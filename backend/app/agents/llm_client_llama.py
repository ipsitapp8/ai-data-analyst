"""Thin wrapper around a Llama model (OpenAI-compatible endpoint) for
tool-forced structured calls.

Used exclusively by the Critic node (see critic.py) so its independent
verification runs on a genuinely different model family than the
Planner/Executor/Dashboard (which use Gemini, see llm_client.py) -- a
different model catches different mistakes than a different prompt on the
same model does.

Same call_tool/call_text/pretty interface as llm_client.py on purpose, so
critic.py can swap between them with a one-line import change.
"""
from __future__ import annotations

import json
import re
import logging
from typing import Any

import time

from openai import BadRequestError, OpenAI, RateLimitError

from app import config, runtime

logger = logging.getLogger(__name__)

_SCHEMA_RETRIES = 2          # further tries when the server refuses a tool call that does not match its schema
_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.LLAMA_API_KEY:
            raise RuntimeError(
                "LLAMA_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        # the SDK retries 429, 5xx and connection errors itself, waiting longer each time and honouring Retry-After
        _client = OpenAI(api_key=config.LLAMA_API_KEY, base_url=config.LLAMA_BASE_URL,
                         timeout=config.LLM_REQUEST_TIMEOUT_SECONDS, max_retries=config.LLAMA_RETRIES)
    return _client


def _allow_absent(schema: Any) -> Any:
    """The schema with every optional field also accepting null. Some OpenAI-compatible servers (Groq among them) check
    a tool call against its schema and refuse the whole reply when a model writes null for a field it has nothing for."""
    if isinstance(schema, list):
        return [_allow_absent(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _allow_absent(v) for k, v in schema.items() if k != "properties"}
    if "properties" in schema:
        required = set(schema.get("required") or [])
        out["properties"] = {}
        for name, value in schema["properties"].items():
            value = _allow_absent(value)
            if name not in required and isinstance(value, dict) and isinstance(value.get("type"), str):
                value = {**value, "type": [value["type"], "null"]}
                if "enum" in value:
                    value["enum"] = [*value["enum"], None]
            out["properties"][name] = value
    return out


def _drop_absent(args: Any, schema: Any) -> Any:
    """The reply as it reads without those nulls: an optional field given as null is a field not given."""
    if not isinstance(schema, dict):
        return args
    if isinstance(args, list):
        return [_drop_absent(x, schema.get("items")) for x in args]
    if not isinstance(args, dict):
        return args
    properties, required = schema.get("properties") or {}, set(schema.get("required") or [])
    return {k: _drop_absent(v, properties.get(k)) for k, v in args.items()
            if not (v is None and k in properties and k not in required)}


def _refused_call(error: BadRequestError) -> str | None:
    """Why the server refused the model's own tool call as not matching the schema; None for any other bad request."""
    body = error.body if isinstance(error.body, dict) else {}
    detail = body.get("error", body)
    if not isinstance(detail, dict) or detail.get("code") != "tool_use_failed":
        return None
    return str(detail.get("message") or "the call did not match the schema")[:600]


_RATE_RETRIES = 2


def _wait_seconds(error: RateLimitError) -> float | None:
    """How long the provider says to wait before asking again, when that is short enough to wait for; else None."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    names = ["retry-after", "x-ratelimit-reset-tokens"]
    if str(headers.get("x-ratelimit-remaining-requests") or "") == "0":      # only when it is the request count that ran out
        names.append("x-ratelimit-reset-requests")
    for name in names:
        raw = str(headers.get(name) or "").strip()
        match = re.fullmatch(r"(?:(\d+)m)?(?:(\d+(?:\.\d+)?)(ms|s)?)?", raw)
        if not raw or not match:
            continue
        minutes, number, unit = match.groups()
        seconds = float(minutes or 0) * 60 + (float(number) / (1000 if unit == "ms" else 1) if number else 0)
        if seconds > 0:
            wait = seconds + 0.5
            return wait if wait <= config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS else None
    return None


def call_tool(
    system: str,
    user_content: str,
    tool_name: str,
    tool_schema: dict[str, Any],
    tool_description: str,
    max_tokens: int = 4096,
    _fallback: bool = False,
) -> dict[str, Any]:
    """Force the Llama model to respond via a single named tool call and return its args dict.

    `_fallback` marks a call made because the primary provider failed, so the
    run trace shows the switch instead of hiding it."""
    runtime.checkpoint(about_to="llm")
    started = time.monotonic()
    override = runtime.get_provider_override()
    if override is not None:
        out = override("llama", system=system, user_content=user_content, tool_name=tool_name,
                       tool_schema=tool_schema, tool_description=tool_description, max_tokens=max_tokens)
        runtime.note_llm_call("scripted", "scripted", tool_name, 0, 0,
                              int((time.monotonic() - started) * 1000))
        return dict(out)
    client = get_client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
    limited = 0
    if config.BACKUP_PROVIDER == "groq":
        max_tokens = min(max_tokens, 2048)       # the allowance counts the tokens a reply may use, not only those it uses
    for attempt in range(_SCHEMA_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config.LLAMA_MODEL,
                max_tokens=max_tokens,
                messages=messages,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "description": tool_description,
                            "parameters": _allow_absent(tool_schema),
                        },
                    }
                ],
                tool_choice={"type": "function", "function": {"name": tool_name}},
            )
            break
        except RateLimitError as e:
            # a per-minute allowance (Groq's is a few thousand tokens a minute): it refills within seconds, so wait for
            # the time the provider names, as long as that is short, rather than give the whole step up
            wait = _wait_seconds(e)
            if limited >= _RATE_RETRIES or wait is None:
                headers = getattr(getattr(e, "response", None), "headers", None) or {}
                kind = re.search(r"on ([a-z ]+ \(\w+\))", str(e))
                logger.warning("provider_event provider=llama tool=%s rate limit not waited for: limit=%s retry_after=%s "
                               "reset_tokens=%s retries_used=%d", tool_name, kind.group(1) if kind else "unknown",
                               headers.get("retry-after"), headers.get("x-ratelimit-reset-tokens"), limited)
                raise
            limited += 1
            runtime.checkpoint(about_to="llm")
            logger.warning("provider_event provider=llama tool=%s kind=rate_limited category=rate_limited status=429 "
                           "attempt=%d/%d action=retry wait_s=%.0f model=%s", tool_name, limited, _RATE_RETRIES + 1, wait,
                           config.LLAMA_MODEL)
            time.sleep(wait)
        except BadRequestError as e:
            # A model that wrote its call wrongly usually writes it correctly when told what was wrong.
            refused = _refused_call(e)
            if refused is None or attempt == _SCHEMA_RETRIES:
                raise
            runtime.checkpoint(about_to="llm")
            logger.warning("provider_event provider=llama tool=%s kind=malformed_output category=schema_mismatch status=400 "
                           "attempt=%d/%d action=retry", tool_name, attempt + 1, _SCHEMA_RETRIES + 1)
            messages = messages[:2] + [{"role": "user", "content": "Your previous call was refused: " + refused +
                                        " Call the tool again, using exactly the field names and types in its schema."}]

    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", None)
    tokens_out = getattr(usage, "completion_tokens", None)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    message = response.choices[0].message
    for call in message.tool_calls or []:
        if call.function.name == tool_name:
            args = _drop_absent(json.loads(call.function.arguments), tool_schema)
            runtime.note_llm_call(config.BACKUP_PROVIDER, config.LLAMA_MODEL, tool_name, tokens_in, tokens_out, elapsed_ms,
                                  fallback=_fallback)
            return args

    runtime.note_llm_call(config.BACKUP_PROVIDER, config.LLAMA_MODEL, tool_name, tokens_in, tokens_out, elapsed_ms,
                          fallback=_fallback, ok=False)
    raise RuntimeError(f"Llama did not return the expected '{tool_name}' tool call")


def call_text(system: str, user_content: str, max_tokens: int = 2048) -> str:
    client = get_client()
    response = client.chat.completions.create(
        model=config.LLAMA_MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)
