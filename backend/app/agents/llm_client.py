"""Thin wrapper around the Gemini API for tool-forced structured calls.

Kept as a small, provider-specific module so the rest of the agent code
(planner/executor/critic/dashboard) only ever calls call_tool/call_text/pretty
and doesn't know or care which LLM provider is behind them.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any

from google import genai
from google.genai import errors, types

from app import config, llm_gateway, runtime
from app.agents import breaker, llm_client_llama

logger = logging.getLogger(__name__)

# Fallback backoff schedule when Gemini's 429 response doesn't carry a
# RetryInfo delay (it usually does, but don't depend on that). Indexed by
# attempt number; the last value repeats for any attempt beyond it.
_DEFAULT_BACKOFF_SECONDS = (15.0, 30.0)
# Transient 5xx responses come in bursts lasting several seconds, so the waits
# are spaced well apart (about 5 s, then 20 s), each varied by +/-20% so that
# concurrent runs do not all retry at the same instant. Indexed by attempt;
# the last value repeats. Only these statuses are retried: the rest of the 5xx
# range (501, 505, ...) is not a passing condition.
_SERVER_ERROR_BACKOFF_SECONDS = (5.0, 20.0)
_SERVER_ERROR_JITTER = 0.2
_RETRYABLE_SERVER_STATUS = frozenset({500, 502, 503, 504})


def _jitter() -> float:
    """A multiplier in [1 - jitter, 1 + jitter]."""
    return 1.0 + random.uniform(-_SERVER_ERROR_JITTER, _SERVER_ERROR_JITTER)


def _retry_after_seconds(error: BaseException) -> float | None:
    """The provider's own Retry-After, when it is a plain number of seconds.
    Reads that one response header and nothing else."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    try:
        value = float(str(headers.get("retry-after")).strip()) if headers is not None and headers.get("retry-after") else None
    except (TypeError, ValueError, AttributeError):
        return None                      # an HTTP date or anything unexpected: fall back to the schedule
    return value if value is not None and value >= 0 else None


def _server_retry_delay_seconds(error: BaseException, attempt: int) -> float:
    """How long to wait before retrying a transient 5xx. Never longer than
    GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS, and never past the run's own deadline."""
    wait = _retry_after_seconds(error)
    if wait is None:
        wait = _SERVER_ERROR_BACKOFF_SECONDS[min(attempt, len(_SERVER_ERROR_BACKOFF_SECONDS) - 1)] * _jitter()
    wait = max(0.0, min(wait, float(config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS)))
    return min(wait, runtime.remaining_seconds(wait))


def _request_timeout_ms() -> int:
    """The limit for one request: the configured one, or what is left of the run when that is less."""
    left = runtime.remaining_seconds(config.LLM_REQUEST_TIMEOUT_SECONDS)
    return int(max(10.0, min(float(config.LLM_REQUEST_TIMEOUT_SECONDS), left)) * 1000)


def _never_reached(error: BaseException) -> bool:
    """The request did not get through (refused, reset, DNS), so sending it again costs nothing but the wait. A request
    that timed out while being answered is not this: repeating it would double a wait that was already too long."""
    name = type(error).__name__
    return any(w in name for w in ("ConnectError", "ConnectTimeout", "ConnectionError", "RemoteProtocolError", "ReadError"))


def _retry_delay_seconds(error: errors.ClientError, attempt: int) -> float:
    """How long to wait before retrying a 429, preferring the server's own RetryInfo."""
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        body = details.get("error", details)
        for item in body.get("details", []) or []:
            if str(item.get("@type", "")).endswith("RetryInfo"):
                match = re.match(r"([\d.]+)", str(item.get("retryDelay", "")))
                if match:
                    return min(float(match.group(1)), config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS)
    default = _DEFAULT_BACKOFF_SECONDS[min(attempt, len(_DEFAULT_BACKOFF_SECONDS) - 1)] * _jitter()
    return min(default, config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS)


# Quota names are provider identifiers ("GenerateRequestsPerDayPerProjectPerModel-FreeTier"); anything else is dropped.
_QUOTA_ID = re.compile(r"[A-Za-z0-9_.\-]{1,120}")


def _error_details(error: BaseException) -> list[dict]:
    details = getattr(error, "details", None)
    body = details.get("error", details) if isinstance(details, dict) else None
    items = body.get("details") if isinstance(body, dict) else None
    return [i for i in (items or []) if isinstance(i, dict)]


def quota_violations(error: BaseException) -> list[tuple[str, str]]:
    """[(quota id, limit)] a 429 names. Identifiers and numbers only, never the error's message."""
    out = []
    for item in _error_details(error):
        if str(item.get("@type", "")).endswith("QuotaFailure"):
            for v in item.get("violations") or []:
                name, limit = str(v.get("quotaId", "")), str(v.get("quotaValue", ""))
                if _QUOTA_ID.fullmatch(name):
                    out.append((name, limit if limit.isdigit() else "?"))
    return out[:5]


def quota_exhausted(error: BaseException) -> bool:
    """A limit that waiting a few seconds cannot clear: a daily quota, or a quota of zero (the plan does not include
    this model)."""
    return any("perday" in name.lower() or limit == "0" for name, limit in quota_violations(error))


def _provider_wait(error: BaseException) -> float | None:
    """How long the provider itself asked us to wait, uncapped."""
    for item in _error_details(error):
        if str(item.get("@type", "")).endswith("RetryInfo"):
            match = re.match(r"([\d.]+)", str(item.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return _retry_after_seconds(error)

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = genai.Client(api_key=config.GEMINI_API_KEY,
                               http_options=types.HttpOptions(timeout=config.GEMINI_REQUEST_TIMEOUT_SECONDS * 1000))
    return _client


class MalformedOutput(llm_gateway.InvalidOutput):
    """The provider answered, but not with the structured output that was
    required. `diagnosis` says what came back instead (never its content)."""

    def __init__(self, provider: str, tool_name: str, diagnosis: dict):
        super().__init__(f"{provider.capitalize()} did not return the expected '{tool_name}' function call "
                         f"({diagnosis.get('category')}; finish reason {diagnosis.get('finish_reasons') or 'unknown'})")
        self.provider, self.tool_name, self.diagnosis = provider, tool_name, diagnosis


_FILTERED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"}
# Kinds of unusable reply that are worth one more try on the same model (see config.GEMINI_MALFORMED_RETRIES).
MALFORMED_RETRYABLE = frozenset({"empty_response", "no_function_call", "prose_instead_of_function_call", "malformed_function_call"})
_MALFORMED_RETRY_WAIT_SECONDS = 1.5


def diagnose_response(response: Any, tool_name: str) -> dict:
    """Why a response carries no usable function call. Reports the shape of the
    response only -- finish reasons, kinds of parts, names of functions called
    -- and never any generated text or arguments."""
    finish, kinds, called = [], set(), []
    candidates = list(getattr(response, "candidates", None) or [])
    for c in candidates:
        reason = getattr(c, "finish_reason", None)
        finish.append(getattr(reason, "name", None) or (str(reason) if reason else None))
        content = getattr(c, "content", None)
        for part in (getattr(content, "parts", None) or []):
            fc = getattr(part, "function_call", None)
            if fc is not None:
                kinds.add("function_call")
                called.append(str(getattr(fc, "name", ""))[:80])
            elif getattr(part, "text", None):
                kinds.add("text")
    block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    block = getattr(block, "name", None) or (str(block) if block else None)
    reasons = {r for r in finish if r}
    if block:
        category = "prompt_blocked"
    elif not candidates:
        category = "empty_response"
    elif "MAX_TOKENS" in reasons:
        category = "output_truncated"
    elif reasons & {"MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS"}:
        category = "malformed_function_call"
    elif reasons & _FILTERED:
        category = "content_filtered"
    elif called and tool_name not in called:
        category = "wrong_function"
    elif "text" in kinds:
        category = "prose_instead_of_function_call"
    else:
        category = "no_function_call"
    return {"category": category, "finish_reasons": sorted(reasons), "part_kinds": sorted(kinds),
            "functions_called": called[:5], "candidates": len(candidates), "block_reason": block}


# The provider's own status word for an error (the canonical RPC codes). Only
# these exact identifiers are ever recorded; anything else a response carries
# in that field is reduced to a neutral value, so nothing free-form is logged.
PROVIDER_STATUS_WORDS = frozenset({
    "CANCELLED", "UNKNOWN", "INVALID_ARGUMENT", "DEADLINE_EXCEEDED", "NOT_FOUND", "ALREADY_EXISTS", "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED", "FAILED_PRECONDITION", "ABORTED", "OUT_OF_RANGE", "UNIMPLEMENTED", "INTERNAL", "UNAVAILABLE",
    "DATA_LOSS", "UNAUTHENTICATED",
})
STATUS_UNSPECIFIED, STATUS_OTHER = "UNSPECIFIED", "OTHER"


def provider_status_word(exc: BaseException) -> str:
    """The provider's status word if it is a known identifier, UNSPECIFIED when
    the failure carries none, OTHER when it carries something unrecognised."""
    word = getattr(exc, "status", None)
    if word is None or word == "":
        return STATUS_UNSPECIFIED
    return word if isinstance(word, str) and word in PROVIDER_STATUS_WORDS else STATUS_OTHER


def _elapsed_ms(started: float) -> int:
    return max(0, int(round((time.monotonic() - started) * 1000)))


# Reasons a provider gives for refusing a key. Compared as whole identifiers; nothing else in an
# error body is read.
_KEY_REJECTED_REASONS = frozenset({"API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_SERVICE_BLOCKED",
                                   "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED"})


def _key_rejected(exc: BaseException) -> bool:
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return False
    body = details.get("error", details)
    items = body.get("details") if isinstance(body, dict) else None
    return any(isinstance(item, dict) and item.get("reason") in _KEY_REJECTED_REASONS for item in (items or []))


def _not_tried(provider: str, kind: str) -> dict:
    return {"provider": provider, "kind": kind, "status": None, "model": ""}


def _log_not_tried(tool_name: str, reasons: list[dict]) -> None:
    """When no request was made to any provider, say so in the log and the run
    trace. A failed request records itself; a run that failed for want of a
    key used to leave nothing behind to explain it."""
    if any(r["kind"] not in ("not_configured", "disabled") for r in reasons):
        return
    for r in reasons:
        failure = {"kind": r["kind"], "category": r["kind"], "status": None, "finish_reasons": None,
                   "retryable": False, "provider_status": STATUS_UNSPECIFIED}
        log_provider_event(r["provider"], tool_name, failure, attempt=0, max_attempts=0, action="not_tried")


def _failed(provider: str, model: str, exc: BaseException) -> dict:
    failure = classify_failure(exc)
    return {"provider": provider, "kind": failure["kind"], "status": failure["status"], "model": model}


def not_called_kind(exc: "llm_gateway.ProviderError") -> str:
    """Why the gateway did not call a provider at all, as a failure kind (see runtime.ProviderUnavailable.WHY)."""
    return {"PROVIDER_UNAVAILABLE": "circuit_open", "RATE_LIMITED": "rate_limited", "AUTH_ERROR": "auth_rejected",
            "BILLING": "billing_hold"}.get(exc.kind.value, "no_time")


def classify_failure(exc: BaseException) -> dict:
    """A provider failure as a category a person can act on, plus its HTTP
    status when there is one. Built from the exception's type and status code
    only: the message, which could echo request data, is never included."""
    # Gemini's errors carry the HTTP status as `.code`; the OpenAI-compatible client carries it as
    # `.status_code` and uses `.code` for a string, which used to hide the status altogether.
    status = next((v for v in (getattr(exc, "code", None), getattr(exc, "status_code", None))
                   if isinstance(v, int) and not isinstance(v, bool)), None)
    name = type(exc).__name__
    if isinstance(exc, llm_gateway.ProviderError):     # never called: circuit open, rate limited, out of time
        kind = not_called_kind(exc)
        return {"kind": kind, "category": kind, "status": None, "finish_reasons": None, "retryable": False,
                "provider_status": STATUS_UNSPECIFIED}
    if isinstance(exc, MalformedOutput):
        return {"kind": "malformed_output", "category": exc.diagnosis.get("category"), "status": None,
                "finish_reasons": exc.diagnosis.get("finish_reasons"), "retryable": False,
                "provider_status": STATUS_UNSPECIFIED}
    if status == 429:
        # a spent daily/monthly quota is not a burst limit: it is never retried (app/llm_gateway.py)
        quota = llm_gateway.classify(exc) == llm_gateway.ErrorKind.QUOTA_EXHAUSTED
        kind = "quota_exhausted" if quota else "rate_limited"
    elif status == 503:
        kind = "overloaded"
    elif status is not None and status >= 500:
        kind = "server_error"
    elif status in (401, 403) or _key_rejected(exc):
        kind = "authentication"      # Gemini reports a bad key as 400 with reason API_KEY_INVALID
    elif status == 402:
        kind = "billing"             # no billing / API budget on the account: never retried, the provider is held
    elif status == 400 and llm_gateway.classify(exc) == llm_gateway.ErrorKind.MODEL_NOT_FOUND:
        kind = "model_not_found"     # Mistral and OpenRouter answer an unknown model with 400, not 404
    elif status == 400:
        kind = "bad_request"
    elif status == 404:
        kind = "model_not_found"
    elif status is not None:
        kind = "client_error"
    elif name == "ValidationError":
        kind = "invalid_schema"
    elif any(word in name for word in ("Timeout", "Connect", "Network", "Transport")):
        kind = "network"
    elif isinstance(exc, llm_gateway.InvalidOutput) or (
            isinstance(exc, RuntimeError) and "did not return the expected" in str(exc)):
        kind = "malformed_output"
    else:
        kind = "other"
    return {"kind": kind, "category": kind, "status": status, "finish_reasons": None,
            "retryable": kind in ("rate_limited", "overloaded", "server_error"),
            "provider_status": provider_status_word(exc)}


def log_provider_event(provider: str, tool_name: str, failure: dict, *, attempt: int, max_attempts: int, action: str,
                       wait_s: float | None = None, error_type: str = "", model: str = "",
                       elapsed_ms: int | None = None) -> None:
    """One line per provider failure, in the server log and in the run trace.

    Contains: provider, configured model, model step, failure kind, HTTP
    status, the provider's status word (from a fixed list), finish reason, how
    long the failed request took, which attempt this was, and what happens
    next. Never: API keys, headers, prompts, dataset values, error bodies or
    generated text."""
    provider_status = failure.get("provider_status") or STATUS_UNSPECIFIED
    detail = {"provider": provider, "tool": tool_name, "kind": failure["kind"], "category": failure.get("category"),
              "status": failure.get("status"), "finish_reasons": failure.get("finish_reasons"), "attempt": attempt,
              "max_attempts": max_attempts, "action": action, "wait_s": wait_s, "error_type": error_type,
              "model": model, "provider_status": provider_status, "elapsed_ms": elapsed_ms}
    logger.warning("provider_event provider=%s tool=%s kind=%s category=%s status=%s finish_reasons=%s attempt=%d/%d action=%s%s"
                   " model=%s provider_status=%s elapsed_ms=%s",
                   provider, tool_name, failure["kind"], failure.get("category"), failure.get("status"),
                   ",".join(failure.get("finish_reasons") or []) or "-", attempt, max_attempts, action,
                   f" wait_s={wait_s:.0f}" if wait_s is not None else "",
                   model or "-", provider_status, "-" if elapsed_ms is None else elapsed_ms)
    runtime.record_event("provider", f"{provider}:{failure['kind']}", detail)


def _hold(provider: str, model: str, error: BaseException) -> None:
    """After a call has failed for good, keep the provider on hold if the failure calls for it, and say so in the log."""
    failure = classify_failure(error)
    exhausted = failure["kind"] == "rate_limited" and quota_exhausted(error)
    for name, limit in quota_violations(error):
        logger.warning("provider_quota provider=%s model=%s quota_id=%s limit=%s", provider, model, name, limit)
    if failure["kind"] != "rate_limited":
        return  # transient faults (overloaded, 5xx, network) are the gateway circuit's to count (llm_gateway.CircuitBreaker)
    seconds = breaker.failed(provider, model, failure, retry_after=_provider_wait(error), quota_exhausted=exhausted)
    if seconds:
        logger.warning("provider_hold provider=%s model=%s kind=%s seconds=%.0f quota_exhausted=%s", provider, model,
                       failure["kind"], seconds, exhausted)


def _on_hold(provider: str, model: str, tool_name: str) -> dict | None:
    """The failure record for a provider that is on hold (no request is made), else None."""
    held = breaker.blocked(provider, model)
    if held is None:
        return None
    failure = {"kind": held["kind"], "category": "cooling_down", "status": held["status"], "finish_reasons": None,
               "retryable": False, "provider_status": STATUS_UNSPECIFIED}
    log_provider_event(provider, tool_name, failure, attempt=0, max_attempts=0, action="skipped_cooling_down",
                       model=model)
    return {"provider": provider, "kind": held["kind"], "status": held["status"], "model": model}


def _thinking_config():
    """Gemini 3 models spend part of max_output_tokens on internal "thinking". With the small limits used for structured
    answers (a triage verdict, a plan) that budget runs out before the answer is written (finish_reason MAX_TOKENS), so the
    run fails. Keep thinking low for these calls. Older model names do not take a level, so they are left alone."""
    if str(config.GEMINI_MODEL).startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    return None


def _output_limit(max_tokens: int) -> int:
    """Headroom for the little thinking that is still done, so a short answer is never cut off."""
    return max_tokens + 2048 if str(config.GEMINI_MODEL).startswith("gemini-3") else max_tokens


def _attempt_http_options():
    seconds = llm_gateway.current_attempt_timeout()
    return types.HttpOptions(timeout=int(seconds * 1000)) if seconds else None


def call_tool_gemini(
    system: str,
    user_content: str,
    tool_name: str,
    tool_schema: dict[str, Any],
    tool_description: str,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Force Gemini to respond via a single named function call and return its args dict.

    Raw single-provider call with no failover -- use call_tool() for the
    Gemini-then-Llama path.
    """
    runtime.checkpoint(about_to="llm")
    started = time.monotonic()
    override = runtime.get_provider_override()
    if override is not None:
        out = override("gemini", system=system, user_content=user_content, tool_name=tool_name,
                       tool_schema=tool_schema, tool_description=tool_description, max_tokens=max_tokens)
        runtime.note_llm_call("scripted", "scripted", tool_name, 0, 0,
                              int((time.monotonic() - started) * 1000))
        return dict(out)
    client = get_client()
    function_decl = types.FunctionDeclaration(
        name=tool_name,
        description=tool_description,
        parameters=tool_schema,
    )

    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=_output_limit(max_tokens),
            thinking_config=_thinking_config(),
            # the gateway's per-attempt timeout: the configured one, cut to what is left of the step's budget
            http_options=_attempt_http_options(),
            tools=[types.Tool(function_declarations=[function_decl])],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=[tool_name],
                )
            ),
        ),
    )

    usage = getattr(response, "usage_metadata", None)
    tokens_in = getattr(usage, "prompt_token_count", None)
    tokens_out = getattr(usage, "candidates_token_count", None)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    for candidate in response.candidates or []:
        content = candidate.content
        if not content or not content.parts:
            continue
        for part in content.parts:
            fc = part.function_call
            if fc and fc.name == tool_name:
                runtime.note_llm_call("gemini", config.GEMINI_MODEL, tool_name, tokens_in, tokens_out, elapsed_ms)
                args = dict(fc.args or {})
                if not args:
                    # A call with no arguments is still "an answer"; callers validate it. Say so in the log.
                    logger.warning("provider_event provider=gemini tool=%s kind=malformed_output category=empty_arguments "
                                   "status=- finish_reasons=%s attempt=1/1 action=returned_to_caller", tool_name,
                                   getattr(getattr(candidate, "finish_reason", None), "name", "-"))
                return args

    runtime.note_llm_call("gemini", config.GEMINI_MODEL, tool_name, tokens_in, tokens_out, elapsed_ms, ok=False)
    raise MalformedOutput("gemini", tool_name, diagnose_response(response, tool_name))


# Which provider served the most recent call_tool(); recorded so the audit
# trail can show what actually produced a result rather than assuming Gemini.
LAST_PROVIDER: str = "none"


def call_tool(
    system: str,
    user_content: str,
    tool_name: str,
    tool_schema: dict[str, Any],
    tool_description: str,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Gemini first, automatically failing over to Llama.

    Covers both common Gemini failures: a 429 once the free-tier per-minute cap
    is hit, and the model replying with prose instead of the required function
    call. A 429 gets a bounded, blocking retry first (this call already runs
    on the graph's background thread, so sleeping here doesn't stall the API) --
    the free-tier window is short enough that most 429s clear on their own
    within a retry or two. Once retries are exhausted, or for any other error,
    the run continues on Llama instead of dying mid-pipeline.
    """
    global LAST_PROVIDER
    kwargs = dict(
        system=system,
        user_content=user_content,
        tool_name=tool_name,
        tool_schema=tool_schema,
        tool_description=tool_description,
        max_tokens=max_tokens,
    )
    failures: list[str] = []
    reasons: list[dict] = []          # one structured entry per provider, for the message a user sees

    if runtime.get_provider_override() is not None:
        LAST_PROVIDER = "scripted"
        return call_tool_gemini(**kwargs)

    if config.LLM_HYBRID_ROUTING_ENABLED:
        # Agent-specific provider chains (app/llm/routing.py). Off by default: the path below is then unchanged.
        from app.llm import routing
        try:
            out, info = routing.call_tool(kwargs)
        except runtime.ProviderUnavailable:
            LAST_PROVIDER = "none"
            raise
        LAST_PROVIDER = f"{info['provider']}:{info['model']}"
        return out

    # The whole step -- retries and the fallback together -- has one time budget (app/llm_gateway.py).
    deadline = llm_gateway.Deadline()
    # What follows a Gemini failure that is not retried, and the total number of tries allowed.
    backup = bool(config.LLAMA_API_KEY) and config.LLM_FAILOVER_ENABLED
    next_step = "failover_to_llama" if backup else "give_up_no_backup_provider"
    tries = config.GEMINI_RATE_LIMIT_RETRIES + 1

    # Llama (Groq) first when it is the configured primary; Gemini then becomes the backup below.
    llama_tried = False
    held_llama = None
    if config.LLM_PRIMARY == "llama" and config.LLAMA_API_KEY:
        llama_tried = True
        out = _try_llama(kwargs, deadline, failures, reasons, call_kwargs={},
                         give_up_action="failover_to_gemini" if config.GEMINI_API_KEY else "give_up",
                         wait_ok=not config.GEMINI_API_KEY)
        if out is not _NOT_SERVED:
            LAST_PROVIDER = f"llama:{config.LLAMA_MODEL}"
            llm_gateway.note_request(True)
            return out

    if config.GEMINI_API_KEY:
        out = _try_gemini(kwargs, deadline, failures, reasons, backup=backup, next_step=next_step,
                          wait_ok=not (backup and not llama_tried), fallback=llama_tried)
        if out is not _NOT_SERVED:
            LAST_PROVIDER = f"gemini:{config.GEMINI_MODEL}"
            llm_gateway.note_request(True, fallback=llama_tried)
            return out
    else:
        failures.append("gemini: no GEMINI_API_KEY set")
        reasons.append(_not_tried("gemini", "not_configured"))

    if llama_tried:
        pass  # already tried first; its failure is recorded above
    elif not config.LLM_FAILOVER_ENABLED and config.GEMINI_API_KEY:
        failures.append("llama: failover disabled (LLM_FAILOVER_ENABLED=false)")
        reasons.append(_not_tried("llama", "disabled"))
    elif config.LLAMA_API_KEY and (held_llama := _on_hold("llama", config.LLAMA_MODEL, tool_name)):
        failures.append(f"llama({config.LLAMA_MODEL}): on hold after a recent failure")
        reasons.append(held_llama)
    elif config.LLAMA_API_KEY:
        served_as_fallback = bool(config.GEMINI_API_KEY)
        out = _try_llama(kwargs, deadline, failures, reasons, call_kwargs={"_fallback": served_as_fallback},
                         give_up_action="give_up", fallback=served_as_fallback)
        if out is not _NOT_SERVED:
            LAST_PROVIDER = f"llama:{config.LLAMA_MODEL}"
            logger.info("Served by Llama (%s).", config.LLAMA_MODEL)
            llm_gateway.note_request(True, fallback=served_as_fallback)
            return out
    else:
        failures.append("llama: no LLAMA_API_KEY set")
        reasons.append(_not_tried("llama", "not_configured"))

    LAST_PROVIDER = "none"
    llm_gateway.note_request(False)
    _log_not_tried(tool_name, reasons)
    raise runtime.ProviderUnavailable(
        "Both model providers failed for this step.\n  - " + "\n  - ".join(failures), failures=reasons,
    )


_NOT_SERVED = object()


def _try_gemini(kwargs: dict, deadline: "llm_gateway.Deadline", failures: list[str], reasons: list[dict], *,
                backup: bool, next_step: str, wait_ok: bool, fallback: bool = False) -> Any:
    """Gemini under the gateway, with its bounded retries: 429 burst limits (RetryInfo first), transient 5xx
    (spaced, jittered waits) and transient malformed output -- all inside the step's deadline, keeping time back for
    the backup when there is one. Returns the tool arguments, or _NOT_SERVED after recording why.

    The existing Gemini -> Llama path and the hybrid router (app/llm/routing.py) both call this, so Gemini behaves
    identically under either."""
    tool_name = kwargs["tool_name"]
    tries = config.GEMINI_RATE_LIMIT_RETRIES + 1
    attempt = 0
    malformed_retries = 0
    last_error: BaseException | None = None      # the failure that preceded a circuit that then refused the retry
    held = _on_hold("gemini", config.GEMINI_MODEL, tool_name)      # the cooldown after a usage limit (agents/breaker.py)
    if held:
        failures.append(f"gemini({config.GEMINI_MODEL}): on hold after a recent failure")
        reasons.append(held)
        return _NOT_SERVED
    while True:
        # wait out a running Retry-After only when Gemini is the last provider that can take the step
        why = llm_gateway.admit("gemini", deadline, wait_ok=wait_ok)
        if why is not None:
            # circuit open, rate limit still in force, or no time left: not called at all
            llm_gateway.note_skipped("gemini", why)
            if last_error is not None:
                _hold("gemini", config.GEMINI_MODEL, last_error)      # the circuit opened on this call's own failures
            failures.append(f"gemini({config.GEMINI_MODEL}): not called ({why.replace('_', ' ')})")
            reasons.append({"provider": "gemini", "kind": why, "status": None, "model": config.GEMINI_MODEL})
            log_provider_event("gemini", tool_name, _skip_failure(why), attempt=attempt, max_attempts=tries,
                               action=next_step, model=config.GEMINI_MODEL)
            break
        started = time.monotonic()
        try:
            with llm_gateway.attempt_timeout(deadline.attempt_timeout(
                    config.GEMINI_REQUEST_TIMEOUT_SECONDS,
                    reserve=config.LLM_FALLBACK_RESERVE_SECONDS if backup else 0.0)):
                out = call_tool_gemini(**kwargs)
            llm_gateway.note_success("gemini", _elapsed_ms(started), fallback=fallback)
            breaker.succeeded("gemini", config.GEMINI_MODEL)
            return out
        except runtime.RunAborted:
            llm_gateway.breaker("gemini").release()
            raise  # cancelled / over budget: not a provider failure, never fail over
        except errors.ClientError as e:
            last_error = e
            failure = classify_failure(e)
            kind = llm_gateway.note_failure("gemini", e, _elapsed_ms(started))
            # a burst limit is retried, inside the budget; an exhausted quota never is
            if e.code == 429 and kind == llm_gateway.ErrorKind.RATE_LIMITED and attempt < config.GEMINI_RATE_LIMIT_RETRIES:
                wait_s = _retry_delay_seconds(e, attempt)
                if _retry_fits(deadline, wait_s, backup):
                    attempt += 1
                    log_provider_event("gemini", tool_name, failure, attempt=attempt, max_attempts=tries, action="retry",
                                       wait_s=wait_s, error_type=type(e).__name__, model=config.GEMINI_MODEL,
                                       elapsed_ms=_elapsed_ms(started))
                    time.sleep(wait_s)
                    continue
            failures.append(f"gemini({config.GEMINI_MODEL}): {e}")
            reasons.append(_failed("gemini", config.GEMINI_MODEL, e))
            log_provider_event("gemini", tool_name, failure, attempt=attempt + 1, max_attempts=tries,
                               action=next_step, error_type=type(e).__name__, model=config.GEMINI_MODEL,
                               elapsed_ms=_elapsed_ms(started))
            _hold("gemini", config.GEMINI_MODEL, e)
            break
        except errors.ServerError as e:
            last_error = e
            # Transient 5xx: the provider's side, and usually brief. Retried with spaced,
            # jittered waits inside the same attempt bound as rate limits (one counter for
            # both, so a call never makes more than `tries` requests whatever the mix).
            failure = classify_failure(e)
            llm_gateway.note_failure("gemini", e, _elapsed_ms(started))
            if e.code in _RETRYABLE_SERVER_STATUS and attempt < config.GEMINI_RATE_LIMIT_RETRIES:
                wait_s = _server_retry_delay_seconds(e, attempt)
                if _retry_fits(deadline, wait_s, backup):
                    attempt += 1
                    log_provider_event("gemini", tool_name, failure, attempt=attempt, max_attempts=tries, action="retry",
                                       wait_s=wait_s, error_type=type(e).__name__, model=config.GEMINI_MODEL,
                                       elapsed_ms=_elapsed_ms(started))
                    time.sleep(wait_s)
                    continue
            failures.append(f"gemini({config.GEMINI_MODEL}): {e}")
            reasons.append(_failed("gemini", config.GEMINI_MODEL, e))
            log_provider_event("gemini", tool_name, failure, attempt=attempt + 1, max_attempts=tries,
                               action=next_step, error_type=type(e).__name__, model=config.GEMINI_MODEL,
                               elapsed_ms=_elapsed_ms(started))
            _hold("gemini", config.GEMINI_MODEL, e)
            break
        except Exception as e:  # noqa: BLE001 - any other Gemini failure should try the backup
            last_error = e
            # MalformedOutput: the model answered without the required structured output. A transient
            # kind (empty reply, prose, a malformed call) gets a bounded retry on Gemini first; anything
            # else, or once that is used up, hands the step to the backup provider. A timeout is not
            # retried on Gemini: the time goes to the backup instead.
            llm_gateway.note_failure("gemini", e, _elapsed_ms(started))
            if (isinstance(e, MalformedOutput) and e.diagnosis.get("category") in MALFORMED_RETRYABLE
                    and malformed_retries < config.GEMINI_MALFORMED_RETRIES
                    and _retry_fits(deadline, _MALFORMED_RETRY_WAIT_SECONDS, backup)):
                malformed_retries += 1
                wait_s = _MALFORMED_RETRY_WAIT_SECONDS * _jitter()
                log_provider_event("gemini", tool_name, classify_failure(e), attempt=malformed_retries,
                                   max_attempts=config.GEMINI_MALFORMED_RETRIES + 1, action="retry", wait_s=wait_s,
                                   error_type=type(e).__name__, model=config.GEMINI_MODEL, elapsed_ms=_elapsed_ms(started))
                time.sleep(wait_s)
                continue
            failures.append(f"gemini({config.GEMINI_MODEL}): {e}")
            reasons.append(_failed("gemini", config.GEMINI_MODEL, e))
            log_provider_event("gemini", tool_name, classify_failure(e), attempt=attempt + 1, max_attempts=tries,
                               action=next_step, error_type=type(e).__name__, model=config.GEMINI_MODEL,
                               elapsed_ms=_elapsed_ms(started))
            _hold("gemini", config.GEMINI_MODEL, e)
            break
    return _NOT_SERVED


def _retry_fits(deadline: "llm_gateway.Deadline", wait_s: float, backup: bool) -> bool:
    """A retry on the same provider only if its wait and one attempt still fit, keeping time back for the backup."""
    need = wait_s + config.LLM_MIN_ATTEMPT_SECONDS + (config.LLM_FALLBACK_RESERVE_SECONDS if backup else 0.0)
    return deadline.fits(need)


def _skip_failure(why: str) -> dict:
    return {"kind": why, "category": why, "status": None, "finish_reasons": None, "retryable": False,
            "provider_status": STATUS_UNSPECIFIED}


def _try_llama(kwargs: dict, deadline: "llm_gateway.Deadline", failures: list[str], reasons: list[dict], *,
               call_kwargs: dict, give_up_action: str, fallback: bool = False, wait_ok: bool = True) -> Any:
    """One Llama attempt under the gateway (circuit breaker, deadline, per-request timeout), with at most
    LLAMA_TRANSIENT_RETRIES jittered retries of a timeout / rate limit / outage that fit the budget.
    Returns the tool arguments, or _NOT_SERVED after recording why."""
    tool_name = kwargs["tool_name"]
    attempts = 1 + max(0, config.LLAMA_TRANSIENT_RETRIES)
    held = _on_hold("llama", config.LLAMA_MODEL, tool_name)        # the cooldown after a usage limit (agents/breaker.py)
    if held:
        failures.append(f"llama({config.LLAMA_MODEL}): on hold after a recent failure")
        reasons.append(held)
        return _NOT_SERVED
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        try:
            out = llm_gateway.guarded("llama", lambda: llm_client_llama.call_tool(**kwargs, **call_kwargs),
                                      deadline=deadline, timeout=config.LLAMA_REQUEST_TIMEOUT_SECONDS, fallback=fallback,
                                      wait_ok=wait_ok)
            breaker.succeeded("llama", config.LLAMA_MODEL)
            return out
        except runtime.RunAborted:
            raise
        except llm_gateway.ProviderError as e:      # not called: circuit open, rate limited, or out of time
            why = not_called_kind(e)
            failures.append(f"llama({config.LLAMA_MODEL}): not called ({why.replace('_', ' ')})")
            reasons.append({"provider": "llama", "kind": why, "status": None, "model": config.LLAMA_MODEL})
            log_provider_event("llama", tool_name, _skip_failure(why), attempt=attempt - 1, max_attempts=attempts,
                               action=give_up_action, model=config.LLAMA_MODEL)
            return _NOT_SERVED
        except Exception as e:  # noqa: BLE001 - recorded; retried once if transient, else the next provider
            kind = llm_gateway.classify(e)
            wait_s = llm_gateway.jittered(min(llm_gateway.retry_after_seconds(e) or 2.0,
                                              float(config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS)))
            if (kind in llm_gateway.TRANSIENT and kind != llm_gateway.ErrorKind.TIMEOUT and attempt < attempts
                    and deadline.fits(wait_s + config.LLM_MIN_ATTEMPT_SECONDS)):
                log_provider_event("llama", tool_name, classify_failure(e), attempt=attempt, max_attempts=attempts,
                                   action="retry", wait_s=wait_s, error_type=type(e).__name__, model=config.LLAMA_MODEL,
                                   elapsed_ms=_elapsed_ms(started))
                time.sleep(wait_s)
                continue
            failures.append(f"llama({config.LLAMA_MODEL}): {e}")
            reasons.append(_failed("llama", config.LLAMA_MODEL, e))
            log_provider_event("llama", tool_name, classify_failure(e), attempt=attempt, max_attempts=attempts,
                               action=give_up_action, error_type=type(e).__name__, model=config.LLAMA_MODEL,
                               elapsed_ms=_elapsed_ms(started))
            _hold("llama", config.LLAMA_MODEL, e)
            return _NOT_SERVED
    return _NOT_SERVED


def call_text(system: str, user_content: str, max_tokens: int = 2048) -> str:
    """Plain text completion, used for the narrative summary. Under hybrid routing it walks the Narrator's chain,
    each provider through its plain chat call (never the tool-call path)."""
    if config.LLM_HYBRID_ROUTING_ENABLED and runtime.get_provider_override() is None:
        from app.llm import routing
        return routing.call_text(system, user_content, max_tokens)
    return _gemini_text(system, user_content, max_tokens)


def _gemini_text(system: str, user_content: str, max_tokens: int = 2048) -> str:
    client = get_client()
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=_output_limit(max_tokens),
            thinking_config=_thinking_config(),
            http_options=_attempt_http_options(),
        ),
    )
    return (response.text or "").strip()


def pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def provider_available(tool_name: str | None = None) -> bool:
    """Whether some model could serve a call right now, as far as configuration
    can tell. A test double installed with `runtime.provider_override` answers
    for itself when it defines `can_answer(tool_name)`."""
    override = runtime.get_provider_override()
    if override is not None:
        can = getattr(override, "can_answer", None)
        return bool(can(tool_name)) if callable(can) and tool_name else True
    if config.LLM_HYBRID_ROUTING_ENABLED:
        from app.llm import routing
        return routing.provider_available(tool_name)
    # A provider whose circuit is open is not available now: callers then take their deterministic paths at
    # once instead of waiting on a provider that has just failed repeatedly.
    gemini = bool(config.GEMINI_API_KEY) and _circuit_closed_enough("gemini")
    llama = bool(config.LLAMA_API_KEY) and (config.LLM_FAILOVER_ENABLED or not config.GEMINI_API_KEY) \
        and _circuit_closed_enough("llama")
    return gemini or llama


def _circuit_closed_enough(provider: str) -> bool:
    b = llm_gateway.breaker(provider)
    return b.state() != llm_gateway.CircuitBreaker.OPEN and not b.credentials_rejected() and not b.billing_held()
