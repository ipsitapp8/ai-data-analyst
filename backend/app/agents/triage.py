"""Triage node: cheap relevance gate in front of the expensive pipeline.

A full run costs several LLM calls plus one sandboxed container per step, so
gibberish or off-topic questions are rejected here rather than being turned
into a plausible-looking plan and a meaningless "verified" dashboard.
"""
from __future__ import annotations

import logging

from app import runtime
from app.agents import llm_client, prompts
from app.agents.state import AgentState, update_stage

logger = logging.getLogger(__name__)

TRIAGE_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "is_analyzable": {
            "type": "boolean",
            "description": "True only if this question expresses genuine analytical intent the dataset could support.",
        },
        "reason": {
            "type": "string",
            "description": "If rejected, a short user-facing explanation of why. Empty if accepted.",
        },
        "suggestions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "If rejected, 2-3 questions this dataset's columns could actually answer.",
        },
    },
    # Only the verdict is required: an accepted question has no reason and no suggestions. Requiring them made a
    # correct reply from the backup model (reason "") count as unusable, so every rate limit on the first provider
    # failed the whole run here.
    "required": ["is_analyzable"],
}

# Below this, it cannot be a real question -- skip the API call entirely.
MIN_QUESTION_CHARS = 4


def _column_summary(profile: dict) -> str:
    cols = profile.get("columns", [])
    return ", ".join(f"{c['name']} ({c['kind']})" for c in cols) or "(no columns)"


_USAGE_LIMIT_KINDS = ("rate_limited", "quota_exhausted")


def _hit_usage_limit(e: Exception) -> bool:
    """True when the failure is a provider's usage limit. Read from the structured record, never from message text:
    a ProviderUnavailable carries one {"provider", "kind", "status"} per provider (so it works whichever provider hit
    the limit, Gemini or not), and a raw SDK error carries its own status code. Text such as a model name that
    happens to contain "429" is not a rate limit."""
    for f in getattr(e, "failures", None) or []:
        if f.get("kind") in _USAGE_LIMIT_KINDS or f.get("status") == 429:
            return True
    return any(getattr(e, a, None) == 429 for a in ("status_code", "code"))


def triage_node(state: AgentState) -> dict:
    question_id = state["question_id"]
    question = (state.get("question_text") or "").strip()
    update_stage(question_id, "triage", "Checking the question against this dataset")

    if len(question) < MIN_QUESTION_CHARS:
        return {
            "rejected": True,
            "rejection_reason": "That question is too short to analyze. Try asking something specific about the data.",
            "suggestions": [],
        }

    profile = state["profile"]
    user_content = f"""Dataset columns: {_column_summary(profile)}
Rows: {profile.get('row_count')}

Full profile:
{prompts.profile_block(profile)}

User's question: {question!r}
"""

    try:
        out = llm_client.call_tool(
            system=prompts.TRIAGE_SYSTEM,
            user_content=user_content,
            tool_name="submit_triage",
            tool_schema=TRIAGE_TOOL_SCHEMA,
            tool_description="Decide whether this question is worth analyzing.",
            max_tokens=1024,
        )
    except Exception as e:  # noqa: BLE001 - a triage outage must not block real questions
        if isinstance(e, runtime.RunAborted) and not isinstance(e, runtime.ProviderUnavailable):
            raise  # cancelled, past deadline or over budget: stop here
        if isinstance(e, runtime.ProviderUnavailable):
            if _hit_usage_limit(e):
                logger.warning("Triage: the AI providers' usage limit was reached; the run is left to the rule-based engine.")
            # No model at all. That says nothing about the question, so it is never "rejected": the graph answers it
            # with the rule-based engine, or reports the provider failure (app/agents/offline.py).
            raise
        logger.warning("Triage check failed (%s); allowing the question through.", type(e).__name__)
        return {"rejected": False}

    if out.get("is_analyzable", True):
        return {"rejected": False}

    return {
        "rejected": True,
        "rejection_reason": out.get("reason", "").strip()
        or "This question doesn't map to anything in this dataset.",
        "suggestions": list(out.get("suggestions") or [])[:3],
    }
