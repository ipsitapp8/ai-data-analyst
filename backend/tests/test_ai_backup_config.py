"""Which provider is the backup: a template value is not a key, and a Groq key stands in when there is no Llama key."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]


def settings(**env) -> dict:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GROQ_", "GEMINI_"))}
    base.update({"LLAMA_API_KEY": "", "GROQ_API_KEY": "", "LLAMA_MODEL": "", "LLAMA_BASE_URL": "", "GROQ_MODEL": ""}, **env)   # a set variable beats .env
    code = ("import json, sys; sys.path.insert(0, '.'); from app import config; "
            "print(json.dumps({'provider': config.BACKUP_PROVIDER, 'set': bool(config.LLAMA_API_KEY), 'model': config.LLAMA_MODEL, "
            "'url': config.LLAMA_BASE_URL}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=base, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-400:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("value", ["your-llama-api-key-here", "changeme", "<paste key>", "token-here"])
def test_a_template_value_is_not_a_key(value):
    from app import config
    assert config._is_template_value(value)  # noqa: SLF001


def test_a_real_looking_key_is_not_a_template():
    from app import config
    assert not config._is_template_value("gsk_a1B2c3D4e5F6g7H8")  # noqa: SLF001


def test_groq_is_the_backup_when_the_llama_key_is_a_template():
    s = settings(LLAMA_API_KEY="your-llama-api-key-here", GROQ_API_KEY="gsk_testtesttesttest", LLAMA_MODEL="Llama-4-Maverick")
    assert s == {"provider": "groq", "set": True, "model": "openai/gpt-oss-120b", "url": "https://api.groq.com/openai/v1"}


def test_a_real_llama_key_wins_over_groq():
    s = settings(LLAMA_API_KEY="real-key-value-123", GROQ_API_KEY="gsk_testtesttesttest")
    assert s["provider"] == "llama" and s["set"] and s["model"] != "openai/gpt-oss-120b"   # the Groq key does not replace it


def test_no_key_at_all_means_no_backup():
    assert settings()["set"] is False


def test_an_investigation_reports_the_provider_that_answered(client):
    """The saved investigation says which provider and model served it, from the run trace, and says nothing when none did."""
    from inquiry_data import education
    from test_inquiry_api import finished
    from app import runtime
    from app.database import SessionLocal
    from app.models import Investigation
    from app.routers.investigations import _ai_served
    import inquiry_data as data
    from platform_helpers import workspace
    ws = workspace(client, data.csv_bytes(education()), "education.csv")
    out = finished(client, ws, "Which factors are associated with the math score?")
    inv_id = out["id"] if "id" in out else out["investigation_id"]
    with SessionLocal() as db:
        inv = db.get(Investigation, inv_id)
        assert _ai_served(db, inv) == {"used_model": False, "providers": []}
        runtime.record_event("llm_call", "reply", {"provider": "groq", "model": "openai/gpt-oss-120b", "ok": True, "fallback": True},
                             question_id=inv.question_id, team_id=inv.team_id)
        runtime.record_event("llm_call", "reply", {"provider": "groq", "model": "openai/gpt-oss-120b", "ok": False, "fallback": True},
                             question_id=inv.question_id, team_id=inv.team_id)
        assert _ai_served(db, inv) == {"used_model": True, "providers": [
            {"provider": "groq", "model": "openai/gpt-oss-120b", "calls": 2, "failed_calls": 1, "as_fallback": True}]}


def test_the_backup_waits_for_a_short_rate_limit_and_not_for_a_long_one():
    import httpx
    from openai import RateLimitError

    from app.agents import llm_client_llama as backup

    def limit(**headers):
        response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://x.test"))
        return RateLimitError("rate limited", response=response, body=None)

    assert backup._wait_seconds(limit(**{"retry-after": "7"})) == 7.5  # noqa: SLF001
    assert backup._wait_seconds(limit(**{"x-ratelimit-reset-tokens": "697ms"})) == pytest.approx(1.197)  # noqa: SLF001
    assert backup._wait_seconds(limit(**{"x-ratelimit-reset-tokens": "1m26.4s"})) is None  # longer than the wait allowed
    assert backup._wait_seconds(limit()) is None  # noqa: SLF001


def test_a_failed_backup_is_named_for_the_vendor_that_serves_it(monkeypatch):
    from app import config, runtime
    failure = [{"provider": "llama", "kind": "rate_limited", "status": 429, "model": "openai/gpt-oss-120b"}]
    monkeypatch.setattr(config, "BACKUP_PROVIDER", "groq")
    assert runtime.ProviderUnavailable.describe(failure) == "Groq (openai/gpt-oss-120b): the usage limit was reached (HTTP 429)."
    monkeypatch.setattr(config, "BACKUP_PROVIDER", "llama")
    assert runtime.ProviderUnavailable.describe(failure).startswith("Llama (")


def test_a_model_interpreted_copilot_message_names_the_provider_that_served_it(monkeypatch):
    from app import copilot
    from app.agents import llm_client

    def served_by_backup(**kwargs):
        llm_client.LAST_PROVIDER = "groq:openai/gpt-oss-120b"
        return {"operations": [{"op": "set_metric", "formula": 'sum("revenue")'}]}
    monkeypatch.setattr(llm_client, "call_tool", served_by_backup)
    profile = {"columns": [{"name": "revenue", "kind": "numeric"}]}
    got = copilot.interpret_with_model("total revenue please", {}, profile)
    assert got["interpreted_by"] == "model" and got["provider"] == "groq:openai/gpt-oss-120b"


def test_when_no_provider_answers_the_copilot_says_nothing_was_interpreted_by_a_model(monkeypatch):
    from app import copilot
    from app.agents import llm_client

    def nobody(**kwargs):
        raise RuntimeError("no provider")
    monkeypatch.setattr(llm_client, "call_tool", nobody)
    assert copilot.interpret_with_model("total revenue please", {}, {"columns": []}) == {"unmapped": True}


def test_the_copilot_model_is_told_a_formula_is_an_aggregation_and_codes_are_not_averaged():
    from app import copilot
    text = copilot.ACTIONS_SYSTEM
    assert "never a bare column name" in text and "sum(col)" in text and "never summed or averaged" in text
