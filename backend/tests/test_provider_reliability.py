"""Timeouts, 429 and 503 handling, bounded retries and failover. No request leaves the machine."""
from __future__ import annotations

import os

import httpx
import pytest
from google.genai import errors

from app import config, runtime
from app.agents import llm_client, llm_client_llama

ARGS = dict(system="s", user_content="u", tool_name="t", tool_schema={"type": "object", "properties": {}},
            tool_description="d")


def api_error(code: int, status: str = ""):
    kind = errors.ClientError if code < 500 else errors.ServerError
    return kind(code, {"error": {"code": code, "status": status, "message": "synthetic"}})


@pytest.fixture
def providers(monkeypatch):
    """A primary that raises what the test lists, a backup that answers, and no real waiting."""
    calls, waits, script = [], [], []
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLAMA_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_FAILOVER_ENABLED", True)
    monkeypatch.setattr(config, "GEMINI_RATE_LIMIT_RETRIES", 2)
    monkeypatch.setattr(llm_client.time, "sleep", waits.append)

    def primary(**kw):
        calls.append("gemini")
        step = script.pop(0) if script else {"ok": "gemini"}
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(llm_client, "call_tool_gemini", primary)
    monkeypatch.setattr(llm_client_llama, "call_tool", lambda **kw: (calls.append("llama"), {"ok": "llama"})[1])
    return calls, waits, script


@pytest.mark.parametrize("code,status", [(429, "RESOURCE_EXHAUSTED"), (503, "UNAVAILABLE"), (500, "INTERNAL"), (504, "DEADLINE_EXCEEDED")])
def test_a_passing_error_is_retried_with_growing_waits_and_then_answered(providers, code, status):
    calls, waits, script = providers
    script += [api_error(code, status), api_error(code, status)]
    assert llm_client.call_tool(**ARGS) == {"ok": "gemini"}
    assert calls == ["gemini"] * 3 and len(waits) == 2 and 0 < waits[0] <= waits[1] <= config.GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS


@pytest.mark.parametrize("code", [429, 503])
def test_after_the_last_retry_the_backup_answers(providers, code):
    calls, _, script = providers
    script += [api_error(code)] * 3
    assert llm_client.call_tool(**ARGS) == {"ok": "llama"}
    assert calls == ["gemini"] * 3 + ["llama"]


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.RemoteProtocolError("reset")])
def test_a_request_that_never_arrived_goes_to_the_backup(providers, error):
    """The gateway fails over at once rather than repeating the request on the provider that could not be reached."""
    calls, waits, script = providers
    script += [error]
    assert llm_client.call_tool(**ARGS) == {"ok": "llama"} and calls == ["gemini", "llama"] and waits == []


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), api_error(400, "INVALID_ARGUMENT"), api_error(401), api_error(404)])
def test_a_slow_or_refused_request_is_not_repeated(providers, error):
    calls, waits, script = providers
    script += [error]
    assert llm_client.call_tool(**ARGS) == {"ok": "llama"} and calls == ["gemini", "llama"] and waits == []


def test_both_failing_is_reported_without_the_error_text(providers, monkeypatch):
    calls, _, script = providers
    script += [api_error(503)] * 3
    monkeypatch.setattr(llm_client_llama, "call_tool", lambda **kw: (_ for _ in ()).throw(TimeoutError("secret detail")))
    with pytest.raises(runtime.ProviderUnavailable) as e:
        llm_client.call_tool(**ARGS)
    assert [f["kind"] for f in e.value.failures] == ["overloaded", "network"]


def test_with_failover_off_nothing_else_is_called(providers, monkeypatch):
    calls, _, script = providers
    monkeypatch.setattr(config, "LLM_FAILOVER_ENABLED", False)
    script += [api_error(503)] * 3
    with pytest.raises(runtime.ProviderUnavailable):
        llm_client.call_tool(**ARGS)
    assert calls == ["gemini"] * 3


def test_both_clients_are_built_with_a_time_limit(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLAMA_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "_client", None)
    monkeypatch.setattr(llm_client_llama, "_client", None)
    backup = llm_client_llama.get_client()
    assert backup.timeout == config.LLAMA_REQUEST_TIMEOUT_SECONDS and backup.max_retries == 0   # the gateway owns retries
    primary = llm_client.get_client()
    assert primary._api_client._http_options.timeout == config.GEMINI_REQUEST_TIMEOUT_SECONDS * 1000
    assert 10_000 <= llm_client._request_timeout_ms() <= config.LLM_REQUEST_TIMEOUT_SECONDS * 1000
    llm_client._client = llm_client_llama._client = None


def test_the_default_limit_leaves_time_to_ask_the_backup():
    """One hanging request must not use up the whole time an investigation waits for a model."""
    if os.getenv("LLM_REQUEST_TIMEOUT_SECONDS"):
        pytest.skip("this environment sets its own request limit")
    assert config.LLM_REQUEST_TIMEOUT_SECONDS * 2 < config.INVESTIGATION_MODEL_WAIT_SECONDS


def test_a_connection_that_never_answers_is_given_up_on(monkeypatch):
    """A real socket that accepts and says nothing: the backup client stops at its limit."""
    import socket
    import threading
    import time

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    held = []
    threading.Thread(target=lambda: held.append(server.accept()), daemon=True).start()
    monkeypatch.setattr(config, "LLAMA_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLAMA_BASE_URL", f"http://127.0.0.1:{server.getsockname()[1]}/v1")
    monkeypatch.setattr(config, "LLAMA_REQUEST_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(llm_client_llama, "_client", None)
    started = time.monotonic()
    try:
        with pytest.raises(Exception) as e:
            llm_client_llama.call_tool(**ARGS)
        assert llm_client.classify_failure(e.value)["kind"] == "network" and time.monotonic() - started < 10
    finally:
        llm_client_llama._client = None
        server.close()


def test_a_spent_daily_allowance_is_not_retried(providers):
    calls, waits, script = providers
    spent = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "synthetic", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "47314s"}]}})
    script += [spent]
    assert llm_client.call_tool(**ARGS) == {"ok": "llama"} and calls == ["gemini", "llama"] and waits == []


def test_a_per_minute_limit_goes_to_the_backup_without_waiting(providers):
    calls, waits, script = providers
    script += [errors.ClientError(429, {"error": {"code": 429, "message": "synthetic", "details": [
        {"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"}]}})]
    assert llm_client.call_tool(**ARGS) == {"ok": "llama"} and calls == ["gemini", "llama"]
