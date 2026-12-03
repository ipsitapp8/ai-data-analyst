"""The backup provider's client with servers that check a tool call against its schema (Groq among them): optional
fields may be null, and a call refused as not matching is asked for again a bounded number of times."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from app import config
from app.agents import llm_client_llama as llama

SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "size": {"type": "number"}, "way": {"type": "string", "enum": ["up", "down"]},
    "steps": {"type": "array", "items": {"type": "object", "properties": {"op": {"type": "string"}, "note": {"type": "string"}},
                                         "required": ["op"]}}}, "required": ["name"]}


def refusal(code: str = "tool_use_failed") -> BadRequestError:
    body = {"code": code, "message": "parameters for tool t did not match schema: missing properties: 'op'"}
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid/v1"))
    return BadRequestError("refused", response=response, body={"error": body})


def reply(arguments: dict):
    call = SimpleNamespace(function=SimpleNamespace(name="t", arguments=json.dumps(arguments)))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))], usage=None)


@pytest.fixture
def server(monkeypatch):
    sent: list[dict] = []

    def install(*answers):
        queue = list(answers)

        def create(**kwargs):
            sent.append(kwargs)
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(llama, "get_client",
                            lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
        return sent

    monkeypatch.setattr(config, "LLAMA_API_KEY", "test-value")
    return install


def ask():
    return llama.call_tool(system="s", user_content="u", tool_name="t", tool_schema=SCHEMA, tool_description="d")


def test_optional_fields_are_sent_as_nullable_and_required_ones_are_not(server):
    sent = server(reply({"name": "a"}))
    ask()
    properties = sent[0]["tools"][0]["function"]["parameters"]["properties"]
    assert properties["name"]["type"] == "string" and properties["size"]["type"] == ["number", "null"]
    assert properties["way"]["enum"] == ["up", "down", None]
    step = properties["steps"]["items"]["properties"]
    assert step["op"]["type"] == "string" and step["note"]["type"] == ["string", "null"]
    assert SCHEMA["properties"]["size"]["type"] == "number", "the caller's schema is not changed"


def test_a_null_for_an_optional_field_reads_as_not_given(server):
    server(reply({"name": "a", "size": None, "way": None, "steps": [{"op": "x", "note": None}]}))
    assert ask() == {"name": "a", "steps": [{"op": "x"}]}


def test_a_null_for_a_required_field_is_refused_as_unusable_so_the_backup_can_answer(server):
    from app.llm_gateway import InvalidOutput
    server(reply({"name": None}))
    with pytest.raises(InvalidOutput, match="required field 'name'"):
        ask()


def test_a_refused_call_is_asked_for_again_with_the_reason(server):
    sent = server(refusal(), reply({"name": "a"}))
    assert ask() == {"name": "a"} and len(sent) == 2
    assert "missing properties" in sent[1]["messages"][-1]["content"] and len(sent[1]["messages"]) == 3


def test_asking_again_is_bounded_and_the_correction_does_not_pile_up(server):
    sent = server(refusal(), refusal(), refusal(), reply({"name": "a"}))
    with pytest.raises(BadRequestError):
        ask()
    assert len(sent) == 3 and all(len(s["messages"]) <= 3 for s in sent)


def test_other_bad_requests_are_not_repeated(server):
    sent = server(refusal("invalid_request_error"))
    with pytest.raises(BadRequestError):
        ask()
    assert len(sent) == 1
