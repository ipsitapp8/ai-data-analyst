"""What happens around the model: its proposals are checked, and whatever it does -- answer late, answer badly or not
at all -- the computed investigation is delivered."""
import datetime as dt
import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

import inquiry_data as data
from app import config, runtime
from app.agents import llm_client
from app.evals.scripted import ScriptedProvider
from app.inquiry import catalog as cat
from app.inquiry import engine, hypotheses
from platform_helpers import run_job, workspace

WHY = "Why are students performing poorly in mathematics?"
GOOD = {"statement": "Lunch type is associated with math score", "test": "association", "column": "lunch"}


@pytest.fixture(scope="module")
def edu() -> pd.DataFrame:
    return data.education()


def run(df, question=WHY, **kw):
    _, report = engine.plan_and_run(df, question, **kw)
    return report


def proposed(report) -> list[dict]:
    return [h for h in report["hypotheses"] if h["source"] == "model"]


def answering(*items) -> ScriptedProvider:
    return ScriptedProvider({"propose_hypotheses": [{"hypotheses": list(items)}]})


class Slow:
    """A provider that takes `seconds` to reply, then fails the way a lost connection would."""

    def __init__(self, seconds: float, reply: dict | None = None):
        self.seconds, self.reply, self.calls = seconds, reply, 0
        self.release = threading.Event()

    def __call__(self, hint, **kwargs):
        self.calls += 1
        self.release.wait(self.seconds)
        if self.reply is None:
            raise ConnectionError("no reply")
        return self.reply

    def can_answer(self, tool_name):
        return True


# ------------------------------------------------------------- the six statuses --

def test_all_six_statuses_come_from_computed_evidence():
    r = np.random.default_rng(5)
    n = 600
    driver, solo = r.normal(0, 1, n), r.normal(0, 1, n)
    df = pd.DataFrame({"outcome": 3 * driver + 2 * solo + r.normal(0, 1, n), "driver": driver, "solo": solo,
                       "shadow": driver + r.normal(0, .3, n), "unrelated": r.normal(0, 1, n),
                       "few": [1.0, 2.0] + [np.nan] * (n - 2)})
    report = run(df, "Why is outcome low?", proposals=[
        {"statement": "solo goes with outcome", "test": "association", "column": "solo"},
        {"statement": "unrelated goes with outcome", "test": "association", "column": "unrelated"},
        {"statement": "shadow goes with outcome", "test": "association", "column": "shadow"},
        {"statement": "few goes with outcome", "test": "association", "column": "few"},
        {"statement": "ghost goes with outcome", "test": "association", "column": "ghost"},
        {"statement": "few goes with outcome whatever driver is", "test": "difference_remains", "column": "unrelated",
         "other_column": "few"},
    ])
    found = {text: h["status"] for text, h in data.by_wording(proposed(report)).items()}
    assert found["solo goes with outcome"] == "Supported"
    assert found["unrelated goes with outcome"] == "Weakened"
    assert found["shadow goes with outcome"] == "Overlapping factor"
    assert found["few goes with outcome"] == "Not testable"
    assert found["ghost goes with outcome"] == "Failed validation"
    thin = df.head(14)
    report = run(thin.assign(unrelated=r.normal(0, 1, 14)), "Why is outcome low?",
                 proposals=[{"statement": "unrelated goes with outcome", "test": "association", "column": "unrelated"}])
    assert proposed(report)[0]["status"] == "Inconclusive"


# ------------------------------------------------------------ checking proposals --

@pytest.mark.parametrize("wording", ["negatively associated with", "inversely related to"])
def test_a_direction_stated_only_in_words_is_checked(edu, wording):
    item = {"statement": f"Reading score is {wording} math score", "test": "association", "column": "reading score"}
    h = proposed(run(edu, proposals=[item]))[0]
    assert h["status"] == "Weakened" and "other way" in " ".join(h["reasons"])


def test_the_direction_is_checked_when_another_column_is_held_fixed(edu):
    item = {"statement": "Standard lunch goes with lower math score even holding gender fixed", "test": "difference_remains",
            "column": "lunch", "other_column": "gender", "expected_higher": "free/reduced"}
    h = proposed(run(edu, proposals=[item]))[0]
    assert h["status"] == "Weakened" and "other way" in " ".join(h["reasons"])


def test_causal_wording_is_not_endorsed(edu):
    causal = {"statement": "Standard lunch causes higher math scores", "test": "association", "column": "lunch"}
    plain, said = proposed(run(edu, proposals=[GOOD]))[0], proposed(run(edu, proposals=[causal]))[0]
    assert any("does not show that one thing causes" in x for x in said["reasons"])
    assert not any("does not show that one thing causes" in x for x in plain["reasons"])


@pytest.mark.parametrize("item", [
    None, 7, "lunch", [], {}, {"statement": "x"}, {"statement": "x", "test": "association"},
    {"statement": "x", "test": "regression", "column": "lunch"}, {"statement": "x", "test": "association", "column": ["lunch"]},
    {"statement": {"a": 1}, "test": 5, "column": 5}, {"statement": "", "test": "association", "column": "lunch"},
    {"statement": "Lunch raises scores by 12 points", "test": "association", "column": "lunch"},
    {"statement": "x", "test": "association", "column": "math score"},
    {"statement": "x", "test": "association", "column": "lunch<span></span>"},
    {"statement": "x", "test": "interaction", "column": "lunch"},
    {"statement": "x", "test": "interaction", "column": "lunch", "other_column": "lunch"},
    {"statement": "y" * 5000, "test": "association", "column": "ghost"}])
def test_a_malformed_proposal_is_refused_and_nothing_breaks(edu, item):
    with runtime.provider_override(answering(item)):
        report = run(edu, propose=True)
    assert report["status"] == "complete" and report["findings"]
    assert [h["status"] for h in proposed(report)] == ["Failed validation"]
    assert len(proposed(report)[0]["statement"]) <= 300
    assert "none could be tested" in report["hypothesis_source"]["text"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("reply", [{"hypotheses": "lunch"}, {"hypotheses": {"column": "lunch"}}, {"hypotheses": None}, {}])
def test_a_reply_of_the_wrong_shape_falls_back(edu, reply):
    with runtime.provider_override(ScriptedProvider({"propose_hypotheses": [reply]})):
        report = run(edu, propose=True)
    assert report["status"] == "complete" and report["hypothesis_source"]["fallback"] and not proposed(report)


def test_a_verdict_is_attached_to_the_claim_that_was_tested(edu):
    """The sentence says one thing, the test columns say the reverse: the verdict belongs to what was measured."""
    muddled = {"statement": "The gap between lunch groups remains when gender is held fixed", "test": "difference_remains",
               "column": "gender", "other_column": "lunch"}
    h = proposed(run(edu, proposals=[muddled]))[0]
    assert h["statement"] == "'gender' is still associated with math score when 'lunch' is held fixed"
    assert "Proposed as: “The gap between lunch groups remains when gender is held fixed”" in h["reasons"]


def test_the_model_is_told_which_groups_are_compared_and_given_no_records(edu):
    plan, _ = engine.plan_and_run(edu, "Why do math scores differ between lunch groups?")
    seen = {}

    def spy(hint, **kw):
        seen.update(json.loads(kw["user_content"]))
        return {"hypotheses": [GOOD]}

    with runtime.provider_override(spy):
        run(edu, "Why do math scores differ between lunch groups?", propose=True)
    assert plan.factor == "lunch" and seen["compared_across"] == "lunch"
    assert all(set(c) <= {"name", "kind", "values"} for c in seen["columns"])
    assert "math score" not in [c["name"] for c in seen["columns"]]


# ------------------------------------------------------------- slow and absent --

def test_a_model_that_never_answers_is_given_up_on(edu, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATION_MODEL_WAIT_SECONDS", 0.6)
    slow = Slow(30)
    started = time.monotonic()
    with runtime.provider_override(slow):
        report = run(edu, propose=True)
    slow.release.set()
    assert time.monotonic() - started < 10
    assert report["status"] == "complete" and report["findings"]
    assert "no answer arrived within the time allowed" in report["hypothesis_source"]["reason"]


def test_the_wait_ends_before_the_runs_own_deadline(edu):
    ctx = runtime.RunContext(question_id=1, record=False, deadline_at=dt.datetime.utcnow() + dt.timedelta(seconds=31))
    slow = Slow(30)
    started = time.monotonic()
    with runtime.run_context(ctx), runtime.provider_override(slow):
        report = run(edu, propose=True)
    slow.release.set()
    assert time.monotonic() - started < 15 and report["hypothesis_source"]["fallback"]
    assert dt.datetime.utcnow() < ctx.deadline_at, "the report is ready while the run still has time to save it"


def test_with_no_time_left_the_model_is_not_asked(edu):
    ctx = runtime.RunContext(question_id=1, record=False, deadline_at=dt.datetime.utcnow() + dt.timedelta(seconds=20))
    provider = answering(GOOD)
    with runtime.run_context(ctx), runtime.provider_override(provider):
        report = run(edu, propose=True)
    assert provider.calls == [] and report["hypothesis_source"]["fallback"]


def test_cancelling_while_waiting_stops_the_run(edu):
    asked = time.monotonic()
    ctx = runtime.RunContext(question_id=1, record=False, should_cancel=lambda: time.monotonic() - asked > 0.5)
    slow = Slow(30)
    with runtime.run_context(ctx), runtime.provider_override(slow), pytest.raises(runtime.RunCancelled):
        run(edu, propose=True)
    slow.release.set()
    assert time.monotonic() - asked < 10


def test_a_call_that_was_given_up_on_makes_no_further_request():
    later = []
    done = threading.Event()

    def lingering():
        time.sleep(0.8)
        try:
            runtime.checkpoint(about_to="llm")
            later.append("asked again")
        except runtime.RunCancelled:
            later.append("stopped")
        done.set()

    with runtime.run_context(runtime.RunContext(question_id=1, record=False)):
        with pytest.raises(runtime.ModelTimeout):
            runtime.model_call(lingering, 0.2)
    assert done.wait(5) and later == ["stopped"]


def test_a_reply_in_time_is_returned_and_counted():
    ctx = runtime.RunContext(question_id=1, record=False)
    with runtime.run_context(ctx):
        assert runtime.model_call(lambda: (runtime.note_llm_call("gemini", "m", "t", 11, 7, 1), "ok")[1], 5) == "ok"
    assert (ctx.llm_calls, ctx.tokens_in, ctx.tokens_out, ctx.providers) == (1, 11, 7, ["gemini:m"])


def test_missing_keys_are_explained_and_the_result_stands(edu, monkeypatch):
    for key in ("GEMINI_API_KEY", "LLAMA_API_KEY"):
        monkeypatch.setattr(config, key, "")
    report = run(edu, propose=True)
    reason = report["hypothesis_source"]["reason"]
    assert report["status"] == "complete" and report["findings"]
    assert "Gemini: no API key is configured" in reason and "Llama: no API key is configured" in reason
    assert "root-cause investigations" not in reason


# ------------------------------------------------------------------ as a job --

@pytest.fixture
def ws(client, edu, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    monkeypatch.setattr(config, "INVESTIGATION_MODEL_WAIT_SECONDS", 0.6)
    return workspace(client, data.csv_bytes(edu), "students.csv")


@pytest.mark.parametrize("dated", [False, True])
def test_a_hypothesis_job_with_a_silent_model_still_delivers(client, monkeypatch, ws, dated):
    if dated:
        ws = workspace(client, data.csv_bytes(data.sales()), "sales.csv")
    question = "Why did revenue change between April and May 2025?" if dated else WHY
    out = client.post("/api/investigations/hypothesis", headers=ws["h"],
                      json={"dataset_id": ws["ds"], "question": question})
    assert out.status_code == 201, out.text
    slow = Slow(30)
    with runtime.provider_override(slow):
        state = run_job(out.json()["job_id"])
    slow.release.set()
    inv = client.get(f"/api/investigations/{out.json()['investigation_id']}", headers=ws["h"]).json()
    assert state == "succeeded" and inv["status"] in ("complete", "inconclusive"), inv["report"].get("error")
    if dated:
        assert inv["params"]["fallback"]["from_engine"] == "hypothesis"
    else:
        assert inv["report"]["hypothesis_source"]["fallback"]
    assert inv["params"].get("plan"), "a follow-up can be asked of it"


def test_a_proposal_never_contradicts_the_verdict_the_same_report_already_reached():
    """A weak column survives correction among a few proposals but not among every column: only one verdict is shown."""
    r = np.random.default_rng(21)
    n = 400
    strong = r.normal(0, 1, n)
    cols = {f"noise {c}": r.normal(0, 1, n) for c in "abcdefghijklmnopqrstuvwxy"}
    weak = r.normal(0, 1, n)
    rating = strong + 0.115 * weak + r.normal(0, 1, n)
    df = pd.DataFrame({**cols, "strong": strong, "weak": weak, "rating": rating})
    question = "Which factors are associated with rating?"
    proposals = [{"statement": "weak goes with rating", "column": "weak", "test": "association"},
                 {"statement": "strong lowers rating", "column": "strong", "test": "association", "expected_higher": "negative"}]
    plain = engine.plan_and_run(df, question)[1]
    screened = {h["statement"].split()[0].lower(): h["status"] for h in plain["hypotheses"]}
    report = engine.plan_and_run(df, question, proposals=proposals)[1]
    of = lambda name: [h for h in report["hypotheses"] if f"'{name}'" in h["statement"].lower()  # noqa: E731
                       or h["statement"].lower().startswith(name + " ")]
    assert len(of("weak")) == 1 and of("weak")[0]["status"] == screened["weak"] != "Supported"
    assert of("weak")[0]["source"] == "model" and any("all 27 columns" in t for t in of("weak")[0]["reasons"])
    assert len(of("strong")) == 1 and of("strong")[0]["status"] == "Weakened", "the proposed direction was wrong"
    assert len(report["hypotheses"]) == len(plain["hypotheses"])
