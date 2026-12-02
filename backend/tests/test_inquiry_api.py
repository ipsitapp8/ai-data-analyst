"""Investigations end to end through the API: submit, run the durable job, read the report, its evidence, its
dashboard and the history -- for datasets with and without dates."""
from __future__ import annotations

import pandas as pd
import pytest

import inquiry_data as data
from app import investigator
from app.agents import llm_client
from app.database import SessionLocal
from app.models import AnalysisJob, Investigation
from platform_helpers import add_member, ask, run_job, workspace

EDU_FILE = "education_student_performance_demo_500.csv"
WHY = "Why are students performing poorly in mathematics?"


@pytest.fixture(scope="module")
def edu_frame() -> pd.DataFrame:
    return data.education()


@pytest.fixture
def edu(client, edu_frame) -> dict:
    return workspace(client, data.csv_bytes(edu_frame), EDU_FILE)


def submit(client, ws: dict, question: str, endpoint: str = "ask", expect: int = 201, **body) -> dict:
    r = client.post(f"/api/investigations/{endpoint}", headers=ws["h"],
                    json={"dataset_id": ws["ds"], "question": question, **body})
    assert r.status_code == expect, (question, r.status_code, r.text)
    return r.json()


def finished(client, ws: dict, question: str, script: dict | None = None, endpoint: str = "ask", **body) -> dict:
    out = submit(client, ws, question, endpoint, **body)
    assert run_job(out["job_id"], script) == "succeeded", question
    return client.get(f"/api/investigations/{out['investigation_id']}", headers=ws["h"]).json()


def get(client, ws: dict, path: str) -> dict:
    r = client.get(path, headers=ws["h"])
    assert r.status_code == 200, (path, r.text)
    return r.json()


def failed_checks(client, ws: dict, question_id: int) -> list[tuple]:
    evidence = get(client, ws, f"/api/questions/{question_id}/evidence")
    records = evidence.get("claims") or evidence.get("records") or []
    assert records, evidence.keys()
    return [(r["claim_type"], c["check"], c["detail"]) for r in records for c in r["checks"] if c["outcome"] == "fail"]


# ------------------------------------------------------------ the dataset --

def test_the_profile_of_an_undated_dataset(client, edu):
    profile = get(client, edu, f"/api/investigations/datasets/{edu['ds']}/profile")
    assert profile["filename"] == EDU_FILE and profile["rows"] == 500 and profile["dates"] == []
    assert "math score" in profile["measures"] and "lunch" in profile["dimensions"]
    assert profile["examples"] and profile["model_available"] is False
    assert any(c["id"] == "time_change" and not c["available"] for c in profile["capabilities"])


def test_every_suggested_question_can_be_submitted(client, edu):
    profile = get(client, edu, f"/api/investigations/datasets/{edu['ds']}/profile")
    for question in profile["examples"]:
        preview = submit(client, edu, question, "plan", expect=200)
        assert preview["ok"], (question, preview["clarification"], preview["unanswerable"])


def test_a_preview_runs_nothing(client, edu):
    preview = submit(client, edu, "Does lunch make a difference to math score?", "plan", expect=200)
    assert preview["ok"] and preview["plan"]["factor"] == "lunch" and preview["interpretation"]
    assert get(client, edu, "/api/investigations")["total"] == 0


# ------------------------------------------------------------ end to end --

ACCEPTANCE = [
    "Which group has the highest average math score?", "Which group has the lowest performance?",
    "Is test preparation associated with math score?", "How do reading and writing scores compare?",
    "Which categorical variables are associated with math score?", "Are there unusual score distributions?",
    "Is there a relationship between reading and math scores?",
    "Does the difference in math score between test preparation groups remain after controlling for lunch?",
    "Which variables have the strongest relationship with math score?", "Why do groups perform differently?",
    "Does the reading writing relationship vary across gender?", WHY,
]


@pytest.mark.parametrize("question", ACCEPTANCE)
def test_an_undated_question_is_investigated_and_verified(client, edu, question):
    out = submit(client, edu, question)
    assert out["engine"] == "inquiry" and out["read_as"]["interpretation"]
    assert run_job(out["job_id"]) == "succeeded"
    inv = get(client, edu, f"/api/investigations/{out['investigation_id']}")
    report = inv["report"]
    assert inv["engine"] == "inquiry" and inv["status"] == "complete", report.get("headline")
    assert report["headline"] and report["findings"] and report["limitations"]
    assert inv["question"] == question and inv["dataset_filename"] == EDU_FILE
    assert inv["evidence"]["status"] == "complete"
    assert failed_checks(client, edu, out["question_id"]) == []
    status = get(client, edu, f"/api/questions/{out['question_id']}/status")
    assert status["status"] == "verified" and status["route"] == "inquiry"
    dashboard = get(client, edu, f"/api/questions/{out['question_id']}/dashboard")
    assert dashboard["kpis"] and dashboard["verdict_state"] in ("VERIFIED", "VERIFIED_WITH_CAVEATS")


def test_headline_figures_on_the_dashboard_are_the_files_own(client, edu, edu_frame):
    inv = finished(client, edu, "Is there a difference in math score between lunch groups?")
    dashboard = get(client, edu, f"/api/questions/{inv['question_id']}/dashboard")
    shown = {k["label"]: k["value"] for k in dashboard["kpis"]}
    means = edu_frame.groupby("lunch")["math score"].mean()
    assert shown["Rows analysed"] == "500"
    for level, mean in means.items():
        value = next(v for k, v in shown.items() if k.endswith(level))
        assert float(value.replace(",", "")) == pytest.approx(mean, abs=0.01)


def test_the_statistics_endpoint_lists_the_tests(client, edu):
    inv = finished(client, edu, "Which factors are associated with math score?")
    listed = get(client, edu, f"/api/investigations/{inv['id']}/statistics")["statistics"]
    assert len(listed) == len(inv["report"]["statistics"]) > 0
    assert len(inv["analyses"]) == len(inv["report"]["analyses"])
    assert inv["hypotheses"] and {h["id"] for h in inv["hypotheses"]} == {h["id"] for h in inv["report"]["hypotheses"]}


def test_history_keeps_question_dataset_and_evidence(client, edu):
    first = finished(client, edu, "Which group has the lowest performance?")
    second = finished(client, edu, "Check the data quality")
    history = get(client, edu, "/api/investigations")
    assert history["total"] == 2
    rows = {r["id"]: r for r in history["investigations"]}
    assert rows[first["id"]]["question"] == "Which group has the lowest performance?"
    assert rows[second["id"]]["dataset_filename"] == EDU_FILE and rows[second["id"]]["summary"]
    reopened = get(client, edu, f"/api/investigations/{first['id']}")
    assert reopened["report"] == first["report"] and reopened["evidence"] == first["evidence"]


def test_follow_ups_carry_context_through_the_api(client, edu):
    first = finished(client, edu, "Why are mathematics scores low?")
    second = finished(client, edu, "Compare students who completed test preparation with those who did not.",
                      parent_id=first["id"])
    assert second["parent_id"] == first["id"]
    assert second["report"]["provenance"]["factor"] == "test preparation course"
    assert second["report"]["provenance"]["target"]["columns"] == ["math score"]
    third = finished(client, edu, "Now compare the same groups by lunch type.", parent_id=second["id"])
    plan = third["report"]["reproducibility"]["plan"]
    assert plan["factor"] == "test preparation course" and plan["stratify"] == "lunch"
    assert third["status"] == "complete" and failed_checks(client, edu, third["question_id"]) == []


def test_a_follow_up_cannot_cross_datasets_or_teams(client, edu, edu_frame):
    first = finished(client, edu, WHY)
    other = client.post("/api/datasets/upload", headers=edu["h"],
                        files={"file": ("sales.csv", data.csv_bytes(data.sales(False)), "text/csv")}).json()["id"]
    r = client.post("/api/investigations/ask", headers=edu["h"],
                    json={"dataset_id": other, "question": "Why is profit low?", "parent_id": first["id"]})
    assert r.status_code == 400 and "same dataset" in r.text
    outsider = workspace(client, data.csv_bytes(edu_frame), EDU_FILE)
    submit(client, outsider, "Only female students", expect=404, parent_id=first["id"])
    for path in (f"/api/investigations/{first['id']}", f"/api/investigations/datasets/{edu['ds']}/profile"):
        assert client.get(path, headers=outsider["h"]).status_code == 404
    r = client.post("/api/investigations/plan", headers=outsider["h"], json={"dataset_id": edu["ds"], "question": WHY})
    assert r.status_code == 404
    assert client.get(f"/api/investigations/datasets/{edu['ds']}/profile", headers=add_member(client, edu)).status_code == 200


def test_the_questions_page_reaches_the_same_engine(client, edu):
    created = ask(client, edu, "Why is math score low?")
    assert run_job(created["job_id"]) == "succeeded"
    status = get(client, edu, f"/api/questions/{created['question_id']}/status")
    assert status["route"] == "inquiry" and status["status"] == "verified"
    rows = get(client, edu, "/api/investigations")["investigations"]
    assert [r["question_id"] for r in rows] == [created["question_id"]] and rows[0]["engine"] == "inquiry"


def test_submitting_twice_with_one_key_creates_one_investigation(client, edu):
    headers = {**edu["h"], "Idempotency-Key": "same-click"}
    body = {"dataset_id": edu["ds"], "question": WHY}
    a = client.post("/api/investigations/ask", headers=headers, json=body).json()
    b = client.post("/api/investigations/ask", headers=headers, json=body).json()
    assert a["investigation_id"] == b["investigation_id"] and a["created"] and not b["created"]


def test_a_cancelled_investigation_can_be_retried(client, edu):
    out = submit(client, edu, WHY)
    assert client.post(f"/api/questions/{out['question_id']}/cancel", headers=edu["h"]).status_code == 200
    assert client.post(f"/api/jobs/{out['job_id']}/retry", headers=edu["h"]).status_code == 200
    assert run_job(out["job_id"]) == "succeeded"
    inv = get(client, edu, f"/api/investigations/{out['investigation_id']}")
    assert inv["status"] == "complete" and len(inv["analyses"]) == len(inv["report"]["analyses"])


def test_a_dataset_that_vanished_fails_with_a_reason(client, edu):
    out = submit(client, edu, WHY)
    db = SessionLocal()
    try:
        row = db.get(Investigation, out["investigation_id"])
        row.params_json = {**row.params_json, "plan": {**row.params_json["plan"], "target": {
            "kind": "column", "columns": ["a column that was removed"], "agg": "mean", "label": "gone"}}}
        db.commit()
    finally:
        db.close()
    run_job(out["job_id"])
    inv = get(client, edu, f"/api/investigations/{out['investigation_id']}")
    assert inv["status"] == "failed" and "no longer has the column" in inv["report"]["headline"]
    db = SessionLocal()
    try:
        assert db.get(AnalysisJob, out["job_id"]).state != "running"
    finally:
        db.close()


# ----------------------------------------------------- what cannot be done --

def test_a_time_question_on_undated_data_is_explained(client, edu):
    refused = submit(client, edu, "Why did math score drop last month?", expect=422)
    assert "no date column" in refused["detail"]
    refused = submit(client, edu, "Why did math score drop last month?", "hypothesis", expect=400)
    assert "no date column" in refused["detail"]
    assert get(client, edu, "/api/investigations")["total"] == 0


@pytest.mark.parametrize("question, word", [
    ("Why?", "could not tell"), ("Why are operational expenses increasing?", "expenses or costs"),
    ("Will math score rise next year?", "forecast"),
])
def test_unclear_or_unanswerable_questions_say_why(client, edu, question, word):
    assert word in submit(client, edu, question, expect=422)["detail"]
    preview = submit(client, edu, question, "plan", expect=200)
    assert not preview["ok"]


@pytest.mark.parametrize("content", [b"a,b\n", b"only\n1\n1\n1\n"])
def test_a_useless_dataset_is_refused_politely(client, content):
    r = client.post("/api/investigations/ask", headers=(ws := workspace(client))["h"], json={
        "dataset_id": ws["ds"], "question": "Why is a low?"})
    assert r.status_code in (201, 422)
    bad = client.post("/api/datasets/upload", headers=ws["h"], files={"file": ("bad.csv", content, "text/csv")})
    if bad.status_code == 200:
        r = client.post("/api/investigations/ask", headers=ws["h"],
                        json={"dataset_id": bad.json()["id"], "question": "Why is a low?"})
        assert r.status_code == 422 and r.json()["detail"]


# ------------------------------------------------------------- dated data --

def test_a_dated_change_question_still_compares_periods(client):
    ws = workspace(client, data.csv_bytes(data.sales()), "orders.csv")
    out = submit(client, ws, "Why did revenue decrease between April and May?")
    assert out["engine"] == "deterministic" and out["read_as"]["formula"] == 'sum("revenue")'
    assert run_job(out["job_id"]) == "succeeded"
    inv = get(client, ws, f"/api/investigations/{out['investigation_id']}")
    assert [p[:7] for p in (inv["report"]["periods"]["a"][0], inv["report"]["periods"]["b"][0])] == ["2025-04", "2025-05"]


def test_a_dated_dataset_also_answers_questions_that_are_not_about_time(client):
    ws = workspace(client, data.csv_bytes(data.sales()), "orders.csv")
    inv = finished(client, ws, "Which region has the lowest profit margin?")
    assert inv["engine"] == "inquiry" and inv["status"] == "complete"
    assert failed_checks(client, ws, inv["question_id"]) == []
    trend = finished(client, ws, "Show the revenue trend over time")
    assert trend["engine"] == "inquiry" and trend["report"]["provenance"]["time_column"] == "order_date"
    assert failed_checks(client, ws, trend["question_id"]) == []


def test_a_level_per_record_is_averaged_over_a_period(client):
    df = data.sales()
    df["satisfaction_score"] = (df.units % 5) + 1
    ws = workspace(client, data.csv_bytes(df), "orders.csv")
    out = submit(client, ws, "Why did satisfaction score drop last month?")
    assert out["read_as"]["formula"] == 'avg("satisfaction_score")'


def test_the_chosen_date_column_is_stated(client):
    df = data.sales()
    df["created_at"] = df["order_date"]
    ws = workspace(client, data.csv_bytes(df[["created_at"] + [c for c in df.columns if c != "created_at"]]), "orders.csv")
    out = submit(client, ws, "Why did revenue decrease last month?")
    assert out["read_as"]["time_column"] == "order_date" and "created_at" in out["read_as"]["note"]
    named = submit(client, ws, "Why did revenue decrease last month by created at?")
    assert named["read_as"]["time_column"] == "created_at"


def test_a_column_name_with_quotes_can_be_compared_over_time(client):
    df = data.sales().rename(columns={"revenue": 'revenue "net"'})
    ws = workspace(client, data.csv_bytes(df), "orders.csv")
    out = submit(client, ws, 'Why did revenue "net" decrease last month?')
    assert run_job(out["job_id"]) == "succeeded"
    assert get(client, ws, f"/api/investigations/{out['investigation_id']}")["status"] in ("complete", "inconclusive")


# --------------------------------------------------------------- hypotheses --

PROPOSALS = {"hypotheses": [
    {"statement": "Lunch type goes with math scores", "test": "association", "column": "lunch"},
    {"statement": "Attendance explains math scores", "test": "association", "column": "attendance"},
]}


def test_hypotheses_need_a_provider_but_investigate_does_not(client, edu):
    refused = submit(client, edu, WHY, "hypothesis", expect=503)
    assert "No AI model provider" in refused["detail"] and "needs no model" in refused["detail"]
    assert finished(client, edu, WHY)["status"] == "complete"


def test_an_undated_hypothesis_investigation_end_to_end(client, edu, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    inv = finished(client, edu, WHY, {"propose_hypotheses": [PROPOSALS]}, endpoint="hypothesis")
    by = data.by_wording(inv["report"]["hypotheses"])
    assert by["Lunch type goes with math scores"]["status"] == "Supported"
    assert by["Attendance explains math scores"]["status"] == "Failed validation"
    assert inv["report"]["hypothesis_source"]["source"] == "model"
    assert {h["status"] for h in inv["hypotheses"]} >= {"supported", "failed_validation"}
    assert get(client, edu, f"/api/questions/{inv['question_id']}/status")["route"] == "inquiry_hypothesis"
    assert failed_checks(client, edu, inv["question_id"]) == []


def test_losing_the_model_mid_run_keeps_the_deterministic_result(client, edu, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    inv = finished(client, edu, WHY, {}, endpoint="hypothesis")
    assert inv["status"] == "complete" and inv["report"]["findings"]
    assert inv["report"]["hypothesis_source"]["fallback"]
    assert get(client, edu, f"/api/questions/{inv['question_id']}/status")["status"] == "verified"


# ------------------------------------------------------------ period reading --

@pytest.mark.parametrize("question, a, b", [
    ("revenue month over month", ("2025-05-01", "2025-06-01"), ("2025-06-01", "2025-06-30")),
    ("revenue between January and March", ("2025-01-01", "2025-02-01"), ("2025-03-01", "2025-03-31")),
    ("revenue in Q2 vs Q1", ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-06-30")),
    ("revenue from December to January 2025", ("2024-12-01", "2025-01-01"), ("2025-01-01", "2025-01-31")),
    ("revenue year over year", ("2024-01-01", "2024-07-01"), ("2025-01-01", "2025-06-30")),
    ("revenue since 2025-05-01", ("2025-03-01", "2025-05-01"), ("2025-05-01", "2025-06-30")),
])
def test_named_periods_are_read_against_the_datas_calendar(question, a, b):
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", "2025-06-30").strftime("%Y-%m-%d")})
    got = investigator.question_periods(question, df, "d")
    assert "error" not in got, got
    assert tuple(x[:10] for x in got["period_a"]) == a
    assert tuple(x[:10] for x in got["period_b"]) == b


@pytest.mark.parametrize("question", ["revenue between 2019 and 2020", "revenue since 2030-01-01", "revenue March vs March"])
def test_impossible_periods_are_explained(question):
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", "2025-06-30").strftime("%Y-%m-%d")})
    got = investigator.question_periods(question, df, "d")
    assert got and got["error"]


def test_a_vague_event_is_not_turned_into_dates():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", "2025-06-30").strftime("%Y-%m-%d")})
    assert investigator.question_periods("revenue since the relaunch", df, "d") is None
