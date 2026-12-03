"""A figure the dataset confirms is verified whatever happens to the AI providers or to the rest of the plan.

Four things are reported on their own and never stand in for each other: each KPI, each chart, the narrative, and whether
the plan was completed. Every expected figure here is computed with plain pandas in the test, never typed in."""
from __future__ import annotations

import io
import json
import re
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import numpy as np
import openai
import pandas as pd
import pytest
from platform_helpers import SALES_CSV, workspace
from test_ai_outage import (CODE, PIPELINE, Gemini, Llama, analyse, daily_quota, gemini_429, llama_429,  # noqa: F401
                            providers, sales)

from app import config, ingest, recheck, verification
from app.agents import offline
from app.database import SessionLocal
from app.models import Dataset

REQUEST = httpx.Request("POST", "https://example.test/v1")
SALES = pd.read_csv(io.BytesIO(SALES_CSV))
AMBITION_BOX = Path(__file__).resolve().parents[2] / "Ambition Box.csv"

# every kind of provider failure, for both providers
FAILURES = {
    "http_429": (gemini_429, llama_429),
    "daily_quota": (daily_quota, llama_429),
    "timeout": (lambda: httpx.ReadTimeout("timed out", request=REQUEST), lambda: openai.APITimeoutError(request=REQUEST)),
}


def lose_the_model_after_the_first_step(first, second):
    """Step 1's code is written, then every provider fails: the plan stops at 1 of 2 steps."""
    calls = {"n": 0}

    class Loses(Gemini):
        def generate_content(self, model, contents, config):
            tool = config.tool_config.function_calling_config.allowed_function_names[0]
            if tool == "submit_code":
                calls["n"] += 1
                if calls["n"] > 1:
                    raise first()
            return super().generate_content(model, contents, config)

    return Loses(first, PIPELINE), Llama(second)


def records_of(client, ws, run) -> dict[str, list[dict]]:
    body = client.get(f"/api/questions/{run.ids['question_id']}/evidence", headers=ws["h"]).json()
    out: dict[str, list[dict]] = {}
    for r in body["records"]:
        out.setdefault(r["claim_type"], []).append(r)
    return out


def check(record: dict, name: str) -> dict:
    return next(c for c in record["checks"] if c["check"] == name)


OPEN = "Give me an executive briefing on the shape of the business"


# ---------------------------------------- 1-3: providers down, figures stay verified --

@pytest.mark.parametrize("failure", list(FAILURES))
def test_figures_and_charts_stay_verified_when_every_provider_fails(client, sales, providers, failure):
    gemini, llama = lose_the_model_after_the_first_step(*FAILURES[failure])
    providers(gemini, llama)
    run = analyse(client, sales, OPEN)
    assert run.job.state == "succeeded", run.question.error
    dash = run.dashboard
    kpis = {k["label"]: k for k in dash["kpis"]}
    # the recomputation is plain pandas on the dataset; the figures shown are the ones it gives
    assert float(kpis["row count"]["value"].replace(",", "")) == len(SALES)
    assert {"row count", "total revenue"} <= set(kpis)
    for label in ("row count", "total revenue"):
        assert kpis[label]["evidence_status"] == "verified", (failure, label)
    records = records_of(client, sales, run)
    for kpi in records["kpi"]:
        recompute = check(kpi, "independent_recomputation")
        assert recompute["outcome"] == "pass" and kpi["recomputed_value"], kpi["claim_text"]
    assert records["kpi"] and all(c["status"] == "verified" for c in records["chart"]), "charts keep their own status"
    assert dash["ai_narrative"] == "unavailable"


def test_the_recomputed_total_is_pandas_own_total(client, sales, providers):
    providers(*lose_the_model_after_the_first_step(daily_quota, llama_429))
    run = analyse(client, sales, OPEN)
    total = next(r for r in records_of(client, sales, run)["kpi"] if r["metric"]["label"] == "total revenue")
    assert float(total["recomputed_value"]) == pytest.approx(float(SALES.revenue.sum()), rel=1e-9)


# --------------------------------------------- 4-7: completeness is its own fact --

def test_two_of_seven_steps_is_an_incomplete_analysis_with_every_missing_step_listed():
    plan = [{"description": f"Step {i}", "goal": "g"} for i in range(1, 8)]
    done = [{"step_index": i, "success": True, "description": plan[i]["description"]} for i in (0, 1)]
    error = NS(failures=[{"provider": "groq", "kind": "rate_limited", "status": 429}])
    ledger = offline.step_ledger(plan, done, error)
    record = verification.analysis_completeness_record(ledger)
    assert record["status"] == "unverified" and record["metric"]["complete"] is False
    assert (record["metric"]["planned"], record["metric"]["computed"]) == (7, 2)
    missing = record["metric"]["missing"]
    assert [m["step_index"] for m in missing] == [2, 3, 4, 5, 6]
    assert all(m["status"] == "not_run" and m["reason"] for m in missing), "each missing step says why"
    assert record["claim_text"] == "Planned steps: 2 of 7 computed"


def test_a_step_that_ran_and_failed_is_not_the_same_as_one_that_never_ran():
    plan = [{"description": "a"}, {"description": "b"}, {"description": "c"}]
    results = [{"step_index": 0, "success": True}, {"step_index": 1, "success": False, "attempts": 3,
                                                    "stderr": "Traceback\nKeyError: 'ratng'"}]
    ledger = offline.step_ledger(plan, results, None)
    assert [e["status"] for e in ledger] == ["computed", "failed", "not_run"]
    assert "KeyError" in ledger[1]["reason"]
    record = verification.analysis_completeness_record(ledger)
    assert check(record, "planned_steps_computed")["outcome"] == "fail"


def test_a_complete_plan_is_complete():
    ledger = offline.step_ledger([{"description": "a"}, {"description": "b"}],
                                 [{"step_index": 0, "success": True}, {"step_index": 1, "success": True}], None)
    record = verification.analysis_completeness_record(ledger)
    assert record["status"] == "verified" and record["metric"]["complete"] is True


def test_the_published_incomplete_analysis_is_never_fully_verified(client, sales, providers):
    providers(*lose_the_model_after_the_first_step(gemini_429, llama_429))
    run = analyse(client, sales, OPEN)
    dash = run.dashboard
    plan = dash["analysis_completeness"]
    assert plan["complete"] is False and (plan["planned"], plan["computed"]) == (2, 1)
    assert plan["missing"] and plan["missing"][0]["reason"] and plan["missing"][0]["description"] == "Revenue by region"
    assert dash["verdict_state"] == "UNVERIFIED" and dash["verified"] is False
    assert "Incomplete: 1 of 2 planned steps were computed" in dash["verification_summary"]
    by_type = dash["evidence_summary"]["by_type"]
    assert by_type["analysis_completeness"]["unverified"] == 1
    assert by_type["kpi"]["verified"] == by_type["kpi"]["claims"] > 0, "verified figures are not downgraded by the gap"


def test_a_figure_the_data_cannot_confirm_is_never_called_verified():
    kpis = [{"label": "Average rating", "value": "4.50", "element_id": "wrong", "source_step_index": 0},
            {"label": "Customer happiness index", "value": "12", "element_id": "unknown", "source_step_index": 0},
            {"label": "Row count", "value": str(len(SALES)), "element_id": "right", "source_step_index": 0},
            {"label": "Row count", "value": "3", "element_id": "no_step", "source_step_index": 9}]
    frame = SALES.assign(rating=3.9)
    structured = recheck.structured_for(kpis, frame, {})
    steps = {0: {"result": {"row_count": len(SALES), "a": 4.5, "b": 12}, "execution_log_id": 1, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": len(SALES)}
    by = {r["element_id"]: r for r in verification.build_evidence(
        kpis=kpis, charts=[], narrative="", narrative_element_id="n", steps=steps, critic=None, dataset=dataset,
        structured=structured, templated_narrative=True) if r["claim_type"] == "kpi"}
    assert by["right"]["status"] == "verified"
    assert by["wrong"]["status"] == "unverified" and check(by["wrong"], "independent_recomputation")["outcome"] == "fail"
    assert by["unknown"]["status"] == "unverified" and check(by["unknown"], "independent_recomputation")["outcome"] == "not_run"
    assert by["no_step"]["status"] == "unverified", "a claim with no computed step behind it is never verified"


def test_verified_figures_stay_verified_beside_unverified_ones_in_a_partial_analysis():
    kpis = [{"label": "Total rows", "value": f"{len(SALES):,}", "element_id": "a", "source_step_index": 0},
            {"label": "Mystery metric", "value": "7", "element_id": "b", "source_step_index": 0}]
    steps = {0: {"result": {"rows": len(SALES), "mystery": 7}, "execution_log_id": 4, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": len(SALES)}
    records = verification.build_evidence(
        kpis=kpis, charts=[], narrative="Rows were counted.", narrative_element_id="n", steps=steps, critic=None,
        dataset=dataset, structured=recheck.structured_for(kpis, SALES, {}), templated_narrative=True)
    ledger = offline.step_ledger([{"description": "a"}, {"description": "b"}], [{"step_index": 0, "success": True}], None)
    records.append(verification.analysis_completeness_record(ledger))
    status = {r["element_id"] or r["claim_type"]: r["status"] for r in records}
    assert status["a"] == "verified" and status["b"] == "unverified" and status["analysis_completeness"] == "unverified"
    summary = verification.summarize_by_type(records)
    assert summary["kpi"]["verified"] == 1 and summary["kpi"]["unverified"] == 1


def test_charts_are_verified_independently_of_the_narrative():
    steps = {0: {"result": {"x": 1}, "execution_log_id": 4, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": 100}
    chart = {"title": "t", "step_index": 0, "element_id": "c1", "plotly_json": {}}
    records = verification.build_evidence(
        kpis=[], charts=[chart], narrative="Sales rose 99999 percent.", narrative_element_id="n", steps=steps,
        critic=None, dataset=dataset, templated_narrative=True)
    by = {r["claim_type"]: r for r in records}
    assert by["narrative"]["status"] == "unverified" and check(by["narrative"], "narrative_numbers_supported")["outcome"] == "fail"
    assert by["chart"]["status"] == "verified", "an unsupported sentence does not touch a chart's own checks"
    no_reviewer = verification.build_evidence(kpis=[], charts=[chart], narrative="Sales rose.", narrative_element_id="n",
                                              steps=steps, critic=None, dataset=dataset)
    assert {r["claim_type"]: r for r in no_reviewer}["chart"]["status"] == "verified"


def test_an_unavailable_narrative_is_not_a_failed_number():
    steps = {0: {"result": {"rows": 1234}, "execution_log_id": 4, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": 100}
    records = verification.build_evidence(kpis=[], charts=[], narrative="Rows is 1,234.", narrative_element_id="n",
                                          steps=steps, critic=None, dataset=dataset, templated_narrative=True)
    narrative = records[0]
    assert check(narrative, "independent_review")["outcome"] == "not_applicable"
    assert check(narrative, "narrative_numbers_supported")["outcome"] == "pass"
    waiting = verification.build_evidence(kpis=[], charts=[], narrative="Rows is 1,234.", narrative_element_id="n",
                                          steps=steps, critic=None, dataset=dataset)[0]
    assert check(waiting, "independent_review")["outcome"] == "not_run", "a reviewer that never ran is a different thing"


def test_a_failed_figure_check_is_not_hidden_by_the_outage():
    kpis = [{"label": "Total rows", "value": "5", "element_id": "a", "source_step_index": 0}]
    steps = {0: {"result": {"rows": 5}, "execution_log_id": 4, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": len(SALES)}
    record = verification.build_evidence(
        kpis=kpis, charts=[], narrative="", narrative_element_id="n", steps=steps, critic=None, dataset=dataset,
        structured=recheck.structured_for(kpis, SALES, {}), templated_narrative=True)[0]
    assert record["status"] == "unverified" and check(record, "independent_recomputation")["reason_code"] == "recomputation_mismatch"


# ------------------------------------ the real file the screenshot was taken from --

pytestmark_real = pytest.mark.skipif(not AMBITION_BOX.exists(), reason="Ambition Box.csv is not present")


@pytestmark_real
def test_the_ambition_box_kpis_recompute_from_the_file():
    frame, report = ingest.read_table(str(AMBITION_BOX))
    assert "column_1" not in frame.columns and frame.shape[1] == 7, "the exported index is dropped at upload"
    raw = pd.read_csv(AMBITION_BOX)
    # the expected figures, computed here with plain pandas
    reviews = raw["review"].str.extract(r"([\d.]+)\s*([kK])?")
    review_total = float((reviews[0].astype(float) * reviews[1].notna().map({True: 1000, False: 1})).sum())
    expected = {"Total rows": len(raw), "Unique companies": raw["name"].nunique(),
                "Average rating": raw["rating"].mean(), "Total reviews": review_total,
                "Companies rated 4+": raw.loc[raw["rating"] >= 4, "name"].nunique(), "Column count": frame.shape[1]}
    kpis = [{"label": k, "value": f"{v:,.2f}" if k == "Average rating" else f"{v:,.0f}", "element_id": k,
             "source_step_index": 0} for k, v in expected.items()]
    structured = recheck.structured_for(kpis, frame, {"Average rating": float(raw["rating"].mean().round(4))})
    steps = {0: {"result": {"k": list(expected.values())}, "execution_log_id": 1, "formula": ""}}
    dataset = {"fingerprint": "f" * 64, "fingerprint_now": "f" * 64, "row_count": len(frame)}
    steps[0]["result"] = {k: v for k, v in expected.items()} | {"Average rating": round(float(expected["Average rating"]), 2)}
    records = {r["element_id"]: r for r in verification.build_evidence(
        kpis=kpis, charts=[], narrative="", narrative_element_id="n", steps=steps, critic=None, dataset=dataset,
        structured=structured, templated_narrative=True) if r["claim_type"] == "kpi"}
    for label, value in expected.items():
        assert float(records[label]["recomputed_value"].strip("'")) == pytest.approx(float(value), rel=1e-5), label
    assert records["Total rows"]["status"] == records["Unique companies"]["status"] == "verified"
    assert records["Average rating"]["status"] == records["Companies rated 4+"]["status"] == "verified"
    assert records["Total reviews"]["status"] == "verified_with_caveats", "rounded source counts are an estimate"
    assert "estimate_from_rounded_source" in records["Total reviews"]["limitations"]


# ------------------------------------------------ 10-11: the exported index column --

def legacy_frame(rows: int = 30, first: str = "column_1", start: int = 0) -> pd.DataFrame:
    return pd.DataFrame({first: np.arange(start, start + rows), "name": [f"c{i}" for i in range(rows)],
                         "rating": np.linspace(3, 5, rows).round(2)})


def test_a_stored_index_column_is_recognised_only_when_it_is_confirmed():
    assert ingest.stored_index_column(legacy_frame()) == "column_1"
    assert ingest.stored_index_column(legacy_frame(start=1)) == "column_1"
    assert ingest.stored_index_column(legacy_frame(first="Unnamed: 0")) == "Unnamed: 0"


@pytest.mark.parametrize("frame", [
    legacy_frame(first="id"), legacy_frame(first="customer_id", start=1), legacy_frame(first="rank", start=1),
    legacy_frame(first="column_1").assign(column_1=lambda d: d.column_1 * 3),                  # not the row positions
    legacy_frame(first="column_1").assign(column_1=lambda d: d.column_1.sample(frac=1, random_state=1).values),
    legacy_frame(first="column_1", start=100),
    legacy_frame(first="column_1")[["column_1"]],                                              # the only column
    legacy_frame(first="column_1")[["name", "column_1", "rating"]],                            # not the first column
])
def test_legitimate_identifiers_and_other_columns_are_preserved(frame):
    assert ingest.stored_index_column(frame) is None


def test_upload_keeps_a_named_id_column_and_drops_only_the_unnamed_index(client):
    named = "id,name,rating\n" + "\n".join(f"{i},c{i},{3 + i % 3}" for i in range(1, 41))
    ws = workspace(client, named.encode(), "named.csv")
    cols = client.get(f"/api/datasets/{ws['ds']}", headers=ws["h"]).json()["profile"]["columns"]
    assert [c["name"] for c in cols][:1] == ["id"]
    unnamed = ",name,rating\n" + "\n".join(f"{i},c{i},{3 + i % 3}" for i in range(40))
    ws = workspace(client, unnamed.encode(), "unnamed.csv")
    cols = client.get(f"/api/datasets/{ws['ds']}", headers=ws["h"]).json()["profile"]["columns"]
    assert [c["name"] for c in cols] == ["name", "rating"]


def store_legacy(ws, frame: pd.DataFrame) -> int:
    """A dataset stored the way older uploads were: the index column kept, under its automatic name."""
    from app.dataset_versions import add_version
    from app.profiling import load_and_profile_csv

    path = config.UPLOADS_DIR / f"{uuid.uuid4().hex}_legacy.csv"
    frame.to_csv(path, index=False)
    _, profile = load_and_profile_csv(str(path))
    db = SessionLocal()
    try:
        dataset = Dataset(team_id=ws["team"], filename="legacy.csv", filepath=str(path), row_count=profile["row_count"],
                          col_count=profile["col_count"], profile_json=profile)
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
        add_version(db, dataset, filename="legacy.csv", filepath=str(path), profile=profile)
        return dataset.id
    finally:
        db.close()


def test_an_already_stored_dataset_is_cleaned_safely_as_a_new_version(client):
    ws = workspace(client)
    frame = legacy_frame(40)
    ds = store_legacy(ws, frame)
    before = client.get(f"/api/datasets/{ds}", headers=ws["h"]).json()
    assert before["col_count"] == 3 and before["version_count"] == 1
    original = Path(config.UPLOADS_DIR / next(p for p in config.UPLOADS_DIR.iterdir() if p.name.endswith("_legacy.csv")).name)
    out = client.post(f"/api/datasets/{ds}/clean-index", headers=ws["h"]).json()
    assert out["cleaned"] is True and out["dropped"] == "column_1" and out["version"] == 2
    after = out["dataset"]
    assert after["col_count"] == 2 and after["version_count"] == 2 and after["row_count"] == len(frame)
    assert [c["name"] for c in after["profile"]["columns"]] == ["name", "rating"]
    assert pd.read_csv(original).columns[0] == "column_1", "the original stored file is untouched"
    again = client.post(f"/api/datasets/{ds}/clean-index", headers=ws["h"]).json()
    assert again["cleaned"] is False and again["version"] == 2, "running it twice changes nothing"


def test_cleaning_leaves_a_dataset_with_a_real_id_column_alone(client):
    ws = workspace(client)
    ds = store_legacy(ws, legacy_frame(40, first="customer_id", start=1))
    out = client.post(f"/api/datasets/{ds}/clean-index", headers=ws["h"]).json()
    assert out["cleaned"] is False and out["version"] == 1
    assert client.get(f"/api/datasets/{ds}", headers=ws["h"]).json()["col_count"] == 3


def test_another_team_cannot_clean_a_dataset(client):
    owner, other = workspace(client), workspace(client)
    ds = store_legacy(owner, legacy_frame(40))
    assert client.post(f"/api/datasets/{ds}/clean-index", headers=other["h"]).status_code == 404


# ------------------------------------- 12: the API, the saved records and the page agree --

def test_the_api_the_saved_evidence_and_the_stored_dashboard_agree(client, sales, providers):
    providers(*lose_the_model_after_the_first_step(gemini_429, llama_429))
    run = analyse(client, sales, OPEN)
    dash = run.dashboard
    evidence = client.get(f"/api/questions/{run.ids['question_id']}/evidence", headers=sales["h"]).json()["records"]
    saved = {r["element_id"]: r["status"] for r in evidence if r["element_id"]}
    for item in dash["kpis"] + dash["charts"]:
        assert item["evidence_status"] == saved[item["element_id"]], item.get("label") or item.get("title")
    counted: dict[str, dict[str, int]] = {}
    for r in evidence:
        row = counted.setdefault(r["claim_type"], {"claims": 0})
        row["claims"] += 1
        row[r["status"]] = row.get(r["status"], 0) + 1
    assert dash["evidence_summary"]["by_type"] == counted
    assert dash["narrative_evidence_status"] == saved[dash["narrative_element_id"]]
    plan = next(r for r in evidence if r["claim_type"] == "analysis_completeness")
    assert dash["analysis_completeness"] == plan["metric"]
    from app.models import Dashboard
    db = SessionLocal()
    try:
        assert db.get(Dashboard, dash["id"]).verdict_state == dash["verdict_state"] == "UNVERIFIED"
    finally:
        db.close()
    assert re.search(r"1 of 2", plan["claim_text"])
    json.dumps(dash)          # everything the page reads is serialisable


def test_when_only_the_writer_fails_the_plan_is_complete_and_the_figures_verified(client, sales, providers):
    answers = {k: v for k, v in PIPELINE.items() if k != "compile_dashboard"}
    providers(Gemini(daily_quota, answers), Llama(llama_429, {k: answers[k] for k in
                                                              ("submit_verification_code", "submit_review")}))
    run = analyse(client, sales, OPEN)
    dash = run.dashboard
    assert dash["ai_narrative"] == "unavailable"
    assert dash["analysis_completeness"]["complete"] is True and dash["analysis_completeness"]["computed"] == 2
    kpis = {k["label"]: k for k in dash["kpis"]}
    assert kpis["row count"]["evidence_status"] == "verified" and kpis["total revenue"]["evidence_status"] == "verified"
    assert float(kpis["row count"]["value"].replace(",", "")) == len(SALES)
