"""A follow-up can be asked of any finished comparison of two periods -- deterministic, model-driven, or one that
used an approved metric -- and keeps the metric, filters, date column and periods it does not mention."""
import numpy as np
import pandas as pd
import pytest

import inquiry_data as data
from app import investigator, runtime
from app.agents import llm_client
from app.inquiry import catalog as cat
from app.inquiry import planner
from app.inquiry.planner import make_plan
from platform_helpers import run_job, workspace
from test_hypothesis_engine import QUESTION, script

PERIODS = "Why did revenue change between April and May 2025?"


def submit(client, ws, question, endpoint="ask", expect=201, **body):
    r = client.post(f"/api/investigations/{endpoint}", headers=ws["h"],
                    json={"dataset_id": ws["ds"], "question": question, **body})
    assert r.status_code == expect, (question, r.status_code, r.text)
    return r.json()


def finished(client, ws, question, replies=None, endpoint="ask", **body):
    out = submit(client, ws, question, endpoint, **body)
    assert run_job(out["job_id"], replies) == "succeeded", question
    return client.get(f"/api/investigations/{out['investigation_id']}", headers=ws["h"]).json()


@pytest.fixture
def sales(client):
    return workspace(client, data.csv_bytes(data.sales()), "sales.csv")


def days(report):
    return [[str(x)[:10] for x in report["periods"][k]] for k in ("a", "b")]


def test_a_follow_up_of_a_comparison_keeps_metric_and_periods(client, sales):
    first = finished(client, sales, PERIODS)
    assert first["can_follow"]
    second = finished(client, sales, "What about the West?", parent_id=first["id"])
    assert second["report"]["metric"]["formula"] == first["report"]["metric"]["formula"] == 'sum("revenue")'
    assert second["report"]["metric"]["filters"] == [{"column": "region", "op": "==", "value": "West"}]
    assert days(second["report"]) == days(first["report"]) and second["parent_id"] == first["id"]
    third = finished(client, sales, "And month over month?", parent_id=second["id"])
    assert third["report"]["metric"] == second["report"]["metric"]
    assert days(third["report"])[1][0] == "2025-06-01", "a period the follow-up names replaces the earlier one"


def test_an_average_stays_an_average_in_the_follow_up(client, sales):
    first = finished(client, sales, "Why did average revenue change between April and May 2025?")
    second = finished(client, sales, "What about the West?", parent_id=first["id"])
    assert second["report"]["metric"]["formula"] == 'avg("revenue")'


def approve(client, ws, name, formula):
    m = client.post("/api/semantic/metrics", json={"name": name, "formula": formula}, headers=ws["h"]).json()
    r = client.post(f"/api/semantic/metrics/{m['id']}/versions/1/approve", headers=ws["h"])
    assert r.status_code == 200, r.text


def test_a_follow_up_of_an_approved_metric_uses_the_same_definition(client, sales):
    approve(client, sales, "Net take", "sum(revenue) - sum(cost)")
    first = finished(client, sales, "Why did net take change between April and May 2025?")
    assert first["can_follow"] and first["report"]["metric"]["label"] == "Net take"
    second = finished(client, sales, "What about the West?", parent_id=first["id"])
    assert second["report"]["metric"]["formula"] == first["report"]["metric"]["formula"]
    assert second["report"]["metric"]["filters"] == [{"column": "region", "op": "==", "value": "West"}]
    assert days(second["report"]) == days(first["report"])
    named = finished(client, sales, "Why did net take change in the West?", parent_id=first["id"])
    assert named["report"]["metric"]["label"] == "Net take" and days(named["report"]) == days(first["report"])
    refused = submit(client, sales, "Which factors are associated with it?", "ask", expect=422, parent_id=first["id"])
    assert "Net take" in refused["detail"]


def test_a_follow_up_of_a_model_driven_investigation(client, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    ws = workspace(client)
    first = finished(client, ws, QUESTION, script(), endpoint="hypothesis")
    assert first["report"]["engine"] == "hypothesis" and first["can_follow"]
    # without a model
    plain = finished(client, ws, "What about the West?", parent_id=first["id"])
    assert plain["report"]["metric"]["formula"] == first["report"]["metric"]["formula"]
    assert plain["report"]["metric"]["filters"] == [{"column": "region", "op": "==", "value": "West"}]
    assert days(plain["report"]) == days(first["report"])
    # with a model: what was carried over is applied by code, whatever the model proposes
    wandering = {"metric_formula": "sum(units)", "metric_label": "Units", "time_column": "order_date",
                 "period_a": ["2025-01-01", "2025-02-01"], "period_b": ["2025-02-01", "2025-03-01"], "population_filters": [],
                 "expected_direction": "unknown", "assumptions": [], "missing_information": []}
    again = finished(client, ws, "And now in the West?", script(submit_understanding=[wandering]),
                     endpoint="hypothesis", parent_id=first["id"])
    u = again["report"]["understanding"]
    assert u["metric"]["formula"] == first["report"]["metric"]["formula"]
    assert u["metric"]["source"] == "carried over from the question before"
    assert u["metric"]["filters"] == [{"column": "region", "op": "==", "value": "West"}]
    assert days(again["report"]) == days(first["report"])
    assert again["can_follow"] and again["parent_id"] == first["id"]


def test_a_fallen_back_follow_up_keeps_its_place_in_history(client, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    ws = workspace(client)
    first = finished(client, ws, QUESTION)
    out = submit(client, ws, "What about the West?", "hypothesis", parent_id=first["id"])

    def unreachable(hint, **kwargs):
        raise runtime.ProviderUnavailable()

    with runtime.provider_override(unreachable):
        assert run_job(out["job_id"]) == "succeeded"
    second = client.get(f"/api/investigations/{out['investigation_id']}", headers=ws["h"]).json()
    assert second["fallback"]["used"] and second["params"]["fallback"]["from_engine"] == "hypothesis"
    assert second["parent_id"] == first["id"] and second["question"] == "What about the West?"
    assert second["report"]["metric"]["filters"] == [{"column": "region", "op": "==", "value": "West"}]


def test_an_unfinished_investigation_offers_no_follow_up(client, sales):
    out = submit(client, sales, PERIODS)
    waiting = client.get(f"/api/investigations/{out['investigation_id']}", headers=sales["h"]).json()
    assert waiting["can_follow"] is False


@pytest.mark.parametrize("formula, kind", [('sum("revenue")', "column"), ('avg("unit price")', "column"),
                                           ('sum("profit") / sum("revenue")', "ratio"),
                                           ('sum("revenue") - sum("cost")', "metric")])
def test_the_carried_plan_reads_the_metric_that_was_used(formula, kind):
    plan = planner.carried_plan("q", {"formula": formula, "label": "L"}, {"a": ["1", "2"], "b": ["2", "3"], "time_column": "d"})
    assert plan["target"]["kind"] == kind and plan["target"]["formula"] == formula and plan["periods"]["b"] == ["2", "3"]


# ------------------------------------------------ one new column or group --

def chain(first, follow, df):
    catalog = cat.understand(df)
    before = make_plan(first, df, catalog)
    assert before.ok, before.clarification
    return before, make_plan(follow, df, catalog, parent=before.as_dict())


@pytest.fixture(scope="module")
def school():
    r = np.random.default_rng(12)
    n = 300
    g1 = r.integers(4, 18, n)
    return pd.DataFrame({"sex": r.choice(["F", "M"], n), "school": r.choice(["GP", "MS"], n), "age": r.integers(15, 20, n),
                         "studytime": r.integers(1, 5, n), "absences": r.poisson(4, n), "G1": g1,
                         "G3": np.clip(g1 + r.integers(-2, 3, n), 0, 20)})


PAIR = "Is there a relationship between absences and G3 after controlling for age?"


def test_a_new_column_after_a_relationship_is_never_silently_ignored(school):
    _, after = chain(PAIR, "What about studytime?", school)
    assert not after.ok and "studytime" in after.clarification["reason"]
    questions = [o["question"] for o in after.clarification["options"]]
    assert "Is there a relationship between studytime and G3 after controlling for age?" in questions
    assert "Is there a relationship between absences and G3 after controlling for studytime?" in questions
    catalog = cat.understand(school)
    for q in questions:
        chosen = make_plan(q, school, catalog)
        assert chosen.ok and "studytime" in chosen.target["columns"] + chosen.other["columns"] + chosen.controls


def test_a_sibling_column_takes_its_place_in_the_pair_and_the_control_stays(school):
    _, after = chain(PAIR, "What about G1?", school)
    assert after.ok and {after.target["columns"][0], after.other["columns"][0]} == {"absences", "G1"}
    assert after.controls == ["age"] and any("takes the place of 'G3'" in a for a in after.assumptions)


def test_a_grouping_column_after_a_relationship_splits_it(school):
    _, after = chain("Is there a relationship between absences and G3?", "What about school?", school)
    assert after.ok and after.stratify == "school" and after.intent == "relationship"


@pytest.mark.parametrize("first", ["Is there a relationship between absences and G3?",
                                   "Does school make a difference to G3?", "Why is G3 low?"])
@pytest.mark.parametrize("follow", ["And for girls?", "What about only female students?"])
def test_naming_one_group_in_a_follow_up_narrows_the_same_question(school, first, follow):
    before, after = chain(first, follow, school)
    assert after.ok and after.intent == before.intent and after.factor == before.factor
    assert after.filters == [{"column": "sex", "op": "==", "value": "F"}]
    assert after.target["columns"] == before.target["columns"]


def test_a_non_sibling_number_after_a_factor_question_is_read_as_a_factor(school):
    _, after = chain("Which factors are associated with G3?", "What about studytime?", school)
    assert after.ok and after.intent == "relationship"
    assert after.target["columns"] == ["G3"] and after.other["columns"] == ["studytime"]
    assert any("read as a factor of G3" in a for a in after.assumptions)


def test_a_sibling_after_a_factor_question_becomes_the_outcome(school):
    _, after = chain("Which factors are associated with G3?", "What about G1?", school)
    assert after.ok and after.intent == "driver" and after.target["columns"] == ["G1"]


# ------------------------------------------- recorded values and premises --

def shop():
    r = np.random.default_rng(14)
    when = pd.to_datetime("2025-09-01") + pd.to_timedelta(r.integers(0, 61, 4000), unit="D")
    late = when.month == 10
    return pd.DataFrame({"InvoiceDate": when.astype(str), "Quantity": r.poisson(np.where(late, 14, 9)),
                         "UnitPrice": r.uniform(1, 6, 4000).round(2),
                         "Country": r.choice(["United Kingdom", "France", "Germany"], 4000, p=[0.6, 0.2, 0.2])})


def test_a_country_name_is_not_read_as_a_column():
    df = shop()
    catalog = cat.understand(df)
    hits, _ = planner.column_hits("What about the United Kingdom?", catalog)
    assert [h.column for h in hits] == []
    assert [h.column for h in planner.column_hits("What is the unit price in the United Kingdom?", catalog)[0]] == ["UnitPrice"]


def test_naming_a_country_after_a_change_keeps_the_metric_and_does_not_split_by_that_country(client):
    ws = workspace(client, data.csv_bytes(shop()), "shop.csv")
    first = finished(client, ws, "Why did Quantity change between September and October 2025?")
    second = finished(client, ws, "What about the United Kingdom?", parent_id=first["id"])
    report = second["report"]
    assert report["metric"]["formula"] == first["report"]["metric"]["formula"] and "sum" in report["metric"]["formula"]
    assert [f["value"] for f in report["metric"]["filters"]] == ["United Kingdom"]
    assert "Country" not in {r["dimension"] for r in report["ranked_contributors"]}
    assert any("the question fixes Country to one value" in t for t in report["unresolved"])
    df = shop()
    uk = df[(df.Country == "United Kingdom") & df.InvoiceDate.str.startswith("2025-10")]
    assert report["totals"]["b"] == pytest.approx(float(uk.Quantity.sum()))


@pytest.mark.parametrize("question,said", [
    ("Why did Quantity decrease between September and October 2025?", "speaks of a fall, but"),
    ("Why did Quantity increase between September and October 2025?", None),
    ("Why did Quantity change between September and October 2025?", None),
])
def test_a_question_that_gets_the_direction_wrong_is_told_so_first(client, question, said):
    ws = workspace(client, data.csv_bytes(shop()), "shop.csv")
    summary = finished(client, ws, question)["report"]["summary"]
    assert (said in summary and summary.startswith("The question speaks of")) if said else "speaks of" not in summary


def test_a_model_investigation_of_one_country_is_not_split_by_that_country(client, monkeypatch):
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    ws = workspace(client, data.csv_bytes(shop()), "shop.csv")
    first = finished(client, ws, "Why did Quantity change between September and October 2025?")
    replies = script(metric_formula='sum("Quantity")', time_column="InvoiceDate", dimensions=["Country"])
    second = finished(client, ws, "What about the United Kingdom?", replies, "hypothesis", parent_id=first["id"])
    understanding = second["report"]["understanding"]
    assert [f["value"] for f in understanding["metric"]["filters"]] == ["United Kingdom"]
    assert "Country" not in understanding["available_dimensions"] + understanding["dimensions_of_interest"]


@pytest.mark.parametrize("question,delta,said", [
    ("Why did revenue fall?", 5.0, "a fall"),
    ("What drove the drop in revenue?", 5.0, "a fall"),
    ("Why did revenue increase last month?", -5.0, "a rise"),
    ("Why did revenue fall after the price increase?", 5.0, "a fall"),
    ("Why did revenue fall?", -5.0, None),
    ("Why did revenue change after the price increase?", -5.0, None),
    ("Why did the growth rate change?", -5.0, None),
    ("Did revenue rise or fall?", 5.0, None),
])
def test_only_a_clearly_wrong_premise_is_pointed_out(question, delta, said):
    assert investigator._asked_the_other_way(question, delta) == said
