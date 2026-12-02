"""A verdict on a model's hypothesis is attached only to what was tested, and a report says which model proposed it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import inquiry_data as data
from app import analysis_ops as ops
from app import runtime
from app.agents import llm_client
from app.evals.scripted import ScriptedProvider
from app import hypothesis_engine as he
from app import metric_engine as me
from app.hypothesis_engine import HypothesisEngine
from platform_helpers import run_job, workspace


def engine(df: pd.DataFrame) -> HypothesisEngine:
    made = HypothesisEngine.__new__(HypothesisEngine)
    made.df = df
    return made


def lines(invoice_repeats: bool = True) -> pd.DataFrame:
    n = 600
    return pd.DataFrame({"InvoiceNo": [f"I{i // 5 if invoice_repeats else i}" for i in range(n)],
                         "CustomerID": [i % 40 for i in range(n)], "Country": ["UK"] * n, "Quantity": [1] * n,
                         "Order Value": np.arange(n)})


COUNT = {"op": "component_change", "params": {"formula": "count()", "filters": []}}


@pytest.mark.parametrize("statement,column", [
    ("The volume of orders placed increased in November.", "InvoiceNo"),
    ("There were more transactions in the later period.", "InvoiceNo"),
    ("More customers bought in November.", "CustomerID"),
])
def test_rows_are_not_presented_as_orders_or_customers(statement, column):
    note = engine(lines())._rows_are_not(statement, COUNT, {"expect": "increase"})
    assert note and column in note and "counts rows" in note


def test_a_row_that_is_one_order_needs_no_note():
    assert engine(lines(invoice_repeats=False))._rows_are_not("Orders increased.", COUNT, {"expect": "increase"}) is None


def test_a_sentence_about_rows_or_a_test_that_counts_orders_needs_no_note():
    made = engine(lines())
    assert made._rows_are_not("The number of line items increased.", COUNT, {"expect": "increase"}) is None
    distinct = {"op": "component_change", "params": {"formula": 'count_distinct("InvoiceNo")'}}
    assert made._rows_are_not("Orders increased.", distinct, {"expect": "increase"}) is None
    assert made._rows_are_not("Orders of high value drove the rise.", {"op": "price_volume", "params": {}},
                              {"expect": "price_driven"}) is None


def test_the_count_distinct_formula_counts_orders():
    """The alternative the model is told about is one the product can run."""
    assert me.evaluate(lines(), 'count_distinct("InvoiceNo")')["value"] == 120
    assert "InvoiceNo" in engine(lines())._row_units() and "count_distinct" in engine(lines())._row_units()
    assert engine(lines()[["Country", "Quantity"]])._row_units() == ""


def test_a_count_of_rows_is_named_as_such():
    claim = he.tested_claim(COUNT, {"expect": "increase"}, "Revenue")
    assert claim == "the number of records (rows) increased between the periods"


def test_a_summary_may_not_count_orders_from_rows():
    made = engine(lines())
    made.analyses = [{"params": {"formula": "count()"}}]
    for text in ("The number of orders rose.", "A higher order count was seen.", "There were more customers."):
        assert made._miscounted(text), text
    assert made._miscounted("The number of rows rose.") is None
    made.analyses = [{"params": {"formula": 'count_distinct("InvoiceNo")'}}]
    assert made._miscounted("The number of orders rose.") is None


def test_a_large_but_proportional_segment_says_what_was_weakened():
    made = engine(lines())
    made.store = type("S", (), {"save_hypothesis": lambda self, h: None})()
    status, reasons, effect = ops._concentration({"share_of_change": 1.02, "base_share": 0.82}, "Country = UK")
    hyp = {"id": "H1", "statement": "The UK accounts for most of the increase.", "status": "proposed",
           "analysis": {"op": "segment_contribution", "params": {"dimension": "Country", "segment": "UK"}},
           "evidence": [{"analysis_id": "A1", "assessment": status, "reasons": reasons, "effect": effect}]}
    made._settle(hyp)
    assert hyp["status"] == "weakened" and "does account for a large part" in hyp["wording_note"]


def test_a_share_that_rounds_to_nothing_is_not_negative():
    _, reasons, _ = ops._share("concentrated", -0.0001, "the change in the number of rows")
    assert "accounts for 0% " in reasons[0]


def test_quotes_a_model_escaped_are_read_and_other_errors_are_not():
    escaped = 'count_distinct(\\"InvoiceNo\\")'
    assert "\\" in escaped and ops._proposed_formula(escaped).text == 'count_distinct("InvoiceNo")'
    for bad in ('count_distinct(\\"InvoiceNo', "drop_table(x)", "sum(a) \\ 2"):
        with pytest.raises(me.FormulaError):
            ops._proposed_formula(bad)


def test_a_mix_share_is_not_read_as_a_share_of_the_total_change():
    facts = {"dimension": "Country", "change_pct": -9.0, "mix_effect": -1.8, "within_segment_effect": -0.2,
             "average_value_change": -2.0, "reconciles": True}
    verdict = ops.evaluate({"op": "mix_shift", "params": {"dimension": "Country"}}, {"facts": facts, "rows_a": 100, "rows_b": 100},
                           {"expect": "shift"})
    assert "90% of the change in the average value per row (not in the total)" in verdict["reasons"][0]


def test_a_report_names_the_model_that_proposed(client, monkeypatch):
    frame = data.education()
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    ws = workspace(client, data.csv_bytes(frame), "students.csv")
    out = client.post("/api/investigations/hypothesis", headers=ws["h"],
                      json={"dataset_id": ws["ds"], "question": "Why are students performing poorly in mathematics?"})
    assert out.status_code == 201, out.text
    script = ScriptedProvider({"propose_hypotheses": [{"hypotheses": [
        {"statement": "Lunch type is associated with math score", "test": "association", "column": "lunch"}]}]})
    with runtime.provider_override(script):
        assert run_job(out.json()["job_id"]) == "succeeded"
    report = client.get(f"/api/investigations/{out.json()['investigation_id']}", headers=ws["h"]).json()["report"]
    assert report["hypothesis_source"]["source"] == "model"
    assert report["reproducibility"]["models"] == ["scripted:scripted"]


def test_a_group_question_proposal_naming_only_the_explanation_is_tested_with_the_groups():
    from app.inquiry import engine as inquiry_engine

    r = np.random.default_rng(3)
    n = 800
    prior = r.normal(10, 3, n)
    school = np.where(prior + r.normal(0, 2, n) > 10, "A", "B")
    frame = pd.DataFrame({"school": school, "prior": prior.round(2), "score": (prior * 2 + r.normal(0, 2, n)).round(2)})
    question = "Why do the schools differ in score?"
    _, report = inquiry_engine.plan_and_run(frame, question, proposals=[
        {"statement": "prior accounts for the school difference", "test": "difference_remains", "column": "prior"},
        {"statement": "nothing to hold fixed", "test": "difference_remains", "column": "school"}])
    model = [h for h in report["hypotheses"] if h["source"] == "model"]
    assert report["reproducibility"]["plan"]["factor"] == "school"
    tested = next(h for h in model if "held fixed" in h["statement"])
    assert tested["statement"] == "'school' is still associated with score when 'prior' is held fixed"
    assert any("prior accounts for the school difference" in x for x in tested["reasons"])
    assert any("needs a second column" in x["reasons"][0] for x in report["rejected_hypotheses"])
