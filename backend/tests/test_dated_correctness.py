"""Dated hypothesis investigations: unequal periods, wrong premises, causal wording and verdicts that must agree."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_hypothesis_engine import engine_for, hyp, script

from app import analysis_ops as ops
from app import hypothesis_engine as he
from app import investigator
from app.profiling import profile_dataframe

FIRST, SECOND = ["2025-01-01", "2025-02-01"], ["2025-02-01", "2025-02-14"]        # 31 days, then 14


def frame(west_later=100.0):
    """Every day each region takes 100, except West in February. January has 31 days of data, February 14."""
    rows = []
    for day in pd.date_range("2025-01-01", "2025-02-14", freq="D"):
        for region in ("East", "North", "West"):
            amount = west_later if region == "West" and day.month == 2 else 100.0
            rows += [{"order_date": day, "region": region, "revenue": amount / 4, "units": 1} for _ in range(4)]
    return pd.DataFrame(rows)


UNDERSTANDING = {"metric_formula": "sum(revenue)", "metric_label": "Revenue", "time_column": "order_date", "period_a": FIRST,
                 "period_b": SECOND, "population_filters": [], "dimensions": ["region"], "expected_direction": "decrease",
                 "requested_outcome": "explain", "assumptions": [], "missing_information": []}


def investigate(df, hypotheses, question="Why did revenue change?", summary=""):
    replies = script(submit_understanding=[UNDERSTANDING], submit_hypotheses=[{"hypotheses": hypotheses}],
                     submit_next_step=[{"decision": "stop", "rationale": "done"}],
                     submit_report=[{"executive_summary": summary, "possible_explanations": [], "follow_up_analyses": []}])
    engine, _ = engine_for(df, profile_dataframe(df), replies, question=question)
    return engine.run()


ONE = [hyp("West sold less", "segment_contribution", {"dimension": "region", "segment": "West"}, "concentrated", 5)]


def test_a_shorter_later_period_is_not_a_fall_when_each_day_is_the_same():
    report = investigate(frame(), ONE, "Why did revenue fall?")
    t = report["totals"]
    assert t["change"] < 0 and t["length_adjusted"] and (t["days_a"], t["days_b"]) == (31, 14)
    assert t["like_for_like_change"] == pytest.approx(0, abs=1e-6) and t["per_day_a"] == pytest.approx(t["per_day_b"])
    assert report["determination"]["code"] == "no_material_change"
    assert "difference in length" in report["determination"]["text"] and report["hypotheses"] == []


def test_a_real_fall_is_decomposed_per_day():
    report = investigate(frame(west_later=40.0), ONE)
    t = report["totals"]
    assert t["like_for_like_change"] == pytest.approx(-60 * 14) and t["like_for_like_pct"] == pytest.approx(-20)
    h = report["hypotheses"][0]
    assert h["status"] == "supported" and h["effect"]["value"] == pytest.approx(1.0), "West is the whole of the per-day change"
    scan = next(a for a in report["analyses"] if a["op"] == "segment_contribution")
    assert scan["result"]["facts"]["total_change"] == pytest.approx(t["like_for_like_change"]) and scan["result"]["facts"]["reconciles"]
    assert not any("not directly comparable" in l for l in report["limitations"])
    assert report["determination"]["code"] != "data_cannot_support_conclusion"
    assert report["summary"].startswith("The periods are 31 and 14 days long")
    assert "per calendar day: Revenue went from 300 to 240 a day (-20.0%)" in report["summary"]


@pytest.mark.parametrize("expect,status", [("decrease", "supported"), ("increase", "weakened")])
def test_a_sum_is_judged_per_day(expect, status):
    word = "fell" if expect == "decrease" else "rose"
    report = investigate(frame(west_later=40.0), [hyp(f"Revenue {word}", "component_change", {"formula": "sum(revenue)"}, expect, 5)])
    h = report["hypotheses"][0]
    assert h["status"] == status and h["effect"]["value"] == pytest.approx(-20)
    facts = next(a for a in report["analyses"] if a["op"] == "component_change")["result"]["facts"]
    assert facts["recorded_change_pct"] < -50 and facts["change_pct"] == pytest.approx(-20)


def test_a_price_volume_split_is_not_made_over_unequal_periods():
    df = frame(west_later=40.0)
    report = investigate(df, [hyp("Volume fell", "price_volume", {}, "volume_driven", 5)])
    h = report["hypotheses"][0]
    assert h["status"] == "not_testable" and "differ in length" in h["evidence"][0]["reasons"][0]


def test_periods_of_equal_length_are_left_as_recorded():
    ctx = ops.AnalysisContext(formula=he.me.parse_formula("sum(revenue)"), label="Revenue", base_filters=[], time_column="order_date",
                              period_a=["2025-01-01", "2025-01-15"], period_b=["2025-01-15", "2025-01-28"], profile={},
                              like_for_like=True)
    assert ctx.scale_for(ctx.formula) == 1.0
    assert ctx.scale_for(he.me.parse_formula("avg(revenue)")) == 1.0


@pytest.mark.parametrize("question,delta_direction", [("Why did revenue rise?", "a rise"), ("What caused the increase in revenue?", "a rise")])
def test_a_premise_the_data_contradicts_is_said_first(question, delta_direction):
    report = investigate(frame(west_later=40.0), ONE, question, summary="West accounts for the change.")
    assert report["summary"].startswith(f"The question speaks of {delta_direction}, but Revenue fell per day of period length.")
    template = investigate(frame(west_later=40.0), ONE, question)
    assert template["executive_summary"]["source"] == "template" and template["summary"].startswith("The question speaks of")


def test_the_deterministic_investigator_judges_the_premise_per_day():
    df = frame(west_later=250.0)           # fewer days, so the total falls; per day it rose
    out = investigator.investigate(df, profile_dataframe(df), {"formula": "sum(revenue)", "label": "Revenue", "time_column": "order_date",
                                                              "period_a": ["2025-01-01", "2025-01-31"],
                                                              "period_b": ["2025-02-01", "2025-02-14"],
                                                              "question": "Why did revenue rise?"})
    assert out["totals"]["change"] < 0 < out["totals"]["like_for_like_change"]
    assert not out["summary"].startswith("The question speaks of")


@pytest.mark.parametrize("sentence", [
    "The decline was driven by West.", "West drove the fall.", "Revenue fell because West sold less.",
    "Lower West sales caused the drop.", "The fall is due to West.", "West is the main driver.", "West led to the decline.", "The fall was driven more by West than by East.",
    "West is responsible for the fall.",
])
def test_a_summary_claiming_a_cause_is_replaced(sentence):
    report = investigate(frame(west_later=40.0), ONE, summary=sentence)
    assert report["executive_summary"]["source"] == "template" and "asserted a cause" in report["executive_summary"]["rejected_reason"]
    assert sentence not in report["summary"]


@pytest.mark.parametrize("sentence", [
    "The change is located in West; this does not show what caused it.",
    "West accounts for the change, which may be due to demand.",
    "The data cannot say why West fell, or whether anything drove it.",
    "West accounts for the change.",
])
def test_denied_and_hedged_wording_is_allowed(sentence):
    assert he.causal_claim(sentence) is None
    assert investigate(frame(west_later=40.0), ONE, summary=sentence)["executive_summary"]["source"] == "model"


def test_a_month_name_does_not_count_as_a_hedge():
    assert he.causal_claim("In May the fall was due to West.") == "due to"


def test_a_summary_pinning_the_change_on_an_unsupported_segment_is_replaced():
    hyps = ONE + [hyp("East sold less", "segment_contribution", {"dimension": "region", "segment": "East"}, "concentrated", 4)]
    report = investigate(frame(west_later=40.0), hyps, summary="East accounts for most of the change.")
    assert report["executive_summary"]["source"] == "template" and "East" in report["executive_summary"]["rejected_reason"]


def test_a_causal_statement_is_kept_but_labelled_with_what_was_tested():
    hyps = [hyp("The fall was caused by West", "segment_contribution", {"dimension": "region", "segment": "West"}, "concentrated", 5)]
    report = investigate(frame(west_later=40.0), hyps)
    h = report["hypotheses"][0]
    assert h["statement"] == "The fall was caused by West" and h["tested_as"] == "the change in Revenue is concentrated in region = West"
    assert "asserts a cause" in h["wording_note"] and "caused by" not in report["summary"]


def test_the_segment_a_statement_names_is_the_one_tested():
    report = investigate(frame(west_later=40.0), [hyp("East lost the revenue", "segment_contribution", {"dimension": "region"},
                                                      "concentrated", 5)])
    h = report["hypotheses"][0]
    assert h["analysis"]["params"]["segment"] == "East" and h["status"] == "weakened", "the verdict is about East, not the largest segment"


@pytest.mark.parametrize("statement,op,params,expect,reason", [
    ("West sold less", "segment_contribution", {"dimension": "region", "segment": "East"}, "concentrated", "is about West"),
    ("Revenue rose", "component_change", {"formula": "sum(revenue)"}, "decrease", "speaks of a rise"),
])
def test_a_statement_that_does_not_match_its_analysis_is_refused(statement, op, params, expect, reason):
    report = investigate(frame(west_later=40.0), [hyp(statement, op, params, expect, 5)])
    assert report["hypotheses"] == [] and reason in report["rejected_hypotheses"][0]["reason"]


def test_two_tests_of_one_claim_that_disagree_give_no_verdict():
    engine = he.HypothesisEngine(question="q", df=frame(), profile={}, call_model=lambda **k: {})
    mean = {"op": "distribution_shift", "params": {"column": "revenue", "estimand": "typical"}}
    average = {"op": "component_change", "params": {"formula": "avg(revenue)"}}
    engine.hypotheses = [{"id": "H1", "analysis": mean, "prediction": {"expect": "decrease"}, "status": "supported", "reasons": []},
                         {"id": "H2", "analysis": average, "prediction": {"expect": "decrease"}, "status": "weakened", "reasons": []},
                         {"id": "H3", "analysis": {"op": "component_change", "params": {"formula": "sum(units)"}},
                          "prediction": {"expect": "decrease"}, "status": "supported", "reasons": []}]
    engine._reconcile_verdicts()
    assert [h["status"] for h in engine.hypotheses] == ["inconclusive", "inconclusive", "supported"]
    assert "disagree" in engine.hypotheses[0]["reasons"][0]


def test_opposite_claims_cannot_both_be_supported_but_one_each_way_is_consistent():
    engine = he.HypothesisEngine(question="q", df=frame(), profile={}, call_model=lambda **k: {})
    units = {"op": "component_change", "params": {"formula": "sum(units)"}}
    fell = {"id": "H1", "analysis": units, "prediction": {"expect": "decrease"}, "status": "supported", "reasons": []}
    rose = {"id": "H2", "analysis": units, "prediction": {"expect": "increase"}, "status": "weakened", "reasons": []}
    engine.hypotheses = [fell, rose]
    engine._reconcile_verdicts()
    assert (fell["status"], rose["status"]) == ("supported", "weakened")
    rose["status"] = "supported"
    engine._reconcile_verdicts()
    assert (fell["status"], rose["status"]) == ("inconclusive", "inconclusive")


def test_a_summary_may_quote_the_share_a_verdict_was_reached_on():
    engine = he.HypothesisEngine(question="q", df=frame(), profile={}, call_model=lambda **k: {})
    engine.hypotheses = [{"status": "supported", "effect": {"value": 1.4905}}]
    assert he.verification.number_matches("149%", engine._numbers_pool({"a": 10.0, "b": 8.0}))[0]
    engine.hypotheses = []
    assert not he.verification.number_matches("149%", engine._numbers_pool({"a": 10.0, "b": 8.0}))[0]


def test_recorded_totals_over_unequal_periods_are_labelled_as_recorded():
    report = investigate(frame(west_later=40.0), ONE)
    assert "In the recorded totals, Revenue fell" in report["summary"]
    assert he.causal_claim("A data-driven review of West.") is None
