"""What the numbers in a column stand for: codes are grouped and counted, never averaged; scales, counts, measurements and
identifiers keep their own handling. Synthetic columns first, then the real files when they are present."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from platform_helpers import ask_and_run, question_row, workspace
from test_inquiry_engine import analyses, investigate, unsupported

from app import column_scale as cs
from app import metric_engine as me
from app.agents import router
from app.analyst import semantics
from app.inquiry import catalog as cat
from app.inquiry.planner import make_plan
from app.profiling import profile_dataframe

CANONICAL = Path(__file__).resolve().parents[2] / "data/training_expansion/canonical"


def frame(n: int = 600, seed: int = 4) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    reason = r.integers(0, 28, n)
    return pd.DataFrame({
        "Reason for absence": reason, "Month of absence": r.integers(1, 13, n), "Day of the week": r.integers(2, 7, n),
        "Seasons": r.integers(1, 5, n), "MARRIAGE": r.integers(0, 4, n), "admission_type_id": r.integers(1, 9, n),
        "department_code": r.integers(10, 16, n), "Education": r.integers(1, 5, n), "satisfaction": r.integers(1, 6, n),
        "age_group": r.integers(1, 6, n), "failures": r.integers(0, 4, n), "number of stores": r.integers(0, 11, n),
        "months_since_hire": r.integers(0, 12, n), "class_size": r.integers(10, 40, n), "Transportation expense": r.integers(100, 124, n),
        "weight_kg": r.normal(70, 9, n).round(1), "customer_id": r.integers(1000, 1400, n),
        "hours": r.integers(0, 40, n) + (reason > 20) * 8})


@pytest.mark.parametrize("column,kind", [
    ("Reason for absence", cs.CODE), ("Month of absence", cs.CODE), ("Day of the week", cs.CODE), ("Seasons", cs.CODE),
    ("MARRIAGE", cs.CODE), ("admission_type_id", cs.CODE), ("department_code", cs.CODE),
    ("Education", cs.ORDINAL), ("satisfaction", cs.ORDINAL), ("age_group", cs.ORDINAL),
    ("failures", cs.COUNT), ("number of stores", cs.COUNT), ("months_since_hire", cs.COUNT), ("class_size", cs.COUNT),
    ("Transportation expense", cs.COUNT), ("weight_kg", cs.CONTINUOUS), ("customer_id", cs.IDENTIFIER)])
def test_a_column_is_read_from_its_name_and_values_together(column, kind):
    assert cs.classify(frame(), column).kind == kind


def test_a_name_alone_or_values_alone_never_make_codes():
    r = np.random.default_rng(1)
    df = pd.DataFrame({"reason": r.normal(5, 1, 100),                   # fractions: not labels
                       "shoe": r.integers(1, 6, 100),                   # few whole numbers, nothing says they are kinds
                       "category": np.arange(100)})                     # named like kinds, but never repeats
    assert cs.classify(df, "reason").kind == cs.CONTINUOUS
    assert cs.classify(df, "shoe").kind in (cs.COUNT, cs.UNCLEAR)       # never codes; unclear is disclosed, not averaged silently
    assert cs.classify(df, "category").kind != cs.CODE


def test_codes_group_records_and_are_never_measures_or_totals():
    c = cat.understand(frame())
    for name in ("Reason for absence", "Month of absence", "MARRIAGE", "department_code"):
        assert name in c.dimensions and name not in c.measures, name
        assert not c.col(name).additive and c.col(name).as_dict()["scale"] == cs.CODE
    assert "Education" in c.measures and not c.col("satisfaction").additive
    assert "customer_id" in c.identifiers
    assert any("Read as category codes" in w and "Reason for absence" in w for w in c.warnings)
    offered = semantics.measure_options(frame(), limit=50)
    assert "Reason for absence" not in offered and "hours" in offered


def test_an_average_of_codes_is_refused_by_the_shared_rule():
    why = semantics.aggregation_problem(frame(), "Reason for absence", "mean")
    assert why and "category codes" in why
    assert semantics.aggregation_problem(frame(), "hours", "mean") is None
    assert semantics.aggregation_problem(frame(), "Reason for absence", "count") is None


@pytest.mark.parametrize("question", ["What is the average Reason for absence?", "What is the distribution of Reason for absence?"])
def test_a_question_about_the_codes_themselves_counts_them(question):
    df = frame()
    plan, report = investigate(df, question)
    assert plan.target["columns"] == ["Reason for absence"] and plan.target["kind"] == "category"
    assert any("not averaged" in a for a in plan.assumptions)
    counted = {v["value"]: v["records"] for v in analyses(report, "frequencies")[0]["values"]}
    assert counted == {str(k): int(v) for k, v in df["Reason for absence"].value_counts().items()}
    assert unsupported(report, question) == []


def test_codes_as_the_groups_of_a_comparison():
    plan = make_plan("Is there a difference in hours between Reason for absence groups?", frame())
    assert plan.ok and plan.intent == "compare" and plan.factor == "Reason for absence" and plan.target["columns"] == ["hours"]


def test_why_about_a_code_looks_for_what_goes_with_each_code():
    plan, report = investigate(frame(), "Which factors are associated with MARRIAGE?")
    assert plan.target == {"kind": "category", "columns": ["MARRIAGE"], "agg": "share", "label": "MARRIAGE"}
    assert unsupported(report, "Which factors are associated with MARRIAGE?") == []


def test_an_ordered_scale_is_averaged_only_with_the_assumption_said():
    plan = make_plan("Which factors are associated with satisfaction?", frame())
    assert plan.ok and plan.target["columns"] == ["satisfaction"]
    assert any("ordered scale" in a and "equally spaced" in a for a in plan.assumptions)


def test_the_article_a_is_not_read_as_a_group_called_a():
    r = np.random.default_rng(2)
    df = pd.DataFrame({"product": r.choice(["A", "B", "C"], 300), "revenue": r.gamma(3, 40, 300).round(2)})
    plan = make_plan("Is there a difference in revenue between product groups?", df)
    assert plan.ok and not plan.levels and plan.factor == "product"
    named = make_plan("Is there a difference in revenue between product A and B?", df)
    assert named.ok and named.levels == ["A", "B"]


REAL = {
    "hr/absenteeism_at_work": ({"Reason for absence", "Month of absence", "Day of the week", "Seasons"}, {"Education"}),
    "banking/credit_card_default": ({"MARRIAGE"}, {"EDUCATION"}),
    "healthcare/diabetes_130_us_hospitals": ({"admission_type_id", "discharge_disposition_id", "admission_source_id"}, set()),
}


def real(name: str) -> pd.DataFrame:
    found = sorted(CANONICAL.glob(f"{name}/data.csv")) or sorted(CANONICAL.glob(f"*/{name.split('/')[-1]}/data.csv"))
    if not found:
        pytest.skip(f"the real file {name} is not present")
    return me.load_frame(str(found[0]))


@pytest.mark.parametrize("name", list(REAL))
def test_real_files_codes_and_scales(name):
    df = real(name)
    codes, ordinals = REAL[name]
    c = cat.understand(df)
    assert {n for n, col in c.columns.items() if col.scale == cs.CODE} == codes
    assert ordinals <= {n for n, col in c.columns.items() if col.scale == cs.ORDINAL}
    assert not codes & set(c.measures)


def test_real_absence_reasons_are_counted_not_averaged():
    df = real("hr/absenteeism_at_work")
    question = "What is the average Reason for absence?"
    _, report = investigate(df, question)
    counted = {v["value"]: v["records"] for v in analyses(report, "frequencies")[0]["values"]}
    assert counted == {str(k): int(v) for k, v in df["Reason for absence"].value_counts().items()}
    assert unsupported(report, question) == []


# ------------------------------------------------------------ the question route --

@pytest.mark.parametrize("question", ["What is the average Reason for absence?", "total Reason for absence by Seasons",
                                      "median MARRIAGE"])
def test_the_quick_answer_route_does_not_average_codes(question):
    df = frame()
    found = router.decide(question, profile_dataframe(df), {"metrics": []}, read_data=lambda: df)
    assert found["route"] == "inquiry", (question, found)
    assert any("category codes" in r for r in found["reasons"])


@pytest.mark.parametrize("question", ["What is the average hours?", "How many records per Reason for absence?"])
def test_measures_and_counts_still_take_the_quick_route(question):
    df = frame()
    assert router.decide(question, profile_dataframe(df), {"metrics": []}, read_data=lambda: df)["route"] == "fast", question


def test_asking_for_an_average_of_codes_through_the_api_counts_them(client):
    df = frame()
    ws = workspace(client, df.to_csv(index=False).encode(), "absence.csv")
    out = ask_and_run(client, ws, "What is the average Reason for absence?")
    assert question_row(out["question_id"]).route == "inquiry"
    listed = client.get(f"/api/investigations?dataset_id={ws['ds']}", headers=ws["h"]).json()
    found = listed["investigations"] if isinstance(listed, dict) else listed
    report = client.get(f"/api/investigations/{found[0]['id']}", headers=ws["h"]).json()["report"]
    counted = {v["value"]: v["records"] for v in analyses(report, "frequencies")[0]["values"]}
    assert counted == {str(k): int(v) for k, v in df["Reason for absence"].value_counts().items()}
