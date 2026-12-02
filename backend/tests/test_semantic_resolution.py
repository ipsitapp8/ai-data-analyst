"""Columns a question describes without spelling, and columns calculated from the outcome. The datasets here are made
up: nothing in the engine knows any dataset's column names."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_inquiry_engine import investigate

from app.inquiry import catalog as cat
from app.inquiry.planner import make_plan


def school(n: int = 300, seed: int = 3) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    medu, fedu = r.integers(0, 5, n), r.integers(0, 5, n)
    base = 8 + medu + r.normal(0, 2, n)
    return pd.DataFrame({
        "sex": r.choice(["F", "M"], n), "Medu": medu, "Fedu": fedu, "Mjob": r.choice(["teacher", "health", "other"], n),
        "Fjob": r.choice(["teacher", "health", "other"], n), "studytime": r.integers(1, 5, n),
        "G1": np.clip(base + r.normal(0, 1, n), 0, 20).round(), "G2": np.clip(base + r.normal(0, 1, n), 0, 20).round(),
        "G3": np.clip(base + r.normal(0, 1, n), 0, 20).round()})


def plant(n: int = 240, seed: int = 7) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    return pd.DataFrame({"line": r.choice(["a", "b"], n), "test_1": r.integers(10, 60, n), "test_2": r.integers(10, 60, n),
                         "test_3": r.integers(10, 60, n)})


@pytest.mark.parametrize("question,column", [
    ("What factors are associated with the final grade?", "G3"),
    ("What is the average final grade by sex?", "G3"),
    ("Compare the first grade between sex groups", "G1"),
    ("What explains the last period grade?", "G3"),
])
def test_the_end_of_a_numbered_series_is_found_by_description(question, column):
    plan = make_plan(question, school())
    assert plan.ok, plan.clarification
    assert plan.target["columns"] == [column] and any(column in a and "numbered" in a for a in plan.assumptions)


def test_the_same_rule_reads_another_dataset_s_series():
    plan = make_plan("What is the average final test by line?", plant())
    assert plan.ok and plan.target["columns"] == ["test_3"]


def test_two_series_that_could_be_meant_are_asked_about():
    r = np.random.default_rng(1)
    df = pd.DataFrame({**{f"g{i}": r.integers(0, 20, 100) for i in (1, 2, 3)},
                       **{f"gr{i}": r.integers(0, 20, 100) for i in (1, 2, 3)}, "team": r.choice(["x", "y"], 100)})
    plan = make_plan("What is the average final grade by team?", df)
    assert not any("numbered" in a for a in plan.assumptions)


def test_a_column_that_spells_the_phrase_is_preferred():
    df = school().assign(final_grade=lambda d: d["G2"] + 1)
    plan = make_plan("What is the average final grade by sex?", df)
    assert plan.ok and plan.target["columns"] == ["final_grade"] and not any("numbered" in a for a in plan.assumptions)


@pytest.mark.parametrize("question,column", [
    ("Is mother's education associated with the final grade?", "Medu"),
    ("Is the father’s education associated with the final grade?", "Fedu"),
    ("Is there a relationship between the education of the mother and G3?", "Medu"),
    ("Compare G3 by mother's job", "Mjob"),
])
def test_an_owner_s_abbreviated_attribute_is_found(question, column):
    plan = make_plan(question, school())
    assert plan.ok, plan.clarification
    used = (plan.target or {}).get("columns", []) + (plan.other or {}).get("columns", []) + [plan.factor]
    assert column in used and any(column in a and "abbreviation" in a for a in plan.assumptions)


def test_an_abbreviation_is_not_guessed_without_a_sibling_or_a_matching_initial():
    lonely = school().drop(columns=["Fedu"])
    assert not any("abbreviation" in a for a in make_plan("Compare G3 by mother's education", lonely).assumptions)
    assert not any("abbreviation" in a for a in make_plan("Compare G3 by guardian's education", school()).assumptions)


def sales(n: int = 200, seed: int = 9) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    weeks = {f"W{i}": r.integers(5, 80, n) for i in range(1, 7)}
    df = pd.DataFrame({"region": r.choice(["n", "s"], n), **weeks})
    block = df[list(weeks)]
    df["lo"], df["hi"] = block.min(axis=1), block.max(axis=1)
    df["Normalized 1"] = ((df["W1"] - df["lo"]) / (df["hi"] - df["lo"])).round(2)
    return df


def test_columns_calculated_from_the_outcome_are_found():
    df = sales()
    ties = cat.computed_from(df, cat.understand(df), "W1")
    assert {c for c, (_, inputs) in ties.items() if "W1" in inputs} >= {"lo", "hi", "Normalized 1"}


def test_calculated_columns_are_not_reported_as_factors():
    _, report = investigate(sales(), "What factors are associated with W1?")
    named = " ".join(f["title"] for f in report["findings"] if f["title"] != "Related outcomes move together")
    assert not any(n in named for n in ("Hi", "Lo", "Normalized 1"))
    assert any("calculated from W1" in l for l in report["limitations"])
    supported = [h["statement"] for h in report["hypotheses"] if h["status"] == "Supported"]
    assert not any(s.startswith(("Hi ", "Lo ", "Normalized")) for s in supported)


@pytest.mark.parametrize("build,target,computed", [
    (lambda a, b: a * b, "qty", "total"),
    (lambda a, b: a + b, "qty", "total"),
    (lambda a, b: a - b, "qty", "total"),
    (lambda a, b: (a / b).round(3), "qty", "total"),
    (lambda a, b: 2.5 * a + 4, "qty", "total"),
])
def test_sums_products_differences_quotients_and_rescalings(build, target, computed):
    r = np.random.default_rng(2)
    a, b = pd.Series(r.integers(20, 900, 200)), pd.Series(r.integers(2, 90, 200))
    df = pd.DataFrame({"qty": a, "price": b, "total": build(a, b), "other": r.normal(0, 1, 200)})
    ties = cat.computed_from(df, cat.understand(df), target)
    assert target in ties[computed][1] and "other" not in ties


def test_an_input_of_a_calculated_outcome_stays_a_factor_and_the_tie_is_said():
    r = np.random.default_rng(2)
    df = pd.DataFrame({"qty": r.integers(1, 20, 300), "price": r.integers(2, 90, 300)})
    df["total"] = df["qty"] * df["price"]
    _, report = investigate(df, "What factors are associated with total?")
    assert any("that tie is arithmetic" in l for l in report["limitations"])
    assert any(h["statement"].lower().startswith("qty") for h in report["hypotheses"])


def test_unrelated_columns_are_not_called_calculated():
    r = np.random.default_rng(4)
    df = pd.DataFrame({c: r.integers(0, 50, 500) for c in ("alpha", "beta", "gamma", "delta")})
    assert cat.computed_from(df, cat.understand(df), "alpha") == {}


@pytest.mark.parametrize("question", [
    "Is mother's education associated with the final grade?",
    "Is Medu related to G3 after controlling for studytime?",
    "Is mother's education correlated with the final grade after controlling for studytime?",
])
def test_what_something_is_associated_with_is_the_outcome(question):
    plan = make_plan(question, school())
    assert plan.ok and plan.intent == "relationship", (plan.intent, plan.clarification)
    assert plan.target["columns"] == ["G3"] and plan.other["columns"] == ["Medu"]
