"""A column of a few whole numbers (1, 2, 3, 4) is a code, an identifier, a rating, a count or a measurement; which one
is settled by its name, its values and what it sits beside. When nothing settles it, the answer says so.

Every average is compared with pandas."""
import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace

from app import column_scale as cs, correlations, profiling
from app.inquiry import engine

rng = np.random.default_rng(5)
N = 400
DF = pd.DataFrame({
    "region_code": rng.choice([1, 2, 3, 4], N), "customer_id": rng.integers(1, 5, N),
    "satisfaction_rating": rng.choice([1, 2, 3, 4], N, p=[.1, .2, .4, .3]),
    "number_of_orders": rng.choice([1, 2, 3, 4], N, p=[.4, .3, .2, .1]), "temperature": rng.choice([1, 2, 3, 4], N),
    "score": rng.choice([1, 2, 3, 4], N), "x": rng.choice([1, 2, 3, 4], N), "survey_q3": rng.choice([1, 2, 3, 4, 5], N),
    "revenue": rng.gamma(2, 50, N).round(2)})


@pytest.mark.parametrize("column,kind", [
    ("region_code", cs.CODE), ("customer_id", cs.IDENTIFIER), ("satisfaction_rating", cs.ORDINAL),
    ("number_of_orders", cs.COUNT), ("temperature", cs.COUNT), ("score", cs.ORDINAL),
    ("x", cs.UNCLEAR), ("survey_q3", cs.UNCLEAR), ("revenue", cs.CONTINUOUS)])
def test_each_kind_of_small_integer_column_is_told_apart(column, kind):
    assert cs.classify(DF, column).kind == kind


def test_the_profile_carries_the_same_reading():
    cols = {c["name"]: c for c in profiling.profile_dataframe(DF)["columns"]}
    assert cols["x"]["scale"] == "unclear" and "name does not say" in cols["x"]["scale_reason"]
    assert cols["satisfaction_rating"]["scale"] == "ordinal" and cols["region_code"]["scale"] == "code"


def test_an_unclear_column_is_flagged_in_the_inquiry_answer_but_still_calculated():
    plan, report = engine.plan_and_run(DF, "What is the average x?")
    assert plan.ok
    assert f"{DF.x.mean():.2f}" in report["headline"]
    assert any("does not say whether they are ratings" in a for a in plan.assumptions)


def test_a_clear_rating_and_a_clear_measure_carry_no_ambiguity_note():
    for q in ("What is the average number_of_orders?", "What is the average revenue?"):
        plan, _ = engine.plan_and_run(DF, q)
        assert not any("does not say" in a for a in plan.assumptions), q


def test_the_copilot_flags_an_unclear_column_and_states_the_figure(client):
    ws = workspace(client, DF.to_csv(index=False).encode(), "small.csv")
    for q, col in (("What is the average x?", "x"), ("What is the average survey_q3?", "survey_q3")):
        r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": q, "use_model": False}, headers=ws["h"])
        assert r.status_code == 200, r.text
        text = r.json()["answer"].replace("**", "")
        assert f"{DF[col].mean():.2f}" in text, text[:300]
        assert "does not say whether they are ratings" in text, text[:400]


def test_the_copilot_adds_no_caveat_to_a_plain_measure(client):
    ws = workspace(client, DF.to_csv(index=False).encode(), "small.csv")
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": "What is the average revenue?",
                                              "use_model": False}, headers=ws["h"])
    text = r.json()["answer"].replace("**", "")
    assert f"{DF.revenue.mean():,.2f}" in text and "does not say" not in text


def test_correlations_skip_codes_identifiers_and_unclear_columns_but_keep_quantities():
    df = DF.assign(revenue2=DF.revenue * 2 + rng.normal(0, 1, N))
    seen = {c for p in correlations.top_correlations(df) for c in (p.get("a"), p.get("b"), p.get("x"), p.get("y"))}
    assert seen & {"revenue", "revenue2"}
    assert not seen & {"region_code", "customer_id", "x", "survey_q3"}
