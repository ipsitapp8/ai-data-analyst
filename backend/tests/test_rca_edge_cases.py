"""Edge cases found in the RCA audit, each checked against pandas: a column named in full is never swapped for a similar
one, a constant column is said to be constant, 'X per unit' is a ratio of totals, and counts read correctly."""
import warnings

import numpy as np
import pandas as pd

from app.inquiry import engine

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
N = 200
DF = pd.DataFrame({"region": rng.choice(list("NSEW"), N), "sales": rng.gamma(2, 100, N).round(2),
                   "cost": rng.gamma(2, 60, N).round(2), "units": rng.integers(1, 20, N), "const": 5, "flag": "x"})


def run(q, df=DF):
    return engine.plan_and_run(df.copy(), q)


def test_a_named_constant_column_is_not_swapped_for_a_similar_name():
    for q in ("What is the average const?", "Does const affect sales?"):
        plan, _ = run(q)
        assert not plan.ok and "'const' holds the single value 5" in plan.unanswerable
        assert "cost" not in plan.unanswerable


def test_counting_a_constant_column_still_works_and_reads_singular():
    plan, report = run("How many unique flag are there?")
    assert plan.ok and report["headline"].startswith("There is 1 distinct flag value")


def test_sales_per_unit_is_a_ratio_of_totals():
    plan, report = run("What is sales per unit?")
    assert plan.ok and plan.target["kind"] == "ratio"
    assert f"{DF.sales.sum() / DF.units.sum():.2f}" in report["headline"]
    assert f"{(DF.sales / DF.units).mean():.2f}" not in report["headline"]


def test_per_unit_by_group_matches_pandas_per_group():
    _, report = run("What is cost per unit by region?")
    by = DF.groupby("region").apply(lambda g: g.cost.sum() / g.units.sum())
    assert f"{by.min():.2f}" in report["headline"] and f"{by.max():.2f}" in report["headline"]
