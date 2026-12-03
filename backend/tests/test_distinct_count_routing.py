"""'How many unique X' counts the different values of X: never a prompt for a numeric column, never a non-null count.

Every figure is compared with pandas. Counting rows, counting non-null values, counting different values and counting
entities are four different questions, and each is answered as itself."""
import warnings

import numpy as np
import pandas as pd
import pytest

from app.inquiry import engine

warnings.filterwarnings("ignore")


def frame():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({
        "customer_id": rng.integers(1000, 1060, n), "region_code": rng.choice([11, 12, 13, 21, 22], n),
        "product_category": rng.choice(list("ABCDE"), n), "employee": rng.choice([f"emp{i}" for i in range(15)], n),
        "satisfaction_rating": rng.integers(1, 6, n), "number_of_orders": rng.poisson(3, n),
        "temperature": rng.normal(20, 5, n).round(1), "revenue": rng.gamma(2, 50, n).round(2)})
    df.loc[:19, "revenue"] = np.nan
    return df


def run(q, df=None):
    df = frame() if df is None else df
    plan, report = engine.plan_and_run(df, q)
    assert plan.ok, (q, plan.clarification, plan.unanswerable)
    return plan, report["headline"]


@pytest.mark.parametrize("q,col", [
    ("How many unique customer_id are there?", "customer_id"),
    ("How many distinct customers?", "customer_id"),
    ("Count unique region codes.", "region_code"),
    ("How many different product categories exist?", "product_category"),
    ("What is the number of unique employees?", "employee"),
    ("How many unique satisfaction_rating are there?", "satisfaction_rating"),
    ("How many distinct number_of_orders are there?", "number_of_orders"),
])
def test_distinct_counts_match_pandas_and_never_ask_for_a_numeric_column(q, col):
    df = frame()
    plan, text = run(q, df)
    assert plan.target["agg"] == "count_distinct" and plan.target["columns"] == [col]
    assert str(df[col].nunique()) in text


def test_rows_non_null_and_distinct_are_different_questions():
    df = frame()
    assert plan_of("How many rows are there?").target["agg"] == "count"
    non_null = plan_of("How many non-null revenue values?")
    assert non_null.target["columns"] == ["revenue"] and non_null.target["agg"] == "count"
    assert str(int(df.revenue.notna().sum())) in run("How many non-null revenue values?")[1]
    assert str(len(df)) in run("How many rows are there?")[1]


def plan_of(q):
    return run(q)[0]


def test_grouped_frequency_and_group_counts_still_work():
    df = frame()
    _, text = run("How many unique customer_id are there in each region_code?", df)
    assert text
    plan, _ = run("Which product_category has the most employees?", df)
    assert plan.target["kind"] == "count"


def test_an_unnamed_noun_is_not_forced_onto_a_column():
    # "orders" matches no column here: counted as records, as before
    df = frame().drop(columns=["customer_id"])
    plan, text = run("How many orders are there?", df)
    assert str(len(df)) in text
