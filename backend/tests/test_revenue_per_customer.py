"""Revenue per customer is each customer's records added up, never the average per record. Checked against pandas."""
import warnings

import pandas as pd
import pytest

from app.inquiry import engine

warnings.filterwarnings("ignore")
ROWS = [("o1", "a", "2025-01-10", 30.0), ("o2", "a", "2025-02-10", 20.0), ("o3", "b", "2025-01-12", 40.0),
        ("o4", "c", "2025-01-15", 10.0), ("o5", "c", "2025-03-15", 50.0), ("o6", "c", "2025-03-20", 30.0),
        ("o7", "d", "2025-03-02", 70.0)]


def frame(extra=None):
    df = pd.DataFrame(ROWS, columns=["order_id", "customer_id", "order_date", "revenue"])
    return df if extra is None else extra(df)


def headline(df, question):
    plan, report = engine.plan_and_run(df, question)
    assert plan.ok, (plan.clarification, plan.unanswerable)
    return report["headline"]


def test_average_per_customer_is_the_mean_of_customer_totals():
    df = frame()
    totals = df.groupby("customer_id").revenue.sum()
    for q in ["What is the average revenue per customer?", "What is the average customer value?"]:
        text = headline(df, q)
        assert "62.5" in text and f"{totals.mean():g}" == "62.5"
        assert "35.71" in text and "per record" in text          # the other figure is named as a different one


@pytest.mark.parametrize("q", ["Compare customer spending", "How much does each customer spend?"])
def test_listing_phrasings_lead_with_the_top_customer_total(q):
    text = headline(frame(), q)
    assert text.startswith("c has the highest revenue: 90") and "36%" in text


@pytest.mark.parametrize("q", ["Which customer generates the most revenue?", "Which customers contribute the most revenue?"])
def test_which_customer_questions_name_the_top_customer_total_and_share(q):
    text = headline(frame(), q)                  # the contribution route: customer totals, not per-record averages
    assert text.startswith("c accounts for 36% of total revenue (90 of 250)")


def test_average_order_value_is_total_over_distinct_orders():
    df = frame()
    assert f"{df.revenue.sum() / df.order_id.nunique():.2f}" in headline(df, "What is the average order value?")


def test_per_customer_per_month_averages_customer_month_totals():
    df = frame()
    by = df.assign(m=pd.to_datetime(df.order_date).dt.to_period("M")).groupby(["customer_id", "m"]).revenue.sum()
    assert f"{by.mean():.2f}" in headline(df, "What is the average revenue per customer per month?")


def test_repeated_transactions_missing_ids_and_missing_revenue_are_disclosed():
    df = pd.concat([frame(), frame().iloc[[0]]], ignore_index=True)          # o1 recorded twice
    df.loc[len(df)] = ["o8", None, "2025-03-21", 99.0]                       # nobody to credit
    df.loc[len(df)] = ["o9", "a", "2025-03-22", None]                        # no revenue
    plan, report = engine.plan_and_run(df, "What is the average revenue per customer?")
    assert "62.5" in report["headline"]
    limits = " ".join(report["limitations"])
    assert "exact repeats" in limits and "no customer id" in limits and "no revenue" in limits


def test_a_file_without_any_revenue_says_so():
    df = frame().drop(columns="revenue").assign(units=1)
    plan, report = engine.plan_and_run(df, "What is the average revenue per customer?")
    assert report is None or "no revenue" in report["headline"].lower() or not plan.ok


def test_per_record_questions_and_other_groupings_keep_their_old_route():
    df = frame().assign(region=list("xyxyxyx"))
    plan, _ = engine.plan_and_run(df, "Compare revenue by region")
    assert not (plan.target or {}).get("kind") == "entity"
    plan, _ = engine.plan_and_run(df, "What is the revenue per order?")
    assert not (plan.target or {}).get("kind") == "entity"


def test_average_order_value_counts_an_order_once_however_many_lines_it_has():
    df = pd.DataFrame([("o1", "a", 30.0), ("o1", "a", 20.0), ("o2", "b", 40.0), ("o3", "c", 10.0)],
                      columns=["order_id", "customer_id", "revenue"])
    assert f"{df.revenue.sum() / df.order_id.nunique():.2f}" in headline(df, "What is the average order value?")
