"""Ranking, group comparison, driver analysis and listings over time told apart; open questions asked about narrowly, with
choices that all run. Every expected figure is computed here with pandas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_inquiry_engine import analyses, investigate, unsupported

from app import metric_engine as me
from app.inquiry import engine, reference
from app.inquiry.planner import make_plan

CANONICAL = Path(__file__).resolve().parents[2] / "data/training_expansion/canonical"


def staff(n: int = 400, seed: int = 3) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    return pd.DataFrame({"employee_id": np.arange(n), "department": r.choice(["IT", "HR", "Sales"], n),
                         "site": r.choice(["north", "south"], n), "shift_code": r.integers(1, 5, n),
                         "salary": r.normal(54000, 6000, n).round(0), "training_hours": r.gamma(3, 10, n).round(1),
                         "rating": r.integers(1, 6, n)})


def orders(n: int = 1200, seed: int = 5, days: int = 400) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    stamp = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.sort(r.integers(0, days, n)), unit="D")
    return pd.DataFrame({"order_date": stamp.strftime("%Y-%m-%d"), "order_id": [f"O{i // 2}" for i in range(n)],
                         "customer_id": [f"C{c}" for c in r.integers(1, 90, n)], "region": r.choice(["North", "South", "West"], n),
                         "channel": r.choice(["web", "shop"], n), "units": r.integers(1, 9, n),
                         "revenue": r.gamma(4, 60, n).round(2)})


def accepted(df: pd.DataFrame, plan) -> list:
    """Every choice offered gives a plan that runs."""
    assert plan.clarification and plan.clarification["options"], (plan.intent, plan.unanswerable)
    out = []
    for option in plan.clarification["options"]:
        chosen, report = engine.plan_and_run(df, option["question"])
        assert report is not None, (option["question"], chosen.unanswerable or chosen.clarification)
        assert unsupported(report, option["question"]) == [], option["question"]
        out.append(chosen)
    return out


# ------------------------------------------------------------ the five questions --

@pytest.mark.parametrize("question", ["Compare employees across groups.", "Is there a difference between groups?"])
def test_an_open_comparison_asks_for_the_measure_and_the_grouping(question):
    df = staff()
    plan = make_plan(question, df)
    assert not plan.ok and plan.intent == "compare"
    reason = plan.clarification["reason"]
    assert "Which measure should be compared, and between which groups" in reason
    assert "salary" in reason and "department" in reason
    assert "employee_id" not in reason.split("Measures:")[1] and "shift_code" not in reason.split("Groupings:")[0]
    for chosen in accepted(df, plan):
        assert chosen.intent == "compare" and chosen.factor and chosen.target["kind"] == "column"


def test_comparing_customers_says_that_records_are_what_is_compared():
    df = orders()
    plan = make_plan("Compare customers across groups.", df)
    assert not plan.ok and "'customer_id' repeats" in plan.clarification["reason"]
    accepted(df, plan)
    unnamed = make_plan("Compare customers across groups.", staff())
    assert "No column is named for customers" in unnamed.clarification["reason"]


def test_a_named_measure_asks_only_which_grouping_and_offers_each_on_its_own():
    df = staff()
    plan = make_plan("Is there a difference in salary between groups?", df)
    assert not plan.ok and plan.clarification["reason"].startswith("Which groups should salary be compared between?")
    chosen = accepted(df, plan)
    assert len(chosen[-1].separate) >= 2, "the last choice compares every grouping, each on its own"


def test_one_possible_measure_and_grouping_are_used_without_asking():
    r = np.random.default_rng(1)
    df = pd.DataFrame({"team": r.choice(["a", "b"], 100), "score_total": r.gamma(3, 4, 100).round(2)})
    plan = make_plan("Is there a difference between groups?", df)
    assert plan.ok and plan.intent == "compare" and plan.factor == "team" and plan.target["columns"] == ["score_total"]
    assert any("only" in a for a in plan.assumptions)


def test_without_a_grouping_there_is_nothing_to_compare():
    r = np.random.default_rng(1)
    df = pd.DataFrame({"x": r.normal(0, 1, 50), "y": r.normal(5, 1, 50)})
    plan = make_plan("Is there a difference between groups?", df)
    assert not plan.ok and "no grouping column" in plan.unanswerable


def test_what_drives_order_value_is_revenue_per_order():
    df = orders()
    plan, report = investigate(df, "What drives order value?")
    assert plan.intent == "driver" and plan.target["label"] == "average order value"
    assert plan.target["denominator"] == 'count_distinct("order_id")'
    per = df.groupby("region").revenue.sum() / df.groupby("region").order_id.nunique()
    found = [a for a in analyses(report, "ratio") if {g["group"] for g in a.get("groups", [])} == set(per.index)][0]
    assert {g["group"]: g["value"] for g in found["groups"]} == pytest.approx(per.to_dict())
    assert any("how many records an order has" in limit for limit in report["limitations"])
    assert unsupported(report, "What drives order value?") == []


def test_order_value_without_an_order_column_asks():
    df = orders().drop(columns="order_id")
    plan = make_plan("What drives order value?", df)
    assert not plan.ok and "No column identifies orders" in plan.clarification["reason"]
    accepted(df, plan)


def test_order_value_with_two_order_columns_asks_which():
    df = orders().assign(invoice_no=lambda d: [f"I{i // 3}" for i in range(len(d))])
    plan = make_plan("What drives order value?", df)
    assert not plan.ok and "Which one counts the orders" in plan.clarification["reason"]
    for chosen in accepted(df, plan):
        assert chosen.target["label"] == "average order value"


def test_order_value_without_any_money_is_not_answered_from_another_column():
    plan = make_plan("What drives order value?", staff())
    assert not plan.ok and "revenue" in plan.unanswerable


@pytest.mark.parametrize("question,grain,freq", [
    ("Show revenue by month.", "M", "M"), ("monthly revenue", "M", "M"), ("revenue per week", "W", "W"),
    ("Show revenue by quarter", "Q", "Q"), ("Which month had the highest revenue?", "M", "M")])
def test_listing_by_period_gives_every_period(tmp_path, question, grain, freq):
    df = orders()
    plan, report = investigate(df, question)
    assert plan.intent == "trend" and plan.grain == grain and plan.listing and plan.factor is None
    expected = df.groupby(pd.to_datetime(df.order_date).dt.to_period(freq)).revenue.sum()
    listed = analyses(report, "periods")[0]
    shown = dict(zip(listed["periods"], listed["values"]))
    assert len(shown) == len(expected)
    for period, total in expected.items():
        key = f"week of {period.start_time.date()}" if freq == "W" else str(period)
        assert shown.get(key, shown.get(f"{key} (incomplete)")) == pytest.approx(total), key
    path = tmp_path / "orders.csv"
    df.to_csv(path, index=False)
    checks = [k for k in report["kpis"] if k["check"] and k["check"]["type"] == "period"]
    assert len(checks) == 2, report["kpis"]
    for k in checks:
        value, why = reference.compute(str(path), k["check"])
        assert value == pytest.approx(k["value"], rel=1e-9), (k, why)
    assert unsupported(report, question) == []


def test_periods_the_data_only_partly_covers_are_marked_and_left_out_of_the_summary():
    df = orders(days=395)                          # 13 months, the last holding a few days
    _, report = investigate(df, "Show revenue by month")
    listed = analyses(report, "periods")[0]
    assert listed["periods"][-1].endswith("(incomplete)") and listed["complete_periods"] == len(listed["periods"]) - 1
    assert any("Incomplete period(s)" in limit for limit in report["limitations"])


def test_years_that_are_all_incomplete_are_called_that():
    df = orders(days=500)
    df = df[df.order_date >= "2024-06-01"]
    _, report = investigate(df, "Revenue by year")
    assert "incomplete years" in report["headline"]


def test_two_periods_are_still_listed():
    df = orders()
    df = df[df.order_date < "2024-03-01"]
    _, report = investigate(df, "Show revenue by month")
    assert "2 complete months" in report["headline"] and any("too few to say" in x for x in report["limitations"])


def test_day_of_the_week_is_a_calendar_pattern():
    plan = make_plan("Revenue by day of the week", orders())
    assert plan.ok and plan.intent == "seasonality" and plan.grain == "D"


def test_a_column_named_for_the_period_is_grouped_by_not_read_as_time():
    df = orders().assign(month=lambda d: pd.to_datetime(d.order_date).dt.month_name())
    plan = make_plan("Show revenue by month", df)
    assert plan.ok and plan.factor == "month" and plan.intent == "contribution"


def test_without_dates_a_listing_by_month_is_refused_rather_than_ignored():
    plan = make_plan("Show salary by month", staff())
    assert not plan.ok and "no date column" in plan.unanswerable


# ------------------------------------------------------------ told apart --

@pytest.mark.parametrize("question,intents", [
    ("Which region has the highest average revenue?", {"rank"}),
    ("Which region generates the most revenue?", {"contribution"}),
    ("Is there a difference in revenue between region groups?", {"compare"}),
    ("Compare revenue by channel", {"contribution"}),        # amounts that add up are compared by their totals
    ("What drives revenue?", {"driver"}),
    ("Which factors affect revenue?", {"driver"}),
    ("Show revenue by month", {"trend"}),
    ("Is there a monthly trend in revenue?", {"trend"}),
    ("Is there monthly seasonality in revenue?", {"seasonality"}),
    ("Why did revenue change last month?", {"temporal_change"}),
    ("What affects monthly revenue?", {"driver"}),
])
def test_each_kind_of_question_is_read_as_itself(question, intents):
    plan = make_plan(question, orders())
    assert plan.intent in intents, (question, plan.intent, plan.clarification, plan.unanswerable)


def test_a_grouping_column_named_like_a_calendar_word_is_not_read_as_time():
    r = np.random.default_rng(6)
    df = pd.DataFrame({"Seasons": r.integers(1, 5, 300), "hours": r.gamma(3, 4, 300).round(1)})
    for question in ("Is there a difference in hours between Seasons groups?", "Compare hours by Seasons"):
        plan = make_plan(question, df)
        assert plan.ok and plan.factor == "Seasons" and plan.intent in ("compare", "contribution"), (question, plan.unanswerable)
    assert not make_plan("Is there seasonality in hours?", df).ok       # a seasonal pattern still needs dates


def test_an_average_listed_by_a_group_answers_per_group():
    df = staff()
    question = "What is the average salary by department?"
    _, report = investigate(df, question)
    per = df.groupby("department").salary.mean()
    found = {g["group"]: g["value"] for g in analyses(report, "aggregate_groups")[0]["groups"]}
    assert found == pytest.approx(per.to_dict())
    assert per.idxmax() in report["headline"] and per.idxmin() in report["headline"]
    assert unsupported(report, question) == []


# ------------------------------------------------------------ real files --

def real(path: str) -> pd.DataFrame:
    if not (CANONICAL / path).exists():
        pytest.skip(f"the real file {path} is not present")
    return me.load_frame(str(CANONICAL / path))


def test_real_retail_revenue_by_month_matches_pandas():
    df = real("sales/online_retail/data.csv")
    plan, report = investigate(df, "Show revenue by month.")
    value = df.Quantity * df.UnitPrice
    expected = value.groupby(pd.to_datetime(df.InvoiceDate).dt.to_period("M")).sum()
    listed = analyses(report, "periods")[0]
    shown = {p.replace(" (incomplete)", ""): v for p, v in zip(listed["periods"], listed["values"])}
    assert shown == pytest.approx({str(k): v for k, v in expected.items()})
    path = CANONICAL / "sales/online_retail/data.csv"
    for k in report["kpis"]:
        if k["check"]:
            assert reference.compute(str(path), k["check"])[0] == pytest.approx(k["value"], rel=1e-9), k
    assert unsupported(report, "Show revenue by month.") == []


def test_real_retail_order_value_by_country_matches_pandas():
    df = real("sales/online_retail/data.csv")
    plan, report = investigate(df, "What drives order value?")
    value = df.Quantity * df.UnitPrice
    per = value.groupby(df.Country).sum() / df.groupby("Country").InvoiceNo.nunique()
    groups = {g["group"]: g["value"] for g in analyses(report, "ratio")[0]["groups"]}
    assert groups == pytest.approx(per.to_dict())
    assert per.idxmax() in report["headline"]


def test_real_absence_open_comparison_offers_no_code_as_a_measure():
    df = real("hr/absenteeism_at_work/data.csv")
    plan = make_plan("Compare employees across groups.", df)
    measures = plan.clarification["reason"].split("Measures:")[1].split("Groupings:")[0]
    assert "Reason for absence" not in measures and "Month of absence" not in measures
    accepted(df, plan)
