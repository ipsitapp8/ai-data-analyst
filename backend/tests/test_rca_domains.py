"""The investigation engine across subjects: what a dataset is about, counts, rates, price histories, budgets, thresholds,
monthly figures, and the figures stated being the figures a separate calculation gives.

Every expected figure is worked out here with pandas, not with the engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_inquiry_engine import investigate, unsupported
from test_inquiry_followups import chain

from app import investigator
from app.dates import period_stamp_months
from app.inquiry import catalog as cat
from app.inquiry import domain, vocabulary
from app.inquiry.planner import make_plan
from app.inquiry.study import Study

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "rca_benchmark"))
import verify  # noqa: E402  (the benchmark's independent checker)


# ------------------------------------------------------------------ subject --

def frame(*names: str, rows: int = 12) -> pd.DataFrame:
    r = np.random.default_rng(0)
    return pd.DataFrame({n: r.normal(10, 2, rows) for n in names})


@pytest.mark.parametrize("subject, columns", [
    ("travel", ["flight date", "airline", "route", "pax", "delay mins"]),
    ("education", ["student", "school", "exam score", "attendance", "teacher"]),
    ("stock", ["ticker", "open", "high", "low", "close", "volume"]),
    ("finance", ["expense", "budget", "ledger", "loan balance", "interest"]),
    ("business", ["employee", "department", "absenteeism", "headcount", "downtime"]),
    ("sales", ["sale", "order", "unitprice", "quantity", "sku", "basket"]),
    ("health", ["patient", "diagnosis", "hospital", "readmitted", "glucose"]),
    ("agriculture", ["crop", "yield", "rainfall", "fertilizer", "soil", "irrigation"]),
])
def test_each_subject_is_recognised_from_column_names_and_the_evidence_is_named(subject, columns):
    found = domain.detect(frame(*columns))
    assert found["domain"] == subject and found["evidence"] and set(found["evidence"]) <= set(columns)


def test_names_that_point_nowhere_are_unknown_and_names_that_point_two_ways_are_mixed():
    assert domain.detect(frame("alpha", "beta", "gamma"))["domain"] == "unknown"
    both = domain.detect(frame("patient", "diagnosis", "hospital", "flight", "airline", "airport"))
    assert both["domain"] == "mixed" and len(both["also"]) >= 2


# --------------------------------------------------------------- vocabulary --

def test_a_unit_written_into_a_column_name_is_not_what_the_column_is():
    assert vocabulary.unit_tokens("ADR (EUR)") == {"eur"} and vocabulary.unit_tokens("Tool wear [min]") == {"min"}
    assert vocabulary.unit_tokens("eur") == set(), "a name that is only a unit keeps it"


def test_a_phrase_names_a_column_only_when_exactly_one_fits_and_the_reading_is_said():
    df = pd.DataFrame({"time_in_hospital": [1, 2, 3], "age": [50, 60, 70]})
    question, notes = vocabulary.phrases("Compare length of stay by age", cat.understand(df))
    assert "time_in_hospital" in question and any("length of stay" in n for n in notes)
    two = pd.DataFrame({"time_in_hospital": [1, 2, 3], "hospital_time_days": [1, 2, 3]})
    assert vocabulary.phrases("length of stay", cat.understand(two))[1] == []


# ----------------------------------------------- counts, rates, thresholds --

@pytest.fixture(scope="module")
def orders() -> pd.DataFrame:
    r = np.random.default_rng(5)
    n_orders = 400
    per = r.integers(1, 6, n_orders)
    order = np.repeat(np.arange(1000, 1000 + n_orders), per)
    country = np.repeat(r.choice(["UK", "FR", "DE"], n_orders, p=[0.6, 0.3, 0.1]), per)
    return pd.DataFrame({"order_id": order.astype(str), "country": country, "quantity": r.integers(1, 9, len(order)),
                         "unit_price": np.round(r.gamma(3, 2, len(order)), 2)})


def test_orders_are_counted_once_however_many_lines_they_have(orders):
    _, report = investigate(orders, "How many orders are there?")
    assert f"{orders['order_id'].nunique():,}" in report["headline"] and f"{len(orders):,}" in report["headline"]
    assert unsupported(report, "How many orders are there?") == []
    _, ranked = investigate(orders, "Which country has the most orders?")
    per_country = orders.groupby("country")["order_id"].nunique()
    assert ranked["headline"].startswith(f"{per_country.idxmax()} has the most orders: {per_country.max():,}")


@pytest.fixture(scope="module")
def flights() -> pd.DataFrame:
    r = np.random.default_rng(8)
    n = 1200
    route = r.choice(["A-B", "A-C", "B-C"], n)
    chance = np.where(route == "A-C", 0.12, 0.04)
    return pd.DataFrame({"route": route, "cancelled": (r.random(n) < chance).astype(int), "delay": r.gamma(2, 8, n).round(1),
                         "pax": r.integers(80, 220, n)})


def test_a_yes_no_column_asked_as_a_rate_is_a_share_of_records_by_group(flights):
    _, overall = investigate(flights, "What is the cancellation rate?")
    assert f"{flights['cancelled'].mean() * 100:.2f}%" in overall["headline"]
    plan, by_route = investigate(flights, "Which route has the highest cancellation rate?")
    rate = flights.groupby("route")["cancelled"].mean() * 100
    assert plan.target["kind"] == "rate" and by_route["headline"].startswith(f"{rate.idxmax()} has the highest")
    assert f"{rate.max():.1f}%" in by_route["headline"] and unsupported(by_route, plan.question) == []


def test_a_threshold_share_counts_the_records_below_the_mark(flights):
    _, report = investigate(flights, "What share of flights have delay below 10?")
    assert verify.shown(report["headline"], (flights["delay"] < 10).mean() * 100) and "below 10" in report["headline"]


def test_an_unstated_pass_mark_is_asked_for_not_invented():
    df = pd.DataFrame({"student": range(60), "score": np.random.default_rng(1).integers(0, 21, 60)})
    plan = make_plan("What is the pass rate?", df)
    assert not plan.ok and "pass mark" in plan.clarification["reason"]


def test_a_rank_headline_says_when_the_figure_is_an_average(flights):
    _, report = investigate(flights, "Which route has the highest delay?")
    mean = flights.groupby("route")["delay"].mean()
    assert f"has the highest average delay: {mean.max():.2f}" in report["headline"]


# ------------------------------------------------------------ price history --

@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    r = np.random.default_rng(3)
    days = pd.bdate_range("2023-01-02", periods=300)
    parts = []
    for symbol, vol in (("AAA", 0.005), ("BBB", 0.02), ("CCC", 0.011)):
        close = 100 * np.cumprod(1 + r.normal(0.0004, vol, len(days)))
        parts.append(pd.DataFrame({"date": days, "symbol": symbol, "open": close, "high": close * 1.01, "low": close * 0.99,
                                   "close": close, "volume": r.integers(1_000, 9_000, len(days))}))
    return pd.concat(parts, ignore_index=True)


def test_volatility_return_and_drawdown_match_an_independent_calculation(prices):
    daily = prices.sort_values(["symbol", "date"]).assign(ret=lambda d: d.groupby("symbol")["close"].pct_change() * 100)
    spread = daily.groupby("symbol")["ret"].std()
    _, vol = investigate(prices, "Which symbol is the most volatile?")
    assert vol["headline"].startswith(f"{spread.idxmax()} has the highest volatility") and f"{spread.max():.2f}%" in vol["headline"]
    first_last = daily.groupby("symbol")["close"].agg(["first", "last"])
    total = (first_last["last"] / first_last["first"] - 1) * 100
    _, best = investigate(prices, "Which symbol had the highest return?")
    assert best["headline"].startswith(f"{total.idxmax()} has the highest total return: {total.max():.2f}%")
    dd = (daily["close"] / daily.groupby("symbol")["close"].cummax() - 1) * 100
    worst = dd.groupby(daily["symbol"]).min()
    _, deep = investigate(prices, "What is the maximum drawdown for each symbol?")
    assert deep["headline"].startswith(f"{worst.idxmin()} has the deepest drawdown: {worst.min():.2f}%")


def test_average_daily_return_is_a_mean_of_daily_changes_not_a_total(prices):
    daily = prices.sort_values(["symbol", "date"]).assign(ret=lambda d: d.groupby("symbol")["close"].pct_change() * 100)
    mean = daily.groupby("symbol")["ret"].mean()
    _, report = investigate(prices, "What is the average daily return of each symbol?")
    assert report["headline"].startswith(f"{mean.idxmax()} has the highest average daily return")
    assert f"{mean.max():.3g}%" in report["headline"] or f"{mean.max():.2f}%" in report["headline"]


def test_a_price_is_never_added_up_over_time(prices):
    _, report = investigate(prices, "Show the closing price of AAA by month")
    monthly = prices[prices["symbol"] == "AAA"].set_index("date")["close"].resample("MS").mean()
    assert "Average" in report["headline"] and f"{monthly.iloc[:-1].max():,.2f}" in report["headline"]


def test_returns_in_a_table_that_is_not_a_price_history_are_not_a_calculation():
    df = pd.DataFrame({"order": range(40), "returns": np.random.default_rng(1).integers(0, 3, 40), "region": ["N", "S"] * 20})
    plan = make_plan("Which region has the highest returns?", df)
    assert (plan.target or {}).get("kind") != "market"


# --------------------------------------------------------------- budgets ----

def test_budget_variance_is_actual_minus_budget_by_group():
    r = np.random.default_rng(2)
    df = pd.DataFrame({"department": np.repeat(["Ops", "Sales", "R&D"], 24), "budget": np.repeat([1000.0, 1100.0, 900.0], 24) + np.tile(np.arange(24) * 2.0, 3),
                       "expenses": r.normal(1000, 80, 72).round(2) + np.repeat([60.0, 0.0, -30.0], 24)})
    gap = df.groupby("department")[["expenses", "budget"]].sum().pipe(lambda g: g["expenses"] - g["budget"])
    _, report = investigate(df, "Which department has the largest budget variance?")
    assert report["headline"].startswith(f"{gap.idxmax()} is furthest above budget: {gap.max():,.0f} above")


# ----------------------------------------------------- levels are not totals --

def test_a_percentage_column_is_averaged_over_periods_never_added():
    months = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"month": np.repeat(months, 3), "property": np.tile(["A", "B", "C"], 24),
                       "occupancy %": np.random.default_rng(4).uniform(60, 95, 72).round(1)})
    monthly = df.groupby("month")["occupancy %"].mean()
    _, report = investigate(df, "Show occupancy % by month")
    assert f"{monthly.max():.2f}" in report["headline"] and report["headline"].lower().startswith("average")


# ------------------------------------------------------------ follow-ups ----

def test_a_follow_up_keeps_the_direction_of_the_question_it_follows():
    r = np.random.default_rng(9)
    df = pd.DataFrame({"sex": r.choice(["F", "M"], 400), "job": r.choice(["a", "b", "c", "d"], 400), "G3": r.integers(0, 21, 400)})
    first, after = chain("Which job has the lowest average G3?", "And for girls only?", df)
    assert first.direction == after.direction == "low" and after.filters == [{"column": "sex", "op": "==", "value": "F"}]


# -------------------------------------------- one record per month or year --

def monthly_frame() -> pd.DataFrame:
    months = pd.date_range("2023-01-01", periods=24, freq="MS")
    return pd.DataFrame({"month": np.repeat(months, 2), "dept": np.tile(["A", "B"], 24), "revenue": np.arange(48) * 10.0 + 100})


def test_figures_stamped_with_the_first_of_each_month_stand_for_the_whole_month():
    df = monthly_frame()
    assert period_stamp_months(df["month"]) == 1
    assert period_stamp_months(pd.Series(pd.date_range("2023-01-01", periods=90, freq="D"))) is None
    assert period_stamp_months(pd.Series(pd.to_datetime(["2023-01-01", "2023-04-01", "2023-07-01", "2023-10-01"]))) == 3
    read = investigator.question_periods("Why did revenue fall last month?", df, "month")
    assert read["period_b"][0].startswith("2024-12-01"), "December's figures are December's: it is the last month"
    assert read["period_a"][0].startswith("2024-11-01")


def test_a_month_is_compared_with_a_month_not_by_its_days():
    a, b = ["2024-11-01T00:00:00", "2024-12-01T00:00:00"], ["2024-12-01T00:00:00", "2024-12-31T23:59:59.999999"]
    assert investigator.length_scale(a, b, stamp_months=1) == 1.0
    assert investigator.length_scale(a, b, stamp_months=None) == pytest.approx(31 / 30), "day-by-day data still is"


# ------------------------------------------------------ codes and meaning ----

def test_a_code_held_fixed_in_a_model_is_its_labels_not_a_number_on_a_line():
    r = np.random.default_rng(6)
    df = pd.DataFrame({"sex": r.choice(["F", "M"], 300), "reason_code": r.choice([1, 5, 9, 14, 23], 300),
                       "hours": r.integers(0, 12, 300)})
    catalog = cat.understand(df)
    study = Study(df, catalog, make_plan("Does the difference in hours between sexes hold after controlling for reason_code?", df, catalog))
    held = study.control("reason_code")
    assert held.map(type).eq(str).all()


def test_a_column_named_season_with_no_dates_is_a_grouping_not_a_seasonal_pattern():
    r = np.random.default_rng(7)
    df = pd.DataFrame({"season": r.choice(["kharif", "rabi"], 200), "production": r.gamma(3, 100, 200)})
    plan = make_plan("Which season has the highest production?", df)
    assert plan.ok and plan.intent in ("rank", "contribution") and plan.factor == "season"


def test_days_with_no_records_are_said_to_be_counted_as_zero_in_a_total():
    days = pd.date_range("2024-01-01", "2024-12-31")
    days = days[days.weekday != 6]                                    # nothing is ever recorded on a Sunday
    df = pd.DataFrame({"day": days, "sales": np.random.default_rng(1).integers(50, 150, len(days)).astype(float)})
    _, report = investigate(df, "Is sales seasonal?")
    assert "no records" in report["headline"] and "Sunday" in report["headline"]


# ---------------------------------------------------- the independent check --

def test_the_independent_checker_accepts_a_printed_figure_only_at_the_precision_printed():
    assert verify.shown("The rate is 5.13% across 468 records", 5.1342)
    assert not verify.shown("The rate is 5.13% across 468 records", 5.2)
    assert verify.shown("rose from 51,252 to 53,694", 53694.0)
    assert not verify.shown("rose from 51,252 to 53,694", 53695.0)


# ------------------------------------- the same reading of a column everywhere --

def coded_frame() -> pd.DataFrame:
    r = np.random.default_rng(11)
    code = r.integers(0, 28, 600)
    return pd.DataFrame({"reason_for_absence": code, "hours": (code * 0.5 + r.normal(0, 3, 600)).round(0).astype(int),
                         "age": r.integers(20, 60, 600), "emp_id": np.arange(600)})


def test_the_profile_records_what_the_numbers_of_a_column_stand_for():
    from app import profiling
    scales = {c["name"]: c.get("scale") for c in profiling.profile_dataframe(coded_frame())["columns"]}
    assert scales["reason_for_absence"] == "code" and scales["emp_id"] == "identifier" and scales["hours"] != "code"


def test_a_code_or_an_identifier_does_not_appear_among_the_strongest_correlations():
    from app import correlations
    found = correlations.top_correlations(coded_frame(), min_abs=0.01)
    assert found and not {c for pair in found for c in (pair["a"], pair["b"])} & {"reason_for_absence", "emp_id"}


def test_a_two_period_analysis_refuses_to_average_or_correlate_a_code():
    from app import analysis_ops as ops
    from app import metric_engine as me
    from app import profiling
    profile = profiling.profile_dataframe(coded_frame())
    ctx = ops.AnalysisContext(formula=me.parse_formula('sum("hours")'), label="Hours", base_filters=[], time_column="d",
                              period_a=["2024-01-01", "2024-02-01"], period_b=["2024-02-01", "2024-03-01"], profile=profile)
    kinds = ctx.kinds()
    with pytest.raises(ops.OpError, match="category codes"):
        ops._need_number(kinds, "reason_for_absence", ctx)
    with pytest.raises(ops.OpError, match="identifiers"):
        ops._need_number(kinds, "emp_id", ctx)
    assert ops._need_number(kinds, "hours", ctx) == "hours"


# ----------------------------------------- a saved scenario keeps its numbers --
# (see test_scenario_definition_disclosure.py for the recalculation of a saved scenario)


def test_kendalls_tau_matches_scipy_and_is_used_for_few_levels():
    import numpy as np
    import pandas as pd
    from scipy import stats as sps

    from app.stats import methods, selector
    rng = np.random.default_rng(3)
    x = rng.integers(1, 5, 200).astype(float)
    y = np.clip(x + rng.integers(-1, 2, 200), 1, 5).astype(float)
    out = methods.kendall(x, y, 0.95)
    ref = sps.kendalltau(x, y, variant="b")
    assert out["estimate"] == pytest.approx(ref.statistic) and out["test"]["p_value"] == pytest.approx(ref.pvalue)
    assert out["interval"]["low"] < out["estimate"] < out["interval"]["high"]
    res = selector.correlation(pd.Series(x), pd.Series(y), x_name="a", y_name="b", estimand="concordance")
    assert res["method"] == "kendall" and res["estimate"] == pytest.approx(ref.statistic)


def _skewed_groups():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(2)
    return pd.DataFrame({"group": ["x"] * 7 + ["y"] * 6, "cost": np.r_[rng.lognormal(3, 1.2, 7), rng.lognormal(3.8, 1.2, 6)].round(1)})


def test_a_typical_value_question_compares_medians_with_a_rank_test():
    from scipy import stats as sps

    from app.inquiry import engine
    df = _skewed_groups()
    plan, report = engine.plan_and_run(df, "Is the median cost different between group x and group y?")
    medians = df.groupby("group").cost.median()
    assert f"x: {medians['x']:g}" in report["headline"] and f"y: {medians['y']:g}" in report["headline"]
    primary = next(s for s in report["statistics"] if s["role"] == "primary")
    assert primary["method"] == "brunner_munzel"
    x, y = df[df.group == "x"].cost, df[df.group == "y"].cost
    assert primary["test"]["p_value"] == pytest.approx(sps.brunnermunzel(y, x, distribution="t").pvalue, abs=0.05)


def test_a_test_of_means_that_cannot_run_still_reports_whether_one_group_tends_to_be_higher():
    from app.inquiry import engine
    plan, report = engine.plan_and_run(_skewed_groups(), "Is the average cost different between group x and group y?")
    text = report["headline"]
    assert "too skewed for a test of means" in text and "tends to have the higher value" in text
    assert "could not be tested" not in text or "tends to have" in text


def test_a_yes_no_question_about_two_measures_asks_about_the_pair_not_one_as_the_outcome():
    import numpy as np
    import pandas as pd

    from app.inquiry import catalog as cat
    from app.inquiry import planner
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"patient_nbr": range(300), "num_medications": rng.integers(1, 40, 300),
                       "time_in_hospital": rng.integers(1, 14, 300), "age": rng.integers(20, 90, 300)})
    c = cat.understand(df)
    for question in ("Do patients with more medications stay longer?", "Do patients with more medications have longer stays?"):
        plan = planner.make_plan(question, df, c)
        assert plan.intent == "relationship", (question, plan.intent)
        assert {plan.target["columns"][0], plan.other["columns"][0]} == {"num_medications", "time_in_hospital"}


def test_an_ordered_control_with_few_levels_is_held_level_by_level():
    import pandas as pd

    from app.inquiry import catalog as cat
    from app.inquiry import planner
    from app.inquiry.study import Study
    df = pd.DataFrame({"education_level": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4] * 20, "x": range(200)})
    c = cat.understand(df)
    assert c.col("education_level").scale == "ordinal"
    study = Study(df, c, planner.make_plan("Does x matter?", df, c))
    assert study.control("education_level").dtype == object        # labels, each level its own, not a number on a line
