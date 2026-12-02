"""One meaning for "per day": an additive figure is divided by every day of the calendar, quiet days included, so the series the
tests run on agrees with the per-day figures in the report -- except where the data keeps an interval of its own, and then it
says that it counted days with records. Expected figures are added up here from the rows."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import analysis_ops as ops
from app import investigator
from app import metric_engine as me
from app.profiling import profile_dataframe
from app.stats import selector as stat

A, B = ["2025-01-01", "2025-03-01"], ["2025-03-01", "2025-04-30"]       # 59 days, then 61 (the end of the later one counts)


def rows(days, value=lambda r, d: float(r.integers(50, 150)), per_day: int = 3, seed: int = 1) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    return pd.DataFrame([{"date": d, "region": ["North", "South", "East"][i % 3], "sales": value(r, d)}
                         for d in days for i in range(per_day)])


def context(a=A, b=B) -> ops.AnalysisContext:
    return ops.AnalysisContext(formula=me.parse_formula("sum(sales)"), label="Sales", base_filters=[], time_column="date",
                               period_a=a, period_b=b, profile={}, like_for_like=True)


def series(df, formula="sum(sales)", filters=None):
    return ops.bucket_series(df, context(), me.parse_formula(formula), filters)


def per_calendar_day(df, lo, hi, days: int) -> float:
    inside = df[(df["date"] >= lo) & (df["date"] < hi)]
    return float(sum(inside["sales"])) / days


ALL_DAYS = pd.date_range("2025-01-01", "2025-04-30", freq="D")


def test_quiet_days_count_as_zero_and_the_mean_equals_the_total_per_calendar_day():
    r = np.random.default_rng(2)
    open_days = [d for d in ALL_DAYS if r.random() > 0.3 or d in (ALL_DAYS[0], ALL_DAYS[-1])]
    df = rows(open_days)
    s = series(df)
    assert len(s["a"]) == 59 and len(s["b"]) == 61 and (s["a"] == 0).sum() > 0
    assert s["a"].mean() == pytest.approx(per_calendar_day(df, "2025-01-01", "2025-03-01", 59))
    assert s["b"].mean() == pytest.approx(per_calendar_day(df, "2025-03-01", "2025-05-01", 61))
    assert s["context"]["excluded"]["buckets_without_rows"]["handling"] == "counted as 0"
    assert s["context"]["details"]["unit"] == "day"


def test_closed_weekends_are_days_with_no_sales():
    df = rows([d for d in ALL_DAYS if d.weekday() < 5])
    s = series(df)
    covered = (pd.Timestamp("2025-03-01") - df["date"].min()).days
    assert len(s["a"]) == covered and s["a"].mean() == pytest.approx(per_calendar_day(df, "2025-01-01", "2025-03-01", covered))


@pytest.mark.parametrize("step", [2, 3, 7])
def test_data_recorded_at_its_own_interval_is_not_padded_with_zeros_and_says_so(step):
    df = rows(pd.date_range("2025-01-01", "2025-04-30", freq=f"{step}D"))
    s = series(df)
    recorded = df[df["date"] < "2025-03-01"].groupby("date")["sales"].sum()
    assert s["bucket"] == "day" and not (s["a"] == 0).any()
    assert s["a"].mean() == pytest.approx(recorded.mean()) and len(s["a"]) == len(recorded)
    assert s["context"]["details"]["unit"] == "day with records"
    assert any("not per calendar day" in w for w in s["context"]["warnings"])
    result = stat.level_shift(s["a"], s["b"], what="sales", bucket=s["bucket"], context=s["context"])
    said = " ".join(result["interpretation"])
    assert "per day with records" in said and "per day (" not in said


def test_an_average_is_never_filled():
    df = rows([d for d in ALL_DAYS if d.day % 5])
    s = series(df, "avg(sales)")
    assert not (s["a"] == 0).any() and len(s["a"]) < 59


def test_one_segment_with_quiet_days_is_judged_on_the_calendar_of_the_whole_data():
    df = rows(ALL_DAYS)
    quiet = (df["region"] == "East") & (df["date"].dt.day % 2 == 0)
    df = df[~quiet].reset_index(drop=True)
    east = [{"column": "region", "op": "==", "value": "East"}]
    s = series(df, filters=east)
    assert len(s["a"]) == 59 and (s["a"] == 0).sum() > 20, "East's quiet days are days without East sales"
    assert s["a"].mean() == pytest.approx(per_calendar_day(df[df["region"] == "East"], "2025-01-01", "2025-03-01", 59))


def test_the_report_states_one_per_day_figure():
    r = np.random.default_rng(4)
    open_days = [d for d in ALL_DAYS if r.random() > 0.25 or d in (ALL_DAYS[0], ALL_DAYS[-1])]
    df = rows(open_days, value=lambda r, d: float(r.integers(50, 150)) * (0.6 if d.month >= 3 else 1.0))
    out = investigator.investigate(df, profile_dataframe(df), {"formula": "sum(sales)", "label": "Sales", "time_column": "date",
                                                              "period_a": A, "period_b": B, "question": "Why did sales fall?"})
    t, shown = out["totals"], out["change_evidence"]["overall"]
    assert shown["bucket"] == "day" and "unit" not in shown
    assert t["per_day_a"] == pytest.approx(per_calendar_day(df, "2025-01-01", "2025-03-01", 59))
    assert shown["estimate"] == pytest.approx(t["per_day_b"] - t["per_day_a"]), "the tested difference is the reported one"
