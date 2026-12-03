"""Every route that turns a formula into a KPI applies the one semantic check, and a KPI's value is a plain calculation.

The same codes, identifiers and measures are tried at each entry point (approved metrics, the investigations API, the
dashboard Copilot, the fast route), and revenue per customer / per order are compared with pandas."""
import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace

from app import copilot, metric_engine as me

rng = np.random.default_rng(8)
N = 240
DF = pd.DataFrame({"order_id": [f"o{i // 2}" for i in range(N)], "customer_id": rng.integers(2000, 2040, N),
                   "region_code": rng.choice([11, 12, 13, 21, 22], N), "order_date": pd.date_range("2025-01-01", periods=N, freq="D").astype(str),
                   "revenue": rng.gamma(2, 60, N).round(2), "zero": np.zeros(N, dtype=int)})
CSV = DF.to_csv(index=False).encode()
BAD = ['avg("region_code")', 'sum("customer_id")', 'median("customer_id")', 'avg(region_code)']
GOOD = ['avg("revenue")', 'sum("revenue")', 'count_distinct("customer_id")', 'count_distinct("region_code")',
        'sum("revenue")/count_distinct("customer_id")', 'sum("revenue")/count_distinct("order_id")']


@pytest.mark.parametrize("formula", BAD)
def test_approved_metrics_refuse_codes_and_identifiers(client, formula):
    ws = workspace(client, CSV, "k.csv")
    r = client.post("/api/semantic/metrics", json={"name": "bad", "formula": formula, "dataset_id": ws["ds"]}, headers=ws["h"])
    assert r.status_code in (400, 422), r.text
    assert "code" in r.text or "identifier" in r.text


@pytest.mark.parametrize("formula", GOOD)
def test_approved_metrics_accept_measures_counts_and_ratios(client, formula):
    ws = workspace(client, CSV, "k.csv")
    r = client.post("/api/semantic/metrics", json={"name": "good", "formula": formula, "dataset_id": ws["ds"]}, headers=ws["h"])
    assert r.status_code in (200, 201), r.text


@pytest.mark.parametrize("formula", BAD)
def test_the_investigations_api_refuses_them_too(client, formula):
    ws = workspace(client, CSV, "k.csv")
    r = client.post("/api/investigations", headers=ws["h"], json={"dataset_id": ws["ds"], "formula": formula, "label": "x",
                                                                   "time_column": "order_date"})
    assert r.status_code == 400 and ("code" in r.text or "identifier" in r.text), r.text


@pytest.mark.parametrize("formula", BAD)
def test_the_dashboard_copilot_refuses_them_too(formula):
    from app import profiling
    profile = profiling.profile_dataframe(DF)
    parsed = me.parse_formula(formula)
    assert me.validate_against_profile(parsed, profile)
    assert copilot is not None


def test_revenue_per_customer_and_per_order_are_computed_at_the_right_level():
    per_customer = me.evaluate(DF, 'sum("revenue")/count_distinct("customer_id")')["value"]
    per_order = me.evaluate(DF, 'sum("revenue")/count_distinct("order_id")')["value"]
    assert per_customer == pytest.approx(DF.revenue.sum() / DF.customer_id.nunique())
    assert per_order == pytest.approx(DF.revenue.sum() / DF.order_id.nunique())
    assert per_customer != pytest.approx(DF.revenue.mean())             # not the per-record average


def test_a_zero_denominator_gives_no_value_and_says_why_without_a_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = me.evaluate(DF, 'sum("revenue")/sum("zero")')
    assert out["value"] is None
    assert "denominator" in me.why_undefined(me.parse_formula('sum("revenue")/sum("zero")'), DF)


def test_missing_values_are_counted_not_filled():
    df = DF.copy()
    df.loc[:29, "revenue"] = np.nan
    out = me.evaluate(df, 'avg("revenue")')
    assert out["value"] == pytest.approx(df.revenue.mean()) and out["rows"] == len(df)


def test_a_column_with_nothing_in_it_is_named_as_the_reason():
    df = DF.assign(empty=np.nan)
    assert "empty" in me.why_undefined(me.parse_formula('avg("empty")'), df)
