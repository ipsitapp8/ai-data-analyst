"""One definition of revenue (quantity x unit price, less any discount) serving every kind of question and the What-if
baseline, for a file that records no revenue. Every expected figure is computed here, record by record, with pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace
from test_inquiry_api import failed_checks, finished
from test_inquiry_engine import analyses, investigate, unsupported

from app import metric_engine as me
from app import revenue, scenario_verify, scenarios
from app.inquiry import engine, reference
from app.inquiry.planner import make_plan
from app.profiling import load_and_profile_csv

COLUMN = "calculated revenue"


def lines(n: int = 4000, seed: int = 11, discount: bool = True, extras: bool = True) -> pd.DataFrame:
    """Two and a half years of order lines; prices differ by region so that an average price times a total quantity is
    not the revenue."""
    r = np.random.default_rng(seed)
    stamp = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(r.integers(0, 912, n)), unit="D")
    region = r.choice(["North", "South", "West"], n, p=[0.5, 0.3, 0.2])
    df = pd.DataFrame({"order_date": stamp.strftime("%Y-%m-%d"), "invoice_no": [f"I{i // 3}" for i in range(n)],
                       "region": region, "channel": r.choice(["web", "shop"], n), "Quantity": r.integers(1, 20, n),
                       "UnitPrice": np.round(r.gamma(3, np.where(region == "West", 8, 3)), 2),
                       "unit_cost": np.round(r.gamma(2, 2, n), 2)})
    if discount:
        df["Discount"] = r.choice([0.0, 0.05, 0.2, np.nan], n)
    if extras:
        df["tax_amount"] = np.round(r.gamma(2, 1, n), 2)
        df["shipping_cost"] = np.round(r.gamma(2, 2, n), 2)
    return df


def money(df: pd.DataFrame) -> pd.Series:
    off = df["Discount"].fillna(0) if "Discount" in df else 0
    return df["Quantity"] * df["UnitPrice"] * (1 - off)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return lines()


@pytest.fixture(scope="module")
def path(df, tmp_path_factory) -> str:
    out = tmp_path_factory.mktemp("lines") / "lines.csv"
    df.to_csv(out, index=False)
    return str(out)


def run(df: pd.DataFrame, path: str, question: str, **kw):
    """The investigation, its published figures recomputed from the file and no number without a calculation."""
    plan, report = investigate(df, question, **kw)
    assert plan.calculated and plan.calculated["formula"] == 'sum("Quantity" * "UnitPrice" * (1 - or0("Discount")))', question
    for k in report["kpis"]:
        if k["check"]:
            value, why = reference.compute(path, k["check"])
            assert value == pytest.approx(k["value"], rel=1e-9), (question, k, why)
    assert unsupported(report, question) == [], question
    text = " ".join(plan.assumptions)
    assert "Quantity × UnitPrice" in text and "Discount" in text and "tax" in text.lower() and "shipping" in text.lower()
    return plan, report


# ------------------------------------------------------- every kind of use --

def test_trend_over_months(df, path):
    _, report = run(df, path, "Is there a trend in revenue?")
    series = money(df).groupby(pd.to_datetime(df.order_date).dt.to_period("M")).sum()
    assert report["headline"] and any(k["check"] for k in report["kpis"])
    _, listed = run(df, path, "Show revenue by month")
    shown = analyses(listed, "periods")[0]
    got = {p.replace(" (incomplete)", ""): v for p, v in zip(shown["periods"], shown["values"])}
    assert got == pytest.approx({str(k): v for k, v in series.items()})


def test_seasonality_uses_the_same_monthly_figures(df, path):
    plan, report = run(df, path, "Is there seasonality in revenue?")
    assert plan.intent == "seasonality" and "cannot be assessed" not in report["headline"]


def test_ranking_by_total(df, path):
    _, report = run(df, path, "Which region generates the most revenue?")
    totals = {s["segment"]: s["total"] for s in analyses(report, "contribution")[0]["segments"]}
    assert totals == pytest.approx(money(df).groupby(df.region).sum().to_dict())


def test_ranking_by_average_per_record(df, path):
    plan, report = run(df, path, "Which region has the highest average revenue?")
    assert money(df).groupby(df.region).mean().idxmax() in report["headline"]


def test_group_comparison(df, path):
    plan, report = run(df, path, "Is there a difference in revenue between region groups?")
    expected = money(df).groupby(df.region).mean()
    assert plan.intent == "compare" and expected.idxmax() in report["headline"]


def test_driver_analysis_never_uses_the_ingredients_as_explanations(df, path):
    plan, report = run(df, path, "What factors affect revenue?")
    assert plan.intent == "driver"
    assert not {"Quantity", "UnitPrice", "Discount"} & set(plan.candidates or [])
    assert not any(name in report["headline"] for name in ("Quantity", "UnitPrice"))


def test_segment_breakdown_adds_back_to_the_total(df, path):
    for column in ("region", "channel"):
        _, report = run(df, path, f"Break down revenue by {column}")
        found = analyses(report, "contribution")[0]["segments"]
        assert sum(s["total"] for s in found) == pytest.approx(money(df).sum())


def test_the_total_and_average_order_value(df, path):
    _, report = run(df, path, "What is the total revenue?")
    assert report["kpis"][0]["value"] == pytest.approx(money(df).sum())
    plan, report = run(df, path, "What is the average order value by region?")
    per = money(df).groupby(df.region).sum() / df.groupby("region").invoice_no.nunique()
    found = {g["group"]: g["value"] for g in analyses(report, "ratio")[0]["groups"]}
    assert found == pytest.approx(per.to_dict())


def test_the_period_comparison_and_the_monthly_listing_agree(client, tmp_path):
    df = lines()
    ws = workspace(client, df.to_csv(index=False).encode(), "order_lines.csv")
    listing = finished(client, ws, "Show revenue by month")
    change = finished(client, ws, "Why did revenue change between January 2025 and February 2025?")
    assert listing["status"] == "complete", listing["report"].get("headline")
    assert change["status"] in ("complete", "inconclusive"), change["report"]       # a verdict on the change, not a failure
    for out in (listing, change):
        assert failed_checks(client, ws, out["question_id"]) == []
    month = pd.to_datetime(df.order_date).dt.strftime("%Y-%m")
    january, february = money(df)[month == "2025-01"].sum(), money(df)[month == "2025-02"].sum()
    shown = analyses(listing["report"], "periods")[0]
    got = dict(zip(shown["periods"], shown["values"]))
    assert (got["2025-01"], got["2025-02"]) == pytest.approx((january, february))
    totals = change["report"]["totals"]
    assert (totals["a"], totals["b"]) == pytest.approx((january, february))
    assert change["report"]["metric"]["formula"] == 'sum("Quantity" * "UnitPrice" * (1 - or0("Discount")))'


# ------------------------------------------------------- the definition --

def test_tax_and_shipping_are_disclosed_whether_or_not_the_file_has_them():
    with_them = revenue.derive(lines(50), ["Quantity", "UnitPrice", "Discount", "tax_amount", "shipping_cost"])
    note = next(c for c in with_them.caveats if "not added to or taken from revenue" in c)
    assert "tax_amount" in note and "shipping_cost" in note and "tax, shipping and fees are not part" in note
    without = revenue.derive(lines(50, discount=False, extras=False), ["Quantity", "UnitPrice"])
    assert without.formula == 'sum("Quantity" * "UnitPrice")'
    assert any(c.startswith("Tax, shipping and fees are not part") for c in without.caveats)


def test_an_approved_per_record_definition_is_used_everywhere(df):
    metric = {"name": "Net sales", "matched_term": "revenue", "formula": 'sum("Quantity" * "UnitPrice" - "unit_cost")',
              "filters": [{"column": "channel", "op": "==", "value": "web"}]}
    plan = make_plan("Which region generates the most revenue?", df, metrics=[metric])
    assert plan.ok and plan.calculated["approved"] == "Net sales" and metric["filters"][0] in plan.filters
    report = engine.run(df, plan)
    web = df[df.channel == "web"]
    expected = (web.Quantity * web.UnitPrice - web.unit_cost).groupby(web.region).sum()
    got = {s["segment"]: s["total"] for s in analyses(report, "contribution")[0]["segments"]}
    assert got == pytest.approx(expected.to_dict())


def test_a_definition_that_has_no_per_record_value_is_not_silently_applied(df):
    metric = {"name": "Revenue per invoice", "matched_term": "revenue",
              "formula": 'sum("Quantity" * "UnitPrice") / count_distinct("invoice_no")', "filters": []}
    plan = make_plan("Which region generates the most revenue?", df, metrics=[metric])
    assert plan.ok and "approved" not in plan.calculated
    assert any("Revenue per invoice" in a and "does not use it" in a for a in plan.assumptions)


# ------------------------------------------------------- what-if --

MAPPING = {"quantity_column": "Quantity", "price_column": "UnitPrice", "unit_cost_column": "unit_cost"}


def baseline(path: str):
    frame, profile = load_and_profile_csv(path)
    return scenarios.baseline_from_dataset(frame, profile, "unit_economics", MAPPING)


def test_a_what_if_baseline_charges_the_discounted_price(df, path):
    out = baseline(path)
    inputs = out["inputs"]
    assert inputs["price"] == pytest.approx(money(df).sum() / df.Quantity.sum())
    assert inputs["price"] * inputs["volume"] == pytest.approx(money(df).sum())
    entry = next(e for e in out["reconciliation"] if e["output"] == "revenue")
    assert entry["agrees"] and entry["observed"] == pytest.approx(money(df).sum())
    assert "net of 'Discount'" in out["sources"]["price"]["note"]
    assert any("tax, shipping and fees" in c for c in out["caveats"])
    checked = scenario_verify.verify_baseline(path, out, None)
    assert checked["status"] == "verified", checked
    same = revenue.derive(df, ["Quantity", "UnitPrice", "Discount"])
    assert me.evaluate(df, same.formula)["value"] == pytest.approx(entry["observed"])


def test_what_if_rows_without_a_price_are_disclosed_and_not_hidden(tmp_path):
    df = lines()
    df.loc[:19, "UnitPrice"] = np.nan
    out_path = tmp_path / "gaps.csv"
    df.to_csv(out_path, index=False)
    out = baseline(str(out_path))
    priced = df.UnitPrice.notna()
    assert out["inputs"]["price"] == pytest.approx(money(df)[priced].sum() / df.Quantity[priced].sum())
    assert any("20 row(s)" in c and "no 'UnitPrice'" in c for c in out["caveats"])
    assert not next(e for e in out["reconciliation"] if e["output"] == "revenue")["agrees"]


def test_a_wrong_net_price_fails_the_independent_check(path):
    out = baseline(path)
    out["inputs"]["price"] *= 1.01
    assert scenario_verify.verify_baseline(path, out, None)["status"] != "verified"


def test_what_if_segments_charge_each_segment_its_own_discounted_price(client, df):
    ws = workspace(client, df.to_csv(index=False).encode(), "order_lines.csv")
    out = client.post("/api/scenarios/segments", headers=ws["h"], json={
        "dataset_id": ws["ds"], "model": "unit_economics", "mapping": MAPPING, "segment_column": "region",
        "constant_inputs": {"fixed_cost": 0}})
    assert out.status_code == 200, out.text
    out = out.json()
    expected = money(df).groupby(df.region).sum() / df.groupby("region").Quantity.sum()
    got = {s["value"]: s["baseline"]["inputs"]["price"] for s in out["segments"]}
    assert got == pytest.approx(expected.to_dict())
    assert out["overall"]["baseline"]["outputs"]["revenue"] == pytest.approx(money(df).sum())
    assert out["verification"]["status"] in ("verified", "verified_with_caveats"), out["verification"]


def test_what_if_period_comparison_uses_the_discounted_price(client, df):
    ws = workspace(client, df.to_csv(index=False).encode(), "order_lines.csv")
    out = client.post("/api/scenarios/compare-periods", headers=ws["h"], json={
        "dataset_id": ws["ds"], "model": "unit_economics", "mapping": MAPPING, "date_column": "order_date",
        "overrides": {"fixed_cost": 0},
        "period_a": {"type": "custom", "start": "2025-01-01", "end": "2025-01-31"},
        "period_b": {"type": "custom", "start": "2025-02-01", "end": "2025-02-28"}})
    assert out.status_code == 200, out.text
    out = out.json()
    month = pd.to_datetime(df.order_date).dt.strftime("%Y-%m")
    for key, wanted in (("a", "2025-01"), ("b", "2025-02")):
        entry = next(e for e in out["periods"][key]["reconciliation"] if e["output"] == "revenue")
        assert entry["agrees"] and entry["observed"] == pytest.approx(money(df)[month == wanted].sum())
    assert out["verification"]["status"] in ("verified", "verified_with_caveats"), out["verification"]


def test_without_a_discount_the_baseline_is_as_before(tmp_path):
    df = lines(discount=False, extras=False)
    out_path = tmp_path / "plain.csv"
    df.to_csv(out_path, index=False)
    out = baseline(str(out_path))
    assert out["sources"]["price"].get("computation", {}).get("kind") != "formula_average"
    assert out["inputs"]["price"] == pytest.approx((df.Quantity * df.UnitPrice).sum() / df.Quantity.sum())
    assert scenario_verify.verify_baseline(str(out_path), out, None)["status"] == "verified"
