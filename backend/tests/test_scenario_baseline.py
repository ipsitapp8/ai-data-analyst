"""What-if baselines from transaction data: the inputs reproduce what the rows record, or the result says they do not.

Every expected figure is a plain-Python sum over the rows written to the file.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import pandas as pd
import pytest
from platform_helpers import workspace

from app import scenario_verify, scenarios

REAL = Path(__file__).resolve().parents[2] / "data/training_expansion/canonical/sales/online_retail/data.csv"


def lines(**extra):
    """Many cheap lines of large quantity and a few expensive single units: the simple average price is far from the truth."""
    rows = [{"qty": 100, "price": 1.0, "cost_each": 0.5, "region": "East"} for _ in range(30)]
    rows += [{"qty": 1, "price": 50.0, "cost_each": 20.0, "region": "West"} for _ in range(10)]
    for r in rows:
        r.update({k: f(r) for k, f in extra.items()})
    return rows


def csv_bytes(rows) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def total(rows, a, b):
    return math.fsum(r[a] * r[b] for r in rows if r[a] != "" and r[b] != "")


def baseline(tmp_path, rows, mapping, model="unit_economics", filters=None):
    path = tmp_path / "lines.csv"
    path.write_bytes(csv_bytes(rows))
    df = pd.read_csv(path)
    profile = {"columns": [{"name": c, "kind": "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical"} for c in df]}
    out = scenarios.baseline_from_dataset(df, profile, model, mapping, filters)
    out["verification"] = scenario_verify.verify_baseline(str(path), out, filters)
    return out


def checked(out, name):
    return {c["check"]: c for c in out["verification"]["checks"]}[name]


def revenue(out, record):
    return next(r for r in out["reconciliation"] if r["output"] == record)


PRICE = {"quantity_column": "qty", "price_column": "price", "unit_cost_column": "cost_each"}


def test_price_and_unit_cost_are_weighted_by_quantity_and_reproduce_the_totals(tmp_path):
    rows = lines()
    out = baseline(tmp_path, rows, PRICE)
    units = sum(r["qty"] for r in rows)
    assert out["inputs"]["volume"] == units
    assert out["inputs"]["price"] == pytest.approx(total(rows, "qty", "price") / units, rel=1e-12)
    assert out["inputs"]["unit_cost"] == pytest.approx(total(rows, "qty", "cost_each") / units, rel=1e-12)
    assert out["inputs"]["price"] < 1.2 < sum(r["price"] for r in rows) / len(rows), "the simple average would be over ten"
    assert out["sources"]["price"]["formula"] == 'sum("qty" × "price") / sum("qty")'
    assert revenue(out, "revenue")["agrees"] and revenue(out, "variable_cost")["agrees"]
    assert out["verification"]["status"] == "verified"
    assert checked(out, "revenue_reconciles_with_records")["status"] == "pass"


def test_the_scenario_calculated_from_the_baseline_reconciles_with_the_records(tmp_path):
    rows = lines()
    out = baseline(tmp_path, rows, PRICE)
    inputs = {**out["inputs"], "fixed_cost": 0.0}
    result = scenarios.evaluate("unit_economics", inputs, {"unchanged": {}, "dearer": {"price": {"type": "pct", "value": 10}}})
    recorded = total(rows, "qty", "price")
    assert result["baseline"]["outputs"]["revenue"] == pytest.approx(recorded, rel=1e-12)
    assert result["baseline"]["outputs"]["variable_cost"] == pytest.approx(total(rows, "qty", "cost_each"), rel=1e-12)
    assert result["scenarios"]["unchanged"]["outputs"] == result["baseline"]["outputs"]
    assert result["scenarios"]["dearer"]["outputs"]["revenue"] == pytest.approx(recorded * 1.1, rel=1e-12)


def test_the_assumption_behind_quantity_times_price_is_stated(tmp_path):
    out = baseline(tmp_path, lines(), PRICE)
    assert any("No recorded amount column is mapped" in c for c in out["verification"]["caveats"])


def test_recorded_amounts_are_used_when_mapped_even_where_they_differ_from_quantity_times_price(tmp_path):
    rows = lines(revenue=lambda r: round(r["qty"] * r["price"] * 0.9, 2))             # a discount the price column omits
    out = baseline(tmp_path, rows, {**PRICE, "amount_column": "revenue"})
    recorded = math.fsum(r["revenue"] for r in rows)
    assert out["inputs"]["price"] * out["inputs"]["volume"] == pytest.approx(recorded, rel=1e-12)
    assert out["verification"]["status"] == "verified"
    assert any("The recorded amounts are used" in c for c in out["verification"]["caveats"])


def test_an_unmapped_amount_column_that_disagrees_stops_the_baseline_being_verified(tmp_path):
    rows = lines(revenue=lambda r: round(r["qty"] * r["price"] * 0.5, 2))
    out = baseline(tmp_path, rows, PRICE)
    assert out["verification"]["status"] == "unverified"
    assert not revenue(out, "revenue")["agrees"]
    assert "Map" in revenue(out, "revenue")["basis"] or "does not match" in revenue(out, "revenue")["basis"]


def test_an_unmapped_amount_column_that_agrees_confirms_quantity_times_price(tmp_path):
    out = baseline(tmp_path, lines(revenue=lambda r: r["qty"] * r["price"]), PRICE)
    assert out["verification"]["status"] == "verified"
    assert not any("No recorded amount column" in c for c in out["verification"]["caveats"])


@pytest.mark.parametrize("name", ["line_total", "TotalAmount", "sales_revenue"])
def test_a_line_total_mapped_as_the_price_is_refused_as_revenue(tmp_path, name):
    rows = lines(**{name: lambda r: r["qty"] * r["price"]})
    out = baseline(tmp_path, rows, {"quantity_column": "qty", "price_column": name})
    assert out["verification"]["status"] == "unverified"
    assert "reads like the total of a line" in checked(out, "revenue_reconciles_with_records")["detail"]


def test_units_with_no_price_are_reported_and_the_baseline_is_not_verified(tmp_path):
    rows = lines()
    rows[0]["price"] = ""
    out = baseline(tmp_path, rows, PRICE)
    assert any("1 row(s) with 100 units have no 'price'" in c for c in out["caveats"])
    assert not revenue(out, "revenue")["agrees"] and out["verification"]["status"] == "unverified"
    assert revenue(out, "revenue")["observed"] == pytest.approx(total(rows, "qty", "price"), rel=1e-12)


def test_returns_are_netted_and_said_to_be(tmp_path):
    rows = lines() + [{"qty": -5, "price": 1.0, "cost_each": 0.5, "region": "East"}]
    out = baseline(tmp_path, rows, PRICE)
    assert out["inputs"]["price"] * out["inputs"]["volume"] == pytest.approx(total(rows, "qty", "price"), rel=1e-12)
    assert any("negative quantity" in c for c in out["caveats"]) and out["verification"]["status"] == "verified"


def test_quantities_that_cancel_out_give_no_price_rather_than_a_nonsense_one(tmp_path):
    rows = [{"qty": 5, "price": 2.0}, {"qty": -5, "price": 3.0}]
    out = baseline(tmp_path, rows, {"quantity_column": "qty", "price_column": "price"})
    assert out["inputs"]["price"] is None and "price" in out["missing"]
    assert "no figure per unit" in out["sources"]["price"]["note"]


def test_a_filtered_baseline_reconciles_with_the_filtered_rows(tmp_path):
    rows = lines()
    out = baseline(tmp_path, rows, PRICE, filters=[{"column": "region", "op": "==", "value": "West"}])
    assert revenue(out, "revenue")["observed"] == pytest.approx(500.0)
    assert out["verification"]["status"] == "verified"


@pytest.mark.parametrize("field", ["observed", "price"])
def test_a_tampered_baseline_is_not_verified(tmp_path, field):
    rows = lines()
    out = baseline(tmp_path, rows, PRICE)
    if field == "observed":
        revenue(out, "revenue")["observed"] *= 2
    else:
        out["inputs"]["price"] *= 2
    assert scenario_verify.verify_baseline(str(tmp_path / "lines.csv"), out, None)["status"] == "unverified"


def test_a_funnel_baseline_reconciles_revenue_and_spend(tmp_path):
    rows = [{"visits": 100 + i, "orders": 5 + i % 3, "revenue": 300.0 + i, "spend": 40.0 + i} for i in range(12)]
    out = baseline(tmp_path, rows, {"visitors_column": "visits", "orders_column": "orders", "revenue_column": "revenue",
                                    "spend_column": "spend"}, model="funnel")
    assert {r["output"]: r["agrees"] for r in out["reconciliation"]} == {"revenue": True, "spend": True}
    assert out["verification"]["status"] == "verified"


def test_segments_with_a_price_column_add_up_to_all_rows(client):
    rows = lines()
    ws = workspace(client, csv=csv_bytes(rows), filename="lines.csv")
    out = client.post("/api/scenarios/segments", headers=ws["h"], json={
        "dataset_id": ws["ds"], "model": "unit_economics", "mapping": PRICE, "segment_column": "region",
        "constant_inputs": {"fixed_cost": 0.0}}).json()
    assert out["consistency"]["revenue"]["agrees"] and out["overall"]["baseline"]["outputs"]["revenue"] == pytest.approx(3500.0)
    assert out["verification"]["status"] == "verified" and out["verification"]["caveats"]


@pytest.mark.skipif(not REAL.exists(), reason="the online retail dataset is not in this checkout")
def test_the_online_retail_baseline_reproduces_the_recorded_revenue():
    df = pd.read_csv(REAL, encoding="utf-8-sig")
    profile = {"columns": [{"name": c, "kind": "numeric"} for c in ("Quantity", "UnitPrice")]}
    out = scenarios.baseline_from_dataset(df, profile, "unit_economics",
                                          {"quantity_column": "Quantity", "price_column": "UnitPrice"})
    recorded = math.fsum(q * p for q, p in zip(df["Quantity"], df["UnitPrice"]))
    assert round(recorded) == 9_747_748
    assert out["inputs"]["price"] * out["inputs"]["volume"] == pytest.approx(recorded, rel=1e-12)
    assert out["inputs"]["price"] == pytest.approx(1.8831, abs=1e-4)
    verification = scenario_verify.verify_baseline(str(REAL), out, None)
    assert verification["status"] == "verified"
    assert any("negative quantity" in c for c in verification["caveats"])
    assert any("negative 'UnitPrice'" in c for c in verification["caveats"])
