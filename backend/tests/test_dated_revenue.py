"""Dated investigations of revenue in files that record only quantities and prices.

Every expected figure is added up here in plain Python from the generated rows,
independently of the metric engine."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace, run_job

from app import hypothesis_engine as he
from app import investigator as inv
from app import metric_engine as me
from app import revenue
from app.evals.scripted import ScriptedProvider
from app.inquiry import planner
from app.profiling import load_and_profile_csv, profile_dataframe

WHY = "Why did revenue change between January and February?"


def transactions(seed: int = 7, discount: str | None = "Discount") -> pd.DataFrame:
    """Jan-Feb 2025, 70 products, four regions. Prices differ between large and small lines, so an average price times
    a total quantity is far from the revenue. The West loses volume in February."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", "2025-02-28", freq="D")
    rows = []
    for day in days:
        for i in range(40):
            region = ["North", "South", "East", "West"][i % 4]
            product = int(rng.integers(0, 70))
            bulk = rng.random() < 0.2
            quantity = int(rng.integers(40, 80)) if bulk else int(rng.integers(1, 5))
            price = round(float(2 + product % 5 + (0 if bulk else 20) + rng.random()), 2)
            if region == "West" and day.month == 2:
                quantity = max(1, quantity // 4)
            rows.append({"InvoiceDate": day, "Region": region, "Product": f"Item {product:02d}", "Quantity": quantity,
                         "UnitPrice": price, **({discount: float(rng.choice([0.0, 0.05, 0.1]))} if discount else {})})
    return pd.DataFrame(rows)


def by_hand(df: pd.DataFrame, month: int, by: str | None = None, discount: str | None = "Discount"):
    totals = defaultdict(list)
    for r in df.to_dict("records"):
        if r["InvoiceDate"].month == month:
            value = r["Quantity"] * r["UnitPrice"] * (1 - r[discount] if discount else 1)
            totals[r[by] if by else "all"].append(value)
    out = {k: math.fsum(v) for k, v in totals.items()}
    return out if by else out["all"]


def investigate(df: pd.DataFrame, question: str = WHY, **spec):
    profile = profile_dataframe(df)
    found = inv.infer_spec(profile, question, df=df)
    assert found is not None
    return inv.investigate(df, profile, {**found, **spec})


# ------------------------------------------------------------ row expressions --

def test_a_row_expression_is_computed_record_by_record_and_matches_the_reference(tmp_path):
    df = pd.DataFrame({"q": [1, 100, 2, None, 3], "unit price": [50.0, 1.0, 40.0, 9.0, None], "d": [0.5, None, 0.0, 0.1, 0.2]})
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    cases = {'sum(q * "unit price")': 50 + 100 + 80,
             'sum(q * "unit price" * (1 - or0(d)))': 25 + 100 + 80,
             'sum(q * "unit price" - or0(d))': 49.5 + 100 + 80,
             'avg(q * "unit price")': (50 + 100 + 80) / 3,
             'count(q * "unit price")': 3,
             'sum(q * "unit price") / sum(q)': 230 / 106}
    for formula, expected in cases.items():
        assert me.evaluate(df, formula)["value"] == pytest.approx(expected), formula
        assert me.reference_evaluate(str(path), formula)["value"] == pytest.approx(expected), formula
    wrong = me.evaluate(df, 'sum(q) * avg("unit price")')["value"]
    assert abs(wrong - 230) > 1000, "an average price times a total quantity is a different number"
    parsed = me.parse_formula('sum(q * "unit price")')
    assert parsed.columns == ["q", "unit price"] and parsed.is_additive
    again = me.parse_formula(str(me.parse_formula('sum(q * "unit price" * (1 - or0(d) / 100))').tree[2]).join(("sum(", ")")))
    assert me.evaluate(df, again)["value"] == pytest.approx(me.evaluate(df, 'sum(q * "unit price" * (1 - or0(d) / 100))')["value"])


@pytest.mark.parametrize("bad", [
    "sum(1 + 1)", "sum(a * abs(b))", "sum(a ** b)", "sum(a.real * b)", "count_distinct(a * b)", "sum(a * sum(b))",
    "sum(or0(a, b))", "sum(a if b else 1)",
])
def test_row_expressions_reject_everything_else(bad):
    with pytest.raises(me.FormulaError):
        me.parse_formula(bad)


def test_a_row_expression_needs_numeric_columns():
    profile = {"columns": [{"name": "q", "kind": "numeric"}, {"name": "region", "kind": "categorical"}]}
    problems = me.validate_against_profile(me.parse_formula("sum(q * region)"), profile)
    assert len(problems) == 1 and "'region' is categorical" in problems[0]


# ------------------------------------------------------------------ detection --

def found(**columns):
    df = pd.DataFrame(columns)
    return revenue.derive(df, [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])])


def test_quantity_and_unit_price_are_multiplied_per_record():
    out = found(Quantity=[1, 2], UnitPrice=[3.0, 4.0], CustomerID=[1, 2])
    assert out.ok and out.formula == 'sum("Quantity" * "UnitPrice")' and out.discount is None
    assert "calculated for each record" in out.assumptions[0]


@pytest.mark.parametrize("name,values,expected", [
    ("Discount", [0.1, 0.0], 1 * 10 * 0.9 + 2 * 20),
    ("discount_pct", [10, 0], 1 * 10 * 0.9 + 2 * 20),
    ("discount_amount", [3, 0], 7 + 40),
])
def test_a_discount_that_can_be_read_is_applied(name, values, expected):
    df = pd.DataFrame({"qty": [1, 2], "unit_price": [10.0, 20.0], name: values})
    out = revenue.derive(df, list(df.columns))
    assert out.ok and out.discount == name and name in out.label
    assert me.evaluate(df, out.formula)["value"] == pytest.approx(expected)


def test_a_discount_that_cannot_be_read_is_left_out_and_named():
    out = found(qty=[1, 2], unit_price=[10.0, 20.0], discount=[5, 30])
    assert out.ok and out.discount is None and out.label.startswith("Gross revenue before discounts")
    assert any("NOT applied" in c and "percentages or amounts" in c for c in out.caveats)


def test_a_price_that_is_already_discounted_is_not_discounted_again():
    out = found(qty=[1, 2], discounted_price=[9.0, 18.0], discount=[0.1, 0.1])
    assert out.ok and out.discount is None and out.price == "discounted_price" and out.label.startswith("Revenue (")


def test_a_blank_discount_is_no_discount_and_is_counted():
    out = found(qty=[1, 2], unit_price=[10.0, 20.0], discount=[0.5, None])
    df = pd.DataFrame({"qty": [1, 2], "unit_price": [10.0, 20.0], "discount": [0.5, None]})
    assert me.evaluate(df, out.formula)["value"] == pytest.approx(5 + 40)
    assert any("1 row(s) have a blank 'discount'" in c for c in out.caveats)


def test_two_possible_prices_are_asked_about_not_guessed():
    out = found(quantity=[1, 2], sale_price=[3.0, 4.0], unit_price=[5.0, 6.0])
    assert not out.ok and "sale_price" in out.problem and "unit_price" in out.problem


def test_a_list_price_is_not_the_price_charged():
    out = found(quantity=[1, 2], list_price=[30.0, 40.0], selling_price=[3.0, 4.0])
    assert out.ok and out.price == "selling_price"


def test_a_bare_price_that_grows_with_quantity_may_be_a_line_total():
    q = list(range(1, 21))
    out = found(quantity=q, price=[10.0 * n for n in q])
    assert not out.ok and "total of each line" in out.problem


def test_a_recorded_amount_is_used_instead_of_a_calculation_and_a_gap_is_reported():
    out = found(quantity=[1, 2], unit_price=[10.0, 20.0], line_total=[9.0, 36.0])
    assert out.formula == 'sum("line_total")' and out.recorded == "line_total"
    assert any("where 'line_total' records" in c for c in out.caveats)


@pytest.mark.parametrize("columns", [{"Quantity": [1, 2]}, {"UnitPrice": [1.0, 2.0]},
                                     {"stock_quantity": [1, 2], "unit_cost": [1.0, 2.0]}])
def test_nothing_is_derived_without_both_parts(columns):
    assert found(**columns) is None


@pytest.mark.parametrize("question,asks", [
    ("Why did revenue fall?", True), ("Why did sales drop last month?", True), ("Why did turnover change?", True),
    ("Why did the number of sales fall?", False), ("Why did units sold fall?", False),
    ("Which sales rep has the most tickets?", False), ("Why did sales volume fall?", False),
])
def test_which_questions_are_about_money(question, asks):
    assert revenue.asks_revenue(question) is asks


# --------------------------------------------------------- the investigation --

def test_totals_regions_and_products_reconcile_with_the_records():
    df = transactions()
    report = investigate(df)
    totals = report["totals"]
    assert totals["a"] == pytest.approx(by_hand(df, 1), rel=1e-12) and totals["b"] == pytest.approx(by_hand(df, 2), rel=1e-12)
    scale = totals["days_b"] / totals["days_a"]
    assert scale == pytest.approx(28 / 31, rel=1e-3)
    dimensions = {d["dimension"]: d for d in report["dimensions"]}
    assert {"Region", "Product"} <= set(dimensions)
    for name, dimension in dimensions.items():
        a, b = by_hand(df, 1, name), by_hand(df, 2, name)
        assert dimension["reconciles"], name
        for s in dimension["segments"]:
            assert s["contribution"] == pytest.approx(b.get(s["segment"], 0) - a.get(s["segment"], 0) * scale, abs=1e-6)
        listed = math.fsum(s["contribution"] for s in dimension["segments"])
        rest = (dimension.get("other_segments") or {}).get("contribution", 0.0)
        assert listed + rest == pytest.approx(totals["like_for_like_change"], abs=1e-6), name
    assert dimensions["Product"]["other_segments"]["count"] > 0, "70 products: those not listed are still counted"
    assert report["ranked_contributors"][0]["segment"] == "West"
    records = report["record_reconciliation"]
    assert records["agrees"] and records["periods"]["a"]["added_record_by_record"] == pytest.approx(by_hand(df, 1), rel=1e-12)
    assert any("calculated for each record" in n for n in report["metric"]["notes"])
    assert report["price_volume"]["reconciles"] and report["price_volume"]["quantity_column"] == "Quantity"


def test_the_revenue_is_not_the_average_price_times_the_quantity():
    df = transactions()
    january = df[df["InvoiceDate"].dt.month == 1]
    shortcut = january["UnitPrice"].mean() * january["Quantity"].sum()
    total = investigate(df)["totals"]["a"]
    assert total == pytest.approx(by_hand(df, 1)) and shortcut > 1.5 * total


def test_a_regional_filter_and_a_product_question():
    df = transactions()
    report = investigate(df, "Why did revenue change by product between January and February?",
                         filters=[{"column": "Region", "op": "==", "value": "West"}])
    west = df[df["Region"] == "West"]
    assert report["totals"]["a"] == pytest.approx(by_hand(west, 1))
    assert report["dimensions"][0]["dimension"] == "Product" and report["dimensions"][0]["reconciles"]


def test_rows_without_a_price_are_left_out_and_counted():
    df = transactions(discount=None)
    df.loc[df.index[:5], "UnitPrice"] = np.nan
    report = investigate(df)
    expected = math.fsum(r.Quantity * r.UnitPrice for r in df[df.InvoiceDate.dt.month == 1].itertuples()
                         if not math.isnan(r.UnitPrice))
    assert report["totals"]["a"] == pytest.approx(expected)
    assert report["record_reconciliation"]["periods"]["a"]["rows_without_a_value"] == 5
    assert any("5 row(s) lack a" in n for n in report["metric"]["notes"])


def test_the_planner_reads_revenue_and_says_how_it_is_calculated():
    df = transactions()
    plan = planner.make_plan(WHY, df)
    assert plan.ok and plan.engine == "temporal" and plan.target["kind"] == "derived"
    assert plan.target["formula"] == 'sum("Quantity" * "UnitPrice" * (1 - or0("Discount")))'
    assert any("calculated for each record" in a for a in plan.assumptions)
    elsewhere = planner.make_plan("Which region has the highest revenue?", df)
    assert elsewhere.ok and elsewhere.intent == "contribution" and elsewhere.factor == "Region"
    assert elsewhere.calculated["formula"] == plan.target["formula"]                 # one definition for both questions
    assert any("Quantity × UnitPrice" in a for a in elsewhere.assumptions)
    ambiguous = planner.make_plan(WHY, df.assign(SalePrice=df["UnitPrice"] * 0.9))
    assert not ambiguous.ok and "price charged for one unit" in ambiguous.clarification["reason"]


def test_a_model_cannot_substitute_average_price_times_quantity():
    df = transactions()
    profile = profile_dataframe(df)
    replies = {"submit_understanding": [{
        "metric_formula": 'sum("Quantity") * avg("UnitPrice")', "metric_label": "Revenue", "time_column": "InvoiceDate",
        "period_a": ["2025-01-01", "2025-02-01"], "period_b": ["2025-02-01", "2025-02-28"], "dimensions": ["Region"]}]}
    provider = ScriptedProvider(replies)
    engine = he.HypothesisEngine(question=WHY, df=df, profile=profile, call_model=lambda **k: provider("test", **k))
    understood = engine.understand()
    assert understood["metric"]["formula"] == 'sum("Quantity" * "UnitPrice" * (1 - or0("Discount")))'
    assert "record by record" in understood["metric"]["source"]
    assert "Product" in understood["available_dimensions"]


def test_the_api_investigates_derived_revenue_end_to_end(client, tmp_path):
    df = transactions()
    ws = workspace(client, df.to_csv(index=False).encode(), "orders.csv")
    r = client.post("/api/investigations/ask", headers=ws["h"], json={"dataset_id": ws["ds"], "question": WHY})
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["read_as"]["formula"].startswith('sum("Quantity" * "UnitPrice"')
    run_job(out["job_id"])
    done = client.get(f"/api/investigations/{out['investigation_id']}", headers=ws["h"]).json()
    assert done["status"] in ("complete", "inconclusive"), done
    report = done["report"]
    assert report["totals"]["a"] == pytest.approx(by_hand(df, 1), rel=1e-9)
    assert report["record_reconciliation"]["agrees"]
    question = client.get(f"/api/questions/{out['question_id']}", headers=ws["h"]).json()
    failed = [c for c in (question.get("verification") or {}).get("checks", []) if c.get("status") == "failed"]
    assert not failed, failed
