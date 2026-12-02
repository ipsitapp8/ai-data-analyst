"""Revenue worked out record by record in ranking and factor investigations, for a file that records none.

Every expected figure is computed here from the quantity and price columns with pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_inquiry_api import failed_checks, finished, get, submit
from test_inquiry_engine import analyses, investigate, unsupported

from app.inquiry import reference
from app.inquiry.planner import make_plan
from platform_helpers import workspace

COLUMN = "calculated revenue"


def lines(n: int = 3000, seed: int = 1) -> pd.DataFrame:
    """Order lines where the country with the dearest lines is not the country that takes the most in total."""
    r = np.random.default_rng(seed)
    country = r.choice(["Big", "Small", "Tiny"], n, p=[0.85, 0.12, 0.03])
    code = r.integers(1, 40, n)
    df = pd.DataFrame({"StockCode": code.astype(str), "Description": [f"item {c}" for c in code],
                       "Quantity": r.integers(1, 20, n),
                       "UnitPrice": np.round(np.where(country == "Big", r.gamma(2, 2, n), r.gamma(2, 6, n)), 2),
                       "CustomerID": r.integers(100, 300, n).astype(float), "Country": country,
                       "channel": r.choice(["web", "shop"], n)})
    df.loc[r.random(n) < 0.2, "CustomerID"] = np.nan
    return df


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return lines()


@pytest.fixture(scope="module")
def value(df) -> pd.Series:
    return df["Quantity"] * df["UnitPrice"]


def totals(report: dict) -> dict[str, float]:
    return {s["segment"]: s["total"] for s in analyses(report, "contribution")[0]["segments"]}


def recomputed(report: dict, df: pd.DataFrame, tmp_path) -> int:
    path = tmp_path / "lines.csv"
    df.to_csv(path, index=False)
    checked = 0
    for k in report["kpis"]:
        if k["check"]:
            found, why = reference.compute(str(path), k["check"])
            assert found == pytest.approx(k["value"], rel=1e-9), (k, why)
            checked += 1
    return checked


@pytest.mark.parametrize("question", ["Which country generates the most revenue?", "Revenue by country",
                                      "total revenue by country", "Compare revenue by country"])
def test_revenue_by_group_is_the_sum_of_quantity_times_price(df, value, tmp_path, question):
    plan, report = investigate(df, question)
    expected = value.groupby(df["Country"]).sum()
    assert plan.intent == "contribution" and plan.factor == "Country" and plan.calculated["column"] == COLUMN
    assert totals(report) == pytest.approx(expected.to_dict())
    # the dearest lines are Tiny's; the most revenue is Big's
    assert value.groupby(df["Country"]).mean().idxmax() == "Tiny"
    assert report["headline"].startswith("Big accounts for")
    assert any("No column records revenue" in a for a in report["assumptions"])
    assert recomputed(report, df, tmp_path) == 2
    assert unsupported(report, question) == []


def test_asking_for_the_average_still_compares_averages(df, value, tmp_path):
    question = "Which country has the highest average revenue?"
    plan, report = investigate(df, question)
    assert plan.intent == "rank" and report["headline"].startswith("Tiny has the highest")
    assert report["kpis"][0]["value"] == pytest.approx(value[df["Country"] == "Tiny"].mean())
    assert recomputed(report, df, tmp_path) == 2


def test_the_smallest_total_is_named_when_the_least_is_asked_for(df, value, tmp_path):
    _, report = investigate(df, "Which country has the least revenue?")
    expected = value.groupby(df["Country"]).sum()
    assert report["headline"].startswith(f"{expected.idxmin()} has the smallest total")
    assert report["kpis"][1]["value"] == pytest.approx(expected.min())
    assert recomputed(report, df, tmp_path) == 2


def test_customers_are_listed_one_by_one_and_unnamed_records_are_said(df, value, tmp_path):
    question = "Which customers bring in the most revenue?"
    plan, report = investigate(df, question)
    expected = value.groupby(df["CustomerID"]).sum()
    missing = value[df["CustomerID"].isna()].sum()
    assert plan.factor == "CustomerID"
    assert analyses(report, "contribution")[0]["segment_count"] == expected.size + 1          # not cut into quarters
    assert report["headline"].startswith(f"{int(expected.idxmax())} accounts for")
    assert "no CustomerID" in report["headline"] and report["kpis"][1]["value"] == pytest.approx(expected.max())
    assert totals(report)["(missing)"] == pytest.approx(missing)
    assert recomputed(report, df, tmp_path) == 2


@pytest.mark.parametrize("products", [40, 6000])
def test_every_figure_in_a_total_by_group_report_is_backed(products):
    """The smallest group and its average per record are named in sentences, however many groups there are."""
    r = np.random.default_rng(2)
    n = products * 3
    code = np.concatenate([np.arange(products), r.integers(1, products, n - products)])    # product 0 sells once
    df = pd.DataFrame({"StockCode": [f"p{c:05d}" for c in code], "Quantity": r.integers(1, 9, n),
                       "UnitPrice": np.round(r.gamma(2, 3, n), 2), "Country": r.choice(["a", "b"], n)})
    df.loc[0, ["Quantity", "UnitPrice"]] = [-7, 913.17]          # one product that only takes money back
    question = "Which products generate the most revenue?"
    plan, report = investigate(df, question)
    assert plan.factor == "StockCode" and any("-6,392" in f["detail"] for f in report["findings"])
    assert unsupported(report, question) == []


def test_two_possible_product_columns_are_asked_about_and_either_answer_runs(df, value, tmp_path):
    plan = make_plan("Top products by revenue", df)
    assert not plan.ok
    options = [o["question"] for o in plan.clarification["options"]]
    assert len(options) == 2
    for option, column in zip(options, ("StockCode", "Description")):
        chosen, report = investigate(df, option)
        assert chosen.factor == column
        expected = value.groupby(df[column]).sum()
        assert report["kpis"][1]["value"] == pytest.approx(expected.max())
        assert recomputed(report, df, tmp_path) == 2


def test_a_named_group_narrows_the_records_before_items_are_listed(df, value, tmp_path):
    options = make_plan("Which items sell the most revenue in Small?", df).clarification["options"]
    plan, report = investigate(df, options[1]["question"])
    small = df["Country"] == "Small"
    expected = value[small].groupby(df.loc[small, "Description"]).sum()
    assert plan.filters == [{"column": "Country", "op": "==", "value": "Small"}]
    assert report["kpis"][0]["value"] == pytest.approx(value[small].sum())
    assert report["kpis"][1]["value"] == pytest.approx(expected.max())
    assert recomputed(report, df, tmp_path) == 2


def test_a_grouping_the_file_does_not_have_is_asked_about(df):
    plan = make_plan("Show revenue by region", df)
    assert not plan.ok and "By which column" in plan.clarification["reason"]
    for option in plan.clarification["options"]:
        assert make_plan(option["question"], df).ok, option


@pytest.mark.parametrize("question", ["What factors affect revenue?", "What drives revenue?",
                                      "What is the biggest driver of revenue?"])
def test_the_inputs_of_revenue_are_never_its_factors(df, question):
    plan, report = investigate(df, question)
    assert plan.intent == "driver" and plan.target["columns"] == [COLUMN]
    named = " ".join(h["statement"] for h in report["hypotheses"])
    assert "UnitPrice" not in named and "Quantity" not in named and "Country" in named
    assert any("make up calculated revenue" in l for l in report["limitations"])
    assert unsupported(report, question) == []


def test_a_proposed_explanation_that_is_part_of_the_calculation_is_refused(df):
    items = [{"statement": "Revenue rises with unit price", "column": "UnitPrice", "test": "association",
              "expect": "positive"},
             {"statement": "Revenue differs between countries", "column": "Country", "test": "association"}]
    _, report = investigate(df, "What factors affect revenue?", proposals=items)
    by = {h["statement"]: h for h in report["hypotheses"]}
    refused = by.get("Revenue rises with unit price") or next(
        h for h in report["rejected_hypotheses"] if "unit price" in h["statement"])
    assert refused["status"] == "Failed validation" and "part of how" in " ".join(refused["reasons"])


def test_filtered_factors_recompute_from_the_file(df, value, tmp_path):
    _, report = investigate(df, "Why is revenue low in Big?")
    assert any(k["value"] == pytest.approx(value[df["Country"] == "Big"].mean()) for k in report["kpis"])
    assert recomputed(report, df, tmp_path) == 3


def test_a_recorded_revenue_column_is_totalled_too_and_nothing_is_calculated(df, value):
    recorded = df.drop(columns=["Quantity", "UnitPrice"]).assign(revenue=value.round(2))
    plan, report = investigate(recorded, "Which country generates the most revenue?")
    assert plan.calculated is None and report["headline"].startswith("Big accounts for")
    assert totals(report) == pytest.approx(recorded.groupby("Country")["revenue"].sum().to_dict())
    plan, report = investigate(recorded, "Which country has the highest average revenue?")
    assert plan.intent == "rank" and report["headline"].startswith("Tiny")


def test_a_follow_up_keeps_the_calculation_and_another_subject_drops_it(df, value):
    first, _ = investigate(df, "Which country generates the most revenue?")
    again = make_plan("and by channel?", df, parent=first.as_dict())
    assert again.ok and again.calculated == first.calculated and again.factor == "channel"
    other = make_plan("Which factors are associated with Quantity?", df, parent=first.as_dict())
    assert other.ok and other.calculated is None and other.target["columns"] == ["Quantity"]
    assert not any("no longer has" in a for a in other.assumptions)


def test_a_follow_up_about_change_over_time_inherits_the_formula(df):
    dated = df.assign(InvoiceDate=pd.date_range("2025-01-01", periods=len(df), freq="h").strftime("%Y-%m-%d %H:%M"))
    first = make_plan("Which country generates the most revenue?", dated)
    assert first.calculated
    later = make_plan("Why did it change over time?", dated, parent=first.as_dict())
    assert later.intent == "temporal_change" and later.calculated is None
    assert later.target["formula"] == 'sum("Quantity" * "UnitPrice")'


def test_a_file_with_no_quantity_or_price_still_says_revenue_is_not_recorded():
    df = pd.DataFrame({"region": list("ab") * 20, "visits": range(40)})
    plan = make_plan("Which region generates the most revenue?", df)
    assert not plan.ok and "revenue" in plan.unanswerable


# ------------------------------------------------------------ through the API --

@pytest.fixture
def shop(client, df) -> dict:
    return workspace(client, df.to_csv(index=False).encode(), "order_lines.csv")


@pytest.mark.parametrize("question", ["Which country generates the most revenue?", "What factors affect revenue?",
                                      "Which country has the highest average revenue?"])
def test_a_revenue_investigation_runs_and_is_verified(client, shop, value, question):
    out = submit(client, shop, question)
    inv = finished(client, shop, question)
    assert inv["status"] == "complete", inv["report"].get("headline")
    assert failed_checks(client, shop, inv["question_id"]) == []
    status = get(client, shop, f"/api/questions/{inv['question_id']}/status")
    assert status["status"] == "verified", status
    assert out["read_as"]["label"] == COLUMN


def test_a_follow_up_through_the_api_reuses_the_calculation(client, shop, df, value):
    first = finished(client, shop, "Which country generates the most revenue?")
    second = finished(client, shop, "and by channel?", parent_id=first["id"])
    assert totals(second["report"]) == pytest.approx(value.groupby(df["channel"]).sum().to_dict())
    assert failed_checks(client, shop, second["question_id"]) == []
