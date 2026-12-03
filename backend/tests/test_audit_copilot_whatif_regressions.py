"""Regressions from the Copilot + What-If audit (2026-12).

Every expected number here is recomputed independently with pandas or by hand -- never with the Silt function under test.
The datasets are synthetic and seeded, in three domains (healthcare, sales, HR), and go through the real ingestion path
(app.analyst.data.load_table) so dates are parsed exactly as for an upload.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import scenario_nl, scenario_service, scenarios as SC
from app.analyst import compound, decomposer, deliverables as D, orchestrator as O, router
from app.analyst.data import load_table
from app.analyst.semantics import profile


# ----------------------------------------------------------------------------------------------------------- data --
def _healthcare(n=150, seed=7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "patient_id": [f"P{1000 + i}" for i in range(n)],
        "age": rng.integers(18, 90, n),
        "city": rng.choice(["Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune", "Hyderabad"], n),
        "department": rng.choice(["Cardiology", "Orthopedics", "Neurology", "General"], n),
        "visit_date": pd.date_range("2024-01-03", periods=n, freq="2D").strftime("%Y-%m-%d"),
        "length_of_stay_days": rng.integers(1, 15, n),
        "num_procedures": rng.integers(0, 6, n),
        "lab_tests": rng.integers(0, 10, n),
        "medication_cost_inr": rng.normal(6000, 1500, n).round(2),
        "room_charges_inr": rng.normal(9000, 3000, n).round(2),
        "total_bill_inr": rng.normal(28500, 6000, n).round(2),
        "satisfaction_score": rng.integers(1, 6, n),
        "readmitted": rng.choice(["Yes", "No"], n, p=[0.2, 0.8]),
    })


def _sales(n=240, seed=3):
    rng = np.random.default_rng(seed)
    units = rng.integers(1, 40, n)
    price = rng.choice([25.0, 40.0, 60.0, 120.0], n)
    rev = (units * price).astype(float)
    return pd.DataFrame({
        "order_id": [f"O{5000 + i}" for i in range(n)],
        "order_date": pd.date_range("2024-01-01", periods=n, freq="1D").strftime("%Y-%m-%d"),
        "region": rng.choice(["North", "South", "East", "West"], n),
        "product": rng.choice(["Widget", "Gadget", "Gizmo"], n),
        "units": units, "unit_price": price, "revenue": rev,
        "cost": (rev * rng.uniform(0.5, 0.8, n)).round(2),
        "marketing_spend": rng.uniform(50, 500, n).round(2),
    })


def _load(frame: pd.DataFrame, tmp_path, name: str) -> pd.DataFrame:
    p = tmp_path / f"{name}.csv"
    frame.to_csv(p, index=False)
    return load_table(str(p))


@pytest.fixture()
def health(tmp_path):
    return _load(_healthcare(), tmp_path, "hospital")


@pytest.fixture()
def sales(tmp_path):
    return _load(_sales(), tmp_path, "sales")


def _ask(q, df, mem):
    return O.ask(q, df, mem, use_model=False)


def _items(out):
    return {d["label"]: d for d in out.get("deliverables") or []}


# ===================================================== Copilot: count + measure, filter kept and removed (the report) --
def test_count_and_average_with_a_filter_are_both_answered(health):
    b = health[health["city"] == "Bengaluru"]
    out = _ask("How many patients are from Bengaluru, and what is their average bill?", health, {})
    ds = out["deliverables"]
    assert out["plan_source"] == "compound" and len(ds) == 2 and not out.get("incomplete")
    count = next(d for d in ds if d["stat"] == "count")
    avg = next(d for d in ds if d["stat"] == "avg")
    assert count["entities"] == {"city": "Bengaluru"} and avg["entities"] == {"city": "Bengaluru"}
    assert list(count["result_values"].values()) == [len(b)]
    assert avg["measures"] == ["total_bill_inr"]                     # "bill" grounded to the ONE bill column
    assert avg["result_values"]["total_bill_inr"] == pytest.approx(b["total_bill_inr"].mean())
    assert all(d["status"] == "done" for d in ds)


@pytest.mark.parametrize("followup", ["for all patients", "overall", "the filter was removed (all records); everything else kept",
                                      "now remove the filter", "without any filter"])
def test_removing_the_filter_keeps_the_count_and_the_measure(health, followup):
    mem = {}
    _ask("How many patients are from Bengaluru, and what is their average bill?", health, mem)
    out = _ask(followup, health, mem)
    ds = out["deliverables"]
    assert out["plan_source"] == "compound" and len(ds) == 2, out["answer"][:400]
    count = next(d for d in ds if d["stat"] == "count")
    avg = next(d for d in ds if d["stat"] == "avg")
    assert count["entities"] == {} and avg["entities"] == {}
    assert list(count["result_values"].values()) == [len(health)]
    # one measure, as asked: never every numeric column, never a value-frequency table of the id
    assert avg["measures"] == ["total_bill_inr"] and list(avg["result_values"]) == ["total_bill_inr"]
    assert avg["result_values"]["total_bill_inr"] == pytest.approx(health["total_bill_inr"].mean())
    assert not any(c.get("tool") == "value_counts" for c in out["calls"])
    assert not out.get("incomplete") and "All 2 requested items are answered" in out["answer"]


def test_a_chain_of_follow_ups_changes_only_the_filter(health):
    mem = {}
    _ask("How many patients are from Bengaluru, and what is their average bill?", health, mem)
    m = health[health["city"] == "Mumbai"]
    out = _ask("same for Mumbai", health, mem)
    vals = {d["stat"]: d["result_values"] for d in out["deliverables"]}
    assert list(vals["count"].values()) == [len(m)]
    assert vals["avg"]["total_bill_inr"] == pytest.approx(m["total_bill_inr"].mean())
    out = _ask("now remove the filter", health, mem)
    vals = {d["stat"]: d["result_values"] for d in out["deliverables"]}
    assert list(vals["count"].values()) == [len(health)]
    assert vals["avg"]["total_bill_inr"] == pytest.approx(health["total_bill_inr"].mean())


def test_a_count_with_a_yes_no_condition_is_not_turned_into_a_count_of_every_record(health):
    # the deliverable cannot carry "readmitted = Yes": the count is left to the path that applies it
    assert D._count_deliverable("How many patients were readmitted", health) is None
    out = _ask("How many patients were readmitted?", health, {})
    assert f"{int((health['readmitted'] == 'Yes').sum())}" in out["answer"]


def test_model_decomposed_count_runs_in_the_compound_engine(health):
    ds, errs = decomposer.ground([{"do": "stat", "stat": "count", "text": "how many patients are from Bengaluru",
                                   "where": {"city": "Bengaluru"}}], health, "how many patients are from Bengaluru")
    assert not errs and ds[0].stat == "count"
    ctx = compound.execute(ds, health)
    assert ds[0].status == "done", ds[0].detail
    assert list(ctx["results"][ds[0].id]["values"].values()) == [int((health["city"] == "Bengaluru").sum())]


def test_count_of_a_numeric_column_does_not_crash():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
    d = D.Deliverable(id=1, kind="stat", clause="count of x", order=0, stat="count", measures=["x"])
    compound.execute([d], df)
    assert d.status == "done", d.detail


# ================================================================================= Copilot: measure grounding --
def test_a_word_naming_one_measure_grounds_it_and_a_shared_word_grounds_none():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"labour_cost": rng.normal(500, 80, 40).round(2), "fuel_cost": rng.normal(90, 20, 40).round(2),
                       "total_bill_inr": rng.normal(2800, 600, 40).round(2)})
    prof = profile(df)
    assert D.measures_in("average bill", df, prof) == ["total_bill_inr"]
    assert D.measures_in("average cost", df, prof) == []            # two cost columns: asked, never both, never one


# ============================================================================ Copilot: time-based aggregation --
@pytest.mark.parametrize("q", ["Show the monthly patient visit trend.", "Show monthly visits as a chart",
                               "How many patients visited each month?"])
def test_records_are_counted_per_month_not_listed_by_id(health, q):
    out = _ask(q, health, {})
    call = next(c for c in out["calls"] if c.get("tool") == "trend")
    assert call["args"]["agg"] == "count" and call["args"]["date"] == "visit_date"
    pts = call["result"]["points"]
    month = pd.to_datetime(health["visit_date"]).dt.to_period("M")
    expected = month.value_counts().reindex(pd.period_range(month.min(), month.max(), freq="M"), fill_value=0).sort_index()
    assert [p["period"] for p in pts] == [str(k) for k in expected.index]          # chronological, no month missing
    assert [p["value"] for p in pts] == [int(v) for v in expected.values]
    assert not any(c.get("tool") in ("value_counts", "calculator") for c in out["calls"])


def test_count_trend_zero_fills_an_empty_month_and_reports_undated_records(tmp_path):
    df = pd.DataFrame({"visit_date": ["2024-01-05", "2024-01-20", "2024-03-02", None, "2024-04-11"],
                       "ward": ["a", "b", "a", "b", "a"], "bill": [1.0, 2.0, 3.0, 4.0, 5.0]})
    df["visit_date"] = pd.to_datetime(df["visit_date"])
    plan = router.record_count_trend("monthly visits", df)
    r = router.run(plan, df, {})
    assert [(p["period"], p["value"]) for p in r["points"]] == [("2024-01", 2), ("2024-02", 0), ("2024-03", 1), ("2024-04", 1)]
    assert r["undated"] == 1 and r["records"] == 4


def test_a_measure_trend_is_still_a_measure_trend(health):
    out = _ask("Plot the monthly average bill", health, {})
    call = next(c for c in out["calls"] if c.get("tool") == "trend")
    assert call["args"]["value"] == "total_bill_inr" and call["args"]["agg"] == "avg"


def test_a_trend_scoped_to_a_city_counts_only_its_records(health):
    out = _ask("Show the monthly visit trend for Bengaluru", health, {})
    call = next(c for c in out["calls"] if c.get("tool") == "trend")
    assert sum(p["value"] for p in call["result"]["points"]) == int((health["city"] == "Bengaluru").sum())


# ===================================================================== Copilot: compound deliverable accounting --
def test_every_part_of_a_five_part_request_is_accounted_for_once(sales):
    out = _ask("Give me a summary, calculate average revenue, compare regions, identify the highest-performing region "
               "and forecast next month's revenue.", sales, {})
    kinds = [d["kind"] for d in out["deliverables"]]
    assert kinds == ["summary", "stat", "compare", "clarify", "forecast"], kinds
    by = {d["kind"]: d for d in out["deliverables"]}
    assert by["stat"]["result_values"]["revenue"] == pytest.approx(sales["revenue"].mean())
    means = sales.groupby("region")["revenue"].mean()
    for g, v in means.items():
        assert by["compare"]["result_values"][g] == pytest.approx(v)
    # "highest-performing" names no measure: asked, never ranked on a borrowed one, and the answer is not "complete"
    assert by["clarify"]["status"] == "needs_input" and "Which one should I use" in by["clarify"]["detail"]
    assert out["incomplete"] and "requested items are answered" not in out["answer"]   # never claimed complete
    assert "calculate" not in (by["stat"].get("detail") or "")       # a task verb is not a missing column


def test_compare_named_groups_is_one_comparison(sales):
    out = _ask("Compare average revenue between East and West, and what is the total cost?", sales, {})
    kinds = [d["kind"] for d in out["deliverables"]]
    assert kinds == ["compare", "stat"]
    cmp_ = out["deliverables"][0]
    assert cmp_["groups"] == ["East", "West"]
    m = sales.groupby("region")["revenue"].mean()
    assert cmp_["result_values"]["East"] == pytest.approx(m["East"]) and cmp_["result_values"]["West"] == pytest.approx(m["West"])
    assert out["deliverables"][1]["result_values"]["cost"] == pytest.approx(sales["cost"].sum())


def test_follow_up_keeps_open_questions_and_a_comparison_across_the_changed_column(sales):
    mem = {}
    _ask("Give me a summary, calculate average revenue, compare regions, identify the highest-performing region "
         "and forecast next month's revenue.", sales, mem)
    out = _ask("same for East", sales, mem)
    by = {d["kind"]: d for d in out["deliverables"]}
    assert set(by) == {"summary", "stat", "compare", "clarify", "forecast"}
    assert by["stat"]["entities"] == {"region": "East"}
    assert by["stat"]["result_values"]["revenue"] == pytest.approx(sales.loc[sales.region == "East", "revenue"].mean())
    assert by["compare"]["entities"] == {} and by["compare"]["status"] == "done"   # still across every region
    assert by["clarify"]["status"] == "needs_input"


# ============================================================================== What-If: the sentence reader --
UE = {"price": 50.0, "volume": 1000.0, "unit_cost": 30.0, "fixed_cost": 5000.0}
FN = {"visitors": 10000.0, "conversion_rate": 0.03, "average_order_value": 80.0, "cost_per_visitor": 0.5}


def _scn(model, base, q):
    r = scenario_service.ask(model, base, {}, q, None)
    return r, ((r.get("intent") or {}).get("scenarios") or {}).get("your scenario")


def test_each_clause_keeps_its_own_amount():
    r, adj = _scn("unit_economics", UE, "What if price increases by 10 and unit cost increases by 5%?")
    assert adj == {"price": {"type": "abs", "value": 10.0}, "unit_cost": {"type": "pct", "value": 5.0}}
    out = r["result"]["scenarios"]["your scenario"]["outputs"]
    price, cost = 50 + 10, 30 * 1.05                                 # by hand
    assert out["revenue"] == pytest.approx(price * 1000)
    assert out["profit"] == pytest.approx(price * 1000 - cost * 1000 - 5000)
    assert out["margin_pct"] == pytest.approx((price * 1000 - cost * 1000 - 5000) / (price * 1000) * 100)


def test_a_shared_amount_still_applies_to_both_inputs():
    _, adj = _scn("unit_economics", UE, "increase price and volume by 10%")
    assert adj == {"price": {"type": "pct", "value": 10.0}, "volume": {"type": "pct", "value": 10.0}}


@pytest.mark.parametrize("q,expected", [
    ("what if conversion rises to 5%", 0.05),
    ("what if conversion goes from 3% to 4.5%", 0.045),
    ("what if conversion falls to 0.5%", 0.005),
])
def test_to_a_value_is_a_set_whatever_the_verb(q, expected):
    r, adj = _scn("funnel", FN, q)
    assert adj == {"conversion_rate": {"type": "set", "value": pytest.approx(expected)}}
    assert r["result"]["scenarios"]["your scenario"]["outputs"]["orders"] == pytest.approx(10000 * expected)


def test_percent_points_and_relative_percent_are_different_operations():
    r_pp, adj_pp = _scn("funnel", FN, "What if conversion improves by 5 percentage points?")
    r_pc, adj_pc = _scn("funnel", FN, "What if conversion improves by 5%?")
    assert r_pp["result"]["scenarios"]["your scenario"]["inputs"]["conversion_rate"] == pytest.approx(0.08)
    assert r_pc["result"]["scenarios"]["your scenario"]["inputs"]["conversion_rate"] == pytest.approx(0.0315)
    assert any("relative" in line for line in r_pc["interpretation"])


def test_absolute_change_and_increase_to_are_different_operations():
    r_by, _ = _scn("unit_economics", UE, "what if we sell 500 more units")
    r_to, _ = _scn("unit_economics", UE, "what if volume increases to 1500")
    r_10, _ = _scn("unit_economics", UE, "what if volume increases by 10%")
    assert r_by["result"]["scenarios"]["your scenario"]["inputs"]["volume"] == pytest.approx(1500)
    assert r_to["result"]["scenarios"]["your scenario"]["inputs"]["volume"] == pytest.approx(1500)
    assert r_10["result"]["scenarios"]["your scenario"]["inputs"]["volume"] == pytest.approx(1100)


@pytest.mark.parametrize("q", ["increase price by 10% and decrease price by 5%", "what if price increases by -10%"])
def test_contradictory_changes_are_asked_about(q):
    r, adj = _scn("unit_economics", UE, q)
    assert r["status"] == "clarify" and adj is None and not r.get("result")


def test_an_absolute_change_on_a_rate_is_asked_about_not_rejected_with_an_error():
    r, _ = _scn("funnel", FN, "What if conversion improves by 2?")
    assert r["status"] == "clarify" and "percentage points" in r["clarification"]["question"]


def test_a_duplicate_change_is_applied_once():
    r, adj = _scn("unit_economics", UE, "increase price by 10% and increase price by 10%")
    assert adj == {"price": {"type": "pct", "value": 10.0}}
    assert r["result"]["scenarios"]["your scenario"]["inputs"]["price"] == pytest.approx(55.0)   # not 60.5


def test_doubling_is_read():
    r, adj = _scn("funnel", FN, "what if visitors double")
    assert adj == {"visitors": {"type": "pct", "value": 100.0}}


def test_code_like_numbers_are_still_refused():
    spec = SC._model("unit_economics")
    assert scenario_nl.parse("price = 10**9", spec)["status"] in ("unsupported", "clarify")


# =========================================================================== What-If in the Copilot, on data --
def test_two_changes_on_data_are_both_applied_and_profit_is_recomputed(sales):
    out = _ask("What if revenue increases by 10% while cost increases by 5%?", sales, {})
    call = next(c for c in out["calls"] if c.get("tool") == "multi_column_change")
    r = call["result"]
    R, C = sales["revenue"].sum(), sales["cost"].sum()
    got = {c["column"]: c for c in r["changes"]}
    assert got["revenue"]["hypothetical"] == pytest.approx(R * 1.10)
    assert got["cost"]["hypothetical"] == pytest.approx(C * 1.05)
    assert r["derived"]["profit"]["observed"] == pytest.approx(R - C)
    assert r["derived"]["profit"]["hypothetical"] == pytest.approx(R * 1.10 - C * 1.05)
    assert r["derived"]["margin_pct"]["hypothetical"] == pytest.approx((R * 1.10 - C * 1.05) / (R * 1.10) * 100)
    for g in r["by_group"]:
        sub = sales[sales["region"] == g["group"]]
        assert g["cost"]["hypothetical"] == pytest.approx(sub["cost"].sum() * 1.05)
    assert "Hypothetical" in out["answer"]
    # the original data is untouched
    assert sales["revenue"].sum() == pytest.approx(R)


@pytest.mark.parametrize("q", ["What if revenue increases by 10% and revenue decreases by 5%?",
                               "What if revenue increases by 10% and cost increases by 500?"])
def test_a_change_that_cannot_be_read_exactly_is_asked_about_not_dropped(sales, q):
    out = _ask(q, sales, {})
    assert (out.get("plan") or {}).get("type") == "clarify" and not any(c.get("status") == "ok" for c in out["calls"])


def test_a_budget_cut_is_not_described_as_needing_negative_extra_revenue(sales):
    out = _ask("What if marketing spend is reduced by 20%?", sales, {})
    assert "at least -" not in out["answer"] and "less" in out["answer"]


# ============================================== end-to-end validation round (live app, 2026-12-03): defects found --
def _funnel_data(n=200, seed=11):
    rng = np.random.default_rng(seed)
    visitors = rng.integers(200, 2000, n)
    conv = rng.uniform(0.01, 0.06, n).round(4)
    orders = (visitors * conv).round().astype(int)
    rev = (orders * rng.uniform(40, 90, n)).round(2)
    return pd.DataFrame({"order_date": pd.date_range("2025-01-02", periods=n, freq="1D").strftime("%Y-%m-%d"),
                         "region": rng.choice(["North", "South", "East", "West"], n),
                         "visitors": visitors, "orders": orders, "conversion_rate": conv, "revenue": rev,
                         "cost": (rev * rng.uniform(0.45, 0.8, n)).round(2)})


@pytest.fixture()
def funnel(tmp_path):
    return _load(_funnel_data(), tmp_path, "funnel")


def test_a_rate_column_never_fills_a_summed_role(funnel):
    from app.analyst.data import business_roles
    roles = business_roles(funnel)["roles"]
    assert roles["conversions"] == "orders" and roles["leads"] == "visitors"
    assert "conversion_rate" not in roles.values()


def test_copilot_conversion_set_to_a_value_starts_from_the_true_conversion_rate(funnel):
    # was: the per-row rates were summed as orders (6.9 "orders") and profit rose 194,596 -> 810,950,452
    out = O.ask("What if conversion rate increases to 5%?", funnel, {}, use_model=False)
    v, o, r, c = (float(funnel[k].sum()) for k in ("visitors", "orders", "revenue", "cost"))
    profit_after = v * 0.05 * (r / o) - c
    assert f"{r - c:,.0f}" in out["answer"] and f"{profit_after:,.0f}" in out["answer"]
    assert f"{o:,.0f}" in out["answer"]                               # the baseline orders are the orders column


@pytest.mark.parametrize("q,pct", [("What if revenue doubles?", 100.0), ("What if cost halves?", -50.0),
                                   ("What if revenue triples?", 200.0)])
def test_copilot_reads_a_multiple_as_a_percentage_change(funnel, q, pct):
    p = router.route(q, funnel, {})
    assert p["tool"] == "column_change" and p["args"]["change_pct"] == pct
    out = O.ask(q, funnel, {}, use_model=False)
    col = p["args"]["column"]
    assert f"{funnel[col].sum() * (1 + pct / 100):,.2f}" in out["answer"]


def test_one_amount_on_two_columns_changes_both_never_only_the_first(funnel):
    p = router.route("What if revenue and cost increase by 10%?", funnel, {})
    assert p["tool"] == "multi_column_change"
    assert p["args"]["changes"] == [{"column": "revenue", "change_pct": 10.0}, {"column": "cost", "change_pct": 10.0}]
    p = router.route("What if cost increases by 10%, what happens to revenue?", funnel, {})
    assert p["type"] == "clarify"                                     # which one changes is unclear: asked, not guessed


def test_a_second_clause_without_a_column_contradicting_the_first_is_asked_about(funnel):
    p = router.route("What if revenue increases by 10% and decreases by 5%?", funnel, {})
    assert p["type"] == "clarify" and "changed twice" in p["question"]
    r, adj = _scn("unit_economics", UE, "What if price increases by 10% and decreases by 5%?")
    assert r["status"] == "clarify" and adj is None and "changed twice" in r["clarification"]["question"]
    r, adj = _scn("unit_economics", UE, "What if price increases by 10% and shipping decreases by 5%?")
    assert r["status"] == "clarify" and "changed twice" not in r["clarification"]["question"]


def test_a_count_task_ignores_a_column_the_model_attached_but_the_words_do_not_name(funnel):
    funnel = funnel.copy()
    funnel.loc[funnel.index[:10], "visitors"] = np.nan               # the attached column has gaps: counting it is wrong
    msg = "How many records are from the North region?"
    ds, errs = decomposer.ground([{"do": "stat", "stat": "count", "col": "visitors", "text": msg,
                                   "where": {"region": "North"}}], funnel, msg)
    assert not errs and ds[0].measures == [] and ds[0].stat == "count"
    ctx = compound.execute(ds, funnel)
    assert list(ctx["results"][ds[0].id]["values"].values()) == [int((funnel["region"] == "North").sum())]


def test_a_monthly_record_count_is_not_reported_as_unanswered(funnel):
    out = O.ask("How many records were there each month?", funnel, {}, use_model=False)
    assert next(c for c in out["calls"] if c.get("tool") == "trend")["args"]["agg"] == "count"
    assert not out.get("incomplete") and "Not answered here" not in out["answer"]
    assert f"{len(funnel):,} records with a date" in out["answer"]


# ================================================== final engineering pass (2026-12-03): defects found and fixed --
@pytest.mark.parametrize("q,pct", [("What if volume grows 2x?", 100.0), ("what if volume grows to 3 times", 200.0),
                                   ("what if volume is 1.5-fold", 50.0)])
def test_a_written_multiple_is_a_multiplier(q, pct):
    r, adj = _scn("unit_economics", UE, q)
    assert r["status"] == "ok"
    assert r["result"]["scenarios"]["your scenario"]["inputs"]["volume"] == pytest.approx(UE["volume"] * (1 + pct / 100))


@pytest.mark.parametrize("q", ["Increase price by 10% twice", "price rises 10% and rises 10% again",
                               "price up 10% 3 times"])
def test_a_repeated_percentage_asks_compounded_or_added(q):
    r, adj = _scn("unit_economics", UE, q)
    assert r["status"] == "clarify" and adj is None
    n = 3 if "3 times" in q else 2
    assert f"{((1.1 ** n) - 1) * 100:+.4g}%" in r["clarification"]["question"] and f"{10 * n:+g}%" in r["clarification"]["question"]


def test_repeated_points_add_up_without_a_question():
    r, _ = _scn("funnel", {"visitors": 10000.0, "conversion_rate": 0.03, "average_order_value": 60.0,
                           "cost_per_visitor": 0.5}, "increase conversion by 2 percentage points twice")
    assert r["status"] == "ok"
    assert r["result"]["scenarios"]["your scenario"]["inputs"]["conversion_rate"] == pytest.approx(0.07)


def test_a_negative_multiple_is_asked_about():
    r, adj = _scn("unit_economics", UE, "cut volume by 2x")
    assert r["status"] == "clarify" and adj is None


def test_the_verb_carries_over_to_a_clause_with_only_an_amount():
    r, _ = _scn("unit_economics", UE, "increase price by 10% and volume by 500")
    sc = r["result"]["scenarios"]["your scenario"]["inputs"]
    assert sc["price"] == pytest.approx(55) and sc["volume"] == pytest.approx(1500)


def test_copilot_absolute_change_needs_its_scope_and_is_exact(funnel):
    q = O.ask("What if we reduce costs by 500?", funnel, {}, use_model=False)
    assert (q.get("plan") or {}).get("type") == "clarify" and "on each record" in q["answer"]
    c = funnel["cost"]
    tot = O.ask("What if cost falls by 500 in total?", funnel, {}, use_model=False)
    each = O.ask("What if cost falls by 5 on each record?", funnel, {}, use_model=False)
    assert f"{c.sum() - 500:,.2f}" in tot["answer"] and f"{(c - 5).sum():,.2f}" in each["answer"]
    north = funnel[funnel.region == "North"].cost
    assert f"{(north - 5).sum():,.2f}" in each["answer"]                  # per group: 5 off each of its records
    assert tot["verify_status"] == "verified" and each["verify_status"] == "verified"


def test_copilot_amount_without_a_verb_is_asked_not_given_the_other_change(funnel):
    p = router.route("What if revenue increases by 10% and cost by 500?", funnel, {})
    assert p["type"] == "clarify"                                     # was: +10% silently applied to cost as well


@pytest.mark.parametrize("q", ["Increase revenue by 10% twice", "What if revenue rises 10% and rises 10% again?"])
def test_copilot_repeated_change_is_asked(funnel, q):
    out = O.ask(q, funnel, {}, use_model=False)
    assert (out.get("plan") or {}).get("type") == "clarify" and "+21%" in out["answer"] and "+20%" in out["answer"]


def test_copilot_set_total_to_a_value(funnel):
    out = O.ask("What if total revenue increases to 600000?", funnel, {}, use_model=False)
    assert "600,000" in out["answer"] and f"{600000 - funnel.revenue.sum():,.2f}" in out["answer"]


def test_scenario_verification_status_is_one_and_honest(funnel):
    # data-column scenarios are recomputed independently; the What-If service's own check is carried, never upgraded
    multi = O.ask("What if revenue increases by 10% while cost increases by 5%?", funnel, {}, use_model=False)
    assert multi["verify_status"] == "verified" and "not independently verified" not in multi["answer"]
    svc = O.ask("What if conversion rate increases to 5%?", funnel, {}, use_model=False)
    assert svc["verify_status"] == "verified" and "What-If service" in svc["answer"]
    from app.analyst import verify
    call = {"tool": "multi_column_change", "args": {"changes": [{"column": "revenue", "change_pct": 10.0}]},
            "result": {"changes": [{"column": "revenue", "observed": float(funnel.revenue.sum()),
                                    "hypothetical": float(funnel.revenue.sum()) * 1.2}]}}        # a wrong figure
    st, _ = verify._check_scenario(call, funnel, None)
    assert st == "failed"
    st, _ = verify._check_scenario({"tool": "scenario_service", "result": {"verification": {"status": "unverified"}}},
                                   funnel, None)
    assert st == "not independently verified"


@pytest.mark.parametrize("q", ["now only Mumbai", "for Mumbai instead", "just for Mumbai"])
def test_replacing_the_filter_keeps_every_item(health, q):
    mem = {}
    _ask("How many patients are from Bengaluru, and what is their average bill?", health, mem)
    out = _ask(q, health, mem)
    m = health[health.city == "Mumbai"]
    assert [d["status"] for d in out["deliverables"]] == ["done", "done"]
    assert f"{m.patient_id.nunique()}" in out["answer"] and f"{m.total_bill_inr.mean():,.2f}" in out["answer"]
    nxt = _ask("the filter was removed (all records); everything else kept", health, mem)
    assert [d["status"] for d in nxt["deliverables"]] == ["done", "done"]
    assert f"{health.total_bill_inr.mean():,.2f}" in nxt["answer"] and "Follow-up to *How many patients" in nxt["answer"]


def test_a_list_of_statistics_shares_its_filter_and_a_column_named_total_is_not_a_sum(health):
    ds = D.extract("What is the average, median and maximum total bill for Delhi?", health)
    assert [(d.stat, d.measures, d.entities) for d in ds] == [(s, ["total_bill_inr"], {"city": "Delhi"})
                                                             for s in ("avg", "median", "max")]
    ds = D.extract("Give me the total bill for Delhi", health)
    assert [(d.stat, d.entities) for d in ds] == [("sum", {"city": "Delhi"})]         # "total" alone is still a total


def test_a_new_pair_to_compare_replaces_the_old_pair(health):
    mem = {}
    _ask("Compare average total bill between Delhi and Chennai", health, mem)
    out = _ask("now compare Mumbai and Pune", health, mem)
    assert "Mumbai or Pune —" in out["answer"] and "Delhi" not in out["answer"].split("\n")[0]
    out = _ask("also compare Bengaluru and Hyderabad", health, mem)
    assert "Bengaluru" in out["answer"] and "Mumbai" in out["answer"]


def test_a_comparison_with_no_measure_is_asked_and_the_reply_completes_it(health):
    mem = {}
    q = _ask("Compare patients across cities", health, mem)
    assert q["plan"]["type"] == "clarify" and "`total_bill_inr`" in q["answer"]      # every measure is offered
    out = _ask("use total bill", health, mem)
    call = next(c for c in out["calls"] if c.get("status") == "ok")
    assert call["tool"] == "compare_groups" and call["args"] == {"outcome": "total_bill_inr", "group": "city"}


@pytest.mark.parametrize("q", ["Average total bill by department between March and June 2024",
                               "Average total bill by department from March to June 2024"])
def test_a_month_span_covers_every_month_of_it(health, q):
    out = _ask(q, health, {})
    d = pd.to_datetime(health.visit_date)
    n = int(((d >= "2024-03-01") & (d < "2024-07-01")).sum())
    assert f"{n} of {len(health)} records" in out["answer"]            # was: March of any year only
    want = health[(d >= "2024-03-01") & (d < "2024-07-01")].groupby("department").total_bill_inr.mean()
    for v in want.values:
        assert f"{v:,.2f}" in out["answer"]


def test_a_ranking_with_no_measure_is_not_turned_into_a_comparison_question(health):
    out = _ask("Which city has the highest?", health, {})
    assert "Compare what across" not in out["answer"]
