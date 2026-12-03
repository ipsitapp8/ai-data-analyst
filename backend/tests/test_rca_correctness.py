"""Root-cause correctness on synthetic data with known answers: the aggregation chosen for a column, the periods a
question names, composition effects, false findings on noise, memory, and which decompositions apply to which metric.
See docs/RCA_ENGINE_AUDIT.md for the defect each group covers (D1-D10)."""
from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace

from app import investigator as inv
from app import root_cause as rc
from app.profiling import profile_dataframe


@pytest.fixture
def ws(client):
    return workspace(client)


def orders(n=1200, start="2025-01-01", days=90, seed=7):
    g = np.random.default_rng(seed)
    day = pd.to_datetime(start) + pd.to_timedelta(np.sort(g.integers(0, days, n)), unit="D")
    return pd.DataFrame({"order_date": day, "region": g.choice(["North", "South", "West"], n),
                         "revenue": g.normal(100, 10, n).round(2), "units": g.integers(1, 9, n)})


def run(df, formula, question="", **extra):
    return inv.investigate(df, profile_dataframe(df), {"formula": formula, "time_column": "order_date", "question": question, **extra})


def halve_later(df, column, factor, mask=None):
    later = df.order_date >= "2025-02-15"
    out = df.copy()
    out[column] = out[column].astype(float)
    out.loc[later if mask is None else later & mask, column] *= factor
    return out


# ------------------------------------------------- D1: never silently sum what cannot be summed --

def people():
    df = orders()
    g = np.random.default_rng(1)
    return df.assign(age=g.integers(18, 70, len(df)), conversion_rate=g.uniform(0, 1, len(df)),
                     customer_id=g.integers(10000, 99999, len(df)))


@pytest.mark.parametrize("question,column", [
    ("Why did age change?", "age"), ("Why did conversion rate drop?", "conversion_rate"),
    ("Why did customer id change?", "customer_id"), ("Why did total age change?", "age")])
def test_a_column_that_cannot_be_summed_is_asked_about_not_summed(question, column):
    profile = profile_dataframe(people())
    assert inv.infer_spec(profile, question) is None
    problem = inv.metric_problem(profile, question)
    assert problem and column in problem


@pytest.mark.parametrize("question,formula", [
    ("Why did average age change?", 'avg("age")'), ("Why did the median age change?", 'median("age")'),
    ("Why did the average conversion rate drop?", 'avg("conversion_rate")'),
    ("Why did the number of distinct customer id values drop?", 'count_distinct("customer_id")'),
    ("Why did revenue drop?", 'sum("revenue")'), ("Why did total units drop?", 'sum("units")'),
    ("Why did average revenue drop?", 'avg("revenue")')])
def test_the_aggregation_follows_the_question_and_the_column(question, formula):
    spec = inv.infer_spec(profile_dataframe(people()), question)
    assert spec and spec["formula"] == formula


def test_the_ask_route_explains_what_it_needs_instead_of_summing(client, ws):
    csv = people().to_csv(index=False).encode()
    w = workspace(client, csv, "people.csv")
    r = client.post("/api/investigations/ask", headers=w["h"], json={"dataset_id": w["ds"], "question": "Why did age change?"})
    assert r.status_code == 422 and "average age" in r.json()["detail"]


def test_a_column_named_as_an_average_is_averaged():
    df = orders().assign(avg_price=np.random.default_rng(4).normal(20, 2, 1200))
    assert inv.infer_spec(profile_dataframe(df), "Why did avg price change?")["formula"] == 'avg("avg_price")'


def test_a_free_question_that_cannot_be_summed_ends_with_options_that_work():
    from app.agents import router

    profile = profile_dataframe(people())
    decision = router.decide("Why did age change last month?", profile, {"metrics": [], "ambiguous": []}, None,
                             model_available=False)
    assert decision["route"] == "clarify"
    options = decision["clarification"]["options"]
    assert [o["label"] for o in options] == ["average age", "median age"]
    for option, fn in zip(options, ("avg", "median")):
        spec = inv.infer_spec(profile, option["question"])
        assert spec["formula"] == f'{fn}("age")' and "last month" in option["question"]


# ------------------------------------------------------------- D2: the periods a question names --

def two_years():
    return orders(6000, "2024-01-01", 731)


@pytest.mark.parametrize("question,a,b", [
    ("Why was revenue in March 2025 lower than in January 2025?", ("2025-01-01", "2025-02-01"), ("2025-03-01", "2025-03-31")),
    ("Why did revenue change between January and February 2025?", ("2025-01-01", "2025-02-01"), ("2025-02-01", "2025-02-28")),
    ("Compare revenue in March 2025 with March 2024", ("2024-03-01", "2024-04-01"), ("2025-03-01", "2025-03-31")),
    ("Why did revenue in March 2025 drop compared to last year?", ("2024-03-01", "2024-04-01"), ("2025-03-01", "2025-03-31")),
    ("Why is revenue down in March year over year?", ("2024-03-01", "2024-04-01"), ("2025-03-01", "2025-03-31")),
    ("Why did revenue change between Q1 2025 and Q2 2025?", ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-06-30")),
    ("Why did revenue change in 2025 vs 2024?", ("2024-01-01", "2025-01-01"), ("2025-01-01", "2025-12-31")),
    ("Why did revenue change week over week?", ("2025-12-18", "2025-12-25"), ("2025-12-25", "2025-12-31")),
    ("Why did revenue change month on month?", ("2025-11-01", "2025-12-01"), ("2025-12-01", "2025-12-31")),
    ("Why did revenue fall in March compared to the previous month?", ("2025-02-01", "2025-03-01"), ("2025-03-01", "2025-03-31"))])
def test_the_periods_named_in_the_question_are_the_ones_compared(question, a, b):
    read = inv.question_periods(question, two_years(), "order_date")
    assert read and "error" not in read, read
    assert (read["period_a"][0][:10], read["period_a"][1][:10]) == a
    assert (read["period_b"][0][:10], read["period_b"][1][:10]) == b


def test_more_than_two_named_periods_is_asked_about_and_a_verb_is_not_a_month():
    df = two_years()
    assert "two periods" in inv.question_periods("Compare January, February and March 2025 revenue", df, "order_date")["error"]
    assert inv.question_periods("What may explain the revenue change?", df, "order_date") is None


# ------------------------------------------------------------- D3: composition (Simpson's paradox) --

def channels(mix_b, rates_b):
    rows = []
    for month, mix in (("2025-01", {"app": (900, .50), "web": (100, .10)}),
                       ("2025-02", {c: (mix_b[c], rates_b[c]) for c in mix_b})):
        for channel, (n, rate) in mix.items():
            rows += [(pd.Timestamp(f"{month}-01") + pd.Timedelta(days=i % 28), channel, 1, int((i * 7919 % n) < round(n * rate)))
                     for i in range(n)]
    return pd.DataFrame(rows, columns=["order_date", "channel", "visits", "conversions"])


CONVERSION = "sum(conversions)/sum(visits)"


def test_a_fall_caused_only_by_mix_is_reported_as_mix():
    df = channels({"app": 100, "web": 900}, {"app": .55, "web": .12})
    r = run(df, CONVERSION, "Why did conversion fall in February 2025?")
    found = r["composition"][0]
    assert found["dimension"] == "channel" and found["paradox"] is True
    assert found["mix_effect"] < 0 < found["rate_effect"]
    assert "mix" in r["summary"] and "every channel" in r["summary"].lower()
    diagnosis = r["root_cause"]["diagnosis"]
    assert diagnosis["code"] == "composition_shift" and "mix" in diagnosis["headline"]


def test_a_fall_inside_every_segment_is_not_called_a_mix_effect():
    df = channels({"app": 900, "web": 100}, {"app": .30, "web": .05})
    r = run(df, CONVERSION, "Why did conversion fall in February 2025?")
    assert r["composition"] == [] and r["root_cause"]["diagnosis"]["code"] != "composition_shift"


# ---------------------------------------------------------------- D4: noise must not look like a finding --

def noise(seed, n=3000):
    g = np.random.default_rng(seed)
    return pd.DataFrame({"order_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(g.integers(0, 90, n), unit="D"),
                         **{f"dim{i}": g.choice(list("ABCDEF"), n) for i in range(5)}, "revenue": g.lognormal(4, 0.5, n)})


def test_pure_noise_rarely_shows_strong_evidence():
    trials, strong, wrongly_strong = 60, 0, 0
    for t in range(trials):
        r = run(noise(5000 + t), "sum(revenue)")
        has = any(x.get("support") == "strong" for x in r["evidence_table"])
        strong += has
        overall = r["change_evidence"]["overall"]
        wrongly_strong += has and overall.get("status") == "ok" and not overall.get("significant")
    assert wrongly_strong == 0, "no strong location inside a change that is within ordinary variation"
    assert strong / trials <= 0.07, f"{strong} of {trials} noise datasets showed strong evidence"


def test_a_real_localised_drop_is_still_strong_evidence():
    r = run(halve_later(noise(1), "revenue", 0.3, noise(1).dim0 == "A"), "sum(revenue)")
    top = next(x for x in r["evidence_table"] if x["candidate"] == "dim0 = A")
    assert top["support"] == "strong"
    family = r["change_evidence"]["family"]
    assert family["screened"] == 30 and family["comparisons"] == 5


# ------------------------------------------------------------------------------- D5: bounded memory --

def test_the_bootstrap_does_not_grow_with_rows_times_replicates():
    df = halve_later(noise(2, 100_000), "revenue", 0.4, noise(2, 100_000).dim0 == "A")[["order_date", "dim0", "dim1", "revenue"]]
    profile = profile_dataframe(df)
    tracemalloc.start()
    r = inv.investigate(df, profile, {"formula": "sum(revenue)", "time_column": "order_date"})
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert r["root_cause"] and r["root_cause"]["factors"]
    assert peak < 120e6, f"peak extra memory {peak / 1e6:.0f} MB"


def test_batched_resampling_gives_the_same_replicates(monkeypatch):
    df = noise(3, 4000)
    df["__m"] = (df.dim0 == "A").astype(int).astype(str)
    from app import metric_engine as me
    f = me.parse_formula("sum(revenue)")
    fa = [{"column": "order_date", "op": "<", "value": "2025-02-15"}]
    fb = [{"column": "order_date", "op": ">=", "value": "2025-02-15"}]

    def replicates():
        boot = rc._Boot(df, f, [], fa, fb, 1.0, True)
        return boot.pct({p: df["__m"].loc[boot.idx[p]].to_numpy() for p in "ab"}, {"in": ["1"], "out": ["0"]})

    whole = replicates()
    monkeypatch.setattr(rc, "BOOT_BATCH_CELLS", 5_000)
    batched = replicates()
    for k in whole:
        assert np.allclose(whole[k], batched[k], rtol=1e-12)


# ---------------------------------------------------- D6, D7: decompositions fit the metric --

def test_price_and_volume_are_only_split_for_money():
    df = orders()
    df["support_minutes"] = np.random.default_rng(2).normal(30, 5, len(df))
    assert run(halve_later(df, "support_minutes", 1.4), 'sum("support_minutes")')["price_volume"] is None
    assert run(halve_later(orders(), "revenue", 0.7), "sum(revenue)")["price_volume"]["reconciles"]


@pytest.mark.parametrize("formula", [
    "sum(revenue)/sum(units)*100", "100*sum(revenue)/sum(units)",
    "(sum(revenue)-sum(cost))/sum(revenue)", "(sum(revenue)-sum(cost))/sum(revenue)*100"])
def test_percentage_ratios_and_margins_are_decomposed_exactly(formula):
    df = orders()
    df["cost"] = df.revenue * 0.6
    df = halve_later(df, "revenue", 0.7, df.region == "West")
    r = run(df, formula)
    assert r["decomposition_method"] == "rate_and_mix" and r["ranked_contributors"]
    for dim in r["dimensions"]:
        assert dim["reconciles"] and math.isclose(dim["explained"], r["totals"]["change"], rel_tol=1e-9, abs_tol=1e-12)
    assert r["ranked_contributors"][0]["segment"] == "West"


def test_a_metric_that_cannot_be_decomposed_says_so_without_claiming_a_comparison():
    r = run(halve_later(orders(), "revenue", 0.7), "median(revenue)")
    note = " ".join(r["unresolved"])
    assert r["decomposition_method"] == "not_decomposable" and "cannot be computed" in note
    assert "only segment-level values are compared" not in note


# ------------------------------------------------------- D8: approved definitions are used --

def test_the_ask_route_uses_an_approved_metric_by_its_business_name(client, ws):
    m = client.post("/api/semantic/metrics", headers=ws["h"], json={
        "name": "Net takings", "formula": "sum(revenue) - sum(cost)", "aliases": ["takings"]}).json()
    assert client.post(f"/api/semantic/metrics/{m['id']}/versions/1/approve", headers=ws["h"]).status_code == 200
    r = client.post("/api/investigations/ask", headers=ws["h"],
                    json={"dataset_id": ws["ds"], "question": "Why did takings fall last month?"})
    assert r.status_code == 201, r.text
    assert r.json()["read_as"]["formula"] == "sum(revenue) - sum(cost)" and r.json()["read_as"]["label"] == "Net takings"


def test_a_phrase_claimed_by_two_approved_metrics_is_asked_about(client, ws):
    for name, formula in (("Gross margin", "sum(revenue) - sum(cost)"), ("Unit margin", "sum(revenue) / sum(units)")):
        m = client.post("/api/semantic/metrics", headers=ws["h"],
                        json={"name": name, "formula": formula, "aliases": ["margin"]}).json()
        client.post(f"/api/semantic/metrics/{m['id']}/versions/1/approve", headers=ws["h"])
    r = client.post("/api/investigations/ask", headers=ws["h"],
                    json={"dataset_id": ws["ds"], "question": "Why did margin fall last month?"})
    assert r.status_code == 422 and "Gross margin" in r.json()["detail"] and "Unit margin" in r.json()["detail"]


# ------------------------------------------------------------------- D9: which date column --

def test_the_date_column_the_question_names_is_used_and_a_silent_choice_is_stated():
    df = orders()
    df.insert(0, "signup_date", pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(len(df)) % 900, unit="D"))
    profile = profile_dataframe(df)
    named = inv.infer_spec(profile, "Why did revenue fall by order date?")
    assert named["time_column"] == "order_date" and not any("date column" in n for n in named["scope_notes"])
    unnamed = inv.infer_spec(profile, "Why did revenue fall?")
    note = " ".join(unnamed["scope_notes"])
    assert unnamed["time_column"] == "signup_date" and "signup_date" in note and "order_date" in note


# ------------------------------------------------ D10: a model's formula is held to the same rule --

@pytest.mark.parametrize("formula", ["sum(age)", "avg(customer_id)"])
def test_a_model_proposed_formula_that_adds_up_a_level_or_identifier_is_not_used(formula):
    from test_hypothesis_engine import UNDERSTANDING, engine_for, script

    from app.profiling import load_and_profile_csv
    from platform_helpers import FIXTURES

    df, _ = load_and_profile_csv(str(FIXTURES / "sales.csv"))
    df = df.assign(age=30 + df.index % 20, customer_id=1000 + df.index)
    built = engine_for(df, profile_dataframe(df), script(submit_understanding=[{**UNDERSTANDING, "metric_formula": formula}]))
    engine = built[0] if isinstance(built, tuple) else built
    read = engine.understand()
    assert read["metric"]["formula"] == 'sum("revenue")'
    assert any("revenue" in a for a in read["assumptions"])
