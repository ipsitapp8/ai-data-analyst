"""The investigation engine (app/inquiry): questions about any dataset, with or without dates.

Expected figures are computed here with numpy, scipy or by hand from datasets whose structure is planted in
tests/inquiry_data.py -- never taken from the engine's own functions."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

import inquiry_data as data
from app import runtime, verification
from app.evals.scripted import ScriptedProvider
from app.inquiry import catalog as cat
from app.inquiry import engine, reference
from app.inquiry.planner import Plan, is_temporal, make_plan


@pytest.fixture(scope="module")
def edu() -> pd.DataFrame:
    return data.education()


def investigate(df: pd.DataFrame, question: str, **kw) -> tuple[Plan, dict]:
    plan, report = engine.plan_and_run(df, question, **kw)
    assert report is not None, (question, plan.intent, plan.clarification, plan.unanswerable)
    return plan, report


def analyses(report: dict, kind: str) -> list[dict]:
    return [a["result"] for a in report["analyses"] if a["type"] == kind]


def stat(report: dict, role: str = "primary") -> dict:
    return next(s for s in report["statistics"] if s["role"] == role)


def unsupported(report: dict, question: str) -> list[tuple[str, list[str]]]:
    """Sentences of a report that state a number no calculation produced."""
    pool = verification.extract_numbers(engine.evidence_result(report)) + [k["value"] for k in report["kpis"]]
    bad = []
    for text in [report["headline"]] + [f"{f['title']}: {f['detail']}" for f in report["findings"]]:
        missing = [t for t in verification.narrative_numbers(text, question) if not verification.number_matches(t, pool)[0]]
        if missing:
            bad.append((text, missing))
    return bad


# ---------------------------------------------------------------- catalogue --

def test_a_dataset_without_dates_is_fully_described(edu):
    c = cat.understand(edu)
    assert c.dates == [] and c.rows == 500
    assert set(c.measures) == {"math score", "reading score", "writing score"}
    assert set(c.dimensions) == {"gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"}
    assert all(c.col(m).additive is False for m in c.measures), "scores are averaged, never summed"
    possible = {x["id"]: x for x in c.capabilities}
    assert all(possible[k]["available"] for k in ("quality", "relationship", "distribution"))
    assert not possible["time_change"]["available"] and "date" in possible["time_change"]["reason"].lower()
    assert not possible["causal"]["available"]
    assert c.examples and not any("last month" in e.lower() for e in c.examples)
    json.dumps(c.as_dict(), allow_nan=False)


def test_amounts_are_summed_and_text_dates_are_recognised():
    c = cat.understand(data.sales())
    assert c.dates == ["order_date"]
    assert c.col("revenue").additive and c.col("units").additive
    assert not c.col("discount").additive
    assert "order_id" in c.identifiers and "customer_id" in c.identifiers


def test_unreadable_dates_are_not_treated_as_a_time_column():
    df = pd.DataFrame({"order_date": ["soon", "later", "n/a", "tomorrow-ish"] * 10, "amount": range(40)})
    assert cat.understand(df).dates == []


def test_several_date_columns_are_all_listed():
    df = data.sales()
    df["ship_date"] = pd.to_datetime(df["order_date"]) + pd.Timedelta(days=3)
    df["ship_date"] = df["ship_date"].dt.strftime("%Y-%m-%d")
    assert cat.understand(df).dates == ["order_date", "ship_date"]


# ------------------------------------------------------------------ planner --

@pytest.mark.parametrize("question, intent, factor", [
    ("Why are students performing poorly in mathematics?", "driver", None),
    ("Which group has the highest average math score?", "rank", None),
    ("Which group has the lowest performance?", "rank", None),
    ("Is test preparation associated with math score?", "compare", "test preparation course"),
    ("How do reading and writing scores compare?", "paired", None),
    ("Which categorical variables are associated with math score?", "driver", None),
    ("Are there unusual score distributions?", "distribution", None),
    ("Does the difference in math score between test preparation groups remain after controlling for lunch?",
     "controlled", "test preparation course"),
    ("Which variables have the strongest relationship with math score?", "driver", None),
    ("Why do groups perform differently?", "driver", None),
    ("How does parental level of education relate to math score?", "compare", "parental level of education"),
    ("Check the data quality", "quality", None),
])
def test_education_questions_are_read_without_a_date(edu, question, intent, factor):
    plan = make_plan(question, edu)
    assert plan.ok, (plan.clarification, plan.unanswerable)
    assert plan.intent == intent
    assert plan.factor == factor
    assert plan.time_column is None


def test_mathematics_means_the_math_column(edu):
    plan = make_plan("Why are students performing poorly in mathematics?", edu)
    assert plan.target["columns"] == ["math score"] and plan.direction == "low"


@pytest.mark.parametrize("question", ["Why did math score drop last month?", "Show the math score trend over time",
                                      "Is math score seasonal?"])
def test_a_time_question_on_undated_data_is_refused_not_faked(edu, question):
    plan = make_plan(question, edu)
    assert not plan.ok
    assert "no date column" in plan.unanswerable and "row order" in plan.unanswerable


@pytest.mark.parametrize("question, temporal", [
    ("Why did revenue drop?", True), ("Why is revenue decreasing in the West?", True),
    ("Compare revenue 2024 vs 2025", True), ("Revenue month over month", True),
    ("Why is revenue low?", False), ("Does discount increase profit?", False),
    ("Which region has the lowest profit?", False),
])
def test_which_questions_are_about_time(question, temporal):
    assert is_temporal(question) is temporal


def test_a_question_that_names_nothing_asks_for_clarification(edu):
    plan = make_plan("Why?", edu)
    assert not plan.ok and plan.clarification["options"]


def test_an_ambiguous_measure_asks_which_one():
    df = pd.DataFrame({"gross revenue": range(40), "net revenue": range(40, 80), "team": ["a", "b"] * 20})
    plan = make_plan("Why is revenue low?", df)
    assert not plan.ok
    assert {"gross revenue", "net revenue"} <= set(plan.clarification["reason"].replace(",", " ,").split(" ,")) \
        or all(c in plan.clarification["reason"] for c in ("gross revenue", "net revenue"))
    chosen = make_plan(plan.clarification["options"][0]["question"], df)
    assert chosen.ok and chosen.target["columns"] in (["gross revenue"], ["net revenue"])


def test_a_measure_the_data_does_not_record_is_not_substituted():
    plan = make_plan("Why are operational expenses increasing?", data.employees())
    assert not plan.ok and "expenses or costs" in plan.unanswerable


def test_follow_up_questions_keep_the_context(edu):
    first = make_plan("Why are mathematics scores low?", edu)
    second = make_plan("Compare students who completed test preparation with those who did not.", edu,
                       parent=first.as_dict())
    assert second.intent == "compare" and second.factor == "test preparation course"
    assert set(second.levels) == {"completed", "none"}
    assert second.target["columns"] == ["math score"], "the measure is carried over from the first question"
    third = make_plan("Now compare the same groups by lunch type.", edu, parent=second.as_dict())
    assert third.factor == "test preparation course" and third.stratify == "lunch"
    assert third.target["columns"] == ["math score"]
    fourth = make_plan("Only female students", edu, parent=third.as_dict())
    assert fourth.filters == [{"column": "gender", "op": "==", "value": "female"}]
    assert fourth.factor == "test preparation course"


def test_a_plan_survives_storage(edu):
    plan = make_plan("Is there a difference in math score between lunch groups?", edu)
    again = Plan.from_dict(json.loads(json.dumps(plan.as_dict())))
    assert again.as_dict() == plan.as_dict()


# ------------------------------------------------------ statistics are right --

def test_two_group_comparison_matches_scipy(edu):
    _, report = investigate(edu, "Is there a difference in math score between test preparation groups?")
    a = edu.loc[edu["test preparation course"] == "completed", "math score"].to_numpy(float)
    b = edu.loc[edu["test preparation course"] == "none", "math score"].to_numpy(float)
    primary = stat(report)
    welch = st.ttest_ind(a, b, equal_var=False)
    sign = 1 if primary["estimate"] > 0 else -1
    assert primary["estimate"] == pytest.approx(sign * abs(a.mean() - b.mean()))
    assert primary["test"]["p_value"] == pytest.approx(welch.pvalue)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = st.t.ppf(0.975, df) * np.sqrt(va + vb)
    assert abs(primary["interval"]["high"] - primary["interval"]["low"]) == pytest.approx(2 * half)
    groups = {g["group"]: g for g in analyses(report, "comparison")[0]["groups"]}
    assert groups["completed"]["mean"] == pytest.approx(a.mean()) and groups["completed"]["n"] == len(a)
    assert groups["none"]["median"] == pytest.approx(np.median(b))


def test_correlation_matches_numpy_and_never_claims_cause(edu):
    _, report = investigate(edu, "Is there a relationship between reading and writing scores?")
    expected = np.corrcoef(edu["reading score"], edu["writing score"])[0, 1]
    assert stat(report)["estimate"] == pytest.approx(expected)
    rank = st.spearmanr(edu["reading score"], edu["writing score"]).statistic
    assert analyses(report, "relationship")[0]["spearman_rho"] == pytest.approx(rank)
    assert not any(word in report["headline"].lower() for word in ("because", "causes", "caused", "due to"))
    assert any("cause" in x for x in report["limitations"])


def test_association_between_categories_matches_scipy():
    df = data.employees()
    _, report = investigate(df, "Is attrition related to department?")
    table = pd.crosstab(df["department"], df["attrition"]).to_numpy()
    chi2, p, _, _ = st.chi2_contingency(table, correction=False)
    v = np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1)))
    assert stat(report)["test"]["p_value"] == pytest.approx(p)
    assert stat(report)["estimate"] == pytest.approx(v)


def test_paired_comparison_uses_the_pairs(edu):
    _, report = investigate(edu, "How do reading and writing scores compare?")
    gap = (edu["reading score"] - edu["writing score"]).to_numpy(float)
    primary = stat(report)
    assert primary["design"] == "paired" or "paired" in primary["method_label"].lower()
    assert primary["estimate"] == pytest.approx(gap.mean())
    assert primary["test"]["p_value"] == pytest.approx(st.ttest_rel(edu["reading score"], edu["writing score"]).pvalue)


def test_controlled_difference_matches_least_squares(edu):
    _, report = investigate(edu, "Does the difference in math score between test preparation groups remain after "
                                 "controlling for lunch?")
    X = np.column_stack([np.ones(len(edu)), edu["test preparation course"] == "completed", edu["lunch"] == "standard"])
    beta = np.linalg.lstsq(X.astype(float), edu["math score"].to_numpy(float), rcond=None)[0]
    adjusted = next(s for s in report["statistics"] if s["role"] == "adjusted")
    assert abs(adjusted["estimate"]) == pytest.approx(abs(beta[1]))
    assert report["verdict"]["code"] == "supported"


@pytest.mark.parametrize("question", [
    "Is there a relationship between reading score and math score after controlling for writing score?",
    "What is the correlation between reading score and math score holding writing score fixed?",
])
def test_a_partial_correlation_matches_the_textbook_formula(edu, question):
    plan, report = investigate(edu, question)
    assert plan.intent == "relationship" and plan.controls == ["writing score"]
    assert set(plan.target["columns"] + plan.other["columns"]) == {"reading score", "math score"}
    r = np.corrcoef(edu[["math score", "reading score", "writing score"]].to_numpy(float), rowvar=False)
    mr, mw, rw = r[0, 1], r[0, 2], r[1, 2]
    expected = (mr - mw * rw) / np.sqrt((1 - mw ** 2) * (1 - rw ** 2))
    partial = next(a for a in analyses(report, "relationship") if "partial_r" in a)
    assert partial["partial_r"] == pytest.approx(expected)
    assert "writing score" in report["headline"].split(".")[0]
    assert unsupported(report, question) == []


def test_a_relationship_that_vanishes_when_adjusted_is_not_reported_as_standing():
    r = np.random.default_rng(5)
    z = r.normal(0, 1, 600)
    df = pd.DataFrame({"temperature": z, "sales": z + r.normal(0, 0.5, 600), "sunburns": z + r.normal(0, 0.5, 600)})
    _, plain = investigate(df, "Is there a relationship between sales and sunburns?")
    assert plain["verdict"]["code"] == "supported"
    _, held = investigate(df, "Is there a relationship between sales and sunburns after controlling for temperature?")
    assert held["verdict"]["code"] == "partly" and "temperature" in held["headline"].split(".")[0]


def test_a_confounded_gap_is_reported_as_overlapping():
    df = data.confounded()
    _, report = investigate(df, "Is there a difference in score between coaching groups?")
    within = [g.groupby("coaching")["score"].mean() for _, g in df.groupby("school")]
    assert all(abs(m["yes"] - m["no"]) < 2 for m in within), "the planted structure: no effect inside a school"
    assert report["verdict"]["code"] == "partly"
    assert "overlaps with school" in report["headline"], "the headline must not stand without the confounder"
    assert any(h["status"] == "Overlapping factor" for h in report["hypotheses"])
    _, controlled = investigate(df, "Does the difference in score between coaching groups remain after controlling for school?")
    assert controlled["verdict"]["code"] == "not_supported"


def test_simpsons_paradox_is_stated_in_the_headline():
    df = data.simpson()
    assert np.corrcoef(df["nurses"], df["recovery"])[0, 1] < 0
    assert all(np.corrcoef(g["nurses"], g["recovery"])[0, 1] > 0.5 for _, g in df.groupby("ward"))
    _, report = investigate(df, "Is there a relationship between nurses and recovery?")
    assert report["verdict"]["code"] == "partly"
    assert "Simpson" in report["headline"] and "ward" in report["headline"]


def test_an_interaction_is_found():
    _, report = investigate(data.interacting(), "Does the effect of layout on basket depend on device?")
    assert report["verdict"]["code"] == "supported"
    assert any(h["status"] == "Supported" and "depends on device" in h["statement"] for h in report["hypotheses"])


@pytest.mark.parametrize("seed", [21, 22, 23, 24, 25])
def test_noise_does_not_produce_findings(seed):
    _, report = investigate(data.noise(seed=seed), "Which factors are associated with output?")
    assert report["verdict"]["code"] in ("not_supported", "inconclusive")
    assert not any(h["status"] == "Supported" for h in report["hypotheses"])


def test_many_comparisons_are_corrected(edu):
    _, report = investigate(edu, "Which factors are associated with math score?")
    screened = [s for s in report["statistics"] if s.get("adjusted")]
    assert screened
    assert all(s["adjusted"]["p_value"] >= s["test"]["p_value"] - 1e-12 for s in screened)
    parent = [h for h in report["hypotheses"] if "Parental level of education" in h["statement"]]
    assert parent and parent[0]["status"] != "Supported", "parental education is planted as noise"


def test_the_planted_drivers_lead(edu):
    _, report = investigate(edu, "Why are students performing poorly in mathematics?")
    assert report["headline"].index("lunch") < report["headline"].index("race/ethnicity")
    assert "do not establish why" in report["headline"]
    means = edu.groupby("lunch")["math score"].mean()
    assert f"{means['free/reduced']:.2f}" in report["headline"]


def test_the_highest_group_is_the_highest_average(edu):
    _, report = investigate(edu, "Which group has the highest average math score?")
    best = max(((c, level, g["math score"].mean()) for c in edu.columns if edu[c].dtype == object
                for level, g in edu.groupby(c)), key=lambda x: x[2])
    assert f"{best[0]} = {best[1]}" in report["headline"] and f"{best[2]:.2f}" in report["headline"]


# ------------------------------------------------- totals, ratios, quality --

def test_contributions_add_up_without_double_counting():
    df = data.sales(dated=False)
    _, report = investigate(df, "Which products contribute most to revenue?")
    segments = analyses(report, "contribution")[0]["segments"]
    expected = df.groupby("product")["revenue"].sum()
    assert {s["segment"]: s["total"] for s in segments} == pytest.approx(expected.to_dict())
    assert sum(s["share_percent"] for s in segments) == pytest.approx(100)


def test_a_margin_is_a_ratio_of_totals_not_a_mean_of_ratios():
    df = data.sales(dated=False)
    _, report = investigate(df, "Which region has the lowest profit margin?")
    rows = {g["group"]: g["value"] for g in analyses(report, "ratio")[0]["groups"]}
    totals = df.groupby("region")[["profit", "revenue"]].sum()
    assert rows == pytest.approx((totals["profit"] / totals["revenue"]).to_dict())
    margins = totals["profit"] / totals["revenue"] * 100
    assert report["headline"].startswith(f"{margins.idxmin()} has the lowest profit margin: {margins.min():.2f}%")
    assert unsupported(report, "Which region has the lowest profit margin?") == []


def test_a_zero_denominator_is_not_reported_as_a_value():
    revenue = [0.0 if i % 2 == 0 else 100.0 + i for i in range(40)]          # region a sells nothing
    df = pd.DataFrame({"region": ["a", "b"] * 20, "revenue": revenue, "profit": [v / 10 for v in revenue]})
    _, report = investigate(df, "Which region has the lowest profit margin?")
    json.dumps(report, allow_nan=False)
    rows = {g["group"]: g["value"] for r in analyses(report, "ratio") for g in r.get("groups", [])}
    assert rows.get("a") is None


def test_an_aggregate_matches_pandas():
    df = data.employees()
    _, report = investigate(df, "What is the median salary by department?")
    assert f"{df['salary'].median():,.0f}" in report["headline"]


def test_data_quality_counts_are_exact():
    df = pd.DataFrame({"id": [1, 2, 2, 4, 5, 6, 7, 8, 9, 10], "city": ["Pune", "pune ", "Delhi", "Delhi", None] + ["Delhi"] * 5,
                       "age": [20, 30, 30, -5, 40, 50, 21, 22, 23, 24],
                       "joined": ["2025-01-01", "bad"] + ["2025-01-03"] * 8})
    df = pd.concat([df, df.iloc[[9]]], ignore_index=True)
    _, report = investigate(df, "Check the data quality")
    facts = analyses(report, "quality")[0]
    assert facts["rows"] == 11 and facts["duplicate_rows"] == 1
    assert facts["completeness_percent"] == pytest.approx(43 / 44 * 100)
    titles = " | ".join(f["title"] for f in report["findings"])
    for expected in ("Invalid values: age", "Invalid dates: joined", "Missing values: city", "Inconsistent categories: city"):
        assert expected in titles, titles


def test_missing_values_are_left_out_and_said_so():
    df = data.education()
    df.loc[:49, "math score"] = np.nan
    _, report = investigate(df, "Is there a difference in math score between lunch groups?")
    groups = analyses(report, "comparison")[0]["groups"]
    assert sum(g["n"] for g in groups) == 450
    assert any(n["column"] == "math score" and "50" in n["detail"] for n in report["data_quality"])


def test_the_unusual_column_among_several_is_named():
    df = data.education()
    _, plain = investigate(df, "Are there unusual score distributions?")
    assert plain["headline"].startswith("None of the single columns is clearly skewed.")
    df.loc[:20, "writing score"] = 0
    _, report = investigate(df, "Are there unusual score distributions?")
    assert abs(st.skew(df["writing score"])) > abs(st.skew(df["reading score"]))
    assert report["headline"].startswith("Among the single columns, writing score departs most")
    assert unsupported(report, "Are there unusual score distributions?") == []


def test_planted_outliers_are_found():
    df = data.employees()
    df.loc[[5, 9], "salary"] = [900_000, 850_000]
    _, report = investigate(df, "Find unusual salaries")
    salary = next(c for c in analyses(report, "outliers")[0]["columns"] if c["column"] == "salary")
    assert salary["agreed"] >= 2 and salary["max"] == 900_000


def test_a_funnel_counts_every_stage():
    df = data.funnel()
    _, report = investigate(df, "Where do users drop off in the funnel?")
    stages = analyses(report, "funnel")[0]["stages"]
    assert [s["count"] for s in stages] == [df[c].sum() for c in ("visited", "signed_up", "added_to_cart", "purchased")]
    assert stages[-1]["from_start_percent"] == pytest.approx(df["purchased"].sum() / len(df) * 100)


def test_cohort_retention_by_hand():
    # six customers first seen in January; three of them come back in February, one in March
    rows = [(c, "2025-01-10") for c in "abcdef"] + [(c, "2025-02-10") for c in "abc"] + [("a", "2025-03-10"),
                                                                                       ("g", "2025-04-15")]
    df = pd.DataFrame(rows, columns=["customer_id", "order_date"])
    df["revenue"] = 10.0
    _, report = investigate(df, "What is the customer retention?")
    facts = analyses(report, "cohort")[0]
    assert facts["entities"] == 7 and facts["repeat_entities"] == 3
    first = facts["pooled"][0]
    assert (first["base"], first["active"]) == (6, 3) and first["churn_percent"] == pytest.approx(50)


def test_a_trend_uses_the_dates():
    days = pd.date_range("2024-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"month": days.strftime("%Y-%m-%d"), "revenue": [100 + 10 * i + (i % 3) for i in range(24)]})
    plan, report = investigate(df, "Show the revenue trend over time")
    assert plan.time_column == "month"
    slope = np.polyfit(np.arange(24), df["revenue"], 1)[0]
    assert stat(report)["estimate"] == pytest.approx(slope)
    assert report["verdict"]["code"] == "supported"


def _monthly(values: list[float]) -> pd.DataFrame:
    days = pd.date_range("2021-01-01", periods=len(values), freq="MS")
    return pd.DataFrame({"month": days.strftime("%Y-%m-%d"), "revenue": values})


def test_a_planted_level_shift_is_located():
    r = np.random.default_rng(3)
    df = _monthly(list(np.r_[r.normal(100, 2, 18), r.normal(160, 2, 18)].round(2)))
    _, report = investigate(df, "When did revenue change? Find the change point")
    assert "2022-07" in report["headline"], report["headline"]          # the 19th month
    assert unsupported(report, "When did revenue change? Find the change point") == []


def test_a_planted_spike_is_found():
    r = np.random.default_rng(4)
    values = list(r.normal(100, 2, 36).round(2))
    values[22] = 400.0                                                   # November 2022
    _, report = investigate(_monthly(values), "Are there spikes in revenue over time?")
    told = report["headline"] + " ".join(f["title"] + " " + f["detail"] for f in report["findings"])
    assert "2022-11" in told, told


def test_a_planted_season_is_found_and_noise_has_none():
    r = np.random.default_rng(6)
    month = np.arange(48) % 12
    seasonal = _monthly(list((100 + 30 * (month == 11) + 20 * (month == 10) + r.normal(0, 2, 48)).round(2)))
    _, report = investigate(seasonal, "Is there seasonality in revenue?")
    assert report["verdict"]["code"] == "supported", report["headline"]
    assert "Dec" in report["headline"] + " ".join(f["detail"] for f in report["findings"])
    _, flat = investigate(_monthly(list(r.normal(100, 5, 48).round(2))), "Is there seasonality in revenue?")
    assert flat["verdict"]["code"] in ("not_supported", "inconclusive"), flat["headline"]


def test_an_unusual_combination_is_found_where_no_single_value_is_unusual():
    r = np.random.default_rng(8)
    height = r.normal(170, 10, 400)
    df = pd.DataFrame({"record_id": range(1, 401), "height": height.round(1),
                       "weight": (height - 100 + r.normal(0, 2, 400)).round(1)})
    df.loc[123, ["height", "weight"]] = [188.0, 52.0]                    # each ordinary alone, never seen together
    _, report = investigate(df, "Find unusual records")
    assert analyses(report, "isolation"), [a["type"] for a in report["analyses"]]
    for column in ("height", "weight"):                                  # neither value is extreme on its own
        assert abs(df.loc[123, column] - df[column].median()) < 3 * df[column].std()
    # an isolation forest also ranks the far ends of the cloud highly, so the claim is that this record is listed
    assert any(str(row[0]) == "124" for t in report["tables"] for row in t["rows"])


# --------------------------------------------------- bad and thin datasets --

def test_a_constant_outcome_cannot_be_explained():
    df = pd.DataFrame({"team": ["a", "b"] * 20, "score": [5] * 40})
    plan, report = engine.plan_and_run(df, "Why is score low?")
    if report is None:
        assert not plan.ok
    else:
        assert report["status"] == "inconclusive" or report["verdict"]["code"] in ("inconclusive", "not_supported")


def test_a_tiny_dataset_is_inconclusive():
    df = pd.DataFrame({"team": ["a", "b", "a"], "score": [1, 9, 2]})
    _, report = investigate(df, "Is there a difference in score between team groups?")
    assert report["verdict"]["code"] == "inconclusive"


def test_an_empty_dataset_is_refused():
    plan = make_plan("Why is score low?", pd.DataFrame({"score": []}))
    assert not plan.ok and "no rows" in plan.unanswerable


def test_negative_values_are_handled():
    r = np.random.default_rng(1)
    df = pd.DataFrame({"team": ["a", "b"] * 60, "profit": r.normal(-50, 30, 120).round(2)})
    _, report = investigate(df, "Which team has the lowest profit?")
    assert df.groupby("team")["profit"].mean().idxmin() in report["headline"]
    json.dumps(report, allow_nan=False)


def test_infinite_values_are_treated_as_missing_and_said_so():
    df = pd.DataFrame({"team": ["a", "b"] * 30, "score": [np.inf, -np.inf] + list(range(58))})
    json.dumps(cat.understand(df).as_dict(), allow_nan=False)
    for question in ("What is the distribution of score?", "Is there a difference in score between team groups?"):
        _, report = investigate(df, question)
        json.dumps(report, allow_nan=False)
        assert any("2 infinite value(s) in 'score'" in x for x in report["limitations"])
        assert "unavailable" not in report["headline"]
    assert np.isinf(df["score"]).sum() == 2, "the caller's frame is untouched"


@pytest.mark.parametrize("name", ["score", "revenue", "units"])
def test_a_quantity_that_counts_upwards_is_still_a_measure(name):
    df = pd.DataFrame({"team": ["a", "b"] * 30, name: range(60), "row_number": range(60)})
    c = cat.understand(df)
    assert c.measures == [name], c.identifiers


def test_a_follow_up_does_not_carry_columns_a_new_version_dropped(edu):
    first = make_plan("Compare math score between test preparation groups", edu)
    newer = edu.drop(columns=["math score"])
    plan = make_plan("Now compare reading score between lunch groups", newer, parent=first.as_dict())
    assert plan.ok and plan.target["columns"] == ["reading score"] and plan.factor == "lunch"
    assert any("math score" in a and "no longer has" in a for a in plan.assumptions)


# ---------------------------------------------------------------- hypotheses --

PROPOSALS = [
    {"statement": "Lunch type goes with math scores", "test": "association", "column": "lunch", "expected_higher": "standard"},
    {"statement": "Parental education goes with math scores", "test": "association", "column": "parental level of education"},
    {"statement": "Reading ability explains math scores", "test": "association", "column": "reading score"},
    {"statement": "Free lunch students score higher", "test": "association", "column": "lunch", "expected_higher": "free/reduced"},
    {"statement": "Attendance explains math scores", "test": "association", "column": "attendance"},
    {"statement": "Preparation raises scores by 40%", "test": "association", "column": "test preparation course"},
    {"statement": "Math explains math", "test": "association", "column": "math score"},
]


def test_proposals_are_validated_and_judged_by_code(edu):
    _, report = investigate(edu, "Why are students performing poorly in mathematics?", proposals=PROPOSALS[:3] + PROPOSALS[4:])
    got = data.by_wording([h for h in report["hypotheses"] if h["source"] == "model"])
    assert got["Lunch type goes with math scores"]["status"] == "Supported"
    assert got["Parental education goes with math scores"]["status"] in ("Inconclusive", "Weakened")
    assert got["Reading ability explains math scores"]["status"] == "Overlapping factor"
    for bad in ("Attendance explains math scores", "Preparation raises scores by 40%", "Math explains math"):
        assert got[bad]["status"] == "Failed validation", bad
        assert bad in [h["statement"] for h in report["rejected_hypotheses"]]


def test_a_proposal_in_the_wrong_direction_is_weakened(edu):
    _, report = investigate(edu, "Why are students performing poorly in mathematics?", proposals=[PROPOSALS[3]])
    h = next(h for h in report["hypotheses"] if h["source"] == "model")
    assert h["status"] == "Weakened" and "other way" in " ".join(h["reasons"])


def test_an_identifier_proposal_is_not_testable():
    df = data.employees()
    _, report = investigate(df, "Why is productivity low?", proposals=[
        {"statement": "The employee identifier explains productivity", "test": "association", "column": "employee_id"}])
    assert next(h for h in report["hypotheses"] if h["source"] == "model")["status"] == "Not testable"


def test_a_scripted_model_proposes_and_code_tests(edu):
    provider = ScriptedProvider({"propose_hypotheses": [{"hypotheses": PROPOSALS[:2]}]})
    with runtime.provider_override(provider):
        _, report = investigate(edu, "Why are students performing poorly in mathematics?", propose=True)
    assert provider.count("propose_hypotheses") == 1
    assert report["hypothesis_source"]["source"] == "model"


@pytest.mark.parametrize("script", [{}, {"propose_hypotheses": [{"hypotheses": []}]}, {"propose_hypotheses": [{"nonsense": 1}]}])
def test_the_investigation_stands_when_the_model_cannot_help(edu, script):
    with runtime.provider_override(ScriptedProvider(script)):
        _, report = investigate(edu, "Why are students performing poorly in mathematics?", propose=True)
    assert report["status"] == "complete" and report["hypothesis_source"]["fallback"]
    assert report["findings"] and any("No AI model proposals" in x for x in report["limitations"])


def test_no_provider_at_all_still_gives_the_investigation(edu):
    _, report = investigate(edu, "Why are students performing poorly in mathematics?", propose=True)
    assert report["status"] == "complete" and report["hypothesis_source"]["fallback"]


# ---------------------------------------------------------------- integrity --

QUESTIONS = ["Why are students performing poorly in mathematics?", "Which group has the lowest performance?",
             "How do reading and writing scores compare?", "Which segments have the lowest math score?",
             "Is there a difference in math score between parental level of education groups?",
             "Does the reading writing relationship vary across gender?", "Check the data quality",
             "What is the distribution of math score?", "Find unusual values in reading score"]


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_number_in_a_report_was_computed(edu, question):
    _, report = investigate(edu, question)
    json.dumps(report, allow_nan=False)
    assert unsupported(report, question) == []


@pytest.mark.parametrize("maker, question", [
    (lambda: data.sales(), "Show the revenue trend over time"), (lambda: data.sales(), "Is there seasonality in revenue?"),
    (lambda: data.sales(), "Which products contribute most to revenue?"),
    (lambda: data.education(40, 1), "Compare math score by race/ethnicity"),
    (lambda: data.confounded(), "Is there a difference in score between coaching groups?"),
    (lambda: data.noise(), "Is there a relationship between age and output?"),
    (lambda: data.funnel(), "Where do users drop off in the funnel?"),
])
def test_every_number_is_computed_on_other_datasets(maker, question):
    _, report = investigate(maker(), question)
    assert unsupported(report, question) == []


def _stable(report: dict) -> str:
    return json.dumps({k: v for k, v in report.items() if k != "budget"}, sort_keys=True)


def test_runs_are_reproducible_isolated_and_leave_the_data_alone(edu):
    before = edu.copy(deep=True)
    question = "Which factors are associated with math score?"
    first = _stable(investigate(edu, question)[1])
    investigate(data.sales(), "Which products contribute most to revenue?")
    assert _stable(investigate(edu, question)[1]) == first
    jobs = [(edu, question), (data.sales(), "Why is profit low?"), (data.employees(), "Why is productivity low?")] * 2
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda j: _stable(investigate(*j)[1]), jobs))
    assert results[0] == results[3] == first and results[1] == results[4] and results[2] == results[5]
    pd.testing.assert_frame_equal(edu, before)


def test_headline_figures_are_recomputed_independently(tmp_path, edu):
    path = tmp_path / "e.csv"
    edu.to_csv(path, index=False)
    for question in ("Why are students performing poorly in mathematics?", "How do reading and writing scores compare?",
                     "Is there a relationship between reading and writing scores?"):
        _, report = investigate(edu, question)
        checked = [k for k in report["kpis"] if k["check"]]
        assert checked, question
        for k in checked:
            value, error = reference.compute(str(path), k["check"])
            assert error is None and value == pytest.approx(k["value"], rel=1e-9), (question, k["label"], error)


def test_the_reference_notices_a_wrong_figure(tmp_path, edu):
    path = tmp_path / "e.csv"
    edu.to_csv(path, index=False)
    value, _ = reference.compute(str(path), {"type": "mean", "columns": ["math score"], "level": None, "filters": []})
    assert value == pytest.approx(edu["math score"].mean()) and value != pytest.approx(edu["math score"].mean() + 0.5)
    assert reference.compute(str(path), {"type": "unknown", "filters": []})[0] is None


def test_lifetime_value_is_the_total_per_customer_to_date_and_churn_is_not_coming_back():
    rows = [(c, "2025-01-10", 10.0 * (i + 1)) for i, c in enumerate("abcdef")] + [(c, "2025-02-10", 20.0) for c in "abc"] + [
        ("a", "2025-03-10", 30.0), ("g", "2025-04-15", 50.0)]
    df = pd.DataFrame(rows, columns=["customer_id", "order_date", "revenue"])
    totals = df.groupby("customer_id")["revenue"].sum()
    _, report = investigate(df, "What is the customer lifetime value?")
    value = analyses(report, "cohort")[0]["lifetime_value"]
    assert value["mean"] == pytest.approx(totals.mean()) and value["median"] == pytest.approx(totals.median())
    assert "not a forecast" in report["headline"]
    assert unsupported(report, "What is the customer lifetime value?") == []
    plan, churn = investigate(df, "What is the churn rate of customers?")
    assert plan.intent == "cohort" and "No column records who churned" in churn["headline"] and "50%" in churn["headline"]
