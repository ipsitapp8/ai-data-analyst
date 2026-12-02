"""Shapes met in real files: large samples, numbers inside column names, numbers in date-named columns."""
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

from app import verification
from app.inquiry import catalog as cat
from app.inquiry import engine, reference
from app.inquiry.planner import make_plan
from app.stats import methods as m


def investigate(df, question):
    plan, report = engine.plan_and_run(df, question)
    assert report is not None, (plan.clarification, plan.unanswerable)
    return report


def untraced(report, question):
    pool = verification.extract_numbers(engine.evidence_result(report)) + [k["value"] for k in report["kpis"]]
    texts = [report["headline"]] + [f"{f['title']}: {f['detail']}" for f in report["findings"]]
    return [(t, x) for t in texts for x in verification.narrative_numbers(t, question)
            if not verification.number_matches(x, pool)[0]]


@pytest.mark.parametrize("n", [20_000, 120_000])
def test_a_large_samples_median_interval_is_quick_and_small_in_memory(n):
    r = np.random.default_rng(2)
    a, b = r.normal(0, 1, n // 2), r.normal(0.2, 1, n - n // 2)
    tracemalloc.start()
    started = time.monotonic()
    low, high, how = m._bootstrap((a, b), m._median_diff, 0.95, 1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert time.monotonic() - started < 30 and peak < 300e6
    assert low < np.median(b) - np.median(a) < high and "percentile" in how


def test_a_small_sample_keeps_the_corrected_bootstrap():
    r = np.random.default_rng(2)
    assert "BCa" in m._bootstrap((r.normal(0, 1, 200), r.normal(0, 1, 200)), m._median_diff, 0.95, 1)[2]


def test_numbers_in_column_names_are_not_untraced_figures():
    r = np.random.default_rng(3)
    base = r.normal(50, 10, 400)
    df = pd.DataFrame({f"Category {i}": (base * (i % 3) + r.normal(0, 8, 400)).round(2) for i in range(14, 24)})
    df.loc[:30, "Category 21"] = 900.0
    for question in ("Why is Category 14 low?", "Check the data quality"):
        report = investigate(df, question)
        assert untraced(report, question) == []


def test_data_quality_figures_are_traceable():
    r = np.random.default_rng(4)
    df = pd.DataFrame({"height": np.r_[r.normal(170, 5, 940), np.full(60, 900.0)], "team": r.choice(["a", "b"], 1000)})
    df = pd.concat([df, df.head(37)], ignore_index=True)
    report = investigate(df, "Check the data quality")
    assert untraced(report, "Check the data quality") == []


def test_every_factor_the_headline_names_is_traceable():
    r = np.random.default_rng(5)
    n = 500
    cols = {f"factor_{c}": r.choice(["no", "yes"], n) for c in "abcdefg"}
    y = r.normal(0, 1, n) + sum((cols[f"factor_{c}"] == "yes") * w for c, w in zip("abcdefg", (.9, .8, .7, .6, .5, .4, .3)))
    df = pd.DataFrame({**cols, "rating": y.round(3)})
    for question in ("Why is rating low?", "Which factors are associated with rating?"):
        assert untraced(investigate(df, question), question) == []


def test_a_year_with_a_fraction_is_not_an_invalid_date():
    r = np.random.default_rng(6)
    df = pd.DataFrame({"transaction date": r.choice([2012.9166667, 2013.0, 2013.5833333], 300), "price": r.normal(40, 5, 300)})
    report = investigate(df, "Check the data quality")
    assert not any("cannot be read as dates" in f["detail"] for f in report["findings"])


def test_text_that_is_not_a_date_is_still_reported():
    df = pd.DataFrame({"ship date": ["2025-01-02"] * 200 + ["soon"] * 20, "price": range(220)})
    report = investigate(df, "Check the data quality")
    assert any("20 value(s) cannot be read as dates" in f["detail"] for f in report["findings"])


def test_a_chosen_column_suffix_is_not_a_second_question():
    r = np.random.default_rng(7)
    df = pd.DataFrame({"hours lost": r.normal(5, 1, 100), "disciplinary failure": r.choice(["yes", "no"], 100)})
    question = "Is there a difference in hours lost between disciplinary failure groups? (use hours lost)"
    plan = make_plan(question, df, cat.understand(df))
    assert plan.ok and plan.factor == "disciplinary failure"


def wide(n, count, planted, seed=8, kind="number"):
    """`count` unrelated columns with one that drives the rating placed at position `planted`."""
    r = np.random.default_rng(seed)
    cols = {}
    for i in range(count):
        cols[f"field_{i:03d}"] = (r.normal(0, 1, n).round(3) if kind == "number" else r.choice(["north", "south"], n))
    name = f"field_{planted:03d}"
    effect = cols[name] if kind == "number" else (cols[name] == "south").astype(float) * 2
    return pd.DataFrame({**cols, "rating": (effect * 2 + r.normal(0, 1, n)).round(3)}), name


@pytest.mark.parametrize("count,planted", [(32, 28), (90, 83)])
def test_the_driving_column_is_found_wherever_it_sits_in_a_wide_table(count, planted):
    df, name = wide(400, count, planted)
    report = investigate(df, "Which factors are associated with rating?")
    words = name.replace("_", " ")
    assert words in report["headline"].lower().replace("_", " ")
    assert untraced(report, "Which factors are associated with rating?") == []


def test_a_very_wide_table_says_what_was_tested_and_corrects_for_all_of_it():
    df, _ = wide(300, 90, 83)
    report = investigate(df, "Which factors are associated with rating?")
    assert any("60 of 90 candidate columns" in t and "allow for all 90" in t for t in report["limitations"])
    screened = next(t for t in report["tables"] if t["title"].startswith("Columns associated with"))
    assert "adjusted for testing 90 columns" in screened["note"]


def test_the_weakest_segment_is_found_in_a_late_column():
    df, name = wide(600, 20, 17, kind="group")
    report = investigate(df, "Which group has the lowest rating?")
    assert f"{name.replace('_', ' ')} = north" in report["headline"].lower().replace("_", " ")


def test_columns_left_out_of_a_secondary_breakdown_are_named():
    df, _ = wide(300, 20, 3, kind="group")
    report = investigate(df, "Show the distribution of rating")
    assert any("covers 3 of 20 columns. Not examined:" in t for t in report["limitations"])


def graded(n=300, seed=9):
    """Three numbered grades that move together, one behaviour that drives them, and numbered ratings that do not."""
    r = np.random.default_rng(seed)
    missed = r.integers(0, 4, n)
    ability = r.normal(11, 3, n) - 1.4 * missed
    grades = {f"G{i}": np.clip(ability + r.normal(0, 1, n), 0, 20).round() for i in (1, 2, 3)}
    return pd.DataFrame({"missed": missed, "hours": r.integers(1, 5, n), **grades})


def test_earlier_grades_are_companion_results_not_explanations():
    report = investigate(graded(), "Which factors are associated with G3?")
    assert "missed" in report["headline"] and "G1" not in report["headline"] and "G2" not in report["headline"]
    related = next(f for f in report["findings"] if f["title"] == "Related outcomes move together")
    assert "G2" in related["detail"] and "G1" in related["detail"]


def test_numbered_columns_that_are_only_loosely_tied_stay_factors():
    r = np.random.default_rng(10)
    first = r.normal(3, 1, 500)
    df = pd.DataFrame({"category 1": (first + r.normal(0, 0.1, 500)).clip(0, 6),
                       "category 2": (0.5 * first + r.normal(1.5, 0.9, 500)).clip(0, 6),
                       "category 3": r.uniform(0, 6, 500)})
    report = investigate(df, "Which factors are associated with category 1?")
    assert "category 2" in report["headline"]


def test_tiny_but_real_associations_are_not_called_chance():
    r = np.random.default_rng(11)
    n = 60_000
    x = r.normal(0, 1, n)
    df = pd.DataFrame({"reading": x, "other": r.normal(0, 1, n), "balance": 0.05 * x + r.normal(0, 1, n)})
    report = investigate(df, "Which factors are associated with balance?")
    assert "too small to matter" in report["headline"] and "beyond what chance" not in report["headline"]
    assert untraced(report, "Which factors are associated with balance?") == []


def skewed_pair(n=600, seed=13):
    """A rank relationship that extreme values hide from a straight line, and a control unrelated to both."""
    r = np.random.default_rng(seed)
    grade = r.normal(11, 3, n)
    missed = np.round(np.exp(1.2 - 0.12 * (grade - 11) + r.normal(0, 0.9, n)))
    missed[:6] = [90, 80, 75, 70, 65, 60]
    grade[:6] = [16, 15, 17, 14, 16, 15]
    return pd.DataFrame({"absences": missed, "grade": grade.round(1), "age": r.integers(15, 20, n)})


def test_an_adjustment_is_made_on_the_same_footing_as_the_relationship():
    df = skewed_pair()
    question = "Is there a relationship between absences and grade after controlling for age?"
    report = investigate(df, question)
    ranks = df.rank()
    X = np.c_[np.ones(len(df)), ranks["age"]]
    left = [ranks[c] - X @ np.linalg.lstsq(X, ranks[c], rcond=None)[0] for c in ("absences", "grade")]
    expected = np.corrcoef(*left)[0, 1]
    assert abs(expected) > 0.15, "the fixture holds a real rank relationship"
    found = next(a["result"] for a in report["analyses"] if a["title"].startswith("Partial rank correlation"))
    assert found["partial_r"] == pytest.approx(expected, abs=1e-9)
    assert report["headline"].startswith("The relationship remains with age held fixed")
    assert untraced(report, question) == []
    shown = next(k for k in report["kpis"] if k["label"].startswith("Rank correlation"))
    assert shown["value"] == pytest.approx(df["absences"].corr(df["grade"], method="spearman"), abs=1e-9)


def test_the_rank_correlation_is_recomputed_independently(tmp_path):
    df = skewed_pair()
    path = tmp_path / "pair.csv"
    df.to_csv(path, index=False)
    check = {"type": "correlation", "x": {"columns": ["absences"]}, "y": {"columns": ["grade"]}, "ranks": True}
    value, why = reference.compute(str(path), check)
    assert why is None and value == pytest.approx(df["absences"].corr(df["grade"], method="spearman"), abs=1e-12)


@pytest.mark.parametrize("question", ["Check the data quality", "Find unusual records", "Are there unusual values in quantity?"])
def test_counts_and_quoted_codes_in_check_sentences_are_traceable(question):
    n = 2000
    rng = np.random.default_rng(4)
    quantity = rng.integers(1, 40, n)
    quantity[:600] *= -1
    code = np.array([str(v) for v in rng.integers(10000, 99999, n)], dtype=object)
    code[:200] = "85099B"
    code[200:260] = "POST"
    df = pd.DataFrame({"stock_code": code, "quantity": quantity, "price": rng.gamma(2, 3, n)})
    plan, report = engine.plan_and_run(df, question)
    assert plan.ok and untraced(report, question) == []


@pytest.mark.parametrize("question", [
    'Which factors are associated with "default payment next month"?',
    "Is there a relationship between credit limit and default payment next month?",
    "Is there a relationship between credit_limit and default_payment_next_month?",
])
def test_a_column_name_that_mentions_the_future_is_not_a_forecast_request(question):
    rng = np.random.default_rng(5)
    name = "default_payment_next_month" if "_next_" in question else "default payment next month"
    df = pd.DataFrame({"credit_limit": rng.gamma(2, 5000, 600), "age": rng.integers(20, 70, 600), name: rng.integers(0, 2, 600)})
    plan, report = engine.plan_and_run(df, question)
    assert plan.ok and report is not None, plan.unanswerable


def test_a_forecast_is_still_declined():
    df = pd.DataFrame({"default payment next month": [0, 1] * 100, "revenue": np.arange(200.0)})
    plan, report = engine.plan_and_run(df, "What will revenue be next month?")
    assert report is None and "does not forecast" in plan.unanswerable


def test_resampling_large_groups_is_batched_and_gives_the_same_result():
    rng = np.random.default_rng(6)
    a, b = rng.lognormal(size=19), rng.lognormal(0.3, size=2981)
    arguments = dict(vectorized=True, n_resamples=999, alternative="greater")
    whole = st.permutation_test((a, b), m.abs_welch_statistic, rng=np.random.default_rng(1), **arguments)
    batched = st.permutation_test((a, b), m.abs_welch_statistic, rng=np.random.default_rng(1),
                                  batch=m._batch(len(a) + len(b)), **arguments)
    assert m._batch(len(a) + len(b)) < 999
    assert batched.pvalue == whole.pvalue


def test_a_permutation_test_on_many_rows_stays_small_in_memory():
    rng = np.random.default_rng(8)
    a, b = rng.lognormal(size=19), rng.lognormal(size=20_000)
    tracemalloc.start()
    try:
        m.permutation_means(a, b, 0.95, 1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 300e6, f"{peak / 1e6:.0f} MB"
