"""A "Supported" mark never means more than the evidence does: whether a difference is distinguishable from noise, whether it
is large enough to matter, how much it accounts for and how reliable it is are answered separately."""
from __future__ import annotations

import numpy as np
import pandas as pd
from test_inquiry_engine import investigate, unsupported

from app import evidence


def two_groups(gap: float, n: int = 400, seed: int = 11, sd: float = 10.0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    g = np.repeat(["a", "b"], n // 2)
    y = r.normal(50, sd, n) + np.where(g == "a", gap, 0.0)
    return pd.DataFrame({"group": g, "score": y.round(2)})


def claim(report: dict, text: str = "differs between") -> dict:
    return next(h for h in report["hypotheses"] if text in h["statement"])


QUESTION = "Is there a difference in score between group groups?"


def test_a_large_clear_difference_is_strong_evidence():
    _, report = investigate(two_groups(9.0), QUESTION)
    h = claim(report)
    assert h["status"] == "Supported"
    assert h["grades"]["statistical"] == "clear" and h["grades"]["practical"] == "material"
    assert h["grades"]["reliability"] == "high" and h["grades"]["label"] == "strong evidence"


def test_a_clear_but_modest_difference_is_not_called_strong():
    _, report = investigate(two_groups(3.0, n=2000), QUESTION)
    h = claim(report)
    assert h["grades"]["statistical"] == "clear" and h["grades"]["practical"] == "modest"
    assert h["grades"]["reliability"] == "moderate"


def test_a_difference_within_noise_is_never_marked_supported():
    _, report = investigate(two_groups(0.3, n=80), QUESTION)
    h = claim(report)
    assert h["status"] != "Supported" and h["grades"]["statistical"] == "within_variation"
    assert h["grades"]["reliability"] == "low"


def test_a_real_but_negligible_difference_says_so():
    _, report = investigate(two_groups(1.0, n=20000), QUESTION)
    h = claim(report)
    assert h["status"] == "Weakened" and h["grades"]["practical"] == "small" and h["grades"]["reliability"] != "high"


def test_a_difference_made_by_a_few_records_is_downgraded():
    r = np.random.default_rng(5)
    df = two_groups(0.0, n=400, sd=2.0)
    extreme = df.index[df["group"] == "a"][:12]
    df.loc[extreme, "score"] = (r.normal(190, 3, len(extreme))).round(2)
    _, report = investigate(df, QUESTION)
    h = claim(report)
    assert h["status"] != "Supported" and h["grades"]["reliability"] == "low"
    assert any("extreme records" in p for p in h["grades"]["problems"])
    assert unsupported(report, QUESTION) == []


def test_a_difference_that_another_column_accounts_for_is_weak_evidence():
    r = np.random.default_rng(6)
    n = 1200
    level = r.choice(["low", "high"], n)
    group = np.where(r.random(n) < np.where(level == "high", 0.85, 0.15), "a", "b")
    df = pd.DataFrame({"group": group, "level": level, "score": (r.normal(50, 5, n) + np.where(level == "high", 15, 0)).round(2)})
    _, report = investigate(df, QUESTION)
    h = claim(report)
    assert h["grades"]["reliability"] == "low" and h["grades"]["problems"], "the unadjusted gap is not strong evidence of anything"


def test_screened_factors_are_graded_by_the_share_they_account_for():
    r = np.random.default_rng(7)
    n = 3000
    x, z = r.normal(0, 1, n), r.normal(0, 1, n)
    df = pd.DataFrame({"strong": x.round(3), "faint": z.round(3), "result": (50 + 6 * x + 1.2 * z + r.normal(0, 5, n)).round(2)})
    _, report = investigate(df, "What factors are associated with result?")
    strong = next(h for h in report["hypotheses"] if h["statement"].startswith("Strong"))
    faint = next(h for h in report["hypotheses"] if h["statement"].startswith("Faint"))
    assert strong["grades"]["reliability"] == "high" and strong["grades"]["contribution"] == "large"
    assert faint["grades"]["reliability"] == "moderate" and faint["grades"]["contribution"] != "large"


def test_an_association_shared_with_other_columns_is_not_strong_evidence():
    r = np.random.default_rng(8)
    n = 3000
    x = r.normal(0, 1, n)
    df = pd.DataFrame({"first": x.round(3), "second": (x + r.normal(0, 0.35, n)).round(3),
                       "result": (50 + 6 * x + r.normal(0, 5, n)).round(2)})
    _, report = investigate(df, "What factors are associated with result?")
    shared = [h for h in report["hypotheses"] if h["status"] == "Overlapping factor"]
    assert shared and all(h["grades"]["reliability"] == "low" for h in shared)


def test_a_finding_that_adjustment_undoes_loses_its_supporting_mark():
    r = np.random.default_rng(9)
    n = 1200
    level = r.choice(["low", "high"], n)
    group = np.where(r.random(n) < np.where(level == "high", 0.85, 0.15), "a", "b")
    df = pd.DataFrame({"group": group, "level": level, "score": (r.normal(50, 5, n) + np.where(level == "high", 15, 0)).round(2)})
    for question in (QUESTION, "Does the group difference in score remain after controlling for level?"):
        _, report = investigate(df, question)
        before = [f for f in report["findings"] if f["title"].startswith("Before adjustment: ")]
        assert before and all(f["verdict"] != "supported" for f in before), (question, before)


def test_nothing_in_a_comparison_that_fails_the_correction_keeps_a_supporting_mark():
    seen = 0
    for seed in range(60):
        r = np.random.default_rng(seed)
        n = 400
        df = pd.DataFrame({"group": r.choice(["a", "b"], n), "level": r.choice(["low", "high"], n),
                           "team": r.choice(["x", "y"], n), "score": r.normal(50, 10, n).round(2)})
        df.loc[df["group"] == "a", "score"] += 2.2
        _, report = investigate(df, "Compare score by group and by level and by team")
        corrected = [h for h in report["hypotheses"] if any("not once the 3 comparisons" in x for x in h["reasons"])]
        if not corrected:
            continue
        seen += 1
        assert all(h["status"] == "Inconclusive" and h["grades"]["reliability"] == "low" for h in corrected)
        for h in corrected:
            first, second = h["statement"].split("differs between ")[1].split(" (")[0].split(" and ")
            named = (f"for {first} than for {second}", f"for {second} than for {first}")
            marked = [f for f in report["findings"] if f["verdict"] == "supported" and any(n in f["title"] for n in named)]
            assert not marked, (seed, marked)
        if seen == 3:
            break
    assert seen, "no seed produced a difference that only passes uncorrected"


def test_a_difference_that_fails_correction_and_adjustment_is_shown_as_neither():
    """Two columns that overlap, each barely related to the outcome: the unadjusted finding is both undone by adjustment and
    not clear after correction, and carries no supporting mark of any strength."""
    seen = 0
    for seed in range(200):
        r = np.random.default_rng(seed)
        n = 400
        group = r.choice(["a", "b"], n)
        level = np.where(r.random(n) < np.where(group == "a", 0.8, 0.2), "high", "low")
        df = pd.DataFrame({"group": group, "level": level, "team": r.choice(["x", "y"], n), "score": r.normal(50, 10, n).round(2)})
        df.loc[df["group"] == "a", "score"] += 2.2
        _, report = investigate(df, "Compare score by group and by level and by team")
        if not any("not once the 3 comparisons" in x and "differs between a and b" in h["statement"]
                   for h in report["hypotheses"] for x in h["reasons"]):
            continue
        about = [f for f in report["findings"] if "for a than for b" in f["title"]]
        if not any("Before" in f["title"] for f in about):
            continue
        seen += 1
        assert all(f["verdict"] == "inconclusive" and f["title"].startswith("Before correction: ") for f in about), (seed, about)
        assert not any("Before adjustment: " in f["title"] and f["title"].startswith("Before correction: ") for f in about)
        if seen == 3:
            break
    assert seen


def test_nothing_untested_is_graded_above_weak():
    assert evidence.grade(statistical="not_tested", practical="material")["reliability"] == "low"


def test_every_claim_carries_the_four_answers():
    for question in (QUESTION, "What factors are associated with score?", "Why is score low?"):
        _, report = investigate(two_groups(5.0), question)
        for h in report["hypotheses"]:
            g = h["grades"]
            assert g["statistical"] in evidence.STATISTICAL and g["practical"] in evidence.PRACTICAL
            assert g["contribution"] in evidence.CONTRIBUTION and g["reliability"] in evidence.RELIABILITY
            if h["status"] == "Supported" and g["practical"] == "not_assessed":
                assert g["reliability"] != "high", h
