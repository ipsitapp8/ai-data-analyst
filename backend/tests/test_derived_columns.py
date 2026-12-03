"""Columns that follow from the outcome by construction are found from the values -- on the whole file -- and are
not offered as explanations. Independent columns are left alone."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_inquiry_engine import investigate, unsupported

from app.inquiry import catalog as cat


def ties(df: pd.DataFrame, target: str) -> dict:
    understood = cat.understand(df)
    return {**cat.derived_values(df, understood, target), **cat.computed_from(df, understood, target)}


def calculated(df: pd.DataFrame, target: str) -> set[str]:
    return {c for c, (_, inputs) in ties(df, target).items() if target in inputs}


def base(n: int = 9000, seed: int = 1) -> tuple[pd.DataFrame, np.random.Generator]:
    r = np.random.default_rng(seed)
    return pd.DataFrame({"a": r.integers(10, 500, n), "b": r.integers(10, 500, n), "c": r.integers(10, 500, n),
                         "d": r.integers(10, 500, n)}), r


# ----------------------------------------------------------------- the whole file --

def test_a_tie_that_holds_only_in_the_first_rows_is_not_one():
    df, r = base()
    df = df[["a", "b"]].assign(total=df["a"] + df["b"])
    df.loc[3000:, "total"] = r.integers(20, 1000, len(df) - 3000)
    assert ties(df, "a") == {}
    first = df.head(3000)
    assert "total" in calculated(first, "a"), "the first rows alone would have said otherwise"


def test_a_tie_that_the_first_rows_cannot_show_is_found():
    df, _ = base()
    df = df.sort_values("a", kind="stable").reset_index(drop=True)
    df.loc[:3199, "a"] = 10                                    # the file opens with one value repeated
    df = df[["a", "b"]].assign(total=df["a"] + df["b"])
    assert "total" in calculated(df, "a")


# ------------------------------------------------------------------ kinds of tie --

@pytest.mark.parametrize("name,build,inputs", [
    ("total", lambda d: d.a + d.b + d.c + d.d, ("a", "b", "c", "d")),
    ("score", lambda d: (0.5 * d.a + 0.3 * d.b + 0.2 * d.c).round(1), ("a", "b", "c")),
    ("net", lambda d: d.a + d.b - d.c, ("a", "b", "c")),
    ("ratio", lambda d: (d.a / d.b).round(4), ("a", "b")),
])
def test_weighted_sums_and_ratios_are_found(name, build, inputs):
    df, r = base(2000)
    df[name] = build(df)
    df["other"] = r.integers(0, 999, len(df))
    for target in inputs:
        found = ties(df, target)
        assert name in found and target in found[name][1], (target, found)
        assert "other" not in found and not set(found) - {name, *inputs}


def test_a_summary_of_the_outcome_over_a_group_is_leakage():
    r = np.random.default_rng(2)
    df = pd.DataFrame({"store": r.choice(list("ABCDEFGHIJKL"), 800), "sales": r.gamma(3, 100, 800).round(2),
                       "visits": r.integers(1, 90, 800)})
    df["store_average"] = df.groupby("store")["sales"].transform("mean")
    df["store_visits"] = df.groupby("store")["visits"].transform("sum")      # a summary of something else
    found = ties(df, "sales")
    assert "mean of sales for each store" in found["store_average"][0]
    assert "store_visits" not in found


def test_a_band_of_the_outcome_is_found_and_two_natural_clusters_are_not():
    r = np.random.default_rng(3)
    score = r.normal(60, 12, 900).round(1)
    kind = r.choice(["x", "y"], 900)
    df = pd.DataFrame({"score": score, "band": np.select([score < 50, score < 70], ["low", "middle"], "high"),
                       "size": np.where(kind == "x", r.normal(10, 1, 900), r.normal(40, 1, 900)).round(2), "kind": kind})
    assert "banding of score" in ties(df, "score")["band"][0]
    assert "kind" not in ties(df, "size"), "groups that differ naturally leave a gap between them"


def test_a_cut_off_that_decides_the_outcome_and_a_recoding_of_it():
    r = np.random.default_rng(4)
    mark = r.integers(0, 101, 700)
    hours = (mark / 10 + r.normal(0, 3, 700)).round(2)
    passed = np.where(mark >= 55, "yes", "no")
    df = pd.DataFrame({"mark": mark, "hours": hours, "passed": passed, "outcome code": np.where(passed == "yes", "P", "F"),
                       "room": r.choice(["north", "south"], 700)})
    found = ties(df, "passed")
    assert "decided by a cut-off on mark" in found["mark"][0] and "outcome code" in found
    assert "hours" not in found and "room" not in found


def test_independent_and_merely_correlated_columns_are_not_called_calculated():
    r = np.random.default_rng(5)
    x = r.normal(50, 10, 3000)
    df = pd.DataFrame({"y": (x + r.normal(0, 4, 3000)).round(2), "x": x.round(2), "z": (0.8 * x + r.normal(0, 6, 3000)).round(2),
                       "w": r.integers(0, 9, 3000), "g": r.choice(list("pqr"), 3000)})
    for target in ("y", "x", "g"):
        assert ties(df, target) == {}


# ------------------------------------------------------------- in an investigation --

def test_columns_built_from_the_outcome_are_not_factors():
    r = np.random.default_rng(6)
    n = 900
    effort = r.normal(20, 5, n)
    df = pd.DataFrame({"effort": effort.round(1), "result": (40 + 2 * effort + r.normal(0, 6, n)).round(1),
                       "team": r.choice(["red", "blue", "green"], n)})
    df["tier"] = np.where(df["result"] > df["result"].median(), "top", "bottom")
    df["team average"] = df.groupby("team")["result"].transform("mean")
    question = "What factors are associated with result?"
    _, report = investigate(df, question)
    supported = " ".join(h["statement"] for h in report["hypotheses"] if h["status"] == "Supported").lower()
    assert "effort" in supported and "tier" not in supported and "team average" not in supported
    assert any("decide it by construction" in l for l in report["limitations"])
    assert unsupported(report, question) == []


def test_a_near_copy_is_warned_about_and_never_held_fixed():
    r = np.random.default_rng(7)
    n = 800
    group = r.choice(["a", "b"], n)
    amount = r.normal(100, 20, n) + np.where(group == "a", 8, 0)
    df = pd.DataFrame({"group": group, "amount": amount.round(3), "amount copy": (amount + r.normal(0, 0.5, n)).round(3),
                       "age": r.integers(20, 60, n)})
    question = "Does the group difference in amount remain after controlling for age?"
    _, report = investigate(df, "Compare amount by group")
    assert any("moves almost exactly with the amount" in l for l in report["limitations"])
    held = " ".join(s["title"] for s in report["statistics"] if s["role"] == "adjusted")
    assert "amount copy" not in held and "age" in held
    assert any(f["title"].startswith("Amount is higher for a") for f in report["findings"]), "the copy did not undo the finding"


def _failures(n: int = 4000, seed: int = 11) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    wear, heat, other = ((r.random(n) < p).astype(int) for p in (0.02, 0.03, 0.015))
    return pd.DataFrame({"wear flag": wear, "heat flag": heat, "failed": ((wear | heat | other) == 1).astype(int),
                         "other flag": other, "stray flag": (r.random(n) < 0.02).astype(int),
                         "speed": r.normal(1500, 80, n).round(1)})


def test_flags_that_make_up_an_outcome_cannot_explain_it():
    df = _failures()
    found = ties(df, "failed")
    assert {"wear flag", "heat flag", "other flag"} == set(found)
    assert "one of the flags that make up failed" in found["wear flag"][0]
    question = "What factors are associated with failed?"
    _, report = investigate(df, question)
    supported = " ".join(h["statement"] for h in report["hypotheses"] if h["status"] == "Supported").lower()
    assert "wear" not in supported and "heat" not in supported
    assert any("decide it by construction" in l for l in report["limitations"])
    assert unsupported(report, question) == []


def test_strong_predictors_that_do_not_make_up_an_outcome_are_kept():
    r = np.random.default_rng(12)
    n = 4000
    alarm, alert = (r.random(n) < 0.05).astype(int), (r.random(n) < 0.05).astype(int)
    # each flag goes with failure often but not always, and many failures have neither
    failed = (r.random(n) < 0.04 + 0.7 * (alarm | alert)).astype(int)
    df = pd.DataFrame({"alarm": alarm, "alert": alert, "failed": failed})
    assert ties(df, "failed") == {}
    # one flag that is always followed by failure but accounts for only some of them is a predictor, not a component
    certain = df.assign(alarm=((r.random(n) < 0.02) & (failed == 1)).astype(int))
    assert ties(certain, "failed") == {}
