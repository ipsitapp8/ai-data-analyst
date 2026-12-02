"""A relationship or a difference reported with something held fixed: title, evidence and verdict from the adjusted result."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_inquiry_engine import investigate
from test_inquiry_engine import unsupported as untraced

from app.inquiry.relations import adjusted_verdict


def pair(own: float, shared: float, n: int = 800, seed: int = 5) -> pd.DataFrame:
    """sales and sunburns share `shared` times temperature, and sales also moves sunburns by `own`."""
    r = np.random.default_rng(seed)
    z = r.normal(0, 1, n)
    sales = shared * z + r.normal(0, 0.6, n)
    sunburns = shared * z + own * sales + r.normal(0, 0.6, n)
    return pd.DataFrame({"temperature": z, "sales": sales, "sunburns": sunburns})


QUESTION = "Is there a relationship between sales and sunburns after controlling for temperature?"


def adjusted(own, shared):
    df = pair(own, shared)
    _, report = investigate(df, QUESTION)
    assert untraced(report, QUESTION) == []
    return df, report


def partial(df):
    X = np.c_[np.ones(len(df)), df["temperature"]]
    left = [df[c] - X @ np.linalg.lstsq(X, df[c], rcond=None)[0] for c in ("sales", "sunburns")]
    return float(np.corrcoef(*left)[0, 1])


def agree(report):
    """The verdict title, the first sentence, the leading finding and the adjusted hypothesis say one thing."""
    title = report["verdict"]["text"]
    assert report["headline"].startswith(title)
    assert report["findings"][0]["title"] == title and report["findings"][0]["verdict"] == report["verdict"]["code"]
    unadjusted = [f for f in report["findings"] if f["title"].startswith("Before adjustment: ")]
    assert unadjusted, "the unadjusted result is kept, and labelled"
    assert any(h["statement"].endswith("holding temperature fixed") for h in report["hypotheses"])
    assert all(h["statement"].endswith(("(before adjustment)", "holding temperature fixed")) or "differs by" in h["statement"]
               for h in report["hypotheses"])
    return title, next(h for h in report["hypotheses"] if h["statement"].endswith("holding temperature fixed"))


def test_a_relationship_that_disappears_is_reported_as_gone():
    df, report = adjusted(own=0.0, shared=1.0)
    assert df["sales"].corr(df["sunburns"]) > 0.5 and abs(partial(df)) < 0.1
    title, h = agree(report)
    assert "disappears" in title and h["status"] == "Overlapping factor" and report["verdict"]["code"] == "partly"
    assert not any(f["title"].startswith("A strong relationship") for f in report["findings"])
    assert next(k for k in report["kpis"] if k["label"].startswith("Correlation"))["label"].endswith("(unadjusted)")


def test_a_relationship_that_remains_is_reported_as_remaining():
    df, report = adjusted(own=1.0, shared=0.3)
    title, h = agree(report)
    assert title == "The relationship remains with temperature held fixed" and h["status"] == "Supported"
    assert report["verdict"]["code"] == "supported"


def test_a_relationship_that_shrinks_says_a_weaker_one_remains():
    df, report = adjusted(own=0.35, shared=1.0)
    assert 0.2 < partial(df) < 0.6 * df["sales"].corr(df["sunburns"])
    title, h = agree(report)
    assert title.startswith("Much of the relationship overlaps with temperature") and h["status"] == "Weakened"


def test_a_relationship_that_reverses_is_reported_as_reversed():
    df, report = adjusted(own=-0.5, shared=1.2)
    assert df["sales"].corr(df["sunburns"]) > 0.2 and partial(df) < -0.2
    title, _ = agree(report)
    assert "reverses" in title


@pytest.mark.parametrize("held,clear,before,after,significant,expected", [
    (True, False, 0.6, 0.02, True, "disappears"),
    (True, True, 0.6, 0.05, True, "all but disappears"),
    (True, True, 0.6, -0.4, True, "reverses"),
    (True, True, 0.6, 0.2, True, "weaker one remains"),
    (True, True, 0.6, 0.55, True, "remains with"),
    (False, True, 0.0, 0.4, False, "appears only once"),
    (False, False, 0.0, 0.01, False, "No clear relationship remains"),
])
def test_every_adjusted_outcome_has_its_own_title(held, clear, before, after, significant, expected):
    title, code, _ = adjusted_verdict(held, clear, before, after, "z", significant)
    assert expected in title
    assert (code == "supported") == (expected == "remains with")


def test_without_a_control_nothing_is_called_unadjusted():
    _, report = investigate(pair(0.0, 1.0), "Is there a relationship between sales and sunburns?")
    assert not any("Before adjustment" in f["title"] for f in report["findings"])


def test_a_group_difference_that_disappears_says_so_in_title_and_headline():
    r = np.random.default_rng(11)
    school = r.choice(["north", "south"], 900)
    coaching = np.where(r.random(900) < np.where(school == "north", 0.85, 0.15), "yes", "no")
    score = np.where(school == "north", 75.0, 55.0) + r.normal(0, 6, 900)
    df = pd.DataFrame({"school": school, "coaching": coaching, "score": score})
    _, report = investigate(df, "Is there a difference in score between coaching groups?")
    assert "disappears once school is held fixed" in report["verdict"]["text"]
    assert "disappears once school is held fixed" in report["headline"] and report["verdict"]["code"] == "partly"
    assert any(f["title"].startswith("Before adjustment: ") for f in report["findings"])
    _, controlled = investigate(df, "Does the difference in score between coaching groups remain after controlling for school?")
    assert "disappears" in controlled["verdict"]["text"] and controlled["verdict"]["code"] == "not_supported"
    assert controlled["findings"][0]["title"] == "After adjustment the difference disappears"


def test_comparisons_inside_each_level_are_not_called_unadjusted():
    import inquiry_data as data
    _, report = investigate(data.education(), "Does the difference in math score between lunch groups remain after controlling for gender?")
    titles = [f["title"] for f in report["findings"]]
    assert any(t.startswith("Before adjustment: ") for t in titles)
    assert not any(t.startswith("Before adjustment: The comparison within") or "depends on" in t and t.startswith("Before")
                   for t in titles)
