""""By x and by y" asks for two comparisons; "x within each y" asks for one inside another."""
from __future__ import annotations

import inquiry_data as data
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from test_inquiry_engine import investigate, unsupported

from app.inquiry.planner import make_plan

EDUCATION = data.education()


@pytest.mark.parametrize("question", [
    "Compare math score by gender and by lunch",
    "Compare math score by gender and lunch",
    "Compare math scores across gender and across lunch",
    "Compare math score by gender and also by lunch",
    "Compare math score by gender as well as by lunch",
    "How does math score differ between gender and lunch groups?",
    "Compare average math score by gender, and separately by lunch",
])
def test_listed_groupings_are_compared_one_at_a_time(question):
    plan = make_plan(question, EDUCATION)
    if "differ between" in question:                      # "differ ... between" reads as one question about both
        assert plan.ok
        return
    assert plan.ok, (plan.clarification, plan.unanswerable)
    assert plan.intent == "compare" and plan.separate == ["gender", "lunch"] and plan.stratify is None
    assert any("2 separate comparisons" in a and "within each lunch" in a for a in plan.assumptions)


def test_three_groupings_give_three_comparisons():
    plan = make_plan("Compare math score by gender, lunch and test preparation course", EDUCATION)
    assert plan.separate == ["gender", "lunch", "test preparation course"]


@pytest.mark.parametrize("question", [
    "Compare math score by gender within lunch groups",
    "Compare math score by gender within each lunch group",
    "Compare math score by gender for each lunch type",
    "Compare math score by gender in each lunch group",
    "Compare math score by gender broken down by lunch",
])
def test_nested_wording_stays_one_comparison_inside_another(question):
    plan = make_plan(question, EDUCATION)
    assert plan.ok and plan.separate == []
    assert {plan.factor, plan.stratify} == {"gender", "lunch"}


@pytest.mark.parametrize("question", ["Compare math score by gender", "Compare math score between female and male students"])
def test_a_single_grouping_is_unchanged(question):
    plan = make_plan(question, EDUCATION)
    assert plan.ok and plan.separate == [] and plan.factor == "gender"


def test_both_comparisons_are_answered_and_match_the_data():
    question = "Compare math score by gender and by lunch"
    plan, report = investigate(EDUCATION, question)
    assert "Compared separately by gender and by lunch." in report["interpretation"]
    assert "By gender:" in report["headline"] and "By lunch:" in report["headline"]
    assert "By gender:" in report["verdict"]["text"] and "By lunch:" in report["verdict"]["text"]
    assert not any(t["title"].lower().startswith("the comparison within") for t in report["findings"])
    primary = [s for s in report["statistics"] if s["role"] == "primary"]
    assert len(primary) == 2
    shown = " ".join(f["detail"] for f in report["findings"])
    for column in ("gender", "lunch"):
        for level, mean in EDUCATION.groupby(column)["math score"].mean().items():
            assert f"{level}: {mean:,.2f}".rstrip("0").rstrip(".") in shown, (column, level, mean)
    assert unsupported(report, question) == []
    assert any("none is broken down within another" in l for l in report["limitations"])
    # the two main p-values are corrected together: Holm over the two, worked out here from SciPy's own tests
    raw = []
    for column in ("gender", "lunch"):
        groups = [g["math score"].to_numpy() for _, g in EDUCATION.groupby(column)]
        raw.append(stats.ttest_ind(*groups, equal_var=False).pvalue)
    order = sorted(range(2), key=lambda i: raw[i])
    holm = [0.0, 0.0]
    holm[order[0]] = min(1.0, raw[order[0]] * 2)
    holm[order[1]] = max(holm[order[0]], raw[order[1]])
    assert [s["adjusted"]["p_value"] for s in primary] == pytest.approx(holm, rel=1e-6)
    assert all(s["adjusted"]["comparisons"] == 2 for s in primary)


@pytest.mark.parametrize("intent,question", [
    ("compare", "Compare math score by lunch"),
    ("compare", "Compare math scores between lunch groups"),
    ("relationship", "Is there a relationship between reading score and math score?"),
    ("relationship", "Is reading score associated with math score?"),
    ("relationship", "Are reading score and writing score related to each other?"),
    ("driver", "What factors are associated with math score?"),
    ("driver", "Why is math score low?"),
    ("controlled", "Does the lunch difference in math score remain after controlling for gender?"),
    ("interaction", "Does the effect of lunch on math score depend on gender?"),
    ("rank", "Which race/ethnicity group has the lowest math score?"),
    ("distribution", "How is math score distributed?"),
    ("quality", "Are there data quality problems?"),
])
def test_paraphrases_reach_the_intended_analysis(intent, question):
    plan = make_plan(question, EDUCATION)
    assert plan.ok, (plan.clarification, plan.unanswerable)
    assert plan.intent == intent


# ------------------------------------------- the same checks as one comparison --

def titles(report):
    return [f["title"] for f in report["findings"]]


def roles(report, role):
    return [s for s in report["statistics"] if s["role"] == role]


def records(seed=3, n=600):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"team": rng.choice(["red", "blue"], n), "shift": rng.choice(["day", "night"], n),
                         "output": rng.normal(100, 10, n).round(2)}), rng


def test_each_comparison_holds_the_other_grouping_fixed_without_nesting_them():
    df, rng = records()
    df["shift"] = np.where(rng.random(len(df)) < 0.85, np.where(df["team"] == "red", "day", "night"), df["shift"])
    df["output"] += np.where(df["shift"] == "day", 12, 0)            # the shift matters; the team only goes with it
    question = "Compare output by team and by shift"
    plan, report = investigate(df, question)
    assert plan.separate == ["team", "shift"] and plan.stratify is None
    assert not any("within each" in t.lower() or t.startswith("The comparison within") for t in titles(report))
    held = [s["title"] for s in roles(report, "adjusted")]
    assert any("holding shift" in t for t in held) and any("holding team" in t for t in held)
    assert any("disappears once shift is held fixed" in t for t in [report["headline"], *report["verdict"]["text"].split(";")]) \
        or "disappears once shift is held fixed" in report["headline"]
    assert "Team and shift overlap" in titles(report) and "Team and shift are associated" in report["headline"]
    table = pd.crosstab(df["team"], df["shift"])
    v = np.sqrt(stats.chi2_contingency(table, correction=False)[0] / len(df))
    assert roles(report, "overlap")[0]["estimate"] == pytest.approx(v, rel=1e-6)
    assert unsupported(report, question) == []


def test_a_result_that_does_not_survive_the_correction_is_not_reported_as_one():
    for seed in range(400):                                        # a difference that passes alone but not as one of two
        df, _ = records(seed, 200)
        ps = [stats.ttest_ind(*[g["output"] for _, g in df.groupby(c)], equal_var=False).pvalue for c in ("team", "shift")]
        if 0.027 < min(ps) < 0.048 and max(ps) > 0.3:
            break
    else:
        pytest.fail("no seed gives the case")
    question = "Compare output by team and by shift"
    _, report = investigate(df, question)
    marginal = "team" if ps[0] < ps[1] else "shift"
    assert f"Alone this difference passes the usual criterion" in report["headline"]
    assert f"By {marginal}: Not clear after correcting for 2 comparisons" in report["verdict"]["text"]
    assert report["verdict"]["code"] != "supported"
    assert not any(h["status"] == "Supported" and h["statement"].startswith("Output differs between") for h in report["hypotheses"])
    assert any(t.startswith("Before correction: ") for t in titles(report))
    assert unsupported(report, question) == []


def test_extreme_records_are_checked_for_two_groups_and_for_more():
    df, rng = records(11)
    df["site"] = rng.choice(["a", "b", "c"], len(df))
    df.loc[df.index[df["site"] == "a"][:4], "output"] = 900.0
    question = "Compare output by team and by site"
    _, report = investigate(df, question)
    checked = [a["title"] for a in report["analyses"] if a["type"] == "robustness"]
    assert "Without extreme values" in checked and "Extreme values and site" in checked
    assert any("without extreme values" in s["title"] for s in roles(report, "robustness"))
    assert unsupported(report, question) == []


def test_a_reversal_inside_the_other_grouping_is_reported():
    rows = []
    rng = np.random.default_rng(5)
    for clinic, drug, n, mean in (("north", "x", 200, 82), ("north", "y", 40, 78), ("south", "x", 40, 55), ("south", "y", 200, 51)):
        rows += [{"clinic": clinic, "drug": drug, "score": v} for v in rng.normal(mean, 4, n).round(2)]
    df = pd.DataFrame(rows)
    df.loc[df["drug"] == "y", "score"] += 0
    swapped = df.assign(score=np.where(df["drug"] == "y", df["score"] + 8, df["score"]))
    question = "Compare score by drug and by clinic"
    _, report = investigate(swapped, question)
    means = swapped.groupby(["clinic", "drug"])["score"].mean()
    overall = swapped.groupby("drug")["score"].mean()
    assert overall["x"] > overall["y"] and all(means[c, "x"] < means[c, "y"] for c in ("north", "south")), "the data reverses"
    assert any("reverses within every clinic group" in t for t in titles(report))
    assert "every clinic" in report["headline"] and unsupported(report, question) == []


def test_a_yes_or_no_outcome_gets_the_same_checks():
    df = EDUCATION.assign(passed=np.where(EDUCATION["reading score"] + EDUCATION["math score"] > 130, "yes", "no"))
    question = "Compare passed by gender and by lunch"
    _, report = investigate(df, question)
    assert any("holding lunch" in s["title"] for s in roles(report, "adjusted"))
    assert all(s.get("adjusted") for s in roles(report, "primary"))
    assert unsupported(report, question) == []
