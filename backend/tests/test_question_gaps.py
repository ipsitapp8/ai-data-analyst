"""Questions that name no column, or only part of one: answered when one reading exists, asked about when several do, and
every choice offered is accepted."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.inquiry import catalog as cat
from app.inquiry import planner


def plan(df: pd.DataFrame, question: str):
    return planner.make_plan(question, df, cat.understand(df))


def accepted(df: pd.DataFrame, p) -> None:
    """Choosing any offered option gives a plan that runs on the column chosen."""
    assert p.clarification and p.clarification["options"], p.unanswerable
    for option in p.clarification["options"]:
        chosen = plan(df, option["question"])
        assert chosen.ok, (option["question"], chosen.unanswerable or chosen.clarification)
        assert option["question"].split("(use ")[1].rstrip(")") in chosen.target["columns"]


def grades(n: int = 400, seed: int = 1) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    g1 = r.integers(0, 21, n)
    return pd.DataFrame({"school": r.choice(["GP", "MS"], n), "sex": r.choice(["F", "M"], n), "studytime": r.integers(1, 5, n),
                         "G1": g1, "G2": np.clip(g1 + r.integers(-2, 3, n), 0, 20), "G3": np.clip(g1 + r.integers(-3, 4, n), 0, 20)})


def absences(n: int = 400, seed: int = 2) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    return pd.DataFrame({"Reason for absence": r.integers(0, 28, n), "Month of absence": r.integers(1, 13, n),
                         "Age": r.integers(20, 60, n), "Social drinker": r.choice(["yes", "no"], n),
                         "Absenteeism time in hours": r.integers(0, 40, n)})


@pytest.mark.parametrize("question", [
    "What drives student outcomes?", "Compare students across groups", "How do students compare?",
    "Which students do better?", "What makes students succeed?", "What influences student success?",
    "Show me what matters for results",
])
def test_how_students_fare_asks_which_grade_is_the_outcome(question):
    df = grades()
    p = plan(df, question)
    assert not p.ok and "Name one of: G3, G2, G1" in p.clarification["reason"], p.clarification
    accepted(df, p)


def test_with_named_groups_the_comparison_stays_a_comparison():
    p = plan(grades(), "How do students compare by school (use G3)")
    assert p.ok and p.intent == "compare" and p.factor == "school"


def test_part_of_a_long_column_name_used_by_one_column_is_taken_as_that_column():
    r = np.random.default_rng(3)
    houses = pd.DataFrame({"house age": r.uniform(0, 40, 300), "distance to station": r.uniform(50, 5000, 300),
                           "price of unit area": r.uniform(10, 80, 300)})
    p = plan(houses, "What drives prices?")
    assert p.ok and p.target["columns"] == ["price of unit area"], p.clarification
    assert any("the only one with that word" in a for a in p.assumptions)


def test_a_word_in_several_columns_is_asked_about_and_each_choice_works():
    df = absences()
    for question in ("What drives absence?", "Who is absent the most?"):
        p = plan(df, question)
        assert not p.ok, (question, p.target)
        offered = [o["question"].split("(use ")[1].rstrip(")") for o in p.clarification["options"]]
        assert offered[0] == "Absenteeism time in hours" and "Reason for absence" in offered, (question, offered)
        accepted(df, p)


def test_a_word_no_column_carries_does_not_pick_one():
    df = absences()
    for question in ("What drives happiness?", "What drives it?", "Why?"):
        p = plan(df, question)
        assert not p.ok and (p.target is None), (question, p.target)


def test_a_repayment_history_is_not_offered_as_the_final_mark():
    r = np.random.default_rng(4)
    df = pd.DataFrame({"limit": r.integers(1, 90, 200) * 1000, **{f"PAY_{i}": r.integers(-1, 4, 200) for i in range(1, 7)}})
    assert "PAY 6" not in cat.understand(df).examples[0]
    assert "G3" in cat.understand(grades()).examples[0]
