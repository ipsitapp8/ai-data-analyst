"""Questions about results in everyday words: the right column when the dataset settles it, a question back when it does not,
and never a column picked because it happens to be some other score."""
from __future__ import annotations

import inquiry_data as data
import numpy as np
import pandas as pd
import pytest

from app.inquiry import catalog as cat
from app.inquiry.planner import make_plan


def plan(df, question):
    return make_plan(question, df, cat.understand(df))


def term_grades(n: int = 400) -> pd.DataFrame:
    r = np.random.default_rng(3)
    g1 = r.integers(3, 19, n)
    return pd.DataFrame({"school": r.choice(["GP", "MS"], n), "Medu": r.integers(0, 5, n), "studytime": r.integers(1, 5, n),
                         "failures": r.choice([0, 0, 0, 1, 2], n), "G1": g1, "G2": np.clip(g1 + r.integers(-2, 3, n), 0, 20),
                         "G3": np.clip(g1 + r.integers(-3, 4, n), 0, 20)})


def named_scores() -> pd.DataFrame:
    return data.education().rename(columns={"math score": "exam1", "reading score": "exam2", "writing score": "final_grade"})


UNNAMED = ["What explains poor academic performance?", "Compare student outcomes across groups.",
           "Compare student performance across groups", "How do student outcomes differ between groups?",
           "Compare outcomes across schools", "What explains low achievement?", "What determines the final result?"]


@pytest.mark.parametrize("question", [*UNNAMED, "Why are maths scores low?"])
def test_numbered_grades_are_asked_about_and_offered_last_first(question):
    p = plan(term_grades(), question)
    assert not p.ok and p.clarification, (question, p.target)
    assert [o["question"].rsplit("(use ", 1)[1][:-1] for o in p.clarification["options"]][:3] == ["G3", "G2", "G1"]


def test_the_choice_offered_answers_the_question():
    df = term_grades()
    asked = plan(df, "Compare outcomes across schools")
    answered = plan(df, asked.clarification["options"][0]["question"])
    assert answered.ok and answered.target["columns"] == ["G3"] and answered.factor == "school"


@pytest.mark.parametrize("question", ["Which factors affect final grades?", "Which factors affect final grade?"])
def test_final_grade_means_the_last_numbered_grade(question):
    p = plan(term_grades(), question)
    assert p.ok and p.intent == "driver" and p.target["columns"] == ["G3"]
    assert plan(named_scores(), question).target["columns"] == ["final_grade"]


def test_a_subject_no_column_is_named_after_is_not_given_another_score():
    p = plan(named_scores(), "Why are maths scores low?")
    assert not p.ok and "maths" in p.clarification["reason"] and "final_grade" in p.clarification["reason"]
    assert plan(data.education(), "Why are maths scores low?").target["columns"] == ["math score"]


def test_failing_students_are_not_read_as_a_count_of_past_failures():
    p = plan(term_grades(), "Why do some students fail?")
    assert not p.ok and "'Fail' could mean" in p.clarification["reason"]
    assert plan(term_grades(), "Which factors are associated with failures?").target["columns"] == ["failures"]


@pytest.mark.parametrize("question", UNNAMED[:4])
def test_a_family_of_scores_is_read_together_and_says_so(question):
    p = plan(data.education(), question)
    assert p.ok and p.intent == "driver" and p.target["kind"] == "composite", (question, p.clarification)
    assert any("mean of those columns" in a for a in p.assumptions)


def test_naming_two_factors_still_asks_whether_one_depends_on_the_other():
    p = plan(data.education(), "Does the effect of gender on math score depend on lunch?")
    assert p.ok and p.intent == "interaction"


def test_outcomes_outside_education_are_not_read_as_scores():
    r = np.random.default_rng(4)
    df = pd.DataFrame({"clinic": r.choice(list("AB"), 300), "wait_minutes": r.gamma(3, 9, 300).round(1),
                       "satisfaction rating": r.integers(1, 6, 300)})
    p = plan(df, "Compare outcomes across clinics")
    assert not p.ok or p.target["columns"] != ["satisfaction rating"], "no column was named, so none is assumed from 'outcomes'"


def test_suggested_questions_lead_with_the_last_numbered_grade():
    assert "G3" in cat.understand(term_grades()).examples[0]
