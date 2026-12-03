"""How a question is worded must not change what is investigated, and an unclear name must never become a guess."""
import numpy as np
import pandas as pd
import pytest

import inquiry_data as data
from app.inquiry import catalog as cat
from app.inquiry.planner import make_plan, respell, series_columns

EDUCATION = data.education()
SALES = data.sales()
SCORES = ["math score", "reading score", "writing score"]


def numbered() -> pd.DataFrame:
    """Terse column names: numbered grades, run-together abbreviations, M/F for sex, a column called "higher"."""
    r = np.random.default_rng(12)
    n = 240
    first = r.integers(4, 19, n)
    return pd.DataFrame({
        "school": r.choice(["GP", "MS"], n), "sex": r.choice(["F", "M"], n), "guardian": r.choice(["mother", "father", "other"], n),
        "Medu": r.integers(0, 5, n), "studytime": r.integers(1, 5, n), "failures": r.integers(0, 4, n),
        "schoolsup": r.choice(["yes", "no"], n), "famsup": r.choice(["yes", "no"], n), "higher": r.choice(["yes", "no"], n),
        "absences": r.integers(0, 30, n), "G1": first, "G2": np.clip(first + r.integers(-2, 3, n), 0, 20),
        "G3": np.clip(first + r.integers(-3, 4, n), 0, 20)})


NUMBERED = numbered()


def read(question, df=EDUCATION, parent=None):
    return make_plan(question, df, cat.understand(df), parent=parent)


def shape(plan):
    assert plan.ok, (plan.question, plan.unanswerable or plan.clarification)
    return plan.intent, tuple(sorted((plan.target or {}).get("columns", []))), plan.factor


@pytest.mark.parametrize("question", [
    "Why are mathematics scores low?", "Why are students performing poorly in maths?",
    "What explains the low mathematics scores?", "Which factors are associated with poor maths performance?",
    "why r math scores so bad", "whats dragging down maths marks", "What is behind weak math results?",
    "Why do kids struggle with math?", "math score low - why?", "I want to understand low math performance",
    "Can you tell me what's going on with the math scores", "What influences how well students do in math?",
    "Why are mathmatics scores low?", "Why are maths scroes low?", 'Why is "math score" low?', "Why is `math score` low?",
    "Why is math_score low?", "Why is MathScore low?"])
def test_ways_of_asking_why_math_is_low_agree(question):
    assert shape(read(question)) == ("driver", ("math score",), None)


@pytest.mark.parametrize("question", ["What is affecting academic performance?", "Why is performance low?",
                                      "Why are scores low?"])
def test_performance_without_a_subject_is_every_score_and_says_so(question):
    plan = read(question)
    assert shape(plan) == ("driver", tuple(SCORES), None)
    assert any("mean of those columns" in a for a in plan.assumptions)


@pytest.mark.parametrize("question", ["boys vs girls in math", "Are girls better than boys at math?",
                                      "Do male and female students differ in maths?", "Does gendr affect math?",
                                      "Is the gap between male and female math scores significant?"])
def test_ways_of_comparing_the_sexes_agree(question):
    assert shape(read(question)) == ("compare", ("math score",), "gender")


@pytest.mark.parametrize("question", ["Compare reading and writing scores", "Is reading different from writing?",
                                      "reading vs writing scores", "How do reading and writing scores compare?"])
def test_ways_of_comparing_two_scores_agree(question):
    plan = read(question)
    assert plan.intent == "paired" and {plan.target["columns"][0], plan.other["columns"][0]} == {"reading score", "writing score"}


@pytest.mark.parametrize("question", ["How do reading and writing marks relate?",
                                      "Is there a relationship between reading and writing scores?",
                                      "Are reading and writing scores correlated?"])
def test_ways_of_asking_about_a_relationship_agree(question):
    plan = read(question)
    assert plan.intent == "relationship"
    assert {plan.target["columns"][0], plan.other["columns"][0]} == {"reading score", "writing score"}


def test_a_corrected_spelling_is_always_reported():
    plan = read("Does test preparaton help math?")
    assert shape(plan) == ("compare", ("math score",), "test preparation course")
    assert "'preparaton' is read as 'preparation'." in plan.assumptions
    assert plan.question == "Does test preparaton help math?"


@pytest.mark.parametrize("question", ["Which factors are associated with math score?", "Is there a season in sales?",
                                      "Did revenue rise or fall by region?", "What is raising costs?"])
def test_ordinary_words_are_not_respelled(question):
    catalog = cat.understand(SALES.assign(rating=3, reason="x"))
    assert respell(question, catalog) == (question, [])


@pytest.mark.parametrize("question", ["Why is science score low?", "Which factors affect history grades?"])
def test_a_subject_with_no_column_is_never_replaced_by_another(question):
    plan = read(question)
    assert not plan.ok
    assert "No column is named after" in plan.clarification["reason"]
    assert [o["label"] for o in plan.clarification["options"]] == SCORES


@pytest.mark.parametrize("question", ["How is attendance affecting math?", "Is attendance related to reading score?"])
def test_a_cause_no_column_records_is_not_dropped(question):
    plan = read(question)
    assert not plan.ok and "records attendance" in plan.unanswerable


def test_two_questions_are_offered_one_at_a_time():
    plan = read("Why are math scores low and does test preparation help reading?")
    assert not plan.ok and "2 separate questions" in plan.clarification["reason"]
    offered = [o["question"] for o in plan.clarification["options"]]
    assert offered == ["Why are math scores low?", "Does test preparation help reading?"]
    assert [shape(read(q))[1] for q in offered] == [("math score",), ("reading score",)]


@pytest.mark.parametrize("question", [
    "Why are mathematics scores low?", "Why are marks low?", "What explains low grades?",
    "What is affecting academic performance?", "Do past failures affect grades?"])
def test_unnamed_grades_ask_which_numbered_column(question):
    plan = read(question, NUMBERED)
    assert not plan.ok, (plan.intent, plan.target, plan.factor)
    assert [o["label"] for o in plan.clarification["options"]] == ["G3", "G2", "G1"]
    chosen = read(plan.clarification["options"][0]["question"], NUMBERED)
    assert chosen.ok and "G3" in chosen.target["columns"] + (chosen.other or {}).get("columns", [])


@pytest.mark.parametrize("question", ["Why is the final grade low?", "Whats the average final grade by school"])
def test_the_final_grade_of_a_numbered_series_is_read_and_said(question):
    """"Final" names the last of the numbered columns. The reading is stated, never silent, and unnamed "grades" still ask."""
    plan = read(question, NUMBERED)
    assert plan.ok, plan.clarification
    assert plan.target["columns"] == ["G3"]
    assert any("G3" in a and "G1, G2, G3" in a and "Name another column" in a for a in plan.assumptions)


def test_a_series_needs_numbers_on_one_scale():
    assert series_columns(cat.understand(NUMBERED)) == ["G3", "G2", "G1"]
    mixed = pd.DataFrame({"q1": np.arange(40) % 5, "q2": np.arange(40) * 100 + 7, "x": np.arange(40) % 3})
    assert series_columns(cat.understand(mixed)) == []


@pytest.mark.parametrize("question, intent, target, factor", [
    ("Do boys score higher than girls in G3?", "compare", ("G3",), "sex"),
    ("Does extra school support help G3?", "compare", ("G3",), "schoolsup"),
    ("Why are absences high?", "driver", ("absences",), None),
    ("Why is G 3 low?", "driver", ("G3",), None),
    ('Does "higher" make a difference to G3?', "compare", ("G3",), "higher"),
    ("Which school has the lowest G3?", "rank", ("G3",), "school"),
])
def test_a_word_that_looks_like_a_column_does_not_take_its_place(question, intent, target, factor):
    assert shape(read(question, NUMBERED)) == (intent, target, factor)


def test_a_possessive_names_whose_not_which_group():
    plan = read("Does mother's education affect G3?", NUMBERED)
    assert plan.factor != "guardian" and not plan.ok


def test_two_numbered_columns_are_compared_record_by_record():
    assert read("Compare G1 and G3", NUMBERED).intent == "paired"


def test_one_word_naming_two_columns_asks_which():
    df = SALES.assign(gross_revenue=SALES["revenue"], net_revenue=SALES["revenue"] * 0.9).drop(columns="revenue")
    plan = read("Why is revenue low?", df)
    assert not plan.ok and {"gross_revenue", "net_revenue"} <= set(plan.clarification["reason"].replace(",", " ").replace(".", " ").split())


def test_follow_ups_keep_what_they_do_not_mention():
    first = read("Does test preparation make a difference to math score?")
    second = read("What about reading?", parent=first.as_dict())
    assert shape(second) == ("compare", ("reading score",), "test preparation course")
    third = read("Now only for female students", parent=second.as_dict())
    assert shape(third) == ("compare", ("reading score",), "test preparation course")
    assert third.filters == [{"column": "gender", "op": "==", "value": "female"}]
