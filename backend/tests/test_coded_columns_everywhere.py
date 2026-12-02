"""A code (a category stored as a number) is never averaged, on any surface: the Analyses question route, the Copilot,
the dataset profile, the correlations list. A genuine measurement beside it still is. The codes here have obvious names
(region_code, customer_id) and a vague one (grp: whole numbers with gaps, as category codes have)."""
import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace

from app import column_scale, correlations, profiling

rng = np.random.default_rng(11)
N = 300
DF = pd.DataFrame({
    "customer_id": rng.integers(1000, 1100, N), "region_code": rng.integers(1, 6, N), "grp": rng.choice([11, 12, 13, 21, 22], N),
    "dept_no": rng.integers(10, 18, N), "satisfaction": rng.integers(1, 6, N), "revenue": rng.gamma(2, 50, N).round(2),
    "units": rng.integers(1, 9, N), "visits": rng.choice([0, 1, 2, 3, 4], N)})
CODES = ["customer_id", "region_code", "grp", "dept_no"]


@pytest.mark.parametrize("column", CODES)
def test_codes_are_recognised_by_name_or_by_their_gaps(column):
    assert column_scale.classify(DF, column).kind in (column_scale.CODE, column_scale.IDENTIFIER)


@pytest.mark.parametrize("column", ["revenue", "units", "visits", "satisfaction"])
def test_measurements_counts_and_ratings_are_not_codes(column):
    assert column_scale.classify(DF, column).kind in (column_scale.CONTINUOUS, column_scale.COUNT, column_scale.ORDINAL)


def test_a_measurement_on_a_grid_of_tens_is_not_mistaken_for_codes():
    points = pd.DataFrame({"pts": rng.choice([0, 10, 20, 50, 100], N)})
    assert column_scale.classify(points, "pts").kind == column_scale.COUNT


def test_the_profile_gives_no_mean_for_codes():
    profile = profiling.profile_dataframe(DF)
    columns = profile["columns"]
    columns = {c["name"]: c for c in columns} if isinstance(columns, list) else columns
    for name in CODES:
        stats = columns[name]["stats"]
        assert not ({"mean", "median", "std"} & set(stats)), (name, stats)
        assert {"min", "max"} <= set(stats)
    assert columns["revenue"]["stats"]["mean"] is not None


def test_correlations_do_not_pair_codes():
    pairs = correlations.top_correlations(DF, min_abs=0.0)
    for pair in pairs:
        assert not {pair.get("a"), pair.get("b"), pair.get("x"), pair.get("y")} & set(CODES), pair


@pytest.mark.parametrize("question", ["What is the average region_code?", "What is the average grp?",
                                      "What is the average customer_id?", "What is the mean dept_no?"])
def test_the_copilot_does_not_average_a_code(client, question):
    ws = workspace(client, DF.to_csv(index=False).encode(), "codes.csv")
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": question, "use_model": False}, headers=ws["h"])
    assert r.status_code == 200, r.text
    text = r.json()["answer"].replace("**", "")
    column = question.rstrip("?").split()[-1]
    wrong = f"{DF[column].mean():.2f}"
    assert wrong not in text, (question, text[:400])


def test_the_copilot_still_averages_a_measurement(client):
    ws = workspace(client, DF.to_csv(index=False).encode(), "codes.csv")
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": "What is the average revenue?", "use_model": False}, headers=ws["h"])
    assert f"{DF.revenue.mean():,.2f}" in r.json()["answer"].replace("**", "")


def test_a_long_tailed_count_is_not_mistaken_for_codes():
    """Mostly small numbers with a few extreme ones (absences: 0-9 and then 60, 65, 90, once each) skips numbers too."""
    values = np.concatenate([rng.poisson(3, 300), [60, 65, 70, 90]])
    counts = pd.DataFrame({"absences": values})
    assert column_scale.classify(counts, "absences").kind != column_scale.CODE


def test_a_short_identifier_named_for_a_measurement_is_still_averaged():
    """Hours 10, 20, 30, 40 are all different like row numbers, but the name says it is a measurement."""
    hours = pd.DataFrame({"Hours": [10, 20, 30, 40]})
    assert not column_scale.is_label("Hours", column_scale.classify(hours, "Hours").kind)
    assert column_scale.is_label("customer_id", column_scale.IDENTIFIER)


def test_an_identifier_whose_numbers_look_like_years_is_still_an_identifier():
    from app.analyst.semantics import column_role
    ids = pd.DataFrame({"customer_id": np.tile(np.arange(2000, 2060), 5), "revenue": rng.gamma(2, 40, 300)})
    assert column_role(ids, "customer_id")["role"] != "year"
    assert column_scale.classify(ids, "customer_id").kind == column_scale.IDENTIFIER
    years = pd.DataFrame({"year": np.tile(np.arange(2010, 2020), 30), "sales": rng.gamma(2, 40, 300)})
    assert column_role(years, "year")["role"] == "year"
