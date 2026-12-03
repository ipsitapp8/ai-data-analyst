"""An explicit formula over a coded column. Counting codes and measuring a real quantity stay allowed; summing or
averaging a category code or an identifier is refused with the reason -- on the Copilot, and on every route that
validates a formula against the dataset profile."""
import numpy as np
import pandas as pd
import pytest

from app import copilot, metric_engine as me, profiling

rng = np.random.default_rng(5)
N = 300
DF = pd.DataFrame({"customer_id": rng.integers(1000, 1100, N), "region_code": rng.integers(1, 6, N),
                   "grp": rng.choice([11, 12, 13, 21, 22], N), "satisfaction": rng.integers(1, 6, N),
                   "revenue": rng.gamma(2, 50, N).round(2), "units": rng.integers(1, 9, N)})
PROFILE = profiling.profile_dataframe(DF)


def problems(formula):
    return me.validate_against_profile(me.parse_formula(formula), PROFILE)


@pytest.mark.parametrize("formula", ['avg("region_code")', 'sum("region_code")', 'avg("grp")', 'median("grp")', 'avg("customer_id")',
                                     'mean("customer_id")', 'sum("customer_id") / count()'])
def test_averaging_or_summing_a_code_or_identifier_is_refused_with_a_reason(formula):
    found = problems(formula)
    assert found and "refused" in found[0] and "Count it" in found[0], found


@pytest.mark.parametrize("formula", ['count_distinct("region_code")', 'count_distinct("customer_id")', 'count("region_code")', "count()",
                                     'avg("revenue")', 'sum("revenue") / count_distinct("customer_id")', 'avg("units")',
                                     'avg("satisfaction")', 'median("satisfaction")', 'sum("units") / sum("revenue")'])
def test_counting_codes_and_measuring_real_quantities_stay_allowed(formula):
    assert problems(formula) == []


def test_the_copilot_refuses_an_explicit_average_of_a_code_and_changes_nothing():
    state = {"formula": 'avg("revenue")', "metric_label": "average revenue", "filters": [], "group_by": []}
    with pytest.raises(copilot.CopilotError) as e:
        copilot.apply_operations(state, [{"op": "set_metric", "formula": 'avg("region_code")'}], PROFILE)
    assert "region_code" in str(e.value) and "code" in str(e.value)
    new, _ = copilot.apply_operations(state, [{"op": "set_metric", "formula": 'count_distinct("region_code")'}], PROFILE)
    assert new["formula"] == 'count_distinct("region_code")'


def test_the_inquiry_route_still_counts_codes_and_reports_their_frequencies():
    from app.inquiry import engine
    plan, report = engine.plan_and_run(DF, "How many region_code are there?")
    assert plan.ok and "5 distinct region code values" in report["headline"]
    plan, report = engine.plan_and_run(DF, "What is the average region_code?")
    assert plan.ok and f"{DF.region_code.mean():.2f}" not in report["headline"]
