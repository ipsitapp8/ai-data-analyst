"""A segment with no dated rows has no time series: the analysis says so instead of crashing the whole investigation."""
import numpy as np
import pandas as pd
import pytest

from app import analysis_ops as ops, metric_engine as me
from app.profiling import profile_dataframe


def test_a_segment_without_dated_rows_is_reported_not_a_crash():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"when": pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 90, 300), unit="D"),
                       "region": rng.choice(["N", "S"], 300), "amount": rng.normal(100, 10, 300)})
    ctx = ops.AnalysisContext(formula=me.parse_formula('sum("amount")'), label="Total amount", base_filters=[],
                              time_column="when", period_a=["2026-01-01", "2026-02-01"],
                              period_b=["2026-02-01", "2026-03-01"], profile=profile_dataframe(df),
                              total_a=1.0, total_b=1.0, stamp_months=None)
    nothing = [{"column": "region", "op": "=", "value": "no such region"}]
    with pytest.raises(ops.OpError):
        ops.bucket_series(df, ctx, ctx.formula, nothing)


def test_the_segment_named_none_selects_the_blank_cells():
    """A column such as coupon_code is blank for most orders; the segment is shown as 'None' and has to select them."""
    df = pd.DataFrame({"coupon": ["A", np.nan, "B", np.nan], "x": [1, 2, 3, 4]})
    assert len(me.apply_filters(df, [{"column": "coupon", "op": "==", "value": "None"}])) == 2
    assert len(me.apply_filters(df, [{"column": "coupon", "op": "!=", "value": "None"}])) == 2
    assert len(me.apply_filters(df, [{"column": "coupon", "op": "==", "value": "A"}])) == 1
