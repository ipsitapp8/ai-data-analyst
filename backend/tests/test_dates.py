"""Dates read from text: the same values as pandas' own reading, without its warning."""
import warnings

import pandas as pd
import pytest

from app.dates import parse_dates

SAMPLES = [["2025-01-31", "2025-02-28", None], ["31/01/2025", "28/02/2025"], ["01/02/2025", "13/02/2025"],
           ["Jan 5 2025", "February 6, 2025"], ["Alice", "Bob", "Carol"], ["Q1", "Q2"], ["morning", "2025-01-01"],
           ["2025-01-01", "not a date"], [None, None], [], ["", "2025-01-01"], ["10:30", "11:45"]]


@pytest.mark.parametrize("values", SAMPLES)
def test_text_is_read_as_before_and_quietly(values):
    series = pd.Series(values, dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = pd.to_datetime(series, errors="coerce")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        after = parse_dates(series)
    pd.testing.assert_series_equal(after, before)
