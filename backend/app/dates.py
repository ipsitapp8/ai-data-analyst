"""Reading a column of text as dates."""
from __future__ import annotations

import pandas as pd
from pandas.tseries.api import guess_datetime_format


def parse_dates(values: pd.Series) -> pd.Series:
    """`pd.to_datetime(values, errors="coerce")`, saying how the text is to be read.

    pandas takes one format from the first value when that value shows one, and otherwise reads each value on its own,
    warning that it had to. The same two readings are chosen here explicitly, so the result is unchanged and there is
    nothing to warn about."""
    first = next((v for v in values if pd.notna(v)), None)
    if isinstance(first, str) and guess_datetime_format(first) is None:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    return pd.to_datetime(values, errors="coerce")


def period_stamp_months(values: pd.Series) -> int | None:
    """How many months one record stands for when a date column stamps whole periods by their first day (monthly,
    quarterly or yearly figures); None for anything else. Such a record covers its whole period: figures dated
    1 December are December's, so the data runs to 31 December, and a month is compared with a month, not by its days."""
    stamps = pd.to_datetime(values, errors="coerce").dropna()
    if stamps.empty:
        return None
    days = stamps.dt.normalize().drop_duplicates().sort_values()
    if len(days) < 3 or (days.dt.day != 1).any():
        return None
    steps = (days.dt.year * 12 + days.dt.month).diff().dropna()
    step = int(steps.median())
    return step if step >= 1 and float((steps == step).mean()) >= 0.9 else None
