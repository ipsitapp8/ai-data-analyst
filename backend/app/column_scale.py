"""What the numbers in a numeric column stand for.

A column of numbers can hold category codes (reason 0-28, month 1-12), the steps of an ordered scale (education 1-4),
counts, measurements, or identifiers. A code is a label written in digits: adding, averaging or correlating it says
nothing about the records.

Judged from the column's name together with its values. A column is read as codes only when both say so -- whole
numbers, few of them, repeating, under a name that says it classifies something or marks a place in the calendar.
Nothing is read as codes from the values alone, so a small count ("failures", 0-3) stays a count.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.analyst.semantics import _code_named, _tokens, column_role

IDENTIFIER, CODE, ORDINAL, BINARY, COUNT, CONTINUOUS = "identifier", "code", "ordinal", "binary", "count", "continuous"
UNCLEAR = "unclear"           # a few consecutive whole numbers under a name that says nothing about what they are
MAX_CODES = 50                  # more different values than this cannot be compared group by group
MAX_STEPS = 11                  # an ordered scale has few steps (0-10 at most)

# Words that say a column sorts records into kinds.
_CLASSIFIES = {"reason", "type", "category", "class", "code", "kind", "mode", "method", "source", "cause", "diagnosis",
               "disposition", "specialty", "speciality", "occupation", "job", "department", "dept", "region", "zone",
               "district", "city", "state", "country", "branch", "store", "channel", "segment", "cluster", "group",
               "product", "brand", "supplier", "vendor", "marital", "marriage", "sex", "gender", "race", "ethnicity",
               "religion", "language", "color", "colour", "zip", "zipcode", "postcode", "pincode", "postal", "status"}
# Of those, the ones that still mean a kind when the name also ends in "id" (admission_type_id, but not customer_id).
_KINDS_WITH_ID = {"reason", "type", "category", "class", "disposition", "source", "status", "method", "mode", "diagnosis"}
_ORDERED = {"level", "grade", "rating", "rank", "stars", "star", "satisfaction", "priority", "severity", "stage", "tier",
            "band", "bracket", "education", "quality", "health", "frequency", "likert", "agreement"}
# Words that say a column measures or counts something, whatever else it is named.
_QUANTITY = {"n", "num", "number", "nbr", "count", "cnt", "qty", "quantity", "total", "sum", "amount", "amt", "value",
             "cost", "costs", "price", "expense", "expenses", "revenue", "sales", "salary", "income", "fee", "spend",
             "profit", "balance", "rate", "pct", "percent", "percentage", "ratio", "share", "score", "scores", "points",
             "mark", "marks", "age", "size", "length", "width", "height", "weight", "distance", "duration", "time", "days",
             "hours", "minutes", "seconds", "months", "years", "weeks", "visits", "calls", "units", "items", "per",
             "avg", "average", "mean", "load", "temperature", "speed"}
_SCORED = {"score", "scores", "mark", "marks"}
# Names of things that are measured on a numeric scale, however few distinct values a sample shows.
_MEASURE_NAMES = {"temperature", "temp", "pressure", "level", "reading", "dose", "speed", "load", "voltage", "humidity",
                  "rainfall", "yield", "depth", "volume", "area", "density", "frequency"}
_ELAPSED = {"since", "tenure", "duration", "contract", "term", "count", "number", "num", "n", "total", "per", "last",
            "previous", "active", "employed", "inactive", "remaining"}


@dataclass(frozen=True)
class Scale:
    kind: str
    reason: str


def classify(df: pd.DataFrame, column, role: dict | None = None) -> Scale | None:
    """The scale of a numeric column, or None for a column that is not numeric or holds nothing."""
    s = df[column]
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return None
    values = s.to_numpy(dtype=float, na_value=np.nan)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    distinct = np.unique(values)
    n, low, high = len(distinct), float(distinct[0]), float(distinct[-1])
    role = role or column_role(df, column)
    words = _tokens(column)
    if not bool(np.all(distinct == np.round(distinct))):
        return Scale(CONTINUOUS, "has fractional values")
    few = n <= MAX_CODES and len(values) >= 2 * n
    span = f"{n} different whole numbers from {low:g} to {high:g}"
    calendar = _calendar(words, n, low, high)
    if calendar and few and n > 2:
        return Scale(CODE, f"{span} marking {calendar}")
    quantity = words & _QUANTITY
    kinds = words & _CLASSIFIES
    identified = role["role"] == "identifier"
    if "id" in words or "ids" in words:
        kinds = words & _KINDS_WITH_ID
    if few and n > 2 and kinds and not quantity and not words & {"band", "bracket", "level"}:
        return Scale(CODE, f"{span} under a name that sorts records into kinds ('{sorted(kinds)[0]}')")
    if identified or (_code_named(column) and n > MAX_CODES):
        return Scale(IDENTIFIER, "named like an identifier")
    # whatever the column is called: a handful of whole-number levels with gaps between them (11, 12, 13, 21, 22) is how
    # category codes look (each level well populated); a count or a rating runs through its values without skipping, and a
    # long-tailed count has rare extreme levels (one record with 90)
    if few and 2 < n <= 12 and low >= 0 and (high - low + 1) > 2 * n and not quantity and not words & _ORDERED \
            and np.unique(values, return_counts=True)[1].min() >= max(3, 0.02 * len(values)) \
            and np.gcd.reduce(np.diff(distinct).astype(int)) == 1:      # levels on a common grid (0, 10, 20, 50) are a measure, not codes
        return Scale(CODE, f"{span}, skipping numbers between them as category codes do")
    if n == 2:
        return Scale(BINARY, "two values")
    ordered = words & _ORDERED
    binned = words & {"group", "band", "bracket"} and quantity
    if few and n <= MAX_STEPS and (binned or (ordered and not quantity - {"score", "scores", "mark", "marks"})):
        name = sorted(ordered or words & {"group", "band", "bracket"})[0]
        return Scale(ORDINAL, f"{span} under a name that orders them ('{name}')")
    if n > MAX_CODES:
        return Scale(CONTINUOUS if low < 0 else COUNT, f"{n:,} different whole numbers")
    run = n >= 3 and high - low + 1 == n                         # 1, 2, 3, 4: no skipped numbers
    if few and run and n <= MAX_STEPS and low >= 0 and words & _SCORED and not quantity - _SCORED:
        return Scale(ORDINAL, f"{span} under a score name: a short whole-number scale, read as ordered steps")
    if few and run and n <= MAX_STEPS and low >= 0 and not quantity and not kinds and not ordered and not calendar \
            and not words & _MEASURE_NAMES \
            and not any(len(w) > 3 and w.endswith('s') and not w.endswith('ss') for w in words):    # a plural noun (failures, absences) counts things
        return Scale(UNCLEAR, f"{span}; the name does not say whether they are ratings, counts or category codes")
    return Scale(COUNT, span)


def _calendar(words: set[str], n: int, low: float, high: float) -> str | None:
    """Which calendar position a column of small whole numbers marks, if its name and range both say so."""
    if words & _ELAPSED or low < 0:
        return None
    if "month" in words and high <= 12:
        return "months of the year"
    if words & {"season", "seasons"} and high <= 4:
        return "seasons"
    if "quarter" in words and high <= 4:
        return "quarters of the year"
    if (words & {"weekday", "dayofweek", "dow"} or {"day", "week"} <= words) and high <= 7:
        return "days of the week"
    if words == {"day"} and low >= 1 and high <= 31 and n >= 20:
        return "days of the month"
    if "hour" in words and high <= 23 and n >= 12 and not words & {"worked", "work"}:
        return "hours of the day"
    return None


def codes(df: pd.DataFrame) -> dict[str, str]:
    """{column: why} for every numeric column that holds category codes."""
    found = {}
    for c in df.columns:
        scale = classify(df, c)
        if scale is not None and scale.kind == CODE:
            found[c] = scale.reason
    return found


def is_label(name: str, kind: str | None) -> bool:
    """Whether sums and averages of this column must be refused. A code always; an identifier only when its NAME says so
    (customer_id, zip_code, order_no): a short column of whole numbers that happen to be all different (hours 10, 20, 30, 40)
    looks like an identifier by its values alone, and refusing to average a real measurement is the worse mistake."""
    return kind == CODE or (kind == IDENTIFIER and _code_named(name))
