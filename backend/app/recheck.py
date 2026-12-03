"""Independent recomputation of a headline figure straight from the dataset, with no model involved.

A KPI card is a label and a number. When the label names a calculation that can be repeated from the data alone
("Total rows", "Unique companies", "Average rating", "Total reviews", "Companies rated 4+"), this module repeats it with
plain pandas and returns the pair verification wants: the figure the run showed, and the figure recomputed here.
`verification.verify_kpi` then decides pass or fail exactly as it does for the deterministic engine.

What it does not do: guess. A label that does not name a repeatable calculation gets `error=...` ("reference not
applicable"), so the card reads "not independently verified" for that reason, never "verified". A value that disagrees
with the recomputation is reported as a mismatch (a failed check), never adjusted. Nothing here depends on an AI
provider being reachable, so an outage cannot lower the status of a figure the data can confirm.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from app import verification

_AGGS: dict[str, str] = {"average": "mean", "avg": "mean", "mean": "mean", "median": "median", "total": "sum", "sum": "sum",
                         "minimum": "min", "min": "min", "lowest": "min", "maximum": "max", "max": "max", "highest": "max"}
_SUFFIX = {"k": 1e3, "m": 1e6, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7, "b": 1e9}
_ROWS = re.compile(r"^(?:total |number of |count of )?(?:rows|records|observations|data points|entries|rows used|rows analy[sz]ed)$"
                   r"|^(?:total )?(?:row|record) count$")
_COLUMNS = re.compile(r"^(?:total |number of |count of )?(?:columns|fields|variables)$|^(?:total )?(?:column|field) count$")
_UNIQUE = re.compile(r"^(?:total |number of |count of )?(?:unique|distinct) (?P<x>.+)$|^(?:number|count) of (?:unique|distinct) (?P<y>.+)$")
_AGG = re.compile(r"^(?P<agg>average|avg|mean|median|total|sum|minimum|min|lowest|maximum|max|highest) (?:of )?(?P<x>.+)$")
_THRESHOLD = re.compile(
    r"^(?P<noun>.+?) (?:rated|scoring|scored|with(?: an?)?|having)(?: (?P<col>[a-z ]+?))? "
    r"(?:(?P<op>above|over|more than|greater than|at least|>=|>)\s*)?(?P<n>\d+(?:\.\d+)?)\s*(?P<plus>\+|or (?:more|above|higher)|and (?:above|up|over))?$")
# a generic name column stands for the entity a plural noun counts ("companies" -> `name`)
_ENTITY_COLUMNS = ("name", "title")


def _words(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.+<>=]+", " ", str(text).lower())).strip()


def _one(word: str) -> str:
    for plural, single in (("ies", "y"), ("ses", "s"), ("s", "")):
        if word.endswith(plural) and len(word) > len(plural) + 1:
            return word[: -len(plural)] + single
    return word


def _stem(text: str) -> str:
    return " ".join(_one(w) for w in _words(text).split())


def find_column(df: pd.DataFrame, phrase: str) -> str | None:
    """The one column a phrase names: the exact name, then the same name singular or plural, then one whose words all
    appear in it. None when nothing matches or more than one does (a guess is not a recomputation)."""
    wanted = _stem(phrase)
    if not wanted:
        return None
    stems = {c: _stem(c) for c in df.columns}
    for test in (lambda s: s == wanted, lambda s: set(wanted.split()) <= set(s.split())):
        hits = [c for c, s in stems.items() if test(s)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    return None


def _entity_column(df: pd.DataFrame, noun: str) -> str | None:
    column = find_column(df, noun)
    if column is not None:
        return column
    named = [c for c in df.columns if _stem(c) in _ENTITY_COLUMNS]
    return named[0] if len(named) == 1 else None


def _text_number(value: Any) -> float | None:
    """'(26.3k Reviews)' -> 26300, '1,200' -> 1200: a figure written in text, with the suffix of a rounded count."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if value == value else None
    match = re.search(r"(-?\d[\d,]*\.?\d*)\s*([a-zA-Z]+)?", str(value))
    if not match:
        return None
    try:
        number = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    word = (match.group(2) or "").lower()
    return number * _SUFFIX[word] if word in _SUFFIX else number


def _numeric(df: pd.DataFrame, column: str) -> tuple[pd.Series | None, bool]:
    """(values, rounded): the column as numbers, and whether they came from text with a rounding suffix (26.3k)."""
    series = df[column]
    if pd.api.types.is_bool_dtype(series):
        return None, False
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), False
    parsed = series.map(_text_number)
    filled = series.notna() & (series.astype(str).str.strip() != "")
    if filled.any() and parsed[filled].notna().mean() >= 0.95:
        rounded = bool(series[filled].astype(str).str.contains(r"\d\s*(?:k|m|l|lakh|lakhs|cr|crore|b)\b", case=False, regex=True).any())
        return parsed.astype(float), rounded
    return None, False


def _decimals(value: float) -> int:
    text = repr(float(value))
    if "e" in text or "." not in text:
        return 0 if float(value).is_integer() else 9
    return len(text.split(".")[1].rstrip("0")) if not text.endswith(".0") else 0


class Reference:
    """What a label names: the recomputed value, how it was computed, and how exactly the shown figure must agree."""

    def __init__(self, value: float, formula: str, exact: bool = False, limitation: str | None = None):
        self.value, self.formula, self.exact, self.limitation = value, formula, exact, limitation


def _candidates(label: str, df: pd.DataFrame) -> tuple[list[Reference], str | None]:
    """The readings of this label that pandas can compute (usually one), or the reason there are none."""
    text = _words(re.sub(r"\([^)]*\)", " ", label))
    if _ROWS.match(text):
        return [Reference(float(len(df)), "count of rows", exact=True)], None
    if _COLUMNS.match(text):
        return [Reference(float(df.shape[1]), "count of columns", exact=True)], None

    m = _UNIQUE.match(text)
    if m:
        phrase = m.group("x") or m.group("y")
        column = _entity_column(df, phrase)
        if column is None:
            return [], f"'{phrase}' does not name one column of this dataset, so the count cannot be repeated from the label."
        return [Reference(float(df[column].nunique(dropna=True)), f"count of distinct values in '{column}'", exact=True)], None

    m = _AGG.match(text)
    if m:
        column = find_column(df, m.group("x"))
        if column is None:
            return [], f"'{m.group('x')}' does not name one column of this dataset, so it cannot be repeated from the label."
        values, rounded = _numeric(df, column)
        if values is None or not values.notna().any():
            return [], f"'{column}' has no numbers to {m.group('agg')}."
        how = _AGGS[m.group("agg")]
        note = (f"The source values in '{column}' are rounded counts (such as 26.3k), so this figure is an estimate."
                if rounded else None)
        return [Reference(float(getattr(values.dropna(), how)()), f"{how} of '{column}'" + (" (parsed from text)" if values is not df[column] and not pd.api.types.is_numeric_dtype(df[column]) else ""),
                          exact=False, limitation="estimate_from_rounded_source" if note else None)], None

    m = _THRESHOLD.match(text)
    if m:
        word = (m.group("col") or "").strip()
        measure = find_column(df, word) if word else None
        if measure is None and re.search(r"\brated\b", text):
            measure = find_column(df, "rating")
        if measure is None and re.search(r"\bscor(?:ing|ed)\b", text):
            measure = find_column(df, "score")
        if measure is None:
            return [], "The label does not say which column the threshold applies to."
        values, _ = _numeric(df, measure)
        if values is None:
            return [], f"'{measure}' is not numeric."
        n = float(m.group("n"))
        op = m.group("op") or ""
        strict = op in ("above", "over", "more than", "greater than", ">")
        hit = values > n if strict else values >= n
        if not m.group("plus") and not op:
            hit = values == n
        reading = f"{measure} {'>' if strict else ('>=' if (m.group('plus') or op) else '=')} {n:g}"
        found = [Reference(float(hit.sum()), f"count of rows where {reading}", exact=True)]
        entity = _entity_column(df, m.group("noun"))
        if entity is not None:
            found.append(Reference(float(df.loc[hit.fillna(False), entity].nunique(dropna=True)),
                                   f"count of distinct '{entity}' where {reading}", exact=True))
        return found, None
    return [], "The label does not name a calculation that can be repeated from the dataset alone."


def _tolerance(shown: float, ref: Reference) -> float:
    """How closely the shown figure must match: exactly for a count; to the precision it is shown at otherwise."""
    if ref.exact:
        return 1e-9
    tolerance = max(0.5 * 10 ** -_decimals(shown), 1e-9) if _decimals(shown) < 9 else max(1e-9, abs(ref.value) * 1e-9)
    return max(tolerance, abs(ref.value) * 1e-6) if ref.limitation else tolerance


def _agrees(shown: float, ref: Reference) -> bool:
    return abs(shown - ref.value) <= _tolerance(shown, ref) + 1e-12


def structured_for(kpis: list[dict], df: pd.DataFrame | None, raw_values: dict[str, float] | None = None,
                   *, keep_unrecognised: bool = True) -> dict[str, dict]:
    """{element_id: structured} for `verification.build_evidence`, one entry per KPI.

    `raw_values` are the unrounded figures the run computed (element_id -> value); without one the displayed figure is
    parsed, so a figure shown rounded is compared at the precision it is shown. `keep_unrecognised=False` leaves out a
    figure whose label names no repeatable calculation, so another reviewer's check on it is not overwritten."""
    raw_values = raw_values or {}
    out: dict[str, dict] = {}
    for kpi in kpis:
        element = kpi.get("element_id")
        if not element:
            continue
        label, display = str(kpi.get("label", "")), str(kpi.get("value", ""))
        shown = raw_values.get(element)
        if shown is None:
            shown = verification.parse_kpi_value(display)
        spec = {"formula": label, "filters": [], "group_by": []}
        if df is None:
            out[element] = {**spec, "engine_value": shown, "reference_value": None,
                            "error": "The dataset file could not be read to recompute this figure."}
            continue
        refs, why = _candidates(label, df)
        if not refs and not keep_unrecognised:
            continue            # another reviewer (the Critic) may still cover this figure
        if not refs or shown is None:
            out[element] = {**spec, "engine_value": shown, "reference_value": None,
                            "error": why or "The figure is not a number that can be compared."}
            continue
        chosen = next((r for r in refs if _agrees(float(shown), r)), refs[0])
        out[element] = {**spec, "formula": chosen.formula, "engine_value": float(shown), "reference_value": chosen.value,
                        "error": None, "tolerance": _tolerance(float(shown), chosen),
                        "limitation": chosen.limitation if _agrees(float(shown), chosen) else None}
    return out
