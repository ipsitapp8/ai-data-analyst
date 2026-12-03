"""The headline figures of an inquiry computed a second time, from the CSV with the standard library, so a
published figure never rests on one implementation. A check that cannot be recomputed returns (None, reason)."""
from __future__ import annotations

import csv
import math
import re
import statistics

from app import metric_engine as me
from app.inquiry import money

_MISSING = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
            "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}


def _number(text: str | None) -> float | None:
    if text is None or text.strip() in _MISSING:
        return None
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _label(text: str | None) -> str | None:
    if text is None or text in _MISSING:
        return None
    value = text.strip()
    try:
        number = float(value)
    except ValueError:
        return value
    return str(int(number)) if number.is_integer() else value


def _matches(row: dict, f: dict) -> bool:
    text = _label(row.get(f["column"]))
    wanted = f["value"] if isinstance(f["value"], list) else [f["value"]]
    wanted = {_label(str(v)) for v in wanted}
    if f["op"] in ("==", "in"):
        return text in wanted
    if f["op"] in ("!=", "not_in"):
        return text not in wanted
    raise me.ReferenceNotApplicable(f"the filter operator {f['op']} is not recomputed here")


def _rows(path: str, filters: list[dict], calculated: dict | None = None):
    """The file's rows, with a calculated column worked out for each from the cells as written."""
    derived = bool(calculated and calculated.get("derive"))
    tree = money.row_tree(calculated["formula"]) if calculated and not derived else None
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        if derived:            # a figure that needs the record before it: the whole file is read, in date order
            rows = _with_derived(list(rows), calculated)
        for row in rows:
            if tree is not None:
                value = me._ref_row(tree, row)
                row[calculated["column"]] = "" if value is None else repr(value)
            if all(_matches(row, f) for f in filters):
                yield row


def _prices(rows: list[dict], date: str, price: str, asset: str | None) -> dict:
    """{asset: [(moment, price, row)] in date order} for the rows that have both a date and a positive price."""
    series: dict = {}
    for row in rows:
        when, value = me._ref_date((row.get(date) or "").strip()), _number(row.get(price))
        if when is None or value is None or value <= 0:
            continue
        series.setdefault(_label(row.get(asset)) if asset else "", []).append((when, value, row))
    for found in series.values():
        found.sort(key=lambda item: item[0])
    return series


def _with_derived(rows: list[dict], calculated: dict) -> list[dict]:
    column = calculated["column"]
    for row in rows:
        row[column] = ""
    for found in _prices(rows, calculated["date"], calculated["price"], calculated.get("asset")).values():
        peak, before = None, None
        for _, value, row in found:
            peak = value if peak is None else max(peak, value)
            if calculated["derive"] == "drawdown":
                row[column] = repr((value / peak - 1) * 100)
            elif before is not None:
                row[column] = repr((value / before - 1) * 100)
            before = value
    return rows


def _market(path: str, filters: list[dict], check: dict) -> tuple[float | None, str | None]:
    asset = check.get("asset")
    rows = list(_rows(path, filters))
    series = _prices(rows, check["date"], check["columns"][0], asset[0] if asset else None)
    found = series.get(asset[1] if asset else "")
    if not found or len(found) < 3:
        return None, "too few prices"
    prices = [v for _, v, _ in found]
    if check["measure"] == "return":
        return (prices[-1] / prices[0] - 1) * 100, None
    if check["measure"] == "mean":
        return statistics.fmean([b / a - 1 for a, b in zip(prices, prices[1:])]) * 100, None
    if check["measure"] == "volatility":
        return statistics.stdev([b / a - 1 for a, b in zip(prices, prices[1:])]) * 100, None
    peak, worst = prices[0], 0.0
    for value in prices:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst * 100, None


def _in_group(row: dict, check: dict) -> bool:
    return not check.get("group") or _label(row.get(check["group"][0])) == check["group"][1]


def _per_row(row: dict, spec: dict) -> float | None:
    """The target's value on one row: a column, the mean of several, or 1/0 for membership of a level or for being
    past a threshold."""
    if spec.get("op"):
        value = _number(row.get(spec["columns"][0]))
        if value is None:
            return None
        limit = spec["threshold"]
        return float({"<": value < limit, "<=": value <= limit, ">": value > limit, ">=": value >= limit}[spec["op"]])
    if spec.get("level") is not None:
        text = _label(row.get(spec["columns"][0]))
        return None if text is None else float(text == spec["level"])
    values = [_number(row.get(c)) for c in spec["columns"]]
    if any(v is None for v in values):
        return None
    return sum(values) / len(values)


def _ranks(values: list[float]) -> list[float]:
    """Ranks from 1, equal values sharing the middle of the places they take."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or values[order[end]] != values[order[start]]:
            for i in order[start:end]:
                out[i] = (start + end + 1) / 2
            start = end
    return out


def _moment(text: str):
    """A date as written, or a year written alone."""
    text = str(text).strip()
    return me._ref_date(f"{text[:4]}-01-01" if re.fullmatch(r"(?:19|20)\d\d(?:\.0+)?", text) else text)


def _in_stretch(row: dict, column: str, bounds: list[dict]) -> bool:
    when = _moment(row.get(column) or "")
    if when is None:
        return False
    return me._ref_date(bounds[0]["value"]) <= when < me._ref_date(bounds[1]["value"])


def compute(path: str, check: dict) -> tuple[float | None, str | None]:
    """(the value, None), or (None, why it cannot be recomputed)."""
    try:
        filters = check.get("filters") or []
        kind = check["type"]
        calculated = check.get("calculated")
        if kind == "ratio":
            top = me.reference_evaluate(path, check["numerator"], filters)["value"]
            bottom = me.reference_evaluate(path, check["denominator"], filters)["value"]
            if top is None or not bottom:
                return None, "the ratio has no value"
            return top / bottom * check.get("scale", 1), None
        if kind == "rows":
            return float(sum(1 for r in _rows(path, filters, calculated) if _in_group(r, check))), None
        if kind == "distinct":
            column = check["columns"][0]
            seen = {_label(r.get(column)) for r in _rows(path, filters, calculated) if _in_group(r, check)}
            return float(len(seen - {None})), None
        if kind == "market":
            return _market(path, filters, check)
        if kind == "gap":
            actual, budget = check["columns"]
            gaps = []
            for r in _rows(path, filters, calculated):
                a, b = _number(r.get(actual)), _number(r.get(budget))
                if a is not None and b is not None and _in_group(r, check):
                    gaps += [a, -b]
            return (math.fsum(gaps), None) if gaps else (None, "no complete record")
        if kind == "values":
            return float(sum(1 for r in _rows(path, filters, calculated) if _per_row(r, check) is not None)), None
        if kind in ("mean", "sum", "median", "min", "max"):
            values = []
            for r in _rows(path, filters, calculated):
                if check.get("group") and _label(r.get(check["group"][0])) != check["group"][1]:
                    continue
                v = _per_row(r, check)
                if v is not None:
                    values.append(v)
            if not values:
                return None, "no rows with a value"
            fn = {"mean": lambda x: math.fsum(x) / len(x), "sum": math.fsum, "median": statistics.median, "min": min,
                  "max": max}[kind]
            scale = 100 if check.get("percent") else 1
            return float(fn(values)) * scale, None
        if kind == "period":           # one stretch of the calendar: the rows dated inside it, summed or averaged
            column = check["time_column"]
            bounds = [{"column": column, "op": ">=", "value": check["start"]}, {"column": column, "op": "<", "value": check["end"]}]
            values = []
            for r in _rows(path, filters, calculated):
                if _in_stretch(r, column, bounds):
                    v = _per_row(r, check)
                    if v is not None:
                        values.append(v)
                elif r.get(column, "").strip() not in _MISSING and _moment(r[column]) is None:
                    return None, f"the dates in '{column}' are written in a way this check does not read"
            if not values and check["agg"] != "sum":
                return None, "no rows with a value"
            total = math.fsum(values)
            value = total / len(values) if check["agg"] == "mean" else total / check.get("per", 1)
            return value * (100 if check.get("percent") else 1), None
        if kind == "difference":
            gaps = []
            for r in _rows(path, filters, calculated):
                a, b = _per_row(r, check["a"]), _per_row(r, check["b"])
                if a is not None and b is not None:
                    gaps.append(a - b)
            return (math.fsum(gaps) / len(gaps), None) if gaps else (None, "no complete pair")
        if kind == "correlation":
            xs, ys = [], []
            for r in _rows(path, filters, calculated):
                x, y = _per_row(r, check["x"]), _per_row(r, check["y"])
                if x is not None and y is not None:
                    xs.append(x)
                    ys.append(y)
            if len(xs) < 2:
                return None, "fewer than two complete rows"
            if check.get("ranks"):
                xs, ys = _ranks(xs), _ranks(ys)
            mx, my = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
            sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
            sxx, syy = math.fsum((x - mx) ** 2 for x in xs), math.fsum((y - my) ** 2 for y in ys)
            return (sxy / math.sqrt(sxx * syy), None) if sxx > 0 and syy > 0 else (None, "a column does not vary")
        return None, f"no reference for '{kind}'"
    except (me.ReferenceNotApplicable, OSError, UnicodeDecodeError, csv.Error, KeyError) as e:
        return None, f"{type(e).__name__}: {e}"
