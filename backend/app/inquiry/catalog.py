"""What a dataset holds, read once before any question is planned.

`understand(df)` classifies every column (building on app.analyst.semantics, which judges a column from its values
as well as its name), chooses how each measure may be aggregated, finds families of measures that are scored on one
scale (math / reading / writing score), derived ratios the columns support (profit margin, conversion rate), the
likely grain, which kinds of analysis are possible -- with the reason when one is not -- and example questions
made from the columns that are actually there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app import column_scale
from app.analyst import semantics
from app.analyst.data import _words
from app.inquiry import domain

MAX_DIMENSION_LEVELS = 50
MEASURE_ROLES = ("amount", "count", "measurement", "rate")
# Words in a column name that say what it records without saying what it is about: "math score" is about math.
GENERIC_TOKENS = {"score", "mark", "grade", "rating", "amount", "value", "total", "number", "num", "count", "rate",
                  "pct", "percent", "percentage", "index", "level", "id", "code", "of", "the", "per", "in", "a", "an",
                  "and", "or", "to", "by", "avg", "average", "mean", "is", "has"}
# Words that name a family of scores/results, used to find "performance" columns.
SCORE_TOKENS = {"score", "mark", "grade", "result", "points", "gpa", "rating", "performance"}
# A number so named is a measure even when it happens to count upwards from row to row.
QUANTITY_TOKENS = SCORE_TOKENS | {"revenue", "sale", "sales", "amount", "value", "total", "count", "quantity", "unit",
                                  "units", "cost", "price", "profit", "salary", "income", "spend"}
STAGE_WORDS = ["impression", "reach", "view", "visit", "session", "click", "lead", "signup", "sign", "register",
               "registration", "trial", "activation", "cart", "checkout", "application", "interview", "offer",
               "quote", "proposal", "order", "purchase", "payment", "paid", "conversion", "hire", "renewal"]


def tokens(name: str) -> list[str]:
    """'race/ethnicity' -> ['race', 'ethnicity'], 'mathScore' -> ['math', 'score']; plurals folded."""
    out = []
    for t in re.split(r"[^a-z0-9]+", _words(str(name)).lower()):
        if not t:
            continue
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
        out.append(t)
    return out


def label(name: str) -> str:
    return re.sub(r"[_]+", " ", str(name)).strip()


@dataclass
class Column:
    name: str
    kind: str                       # numeric | category | boolean | datetime | year | identifier | text | constant
    role: str                       # the semantic role (app.analyst.semantics)
    unique: int
    missing: int
    tokens: list[str]
    agg: str | None = None          # default way to summarise a measure over a group: "mean" or "sum" (for totals)
    additive: bool = False
    values: list[str] = field(default_factory=list)      # levels of a dimension, most frequent first
    positive: str | None = None     # the "yes" level of a two-level column, when it reads as one
    minimum: float | None = None
    maximum: float | None = None
    scale: str | None = None        # for a number: identifier | code | ordinal | binary | count | continuous
    scale_reason: str = ""

    def as_dict(self) -> dict:
        d = {"name": self.name, "kind": self.kind, "role": self.role, "unique": self.unique, "missing": self.missing}
        if self.scale:
            d.update(scale=self.scale, scale_reason=self.scale_reason)
        if self.agg:
            d.update(aggregation=self.agg, additive=self.additive, min=self.minimum, max=self.maximum)
        if self.values:
            d["values"] = self.values[:12]
        return d


@dataclass
class Catalog:
    rows: int
    columns: dict[str, Column]
    measures: list[str]
    dimensions: list[str]
    dates: list[str]
    identifiers: list[str]
    constants: list[str]
    families: dict[str, list[str]]          # shared token -> measures on one scale
    ratios: list[dict]                      # derived metrics the columns support
    grain: dict
    capabilities: list[dict]
    examples: list[str]
    warnings: list[str]
    domain: dict = field(default_factory=dict)     # which subject the columns point to (app.inquiry.domain)

    def col(self, name: str) -> Column:
        return self.columns[name]

    def repeating(self) -> list[str]:
        """Identifying columns whose values recur: entities with several records each."""
        return [n for n in self.identifiers if self.columns[n].unique < 0.95 * max(1, self.rows - self.columns[n].missing)]

    def as_dict(self) -> dict:
        return {"rows": self.rows, "columns": [c.as_dict() for c in self.columns.values()],
                "measures": self.measures, "dimensions": self.dimensions, "dates": self.dates,
                "identifiers": self.identifiers, "constants": self.constants,
                "families": self.families, "derived_metrics": self.ratios, "grain": self.grain,
                "capabilities": self.capabilities, "examples": self.examples, "warnings": self.warnings,
                "domain": self.domain}


def level_strings(s: pd.Series) -> pd.Series:
    """Group labels as text, missing left missing. Whole-number floats read as whole numbers (2024, not 2024.0)."""
    out = s.astype("object").where(s.notna(), None)

    def text(v):
        if v is None:
            return None
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v).strip()
    return out.map(text)


def _positive_level(values: list[str]) -> str | None:
    yes = {"yes", "y", "true", "1", "completed", "complete", "pass", "passed", "success", "active", "churned", "won"}
    no = {"no", "n", "false", "0", "none", "incomplete", "fail", "failed", "inactive", "retained", "lost",
          "not completed"}
    low = [v.lower() for v in values]
    if len(values) != 2:
        return None
    for i, v in enumerate(low):
        if v in yes and low[1 - i] not in yes:
            return values[i]
    for i, v in enumerate(low):
        if v in no and low[1 - i] not in no:
            return values[1 - i]
    return None


def _holds_dates(s: pd.Series) -> bool:
    """Text that reads as calendar dates (for a frame whose dates have not been parsed yet)."""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return False
    sample = s.dropna().astype(str).str.strip().head(200)
    if sample.empty or sample.str.match(r"\d{4}-\d{1,2}(?:-\d{1,2})?|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|"
                                        r"\d{1,2} [A-Za-z]{3,9} \d{4}|[A-Za-z]{3,9} \d{1,2},? \d{4}").mean() < 0.8:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() >= 0.8


def _column(df: pd.DataFrame, name: str) -> Column:
    s = df[name]
    if _holds_dates(s):
        return Column(name=name, kind="datetime", role="datetime", unique=int(s.nunique()), missing=int(s.isna().sum()),
                      tokens=tokens(name))
    info = semantics.column_role(df, name)
    role = info["role"]
    unique, missing = int(s.nunique(dropna=True)), int(s.isna().sum())
    col = Column(name=name, kind="text", role=role, unique=unique, missing=missing, tokens=tokens(name))
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    scale = column_scale.classify(df, name, info) if numeric and role not in ("constant", "datetime", "year", "flag") else None
    if scale:
        col.scale, col.scale_reason = scale.kind, scale.reason
    if role == "constant":
        col.kind = "constant"
    elif role == "datetime":
        col.kind = "datetime"
    elif role == "year":
        col.kind = "year"
    elif scale and scale.kind == column_scale.CODE:
        col.kind = "category"          # a label written in digits: grouped and counted, never added or averaged
    elif role == "identifier" or ((role == "person_name" or set(col.tokens) & {"id", "uuid"} and role != "datetime")
                                  and unique > MAX_DIMENSION_LEVELS):
        # "customer_id" names an entity even when it repeats: it is not a free-text column or a measure
        col.kind = "identifier"
    elif numeric and role in MEASURE_ROLES + ("flag",):
        col.kind = "boolean" if role == "flag" else "numeric"
    elif role in ("free_text", "time_of_day"):
        col.kind = "text"
    elif role == "flag":
        col.kind = "boolean"
    elif unique <= MAX_DIMENSION_LEVELS:
        col.kind = "category"
    elif unique > 0.5 * max(1, s.notna().sum()):
        col.kind = "identifier"
    else:
        col.kind = "text"
    # a small table of measurements: a number that happens to be unique per row is still a measure unless named as one
    if col.kind == "identifier" and numeric and not (semantics._code_named(name) or set(col.tokens) & {"id", "index", "row"}) \
            and not (s.dropna().is_monotonic_increasing and (s.dropna() % 1 == 0).all()
                     and not set(col.tokens) & QUANTITY_TOKENS):
        col.kind, col.role = "numeric", "measurement"
    if numeric and col.kind in ("numeric", "boolean"):
        clean = pd.to_numeric(s, errors="coerce").dropna()
        if len(clean):
            col.minimum, col.maximum = float(clean.min()), float(clean.max())
        col.additive = semantics.additive(df, name, info) and col.role != "rate" and col.scale != column_scale.ORDINAL
        col.agg = "sum" if col.additive else "mean"
    if col.kind in ("category", "boolean", "year") or (col.kind == "numeric" and 2 <= unique <= 10 and
                                                       (s.dropna() % 1 == 0).all()):
        levels = level_strings(s).dropna().value_counts()
        col.values = [str(v) for v in levels.index[:MAX_DIMENSION_LEVELS]]
        col.positive = _positive_level(col.values)
    return col


def _families(columns: dict[str, Column], measures: list[str]) -> dict[str, list[str]]:
    """Measures sharing a name token and recorded on one scale: they can be averaged into one score."""
    by_token: dict[str, list[str]] = {}
    for m in measures:
        for t in set(columns[m].tokens):
            if t not in ("id", "of", "the", "per", "in", "a", "and", "to", "by"):
                by_token.setdefault(t, []).append(m)
    out = {}
    for t, cols in by_token.items():
        if len(cols) < 2 or t not in SCORE_TOKENS:
            continue
        lows, highs = [columns[c].minimum for c in cols], [columns[c].maximum for c in cols]
        if None in lows or None in highs or min(lows) < 0 or max(highs) > 2 * max(1e-12, min(highs)):
            continue
        out[t] = cols
    return out


def _ratios(columns: dict[str, Column], measures: list[str]) -> list[dict]:
    """Derived metrics the columns support, each as a numerator and a denominator."""
    def find(*words: str, reject: tuple = ()) -> str | None:
        hits = [m for m in measures if set(columns[m].tokens) & set(words) and not set(columns[m].tokens) & set(reject)]
        return hits[0] if len(hits) == 1 else None

    out = []
    revenue = find("revenue", "sale", "turnover", reject=("unit", "price", "count", "quantity", "margin"))
    profit = find("profit", reject=("margin", "rate", "pct"))
    cost = find("cost", "expense", reject=("unit", "price", "rate"))
    has_margin = any("margin" in columns[m].tokens for m in measures)
    if revenue and not has_margin:
        if profit:
            out.append({"name": "profit margin", "words": ["margin", "profitability"], "numerator": f'sum("{profit}")',
                        "denominator": f'sum("{revenue}")', "columns": [profit, revenue], "percent": True})
        elif cost and cost != revenue:
            out.append({"name": "gross margin", "words": ["margin", "profitability"],
                        "numerator": f'sum("{revenue}") - sum("{cost}")', "denominator": f'sum("{revenue}")',
                        "columns": [revenue, cost], "percent": True})
    conversions = next((hit for word in ("conversion", "converted", "purchase", "order", "signup")
                        if (hit := find(word, reject=("rate", "value", "revenue")))), None)
    visits = find("visit", "session", "click", "lead", "visitor", "impression", reject=("rate",))
    if conversions and visits and conversions != visits and not any(
            {"conversion", "rate"} <= set(columns[m].tokens) for m in measures):
        out.append({"name": "conversion rate", "words": ["conversion", "convert"], "numerator": f'sum("{conversions}")',
                    "denominator": f'sum("{visits}")', "columns": [conversions, visits], "percent": True})
    orders = [n for n, c in columns.items() if c.kind in ("identifier", "text") and
              set(c.tokens) & {"order", "invoice", "transaction", "basket"}]
    if revenue and len(orders) == 1:
        out.append({"name": "average order value", "words": ["order value", "basket size", "aov"],
                    "numerator": f'sum("{revenue}")', "denominator": f'count_distinct("{orders[0]}")',
                    "columns": [revenue, orders[0]], "percent": False})
    return out


def _grain(df: pd.DataFrame, columns: dict[str, Column]) -> dict:
    n = len(df)
    ids = [c for c, col in columns.items() if col.kind == "identifier" and n and col.unique >= 0.999 * (n - col.missing)]
    if ids:
        return {"description": f"one row per {label(ids[0])}", "key": [ids[0]], "confidence": "high"}
    repeating = [c for c, col in columns.items() if col.kind == "identifier" and col.unique < 0.999 * n]
    dates = [c for c, col in columns.items() if col.kind == "datetime"]
    for e in repeating:
        for d in dates:
            if not df.duplicated([e, d]).any():
                return {"description": f"one row per {label(e)} per {label(d)}", "key": [e, d], "confidence": "medium"}
    if repeating:
        return {"description": f"several rows per {label(repeating[0])} (event or transaction level)",
                "key": [], "confidence": "medium"}
    return {"description": "one row per record; no identifier column says what a record is", "key": [],
            "confidence": "low"}


def _cap(cid: str, text: str, ok: bool, reason: str = "") -> dict:
    return {"id": cid, "label": text, "available": bool(ok), "reason": "" if ok else reason}


def _capabilities(c: dict) -> list[dict]:
    m, d, dates = c["measures"], c["dimensions"], c["dates"]
    date_reason = "the dataset has no date column with at least two distinct dates"
    return [
        _cap("groups", "Compare groups", m and d or len(d) >= 2, "needs a grouping column and a value to compare"),
        _cap("drivers", "Find associated factors", (len(m) >= 2 or (m and d) or len(d) >= 2),
             "needs an outcome and at least one other column"),
        _cap("relationship", "Relationships between columns", len(m) >= 2 or (m and d) or len(d) >= 2,
             "needs two usable columns"),
        _cap("controlled", "Control for other variables", m and d and len(m) + len(d) >= 3,
             "needs a measure, a grouping column and a third variable"),
        _cap("distribution", "Distributions and outliers", m, "there is no numeric measure"),
        _cap("quality", "Data quality", True),
        _cap("contribution", "Segment contributions", d and any(c["columns"][x].additive for x in m),
             "needs an additive measure (an amount or count) and a grouping column"),
        _cap("time_change", "Compare two periods", dates and m, date_reason if not dates else "there is no numeric measure"),
        _cap("trend", "Trends, seasonality and change points", dates and m,
             date_reason if not dates else "there is no numeric measure"),
        _cap("cohort", "Cohorts and retention", dates and c["repeating_ids"],
             date_reason if not dates else "needs an identifier that appears on more than one row"),
        _cap("funnel", "Funnels", c["funnel"], "no ordered stage column or stage counts were found"),
        _cap("causal", "Prove what caused something", False,
             "no analysis of recorded data can; findings are associations, and a controlled experiment would be needed"),
    ]


def funnel_stages(df: pd.DataFrame, columns: dict[str, Column]) -> dict | None:
    """A funnel recorded either as a stage column (one row per entity per stage reached, or the stage reached) or as
    count columns named after stages (visits, signups, purchases)."""
    def position(word: str) -> int | None:
        for t in tokens(word):
            # "visited", "purchased" and "signed" name the stage as much as "visit", "purchase" and "sign" do
            for form in (t, t[:-1] if t.endswith("d") else t, t[:-2] if t.endswith("ed") else t):
                if form in STAGE_WORDS:
                    return STAGE_WORDS.index(form)
        return None

    for name, col in columns.items():
        if col.kind in ("category",) and set(col.tokens) & {"stage", "step", "funnel", "event"} and 2 <= col.unique <= 12:
            pos = {v: position(v) for v in col.values}
            if all(p is not None for p in pos.values()) and len(set(pos.values())) == len(pos):
                return {"type": "stage_column", "column": name, "stages": sorted(col.values, key=pos.get),
                        "order_source": "the usual order of these stage names"}
            counts = level_strings(df[name]).value_counts()
            return {"type": "stage_column", "column": name, "stages": [str(v) for v in counts.index],
                    "order_source": "assumed from how many rows reach each stage, largest first"}
    cands = [(position(n), n) for n, c in columns.items()
             # the first stage is often 1 on every row ("visited"), so a constant number counts as a stage too
             if (c.kind in ("numeric", "boolean") or c.kind == "constant" and pd.to_numeric(df[n], errors="coerce").sum() > 0)
             and position(n) is not None
             and not set(c.tokens) & {"rate", "value", "revenue", "amount", "cost", "price", "time", "id", "pct"}]
    if len(cands) >= 3:
        cands.sort()
        names = [n for _, n in cands]
        totals = [float(pd.to_numeric(df[n], errors="coerce").sum()) for n in names]
        if all(a >= b for a, b in zip(totals, totals[1:])) and totals[0] > 0:
            return {"type": "stage_counts", "stages": names, "order_source": "the usual order of these stage names"}
    return None


_SCORE_SERIES = {"g", "grade", "exam", "test", "score", "mark", "quiz", "term", "midterm", "assessment"}


def examples_for(c: dict) -> list[str]:
    cols, m, d, dates = c["columns"], c["measures"], c["dimensions"], c["dates"]
    if not m and not d:
        return ["Are there any data-quality problems?"]
    out: list[str] = []
    levels = [x for x in d if cols[x].unique <= 12]
    family = next(iter(c["families"].values()), None)
    additive = [x for x in m if cols[x].additive]
    # of three or more numbered measures (G1, G2, G3) the last is the one people ask about, ahead of whatever is listed first
    steps = [(found.group(1).lower(), int(found.group(2)), x) for x in m
             if (found := re.fullmatch(r"([A-Za-z]{1,15}?)[ _]?(\d{1,2})", x))]
    steps = [v for v in steps if v[0] in _SCORE_SERIES]       # PAY_1 ... PAY_6 is a history, not marks leading to a final one
    stems = [stem for stem, _, _ in steps]
    last = [x for stem, _, x in sorted(steps, key=lambda v: v[1], reverse=True) if stems.count(stem) >= 3]
    main = (family[:1] if family else last or additive or m or [None])[0]
    two = next((x for x in levels if cols[x].unique == 2), None)
    many = next((x for x in levels if cols[x].unique >= 3), levels[0] if levels else None)
    if main:
        name = label(main)
        if dates and cols[main].additive:
            out += [f"Why did {name} decrease last month?",
                    f"Which {label(many)} contributed most to the change in {name}?" if many else f"Is there a trend in {name}?"]
        else:
            out.append(f"Why is {name} low?")
        out.append(f"Which factors are associated with {name}?")
        if many:
            out.append(f"Which {label(many)} has the lowest average {name}?")
        if two:
            out.append(f"Does {label(two)} make a difference to {name}?")
        other = next((x for x in m if x != main), None)
        if other:
            out.append(f"Is there a relationship between {label(other)} and {name}?")
        if cols[main].additive and many:
            out.append(f"Which {label(many)} contributes most to {name}?")
        out.append(f"Are there unusual values in {name}?")
    elif levels:
        out.append(f"Which factors are associated with {label(levels[0])}?")
    for r in c["ratios"][:1]:
        out.insert(1, f"Why did {r['name']} decrease?" if dates else f"Which factors explain differences in {r['name']}?")
    out.append("Are there any data-quality problems?")
    seen: list[str] = []
    for q in out:
        if q not in seen:
            seen.append(q)
    return seen[:7]


def finite(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """(the frame with infinite numbers made missing, {column: how many there were}); the frame itself when none."""
    found = {}
    for name in df.select_dtypes(include="number").columns:
        infinite = np.isinf(df[name].to_numpy(dtype=float, na_value=np.nan))
        if infinite.any():
            found[name] = infinite
    if not found:
        return df, {}
    out = df.copy()
    for name, infinite in found.items():
        out[name] = out[name].mask(infinite)
    return out, {str(name): int(infinite.sum()) for name, infinite in found.items()}


def understand(df: pd.DataFrame) -> Catalog:
    df, infinite = finite(df)
    columns = {str(c): _column(df, c) for c in df.columns}
    measures = [n for n, c in columns.items() if c.kind in ("numeric",) or (c.kind == "boolean" and c.minimum is not None)]
    dimensions = [n for n, c in columns.items()
                  if c.kind in ("category", "boolean", "year") and 2 <= c.unique <= MAX_DIMENSION_LEVELS]
    dates, warnings = [], [f"{k} infinite value(s) in '{n}' are treated as missing." for n, k in infinite.items()]
    for n, c in columns.items():
        if c.kind != "datetime":
            continue
        parsed = pd.to_datetime(df[n], errors="coerce", format="mixed")
        bad = int(parsed.isna().sum() - df[n].isna().sum())
        if parsed.dropna().nunique() >= 2:
            dates.append(n)
        else:
            warnings.append(f"'{n}' holds fewer than two distinct dates, so nothing can be compared over time with it.")
        if bad > 0:
            warnings.append(f"{bad} value(s) in '{n}' are not valid dates and are left out of time analyses.")
    for n, s in df.items():
        if columns[str(n)].kind in ("category", "text", "identifier") and re.search(r"date|_at$|timestamp", str(n), re.I):
            share = pd.to_datetime(s.dropna().astype(str).head(200), errors="coerce", format="mixed").notna().mean() \
                if s.notna().any() else 0
            if share < 0.8:
                warnings.append(f"'{n}' is named like a date but its values cannot be read as dates; it is not used as one.")
    identifiers = [n for n, c in columns.items() if c.kind == "identifier"]
    coded = [n for n, c in columns.items() if c.scale == column_scale.CODE]
    if coded:
        warnings.append("Read as category codes, so grouped and counted but never added or averaged: "
                        + "; ".join(f"'{n}' ({columns[n].scale_reason})" for n in coded[:6])
                        + (f"; and {len(coded) - 6} more." if len(coded) > 6 else "."))
    constants = [n for n, c in columns.items() if c.kind == "constant"]
    if constants:
        warnings.append("Columns with a single value cannot explain anything: " + ", ".join(constants[:8]) + ".")
    if len(df) < 30:
        warnings.append(f"The dataset has only {len(df)} rows, so most comparisons will be very uncertain.")
    families = _families(columns, [m for m in measures if columns[m].kind == "numeric"])
    ratios = _ratios(columns, [m for m in measures if columns[m].kind == "numeric"])
    repeating = [n for n in identifiers if columns[n].unique < 0.95 * max(1, len(df) - columns[n].missing)]
    base = {"columns": columns, "measures": measures, "dimensions": dimensions, "dates": dates,
            "identifiers": identifiers, "families": families, "ratios": ratios, "repeating_ids": repeating,
            "funnel": funnel_stages(df, columns)}
    return Catalog(rows=int(len(df)), columns=columns, measures=measures, dimensions=dimensions, dates=dates,
                   identifiers=identifiers, constants=constants, families=families, ratios=ratios,
                   grain=_grain(df, columns), capabilities=_capabilities(base), examples=examples_for(base),
                   warnings=warnings, domain=domain.detect(df))


def numbered_series(catalog: Catalog) -> list[list[str]]:
    """Numbered measures on one scale (G1, G2, G3 or test_1, test_2), each group with its highest number first."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for name in catalog.measures:
        m = re.fullmatch(r"([A-Za-z][A-Za-z _]{0,15}?)[ _]?(\d{1,2})", name)
        col = catalog.col(name)
        if m and col.kind == "numeric" and col.maximum is not None:
            groups.setdefault(m.group(1).lower(), []).append((int(m.group(2)), name))
    out = []
    for found in sorted(groups.values(), key=len, reverse=True):
        highs = [catalog.col(n).maximum for _, n in found]
        if len(found) >= 2 and max(highs) <= 2 * max(1e-12, min(highs)):
            out.append([n for _, n in sorted(found, reverse=True)])
    return out


_IDENTITY_ROWS = 3000          # rows looked at to propose a tie; every proposed tie is then confirmed on all rows
_IDENTITY_MEASURES = 120
_AGGREGATES = ("mean", "sum", "median", "max", "min")
_GROUPINGS = 20                 # grouping columns tried when looking for group-level summaries of an outcome
_MIN_PROOF = 30                 # rows needed before a perfect separation or mapping is taken to be a construction
_FLAG_PROOF = 10                # records a yes/no column must be set on before it can be taken as part of an outcome
_FLAG_PURITY, _FLAG_COVER = 0.99, 0.95


def _same_values(found: np.ndarray, recorded: np.ndarray, decimals: int) -> bool:
    """Whether a computation reproduces a column, to the number of decimals the column is recorded with."""
    ok = np.isfinite(found) & np.isfinite(recorded)
    if ok.sum() < 20 or ok.sum() < 0.9 * np.isfinite(recorded).sum():
        return False
    allowed = np.maximum(0.51 * 10.0 ** -decimals if decimals else 1e-9, 1e-9 * np.abs(recorded[ok]))
    return bool((np.abs(found[ok] - recorded[ok]) <= allowed).mean() >= 0.995)


def _decimals(values: np.ndarray) -> int:
    v = values[np.isfinite(values)][:200]
    return next((d for d in range(0, 7) if np.allclose(v, np.round(v, d), rtol=0, atol=1e-9)), 7)


def _spread_rows(n: int) -> np.ndarray:
    """Rows from the whole file, not its beginning: a file sorted or appended to differs from its first rows."""
    if n <= _IDENTITY_ROWS:
        return np.arange(n)
    even = np.linspace(0, n - 1, _IDENTITY_ROWS * 2 // 3).astype(int)
    drawn = np.random.default_rng(0).integers(0, n, _IDENTITY_ROWS // 3)
    return np.unique(np.concatenate([even, drawn]))


class _Columns:
    """The numeric columns, read once: all rows for confirming a tie, a spread of rows for proposing one."""

    def __init__(self, df: pd.DataFrame):
        self.df, self.rows, self._all = df, _spread_rows(len(df)), {}

    def all(self, column: str) -> np.ndarray:
        if column not in self._all:
            self._all[column] = pd.to_numeric(self.df[column], errors="coerce").to_numpy(float)
        return self._all[column]

    def some(self, column: str) -> np.ndarray:
        return self.all(column)[self.rows]


def computed_from(df: pd.DataFrame, catalog: Catalog, target: str) -> dict[str, tuple[str, list[str]]]:
    """{column: (how it is computed, its inputs)} for arithmetic ties between `target` and other numeric columns, found
    from the values alone: a restatement on another scale, a row-wise maximum, minimum, total or mean of a numbered
    series, a series member rescaled between two columns, one column being the sum, product or quotient of two others,
    or a weighted sum of several. The computed column of a tie between several is the one the dataset lists last.

    Ties are proposed from rows spread over the file and reported only when they hold on all of it."""
    names = [c for c in catalog.measures if catalog.col(c).kind == "numeric"][:_IDENTITY_MEASURES]
    if target not in names:
        return {}
    cols = _Columns(df)
    data = {c: cols.some(c) for c in names}
    varies = {c for c in names if len(np.unique(data[c][np.isfinite(data[c])])) >= 5}
    if target not in varies:
        return {}
    places = {c: _decimals(data[c]) for c in names}
    order = {c: i for i, c in enumerate(df.columns)}
    out: dict[str, tuple[str, list[str]]] = {}
    t = data[target]
    others = [c for c in names if c != target and c in varies]

    def holds(compute, result: str, inputs: list[str]) -> bool:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return _same_values(compute(*[cols.some(c) for c in inputs]), data[result], places[result]) \
                and _same_values(compute(*[cols.all(c) for c in inputs]), cols.all(result), places[result])

    def straight(a: np.ndarray, b: np.ndarray) -> bool:
        ok = np.isfinite(a) & np.isfinite(b)
        return bool(ok.sum() >= 20 and np.std(b[ok]) and np.std(a[ok]) and abs(np.corrcoef(a[ok], b[ok])[0, 1]) > 1 - 1e-9)

    for c in others:                                            # a restatement of the same figure
        if straight(t, data[c]) and straight(cols.all(target), cols.all(c)):
            later, earlier = (c, target) if order[c] > order[target] else (target, c)
            out[c] = (f"{later} is {earlier} on another scale", [target])      # neither explains the other

    series = [s for s in numbered_series(catalog) if len(s) >= 3 and target in s]
    for members in series:                                      # row-wise summaries of a series the target belongs to
        summaries = {}
        for word, fn in (("largest", np.max), ("smallest", np.min), ("total", np.sum), ("mean", np.mean)):
            def across(*block, fn=fn):
                stacked = np.column_stack(block)
                full = np.isfinite(stacked).all(axis=1)
                values = np.full(len(stacked), np.nan)
                values[full] = fn(stacked[full], axis=1)
                return values
            for c in others:
                if c not in members and holds(across, c, list(members)):
                    out[c] = (f"{c} is the {word} of {members[-1]} to {members[0]} in each row", list(members))
                    summaries[word] = c
        if {"largest", "smallest"} <= set(summaries):
            def scaled(value, low, high):
                return np.where(high > low, (value - low) / (high - low), np.nan)
            used = [target, summaries["smallest"], summaries["largest"]]
            for c in others:
                if c not in out and np.nanmax(np.abs(cols.all(c))) <= 1.000001 and holds(scaled, c, used):
                    out[c] = (f"{c} is {target} rescaled between {summaries['smallest']} and {summaries['largest']}", used)

    rest = [c for c in others if c not in out]
    head = {c: data[c][:: max(1, len(cols.rows) // 60)] for c in rest + [target]}
    operations = (("+", np.add, "the sum of {} and {}"), ("*", np.multiply, "{} times {}"), ("/", np.divide, "{} divided by {}"))
    tied: set[str] = set()
    for i, a in enumerate(rest):
        for b in rest[i + 1:]:
            trio = sorted([target, a, b], key=order.get)
            last, x, y = trio[2], trio[0], trio[1]
            for symbol, op, words in operations:
                pairs = ((x, y), (y, x)) if symbol == "/" else ((x, y),)
                # a difference is a sum read the other way round, so the last column is tried as each side of one
                layouts = [(last, p, q) for p, q in pairs]
                if symbol == "+":
                    layouts += [(x, y, last), (y, x, last)]
                for result, p, q in layouts:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        if not _quick(op(head[p], head[q]), head[result], places[result]) or not holds(op, result, [p, q]):
                            continue
                    if result == last:
                        how, computed, inputs = f"{last} is " + words.format(p, q), last, [p, q]
                    else:                                       # result = p + last, so last = result - p
                        how, computed, inputs = f"{last} is {result} minus {p}", last, [result, p]
                    tied |= {a, b}
                    if computed != target:
                        out.setdefault(computed, (how, inputs))
                    else:
                        for other in inputs:
                            out.setdefault(other, (how, []))     # an input of the target: tied to it, not computed from it
    for column, how, inputs in _weighted_sums(cols, data, places, [c for c in names if c in varies], target,
                                              set(out) | tied):
        listed_last = max([column, *inputs], key=order.get)
        if listed_last != target and column == listed_last:
            out.setdefault(column, (how, inputs))
        elif column == target and listed_last == target:
            for other in inputs:
                out.setdefault(other, (how, []))
    return out


def _weighted_sums(cols: _Columns, data: dict, places: dict, names: list[str], target: str, explained: set[str]):
    """(column, how, inputs) for a column that is exactly a weighted sum of three or more others (or of two with weights
    other than one), where `target` is the column or one of the inputs."""
    names = names[:40]                       # each is regressed on the rest; wider files are checked on their first 40
    if target not in names or len(names) < 3:
        return
    matrix = np.column_stack([data[c] for c in names])
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    if len(matrix) < max(30, 3 * len(names)):
        return
    index = {c: i for i, c in enumerate(names)}

    def fit(column: str, inputs: list[str]):
        design = np.column_stack([matrix[:, [index[c] for c in inputs]], np.ones(len(matrix))])
        weights = np.linalg.lstsq(design, matrix[:, index[column]], rcond=None)[0]
        return weights if _same_values(design @ weights, matrix[:, index[column]], places[column]) else None

    for column in [c for c in names if c not in explained]:
        inputs = [c for c in names if c != column and (column == target or c not in explained)]
        if len(inputs) < 2 or fit(column, inputs) is None:
            continue
        for candidate in list(inputs):                          # the fewest columns that still reproduce it
            fewer = [c for c in inputs if c != candidate]
            if candidate != target and fewer and fit(column, fewer) is not None:
                inputs = fewer
        weights = fit(column, inputs)
        if len(inputs) < 2 or (column != target and target not in inputs) or weights is None:
            continue
        if column != target and fit(column, [c for c in inputs if c != target]) is not None:
            continue                                            # the target is not needed to reproduce it
        stacked = np.column_stack([cols.all(c) for c in inputs] + [np.ones(len(cols.df))])
        if _same_values(stacked @ weights, cols.all(column), places[column]):
            shown = ", ".join(inputs)
            yield column, f"{column} is a weighted sum of {shown}", inputs


def derived_values(df: pd.DataFrame, catalog: Catalog, target: str) -> dict[str, tuple[str, list[str]]]:
    """{column: (how it follows from `target`, [target])} for ties that are not arithmetic between numbers: a band or a
    yes/no cut of a numeric outcome, a summary of the outcome over a group of records, a recoding of a categorical
    outcome, and a number whose cut-off decides a two-valued outcome. Each is confirmed on all rows."""
    if target not in df.columns or len(df) < _MIN_PROOF:
        return {}
    out: dict[str, tuple[str, list[str]]] = _component_flags(df, catalog, target)
    numeric = {c for c in catalog.columns if catalog.col(c).kind == "numeric"}
    labelled = [c for c in catalog.dimensions if c != target and catalog.col(c).kind in ("category", "boolean")]
    if target in numeric:
        values = pd.to_numeric(df[target], errors="coerce")
        for c in labelled + [c for c in catalog.measures if c in numeric and c != target and 2 <= catalog.col(c).unique <= 10]:
            cut = _cuts(values, df[c])
            if cut is not None:
                out[c] = (f"{c} is a banding of {target}: its values cover separate ranges of it that meet end to end ({cut})",
                          [target])
        groupings = [g for g in catalog.dimensions + catalog.identifiers if g != target and g in df.columns
                     and 2 <= df[g].nunique() <= len(df) // 3][:_GROUPINGS]
        cols = _Columns(df)
        candidates = [c for c in catalog.measures if c in numeric and c != target and c not in out]
        for g in groupings:
            grouped = values.groupby(df[g])
            for how in _AGGREGATES:
                summary = grouped.transform(how).to_numpy(float)
                if len(np.unique(summary[np.isfinite(summary)])) < 2:
                    continue
                for c in candidates:
                    if c in out or c == g:
                        continue
                    places = _decimals(cols.some(c))
                    if _same_values(summary[cols.rows], cols.some(c), places) and _same_values(summary, cols.all(c), places):
                        out[c] = (f"{c} is the {how} of {target} for each {g}, so it contains the outcome", [target])
    else:
        outcome = df[target]
        if not 2 <= outcome.nunique() <= 10:
            return out
        for c in labelled:
            pairs = df[[target, c]].dropna()
            if len(pairs) >= _MIN_PROOF and 2 <= pairs[c].nunique() <= outcome.nunique() \
                    and (pairs.groupby(target)[c].nunique() == 1).all():
                out[c] = (f"{c} follows from {target}: every value of {target} has exactly one value of {c}", [target])
        for c in (c for c in catalog.measures if c in numeric and c != target):
            cut = None if c in out else _cuts(pd.to_numeric(df[c], errors="coerce"), outcome)
            if cut is not None:
                out[c] = (f"{target} is decided by a cut-off on {c} ({cut}), so {c} cannot explain it", [target])
    return out


def _component_flags(df: pd.DataFrame, catalog: Catalog, target: str) -> dict[str, tuple[str, list[str]]]:
    """Yes/no columns that between them make up a two-valued outcome, as separate failure types make up "failure": each,
    when set, all but always goes with the outcome's rarer value, and together they account for nearly every such record.
    One column that merely predicts the outcome well does not meet this."""
    outcome = df[target]
    counts = outcome.value_counts()
    if len(counts) != 2 or counts.iloc[1] >= counts.iloc[0]:
        return {}
    rare = outcome == counts.index[1]
    parts: dict[str, pd.Series] = {}
    for c, column in catalog.columns.items():
        if c == target or c not in df.columns or column.kind == "identifier" or column.unique != 2:
            continue
        values = df[c].value_counts()
        if len(values) != 2 or values.iloc[1] >= values.iloc[0]:
            continue
        flag = df[c] == values.index[1]
        known = flag & outcome.notna()
        if known.sum() >= _FLAG_PROOF and rare[known].mean() >= _FLAG_PURITY:
            parts[c] = flag
    if len(parts) < 2:
        return {}
    covered = float(np.logical_or.reduce([f.to_numpy() for f in parts.values()])[rare.to_numpy()].mean())
    if covered < _FLAG_COVER:
        return {}
    named = ", ".join(parts)
    return {c: (f"{c} is one of the flags that make up {target}: when it is set, {target} is {counts.index[1]}, and together "
                f"{named} account for {covered:.0%} of those records", [target]) for c in parts}


def _cuts(values: pd.Series, bands: pd.Series) -> str | None:
    """Whether the labels cut a number into ranges that do not overlap and leave next to no space between them, as a
    rule applied to the number does and two naturally different groups of records do not. Returns the cut-offs."""
    both = values.notna() & bands.notna()
    x, k = values[both], bands[both]
    if len(x) < _MIN_PROOF or not 2 <= k.nunique() <= 20:
        return None
    ranges = x.groupby(k.astype(str)).agg(["min", "max", "count"]).sort_values("min")
    if (ranges["count"] < 5).any() or x.nunique() < max(8, 3 * len(ranges)):
        return None
    gaps = ranges["min"].to_numpy()[1:] - ranges["max"].to_numpy()[:-1]
    if (gaps <= 0).any():
        return None
    distinct = np.unique(x.to_numpy(float))
    usual = float(np.median(np.diff(distinct)))
    allowed = max(3 * usual, 0.01 * float(distinct[-1] - distinct[0]))
    if (gaps > allowed).any():
        return None
    return ", ".join(f"{v:,.6g}" for v in ranges["min"].to_numpy()[1:])


def _quick(found: np.ndarray, recorded: np.ndarray, decimals: int) -> bool:
    """A cheap first look at a few rows before comparing every one."""
    ok = np.isfinite(found) & np.isfinite(recorded)
    if ok.sum() < 5:
        return False
    allowed = np.maximum(0.51 * 10.0 ** -decimals if decimals else 1e-9, 1e-9 * np.abs(recorded[ok]))
    return bool((np.abs(found[ok] - recorded[ok]) <= allowed).mean() >= 0.95)


def series_columns(catalog: Catalog) -> list[str]:
    """The largest numbered series, if there is one."""
    found = numbered_series(catalog)
    return found[0] if found else []

