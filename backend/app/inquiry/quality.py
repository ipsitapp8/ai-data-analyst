"""Whether the data can be trusted: missing values, duplicates, invalid and inconsistent values, unexpected types,
dates, constant columns. Structural checks reuse app.data_quality; nothing is changed in the data."""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

from app import data_quality
from app.inquiry.catalog import label
from app.inquiry.describe import _impossible
from app.inquiry.study import Study, num, say, stated_figures

MAX_LISTED = 8


def _variants(s: pd.Series) -> list[list[str]]:
    """Spellings that differ only in capitals, spacing or punctuation ('North', 'north ', 'NORTH')."""
    values = s.dropna().astype(str)
    groups: dict[str, set] = {}
    for v in values.unique()[:5000]:
        key = re.sub(r"[\s_\-.]+", "", v).lower()
        if key:
            groups.setdefault(key, set()).add(v)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def quality(study: Study) -> None:
    df, catalog = study.full, study.catalog
    rows = len(df)
    snapshot = data_quality.build_snapshot(df)
    issues: list[list] = []          # [severity, check, column, detail]

    def issue(severity: str, check: str, column: str | None, detail: str) -> None:
        issues.append([severity, check, column or "(whole table)", detail])

    for f in data_quality.single_version_findings(snapshot, data_quality.default_thresholds()):
        if f["check"] != "freshness":
            issue(f["severity"], "duplicate rows", f["column"], f["message"])
    duplicates = int(df.duplicated().sum()) if rows else 0
    if duplicates and not any(i[1] == "duplicate rows" for i in issues):
        issue("note", "duplicate rows", None, f"{say(duplicates)} row(s) repeat another row exactly.")

    missing_rows = []
    for c in df.columns:
        k = int(df[c].isna().sum())
        if df[c].dtype == object:
            k += int((df[c].dropna().astype(str).str.strip() == "").sum())
        if k:
            share = k / rows * 100
            missing_rows.append([str(c), k, share])
            issue("high" if share >= 20 else "warn" if share >= 5 else "note", "missing values", str(c),
                  f"{say(k)} of {say(rows)} values are missing ({say(num(share, 1))}%).")
    cells = rows * len(df.columns)
    filled = cells - sum(r[1] for r in missing_rows)
    completeness = filled / cells * 100 if cells else None

    for c in df.columns:
        col = catalog.col(str(c))
        s = df[c]
        toks = set(col.tokens)
        id_named = bool(toks & {"id", "key", "uuid"}) or col.kind == "identifier"
        present = s.dropna()
        if id_named and len(present) and col.unique >= 0.9 * len(present) and col.unique < len(present):
            k = int(present.duplicated(keep=False).sum())
            issue("high", "duplicate identifiers", str(c), f"{say(k)} rows share an identifier with another row, in a column that "
                  "is otherwise unique per row.")
        if col.kind == "constant":
            issue("note", "constant column", str(c), "Holds a single value, so it cannot distinguish any record.")
            continue
        if s.dtype == object and len(present):
            text = present.astype(str).str.strip()
            numeric = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
            share = float(numeric.notna().mean())
            if 0.6 <= share < 1:
                bad = text[numeric.isna()].value_counts()
                issue("warn", "unexpected type", str(c), f"Mostly numbers, but {say(int(numeric.isna().sum()))} value(s) are "
                      f"text (for example {', '.join(repr(v) for v in bad.index[:3])}), so the column is read as text.")
            padded = int((present.astype(str) != present.astype(str).str.strip()).sum())
            if padded:
                issue("note", "stray spaces", str(c), f"{say(padded)} value(s) begin or end with a space.")
            if col.kind in ("category", "text") and col.unique <= 500:
                for variants in _variants(s)[:3]:
                    issue("warn", "inconsistent categories", str(c), "The same value is spelled several ways: "
                          + ", ".join(repr(v) for v in variants[:4]) + ".")
        if col.kind in ("numeric", "boolean"):
            y = pd.to_numeric(s, errors="coerce")
            for problem in _impossible(str(c), y):
                issue("high", "invalid values", str(c), problem.capitalize() + ".")
            infinite = int(np.isinf(y.to_numpy(float)).sum())
            if infinite:
                issue("high", "invalid values", str(c), f"{say(infinite)} infinite value(s).")
            v = y.dropna()
            if len(v) >= 20 and v.nunique() > 10:
                q1, q3 = v.quantile([0.25, 0.75])
                if q3 > q1:
                    far = int(((v < q1 - 3 * (q3 - q1)) | (v > q3 + 3 * (q3 - q1))).sum())
                    if far:
                        issue("note", "distribution", str(c), f"{say(far)} value(s) lie more than 3 interquartile ranges beyond "
                              "the middle half.")
                top = float(v.value_counts(normalize=True).iloc[0])
                if top >= 0.5:
                    issue("note", "distribution", str(c), f"{say(num(top * 100, 1))}% of values are the same number, which can mean "
                          "a default or placeholder was recorded.")
        looks_dated = col.kind == "datetime" or bool(re.search(r"date|_at$|timestamp", str(c), re.I))
        # a number in a column named like a date (a year with a fraction, a day count) is not an unreadable date
        if looks_dated and len(present) and (col.kind == "datetime" or not pd.api.types.is_numeric_dtype(s)):
            parsed = pd.to_datetime(present.astype(str), errors="coerce", format="mixed")
            bad = int(parsed.isna().sum())
            if bad:
                issue("high" if bad > 0.05 * len(present) else "warn", "invalid dates", str(c),
                      f"{say(bad)} value(s) cannot be read as dates.")
            ok = parsed.dropna()
            if len(ok):
                future = int((ok > pd.Timestamp(dt.date.today()) + pd.Timedelta(days=1)).sum())
                if future:
                    issue("warn", "date range", str(c), f"{say(future)} date(s) are in the future.")
                old = int((ok < pd.Timestamp("1900-01-01")).sum())
                if old:
                    issue("warn", "date range", str(c), f"{say(old)} date(s) are before 1900.")

    order = {"high": 0, "warn": 1, "note": 2}
    issues.sort(key=lambda i: order.get(i[0], 3))
    counts = {k: sum(1 for i in issues if i[0] == k) for k in order}
    study.record("quality", "Data quality checks", "What was checked and what was found",
                 {"rows": rows, "columns": int(len(df.columns)), "duplicate_rows": duplicates, "completeness_percent": completeness,
                  "missing": [{"column": c, "missing": k, "percent": p} for c, k, p in missing_rows], "issues": counts,
                  # the figures the checks put into their sentences, so each can be traced to this check
                  "stated": stated_figures(i[3] for i in issues)},
                 method="column-by-column checks")
    study.kpi("Records", rows, {"type": "rows"})
    study.kpi("Cells filled (%)", completeness)
    study.kpi("Duplicate rows", duplicates)
    study.table("Data-quality findings", ["severity", "check", "column", "detail"], issues)
    study.table("Column profile", ["column", "read as", "distinct values", "missing"],
                [[c.name, c.kind, c.unique, c.missing] for c in catalog.columns.values()])
    for sev, check, column, detail in issues[:MAX_LISTED]:
        study.finding(f"{check.capitalize()}: {label(column)}", detail, "supported",
                      importance={"high": 3.0, "warn": 2.0, "note": 1.0}[sev])
    serious = counts["high"] + counts["warn"]
    full = say(num(completeness, 1))
    if serious:
        study.headline = (f"{say(serious)} data-quality problem(s) need attention in {say(rows)} rows and "
                          f"{say(len(df.columns))} columns; {full}% of cells are filled.")
        study.verdict = ("supported", "Problems found")
    else:
        study.headline = (f"No serious problem was found in {say(rows)} rows and {say(len(df.columns))} columns: {full}% of cells "
                          f"are filled and {say(duplicates)} rows are exact duplicates.")
        study.verdict = ("not_supported" if not issues else "partly", "No serious problem")
        study.finding("No serious problem found", study.headline, "descriptive", importance=3.5)
    study.assume("Checks look at the file alone; whether a value is correct in the real world cannot be verified from it.")
    study.suggest("Are there unusual values?", *catalog.examples[:2])
