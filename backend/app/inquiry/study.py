"""One investigation in progress: the rows, the plan, and everything found so far.

Every figure that reaches a finding is first recorded in an analysis entry (`record` or `test`), so the report's
words can be checked against computed results."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app import column_scale, evidence, verification
from app.inquiry import money
from app.inquiry.catalog import Catalog, computed_from, derived_values, label, level_strings, numbered_series
from app.inquiry.planner import Plan
from app.stats.result import fmt, p_text

MIN_SEGMENT = 5
MAX_ROWS_SHOWN = 30
SAME_MEASUREMENT_R = 0.7
NEAR_COPY_R = 0.995      # two columns this close in step carry the same information, whatever either is called
# Conventional bands for effect sizes (Cohen, 1988). They are a reading aid, not a test of importance.
BANDS = {"g": (0.2, 0.5, 0.8), "share": (0.01, 0.06, 0.14), "r": (0.1, 0.3, 0.5), "v": (0.1, 0.3, 0.5)}
# measures computed from another: they move with it by arithmetic, so they do not explain it
DERIVED_FROM = {"revenue": {"profit", "margin"}, "sale": {"profit", "margin"}, "cost": {"profit", "margin"},
                "expense": {"profit", "margin"}, "profit": {"margin"}}
VERDICTS = {
    "supported": "Supported by the data",
    "partly": "Partly supported",
    "not_supported": "Not supported by the data",
    "inconclusive": "Inconclusive",
    "descriptive": "Description of the data",
}


def band(value: float | None, kind: str) -> str:
    if value is None:
        return "unmeasured"
    small, medium, large = BANDS[kind]
    v = abs(value)
    return "negligible" if v < small else "small" if v < medium else "moderate" if v < large else "large"


def num(value, digits: int = 6):
    """A finite float rounded for storage, or None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def say(value, units: str | None = None) -> str:
    """A number as the report writes it."""
    if value is None:
        return "unavailable"
    f = float(value)
    if f == int(f) and abs(f) < 1e12:
        return f"{int(f):,}" + (f" {units}" if units else "")
    if 0 < abs(f) < 0.001:          # written out in full: "1.1e-05" is hard to read and to check
        text = np.format_float_positional(f, precision=3, unique=False, fractional=False, trim="-")
        return text + (f" {units}" if units else "")
    if abs(f) >= 1 and abs(f) < 1000 and round(f, 1) == f:       # 28.3, not 28.30: the digits shown are the digits known
        return f"{f:,.1f}" + (f" {units}" if units else "")
    return fmt(f, units)


def detectable_share(n: int, df: int = 1, power: float = 0.8, alpha: float = 0.05) -> float | None:
    """The smallest share of variation an F test on `n` records with `df` terms would detect `power` of the time.
    Used to tell "nothing there of any size that matters" from "too little data to say"."""
    from scipy.optimize import brentq
    from scipy.stats import f as f_dist, ncf

    df2 = n - df - 1
    if df2 < 2:
        return None
    cut = f_dist.isf(alpha, df, df2)
    try:
        noncentrality = brentq(lambda x: ncf.sf(cut, df, df2, x) - power, 1e-6, 1e4)
    except ValueError:
        return None
    f2 = noncentrality / n
    return float(f2 / (1 + f2))


def absence(study: "Study", n: int, df: int = 1) -> tuple[str, str]:
    """(status, reason) for an association that was looked for and not found."""
    smallest = detectable_share(n, df)
    if smallest is not None:
        study.record("power", "Smallest association that would show", "What not finding one can and cannot rule out",
                     {"records": n, "detectable_share": smallest}, method="F test power, 80% at 5%")
    if smallest is None:
        return "Inconclusive", "There are too few records to say what could have been detected."
    if smallest <= 0.025:
        return "Weakened", (f"With {say(n)} records, an association accounting for {pct(smallest)} of the variation would "
                            "usually have shown, so any real one is probably smaller than that.")
    return "Inconclusive", (f"With {say(n)} records only an association accounting for about {pct(smallest)} of the variation "
                            "would usually show, so the data cannot rule one in or out.")


def pct(share) -> str:
    return "unavailable" if share is None else f"{share * 100:.1f}%"


def stated_figures(sentences) -> list[float]:
    """The figures that sentences state, read exactly as the number checker reads them (a quoted code such as '85099B'
    included), so each can be traced to the check that wrote the sentence."""
    return [v for s in sentences for t in verification.narrative_numbers(s)
            if (v := verification.parse_kpi_value(t)) is not None]


MAX_ORDINAL_DUMMIES = 8      # ordered levels held fixed one by one up to this many; more are held as a number


class Study:
    def __init__(self, df: pd.DataFrame, catalog: Catalog, plan: Plan):
        self.full, self.catalog, self.plan = df, catalog, plan
        self.df = df
        self.findings: list[dict] = []
        self.tables: list[dict] = []
        self.charts: list[dict] = []
        self.statistics: list[dict] = []
        self.hypotheses: list[dict] = []
        self.screened: dict[str, dict] = {}     # factors already tested against the outcome, with their verdicts
        self.analyses: list[dict] = []
        self.kpis: list[dict] = []
        self.limitations: list[str] = []
        self.assumptions: list[str] = list(plan.assumptions)
        self.follow_ups: list[str] = []
        self._ties: dict[str, dict] = {}        # column -> the columns arithmetically tied to it
        self._copies: dict[str, set] = {}       # column -> measures that move almost exactly with it
        self.headline = ""
        self.summary: list[str] = []
        self.verdict: tuple[str, str] = ("descriptive", "")

    # ------------------------------------------------------------ recording --

    def record(self, kind: str, title: str, purpose: str, result: dict, method: str = "", status: str = "ok") -> str:
        aid = f"A{len(self.analyses) + 1}"
        self.analyses.append({"id": aid, "type": kind, "title": title, "purpose": purpose, "method": method,
                              "status": status, "result": _clean(result)})
        return aid

    def test(self, stat: dict, title: str, purpose: str, role: str = "supporting") -> dict:
        """Keep one statistical result, with its analysis entry."""
        stat = {**stat}
        aid = self.record("statistical_test", title, purpose, {"facts": {"stat": stat}}, method=stat["method_label"],
                          status="ok" if stat["status"] == "ok" else "unavailable")
        self.statistics.append({**stat, "analysis_id": aid, "title": title, "role": role})
        return stat

    def finding(self, title: str, detail: str, verdict: str = "descriptive", importance: float = 0.0,
                evidence: list[str] | None = None) -> None:
        self.findings.append({"title": title, "detail": detail, "verdict": verdict, "importance": num(importance) or 0.0,
                              "evidence": evidence or []})

    def before_adjustment(self, findings: int | None = None, hypotheses: int | None = None, *, holds: bool = True) -> None:
        """Say which results were reached with nothing held fixed, so that none of them reads as the final answer once an
        adjusted one exists. Applied to the first `findings` and `hypotheses` recorded, or to everything recorded so far.
        Where the adjusted result does not hold up (`holds` false), an unadjusted finding loses its supporting mark."""
        for f in self.findings[:findings]:
            if not f["title"].startswith("Before adjustment: "):
                f["title"] = f"Before adjustment: {f['title']}"
            if not holds and f["verdict"] == "supported":
                f["verdict"] = "partly"
        for h in self.hypotheses[:hypotheses]:
            if not h["statement"].endswith(" (before adjustment)"):
                h["statement"] += " (before adjustment)"
        for k in self.kpis:
            if k["label"].startswith(("Correlation of", "Rank correlation of")) and not k["label"].endswith(" (unadjusted)"):
                k["label"] += " (unadjusted)"

    def table(self, title: str, columns: list[str], rows: list[list], note: str = "") -> None:
        if not rows:
            return
        shown = [[_cell(v) for v in r] for r in rows[:MAX_ROWS_SHOWN]]
        if len(rows) > MAX_ROWS_SHOWN:
            note = (note + " " if note else "") + f"The first {MAX_ROWS_SHOWN} of {len(rows)} rows are shown."
        self.tables.append({"title": title, "columns": columns, "rows": shown, "note": note})
        self.record("table", title, "The figures shown in this table", {"columns": columns, "rows": shown}, method="aggregation")

    def hypothesis(self, statement: str, status: str, reasons: list[str], effect: str = "", source: str = "rules", *,
                   statistical: str | None = None, practical: str = "not_assessed", share: float | None = None,
                   problems: list[str] | None = None) -> dict:
        """A claim, what became of it, and how far that can be relied on. A call that does not say how large the effect is
        can never be graded as strong evidence."""
        statistical = statistical or {"Supported": "clear", "Weakened": "clear", "Overlapping factor": "clear",
                                      "Inconclusive": "within_variation"}.get(status, "not_tested")
        if status == "Overlapping factor":      # an association that cannot be credited to this column is not strong support
            problems = [*(problems or []), "much of it is shared with other columns, so it cannot be credited to this one"]
        entry = {"id": f"H{len(self.hypotheses) + 1}", "statement": statement, "status": status, "reasons": reasons,
                 "effect": effect, "source": source,
                 "grades": evidence.grade(statistical=statistical, practical=practical, share=share, problems=problems)}
        self.hypotheses.append(entry)
        return entry

    def limit(self, text: str) -> None:
        if text and text not in self.limitations:
            self.limitations.append(text)

    def capped(self, names: list[str], limit: int, what: str) -> list[str]:
        """The first `limit` columns, naming those left out: a silent cut reads as if every column had been looked at."""
        if len(names) > limit:
            left = ", ".join(label(n) for n in names[limit:limit + 8]) + (" and others" if len(names) > limit + 8 else "")
            self.limit(f"{what} covers {limit} of {len(names)} columns. Not examined: {left}. Name a column to examine it.")
        return names[:limit]

    def assume(self, text: str) -> None:
        if text and text not in self.assumptions:
            self.assumptions.append(text)

    def suggest(self, *questions: str) -> None:
        for q in questions:
            if q and q != self.plan.question and q not in self.follow_ups:
                self.follow_ups.append(q)

    def kpi(self, name: str, value, check: dict | None = None) -> None:
        """A headline figure. `check` says how app.inquiry.reference can compute it a second time; a figure
        without one is shown in the report but is not published as a verified dashboard figure."""
        v = num(value, 10)
        if check is not None and self.plan.calculated:
            check = {**check, "calculated": self.plan.calculated}
        if v is not None and len(self.kpis) < 6:
            self.kpis.append({"label": name, "value": v,
                              "check": None if check is None else {**check, "filters": self.plan.filters}})

    def check_for(self, target: dict, kind: str = "mean", group: tuple[str, str] | None = None) -> dict | None:
        """The recomputation recipe for a per-row summary of a target, or None when there is none."""
        if target["kind"] not in ("column", "composite", "rate"):
            return None
        out = {"type": kind, "columns": target["columns"], "level": target.get("level"),
               "percent": target["kind"] == "rate" and kind == "mean"}
        if target.get("op"):
            out.update(op=target["op"], threshold=target["threshold"])
        if group:
            column, value = group
            raw = level_strings(self.df[column])
            banded = self.catalog.col(column).kind == "numeric" and self.catalog.col(column).unique > 10 and not money.is_entity(column)
            if banded or value not in set(raw.dropna()):
                return None          # a band of numbers, or "everyone else": not a value recorded in the file
            out["group"] = [column, value]
        return out

    # --------------------------------------------------------------- values --

    def values(self, target: dict, frame: pd.DataFrame | None = None) -> pd.Series:
        """One number per row for a row-level target (a measure, a mean of measures, or a yes/no share)."""
        frame = self.df if frame is None else frame
        kind, cols = target["kind"], target["columns"]
        if kind == "column":
            return pd.to_numeric(frame[cols[0]], errors="coerce")
        if kind == "composite":
            m = frame[cols].apply(pd.to_numeric, errors="coerce")
            return m.mean(axis=1).where(m.notna().all(axis=1))
        if kind == "rate" and target.get("op"):
            numbers = pd.to_numeric(frame[cols[0]], errors="coerce")
            limit = target["threshold"]
            met = {"<": numbers < limit, "<=": numbers <= limit, ">": numbers > limit, ">=": numbers >= limit}[target["op"]]
            return met.astype(float).where(numbers.notna())
        if kind == "rate":
            text = level_strings(frame[cols[0]])
            return (text == target["level"]).astype(float).where(text.notna())
        raise ValueError(f"'{target['label']}' has no value per row")

    def groups(self, column: str, frame: pd.DataFrame | None = None) -> pd.Series:
        """Group labels for a column; a many-valued number is cut into quarters."""
        frame = self.df if frame is None else frame
        s = frame[column]
        col = self.catalog.col(column)
        if col.kind == "numeric" and col.unique > 10:
            try:
                cut = pd.qcut(pd.to_numeric(s, errors="coerce"), 4, duplicates="drop")
            except ValueError:
                return level_strings(s)
            return cut.map(lambda i: f"{say(num(i.left, 2))} to {say(num(i.right, 2))}", na_action="ignore").astype("object") \
                .where(cut.notna(), None)
        return level_strings(s)

    def control(self, column: str) -> pd.Series:
        """A column as it is held fixed in a model: a code as the labels it stands for, never as a number on a line."""
        col = self.catalog.col(column)
        if col.scale == column_scale.CODE:
            return level_strings(self.df[column])
        if col.scale == column_scale.ORDINAL and self.df[column].nunique() <= MAX_ORDINAL_DUMMIES:
            return level_strings(self.df[column])        # a few ordered levels: each its own, with no straight-line assumption
        if col.scale == column_scale.ORDINAL:
            note = (f"{label(column)} is held fixed as an ordered number: the adjustment assumes the same straight-line effect "
                    "for each step.")
            if note not in self.assumptions:
                self.assumptions.append(note)
        return self.df[column]

    def related(self, target: dict) -> set[str]:
        """Other measures of the same thing as the target (the other scores): associated with it, but outcomes
        themselves, so they never count as explanations."""
        out: set[str] = set()
        mine = set(target.get("columns", []))
        for cols in self.catalog.families.values():
            if set(cols) & mine:
                out |= set(cols)
        for series in numbered_series(self.catalog):
            for target_column in mine & set(series):
                first = pd.to_numeric(self.df[target_column], errors="coerce")
                # numbered columns that move almost as one are repeated measurements; loosely tied ones stay factors
                out |= {c for c in set(series) - mine
                        if abs(first.corr(pd.to_numeric(self.df[c], errors="coerce"))) >= SAME_MEASUREMENT_R}
        derived: set[str] = set()
        for c in mine:
            if c in self.catalog.columns:
                for word in self.catalog.col(c).tokens:
                    derived |= DERIVED_FROM.get(word, set())
        out |= {m for m in self.catalog.measures if set(self.catalog.col(m).tokens) & derived}
        out |= self.computed_columns(mine)
        return out - mine

    def computed_columns(self, mine: set[str]) -> set[str]:
        """Columns calculated from the outcome: they follow it by construction, so none is a factor. An arithmetic tie
        the other way round (the outcome calculated from them) is said, and they stay."""
        out: set[str] = set()
        for column in sorted(mine & set(self.catalog.columns)):
            if column not in self._ties:
                self._ties[column] = {**derived_values(self.full, self.catalog, column),
                                      **computed_from(self.full, self.catalog, column)}
            ties = self._ties[column]
            calculated = {c: how for c, (how, inputs) in ties.items() if column in inputs and c not in mine}
            if calculated:
                shown = "; ".join(sorted(set(calculated.values()))[:4])
                self.limit(f"{len(calculated)} column(s) are calculated from {label(column)} or decide it by construction, so "
                           f"none is treated as a factor: {shown}.")
                out |= set(calculated)
            for how in sorted({how for c, (how, inputs) in ties.items() if column not in inputs})[:3]:
                self.limit(f"{how}: that tie is arithmetic, so an association between these columns is not a finding about "
                           "the data.")
        return out

    def near_copies(self, target: dict) -> set[str]:
        """Measures that move almost exactly with the outcome without being exact arithmetic on it. They are still shown
        as associated, with a warning, and are never held fixed: adjusting for a copy of the outcome removes anything."""
        out: set[str] = set()
        for column in sorted(set(target.get("columns", [])) & set(self.catalog.measures)):
            if column not in self._copies:
                first = pd.to_numeric(self.full[column], errors="coerce")
                self._copies[column] = {
                    c for c in self.catalog.measures if c != column and self.catalog.col(c).kind == "numeric"
                    and abs(first.corr(pd.to_numeric(self.full[c], errors="coerce"))) >= NEAR_COPY_R}
            out |= self._copies[column]
        out -= self.related(target) | set(target.get("columns", []))
        for c in sorted(out)[:4]:
            self.limit(f"{label(c)} moves almost exactly with the {target['label']}, so it may be the same measurement under "
                       "another name or be built from it. Its association is not evidence of an explanation, and it is not "
                       "held fixed.")
        return out

    def factors(self, target: dict, kinds: str | None = None) -> list[str]:
        used = set(target.get("columns", []))
        filtered = {f["column"] for f in self.plan.filters if f["op"] == "=="}
        names = [c for c in self.catalog.dimensions + self.catalog.measures
                 if c not in used and c not in filtered and self.catalog.col(c).kind != "constant"]
        names = list(dict.fromkeys(names))
        calculated = self.plan.calculated
        if calculated and calculated["column"] in used:
            parts = [c for c in names if c in calculated["inputs"]]
            if parts:
                self.limit(f"{', '.join(parts)} make up {calculated['column']}, so none is examined as a factor of it.")
            names = [c for c in names if c not in calculated["inputs"]]
        if kinds == "categorical":
            names = [c for c in names if c in self.catalog.dimensions]
        elif kinds == "numeric":
            names = [c for c in names if self.catalog.col(c).kind == "numeric"]
        return names

    def is_numeric(self, column: str) -> bool:
        col = self.catalog.col(column)
        return col.kind == "numeric" and not (col.unique <= 2)

    def coverage(self, target: dict) -> None:
        """Say how many rows the target is missing, once."""
        if target["kind"] in ("column", "composite", "rate"):
            missing = int(self.values(target).isna().sum())
            if missing:
                self.limit(f"{say(missing)} of {say(len(self.df))} rows have no value for the {target['label']} and are left "
                           "out; nothing is filled in. If they are missing for a reason, the figures could be biased.")
                self.record("coverage", "Rows without the outcome", "How much of the data the figures leave out",
                            {"missing_rows": missing, "rows": len(self.df)}, method="count")

    def report_p(self, stat: dict) -> str:
        if stat.get("adjusted"):
            return f"adjusted {p_text(stat['adjusted']['p_value'])}"
        t = stat.get("test")
        return p_text(t["p_value"]) if t else "no test"

    def name(self, column: str) -> str:
        return label(column)


def _cell(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else round(f, 4)
    if isinstance(v, (int, str, bool)):
        return v
    return str(v)


def _clean(obj):
    """A JSON-safe copy: numpy numbers become Python numbers, NaN becomes None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if obj is None or isinstance(obj, (int, str, bool)):
        return obj
    return str(obj)
