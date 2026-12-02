"""Revenue (or any amount) per customer: each customer's records added up first, then averaged across customers.

"Average revenue per customer" is not the average of the records grouped by customer: a customer with ten small orders
would count ten times. The Copilot's `compute_metric` takes `per=<column>` for this; this module finds the question's
customer column and amount, and computes and recomputes the figure."""
from __future__ import annotations

import re

import pandas as pd

from app.analyst.data import kind_of

ENTITY_WORDS = {"customer", "client", "buyer", "shopper", "consumer", "user", "member", "account", "guest"}
NOT_AN_ENTITY = {"segment", "type", "group", "category", "tier", "region", "country", "city", "status", "class", "level",
                 "count", "satisfaction", "age", "gender", "since", "rating", "score"}
AMOUNT_WORDS = {"revenue": ("revenue", "sales", "amount"), "sales": ("sales", "revenue", "amount"),
                "spend": ("spend", "amount", "revenue", "total"), "spending": ("spend", "amount", "revenue", "total"),
                "value": ("revenue", "sales", "amount", "total")}
_ASK = re.compile(r"\b(?:average|mean)\s+(?:(revenue|sales|spend(?:ing)?|value)\s+(?:per|for each|by)\s+(customer|client|buyer|shopper|consumer|user|member|account)s?"
                  r"|(customer|client|buyer|shopper|consumer|user|member|account)\s+(value|revenue|spend(?:ing)?))\b", re.I)


_WHO = r"(customer|client|buyer|shopper|consumer|user|member|account)s?"
_EACH = re.compile(rf"\bhow much (?:does|do|did|has|have) (?:each|every|the) {_WHO} (?:spend|spent|pay|paid|generate|bring)\b|"
                   rf"\bcompare {_WHO}(?:'s)? (?:spend\w*|revenue|sales|value)\b|\b{_WHO} spending\b", re.I)
_AOV = re.compile(r"\b(?:average|mean)\s+(order|basket|invoice|transaction)\s+(?:value|size|amount|total)\b|\baov\b", re.I)


def _tokens(name: str) -> set[str]:
    return {t.rstrip("s") if len(t) > 3 else t for t in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name)).lower()) if t}


def entity_of(df: pd.DataFrame, word: str, repeating: bool = True) -> str | None:
    """The column naming whose records these are. A customer column must repeat (else every customer is one record and
    the per-record figure is already per customer); an order column may be unique (one line per order)."""
    n = len(df)
    for c in df.columns:
        t = _tokens(c)
        limit = 0.95 * max(1, df[c].notna().sum()) if repeating else max(1, df[c].notna().sum()) + 1
        if word in t and not t & NOT_AN_ENTITY and 3 <= df[c].nunique() < limit and n:
            return c
    return None


def amount_of(df: pd.DataFrame, what: str, skip: str) -> str | None:
    for token in AMOUNT_WORDS.get(what, (what,)):
        for c in df.columns:
            if c != skip and token in _tokens(c) and kind_of(df[c]) == "numeric":
                return c
    return None


_GROUPED = re.compile(r"\b(?:by|for each|in each|across|within|broken down|split)\b", re.I)


def plan(low: str, df: pd.DataFrame) -> dict | None:
    if _GROUPED.search(low):             # "... by region": a grouped question has its own route (defined metrics, breakdowns)
        return None
    each = _EACH.search(low)
    if each:                                                    # what each customer spends: the list of per-customer totals
        who = next(g for g in each.groups() if g).lower()
        entity = entity_of(df, who)
        column = amount_of(df, "revenue", entity or "") if entity else None
        if entity and column:
            return {"type": "tools", "intent": "metric", "calls": [{"tool": "compute_metric", "args": {
                "aggregation": "sum", "column": column, "group_by": entity, "order": "desc"}}]}
        return None
    aov = _AOV.search(low)
    if aov:                                                     # an order's value is its lines added up
        word = aov.group(1).lower() if aov.group(1) else "order"
        entity = next((c for c in (entity_of(df, w, repeating=False) for w in (word, "order", "invoice", "transaction")) if c), None)
        column = amount_of(df, "revenue", entity or "") if entity else None
        if entity and column:
            return {"type": "tools", "intent": "metric", "calls": [{"tool": "compute_metric", "args": {
                "aggregation": "avg", "column": column, "per": entity}}]}
        return None
    m = _ASK.search(low)
    if not m or re.search(r"\b(?:per|each|by)\s+(?:order|transaction|record|row|invoice|item|product)\b", low):
        return None
    what = (m.group(1) or m.group(4)).lower()
    who = (m.group(2) or m.group(3)).lower()
    entity = entity_of(df, who)
    column = amount_of(df, what.rstrip("g") if what == "spending" else what, entity or "") if entity else None
    if not entity or not column:
        return None
    return {"type": "tools", "intent": "metric",
            "calls": [{"tool": "compute_metric", "args": {"aggregation": "avg", "column": column, "per": entity}}]}


def compute(data: pd.DataFrame, a: dict) -> dict:
    """The mean, over customers, of each customer's total. Records with no customer, or no amount, add to nobody."""
    col, per = a["column"], a["per"]
    amount = pd.to_numeric(data[col], errors="coerce")
    totals = amount.groupby(data[per]).sum(min_count=1).dropna()
    return {"aggregation": "avg", "column": col, "per": per, "value": float(totals.mean()) if len(totals) else None,
            "rows": int(len(totals)), "records": int(len(data)), "total": float(totals.sum()),
            "median": float(totals.median()) if len(totals) else None,
            "per_record": float(amount.mean()) if amount.notna().any() else None,
            "no_customer": int(data[per].isna().sum()), "filters": a.get("filters") or [], "excluded": []}


def recompute(d: pd.DataFrame, r: dict) -> list[dict]:
    """The same figure from the records with plain pandas, for the independent check."""
    import math
    x = pd.to_numeric(d[r["column"]], errors="coerce")
    t = x.groupby(d[r["per"]]).sum(min_count=1).dropna()
    out = []
    for label, shown, want in (("average per customer", r["value"], float(t.mean())), ("customers", r["rows"], int(len(t))),
                               ("total", r["total"], float(t.sum()))):
        out.append({"check": f"independent recomputation: {label}", "ok": math.isclose(float(shown), float(want), rel_tol=1e-9, abs_tol=1e-9),
                    "detail": f"{label}: shown {shown}, recomputed {want}"})
    return out


def render(r: dict, f) -> str:
    who, col = r["per"], r["column"]
    text = (f"The average {col} per {who} is **{f(r['value'])}**: each {who}'s records are added up first (a combined {f(r['total'])} "
            f"across {r['rows']:,} {who} values), then averaged. The median {who} is {f(r['median'])}.")
    if r.get("per_record") is not None:
        text += f" The average per record is {f(r['per_record'])}, a different figure: it is per record, not per {who}."
    if r.get("no_customer"):
        text += f"\n\n_{r['no_customer']:,} record(s) with no {who} could not be credited to anyone and are left out._"
    return text
