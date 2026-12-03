"""Hypothetical scenarios on the user's own data, with every assumption named.

Three kinds, all arithmetic on observed figures unless a trained model is used:

* column_change  "what if salaries increase by 10%": the column's total and
  average before and after. If this conversation's Random Forest uses the
  column as an input, the model's average prediction is recomputed with the
  changed values and reported separately, labelled as a model-based estimate.
* conversion_change  "conversion improves from 3% to 5%": expected conversions
  and revenue from the observed leads and observed revenue per conversion.
* rate_change  "churn decreases by 5%": a share of rows with one value of a
  categorical column; relative change and percentage points must not be
  confused, so the unit has to be stated.

Nothing here predicts how the world responds to a change; the result says so.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app.analyst.business import Insufficient
from app.analyst.data import business_roles, finite, kind_of

HYPOTHETICAL = ("Hypothetical: this is arithmetic under the stated assumptions, not an observed result or a "
                "forecast of what will happen.")


def column_change(df: pd.DataFrame, column: str, change_pct: float, memory: dict | None = None,
                  group: str | None = None) -> dict:
    if column not in df.columns:
        raise Insufficient(f"There is no column named '{column}'.")
    if kind_of(df[column]) != "numeric":
        raise Insufficient(f"'{column}' is not numeric, so a percentage change does not apply to it.")
    if not -100 < change_pct <= 500:
        raise Insufficient("The change must be between -100% and +500%.")
    x = finite(df[column])
    p = change_pct / 100
    out = {"kind": "column_change", "column": column, "change_pct": change_pct, "rows": int(len(x)),
           "observed": {"total": float(x.sum()), "average": float(x.mean())},
           "hypothetical": {"total": float(x.sum() * (1 + p)), "average": float(x.mean() * (1 + p))},
           "assumptions": [f"Every value of '{column}' changes by {change_pct:+g}%.",
                           "Nothing else in the data changes as a consequence (no knock-on effects are assumed)."],
           "caveat": HYPOTHETICAL}
    out["difference"] = {"total": out["hypothetical"]["total"] - out["observed"]["total"],
                         "average": out["hypothetical"]["average"] - out["observed"]["average"]}
    if group and group in df.columns:
        g = df.groupby(group)[column].sum()
        out["by_group"] = [{"group": str(k), "observed": float(v), "hypothetical": float(v * (1 + p)),
                            "difference": float(v * p)} for k, v in g.sort_values(ascending=False).items()]
    trained = (memory or {}).get("model")
    if trained and column in trained["features"] and column != trained["target"]:
        out["model_estimate"] = _model_estimate(df, trained, column, p)
    return out


def _profit_columns(df: pd.DataFrame) -> tuple[str | None, str | None, str | None]:
    """(revenue, cost, why-not) for the derived profit of a multi-change scenario: exactly one revenue column and exactly
    one cost / expense column, else no profit is derived (and the reason is given). A stored profit column must agree
    with revenue - cost on the baseline, or the formula is not the data's definition and is not used."""
    rev = business_roles(df)["roles"].get("revenue")
    costs = [c for c in df.columns if kind_of(df[c]) == "numeric" and c != rev and
             re.search(r"(^|_|\b)(cost|costs|expense|expenses|cogs)(_|\b|$)", str(c).lower())
             and not re.search(r"per|unit|rate|avg|average|pct|percent", str(c).lower())]
    if not rev or len(costs) != 1:
        return None, None, ("profit is not derived: the data needs exactly one revenue column and one cost column "
                            f"(found revenue: {rev or 'none'}; cost: {', '.join(costs) or 'none'})")
    stored = [c for c in df.columns if str(c).lower() in ("profit", "net_profit", "gross_profit") and kind_of(df[c]) == "numeric"]
    if stored:
        a, b = float(finite(df[stored[0]]).sum()), float(finite(df[rev]).sum() - finite(df[costs[0]]).sum())
        if abs(a - b) > 0.005 * max(1.0, abs(a)):
            return None, None, (f"profit is not derived: the stored `{stored[0]}` ({a:,.2f}) is not `{rev}` − "
                                f"`{costs[0]}` ({b:,.2f}), so that formula is not this data's definition of profit")
    return rev, costs[0], None


def change_label(ch: dict) -> str:
    if ch.get("change_pct") is not None:
        return f"{float(ch['change_pct']):+g}%"
    a = float(ch["absolute"])
    return f"{a:+,.10g} " + ("on each record" if ch["scope"] == "each" else "in total")


def _changed(x, ch: dict, total: float | None = None):
    """The column's values after one change: a percentage of each value, the same amount added to each record, or an
    amount on the total spread over the records in proportion to their current values."""
    if ch.get("change_pct") is not None:
        return x * (1 + float(ch["change_pct"]) / 100)
    a = float(ch["absolute"])
    if ch["scope"] == "each":
        return x + a
    total = float(x.sum()) if total is None else total          # a group is spread with the whole column's total
    if total == 0:
        raise Insufficient(f"The total of '{ch['column']}' is 0, so an amount on the total cannot be spread over its "
                           "records in proportion to their values. Give the change per record instead.")
    return x * (1 + a / total)


def multi_column_change(df: pd.DataFrame, changes: list[dict], group: str | None = None) -> dict:
    """Several columns changed at once ("revenue +10% while cost +5%"), each change applied exactly once to its own
    column. A change is a percentage ({"change_pct"}) or an amount with its scope stated ({"absolute", "scope": "each" |
    "total"}); an amount whose scope was not stated never reaches here (the router asks). Profit (revenue - cost) and
    margin are recomputed only when the data defines them unambiguously (_profit_columns); nothing else is assumed to
    react."""
    if len({c["column"] for c in changes}) != len(changes):
        raise Insufficient("The same column is changed more than once; give one change per column.")
    rows, new, series = [], {}, {}
    for ch in changes:
        col = ch["column"]
        if col not in df.columns:
            raise Insufficient(f"There is no column named '{col}'.")
        if kind_of(df[col]) != "numeric":
            raise Insufficient(f"'{col}' is not numeric, so a change in amount does not apply to it.")
        if "change_pct" in ch and not -100 < float(ch["change_pct"]) <= 500:
            raise Insufficient(f"The change to '{col}' must be between -100% and +500%.")
        if "change_pct" not in ch and ch.get("scope") not in ("each", "total"):
            raise Insufficient(f"Say whether the change to '{col}' is on each record or on the total.")
        x = finite(df[col])
        after = _changed(x, ch)
        base = float(x.sum())
        hyp = float(x.sum() * (1 + float(ch["change_pct"]) / 100)) if "change_pct" in ch else float(after.sum())
        if "change_pct" not in ch and float(x.min()) >= 0 and float(after.min()) < 0:
            raise Insufficient(f"That change would make some '{col}' values negative, which this column never is.")
        new[col], series[col] = hyp, base
        rows.append({"column": col, "change_pct": ch.get("change_pct"), "absolute": ch.get("absolute"),
                     "scope": ch.get("scope"), "label": change_label(ch), "observed": base, "hypothetical": hyp,
                     "difference": hyp - base, "records": int(len(x))})
    out = {"kind": "multi_column_change", "changes": rows, "caveat": HYPOTHETICAL,
           "assumptions": [(f"Every value of '{r['column']}' changes by {r['change_pct']:+g}%, applied once."
                            if r["change_pct"] is not None else
                            f"Every record's '{r['column']}' changes by {r['absolute']:+,.10g}, applied once."
                            if r["scope"] == "each" else
                            f"The total of '{r['column']}' changes by {r['absolute']:+,.10g}, applied once, spread over its "
                            "records in proportion to their current values.") for r in rows]
           + ["Nothing else in the data changes as a consequence (no knock-on effects are assumed)."]}
    rev, cost, why = _profit_columns(df)
    if rev and (rev in new or cost in new):
        r0, c0 = float(finite(df[rev]).sum()), float(finite(df[cost]).sum())
        r1, c1 = new.get(rev, r0), new.get(cost, c0)
        out["derived"] = {
            "formula": f"profit = total {rev} − total {cost}; margin = profit ÷ total {rev} × 100",
            "profit": {"observed": r0 - c0, "hypothetical": r1 - c1, "difference": (r1 - c1) - (r0 - c0)},
            "margin_pct": {"observed": (r0 - c0) / r0 * 100 if r0 else None,
                           "hypothetical": (r1 - c1) / r1 * 100 if r1 else None}}
    elif why:
        out["derived_note"] = why
    if group and group in df.columns:
        out["by_group"] = []
        for k, g in df.groupby(group):
            out["by_group"].append({"group": str(k), **{r["column"]: {
                "observed": float(finite(g[r["column"]]).sum()),
                "hypothetical": (float(finite(g[r["column"]]).sum() * (1 + r["change_pct"] / 100)) if r["change_pct"] is not None
                                 else float(_changed(finite(g[r["column"]]), r, series[r["column"]]).sum()))} for r in rows}})
    return out


def _model_estimate(df: pd.DataFrame, trained: dict, column: str, p: float) -> dict:
    data = df[df[trained["target"]].notna()]
    X = data[trained["features"]].copy()
    for c in X.columns:
        if kind_of(X[c]) != "numeric":
            X[c] = X[c].astype("object").where(X[c].notna(), np.nan).astype(str).replace("nan", np.nan)
    X2 = X.copy()
    X2[column] = pd.to_numeric(X2[column], errors="coerce") * (1 + p)
    model = trained["_model"]
    out = {"target": trained["target"], "task": trained["task"], "rows": int(len(X)),
           "caution": ("Model-based estimate: the Random Forest learned associations in this data, not causes, and a "
                       "forest cannot extrapolate beyond the values it saw. Treat it as a rough indication.")}
    if trained["task"] == "regression":
        before, after = float(model.predict(X).mean()), float(model.predict(X2).mean())
        out.update(average_prediction_before=before, average_prediction_after=after, difference=after - before)
    else:
        classes = list(model.classes_)
        pb, pa = model.predict_proba(X).mean(axis=0), model.predict_proba(X2).mean(axis=0)
        out["class_shares"] = [{"class": str(c), "before": float(b), "after": float(a), "difference": float(a - b)}
                               for c, b, a in zip(classes, pb, pa)]
        out["caution"] += (" The forest was trained with class weighting, so its average probability for a rare class "
                           "is higher than that class's actual share: compare before with after, not with the data.")
    return out


def conversion_change(df: pd.DataFrame, to_rate: float, from_rate: float | None = None) -> dict:
    roles = business_roles(df)["roles"]
    need = [r for r in ("leads", "conversions") if r not in roles]
    if need:
        raise Insufficient("A conversion scenario needs a leads/visitors column and a conversions column; this dataset "
                           f"has no {' or '.join(need)} column.")
    if not 0 < to_rate <= 1:
        raise Insufficient("The new conversion rate must be between 0% and 100%.")
    leads = float(df[roles["leads"]].sum())
    conv = float(df[roles["conversions"]].sum())
    observed_rate = conv / leads if leads else None
    out = {"kind": "conversion_change", "columns": {k: roles[k] for k in ("leads", "conversions", "revenue") if k in roles},
           "observed": {"leads": leads, "conversions": conv, "conversion_rate": observed_rate},
           "assumed_from_rate": from_rate, "to_rate": to_rate,
           "assumptions": [f"Leads stay at the observed {leads:,.0f}.",
                           f"The conversion rate becomes {to_rate * 100:g}%."],
           "caveat": HYPOTHETICAL}
    new_conv = leads * to_rate
    out["hypothetical"] = {"conversions": new_conv}
    if "revenue" in roles:
        rev = float(df[roles["revenue"]].sum())
        per = rev / conv if conv else None
        out["observed"].update(revenue=rev, revenue_per_conversion=per)
        out["assumptions"].append(f"Each conversion brings the observed average revenue of {per:,.2f}." if per else
                                  "Revenue per conversion is unknown.")
        if per:
            out["hypothetical"]["revenue"] = new_conv * per
            out["difference"] = {"conversions": new_conv - conv, "revenue": new_conv * per - rev}
            if from_rate:
                base = leads * from_rate * per
                out["from_rate_revenue"] = base
                out["difference_vs_from_rate"] = new_conv * per - base
    else:
        out["difference"] = {"conversions": new_conv - conv}
        out["assumptions"].append("There is no revenue column, so only conversions are estimated.")
    if from_rate is not None and observed_rate is not None and abs(from_rate - observed_rate) > 0.005:
        out["note"] = (f"You said the current rate is {from_rate * 100:g}%; the data shows {observed_rate * 100:.2f}%. "
                       "Both baselines are shown.")
    return out


def rate_change(df: pd.DataFrame, column: str, value: str, change: float, unit: str) -> dict:
    """Share of rows where `column == value`, changed by `change` (relative % or percentage points)."""
    if unit not in ("relative", "points"):
        raise Insufficient("State whether the change is relative (e.g. 5% of the current rate) or in percentage points.")
    s = df[column].dropna().astype(str)
    n = len(s)
    k = int((s == value).sum())
    rate = k / n if n else 0.0
    new_rate = rate * (1 + change / 100) if unit == "relative" else rate + change / 100
    if not 0 <= new_rate <= 1:
        raise Insufficient(f"That change would take the rate outside 0–100% (from {rate * 100:.1f}%).")
    out = {"kind": "rate_change", "column": column, "value": value, "rows": n, "unit": unit, "change": change,
           "observed": {"count": k, "rate": rate}, "hypothetical": {"count": new_rate * n, "rate": new_rate},
           "difference": {"count": new_rate * n - k, "rate_points": (new_rate - rate) * 100},
           "assumptions": [f"The share of '{value}' in '{column}' moves from {rate * 100:.1f}% to {new_rate * 100:.1f}% "
                           f"({'relative change of ' + format(change, '+g') + '%' if unit == 'relative' else format(change, '+g') + ' percentage points'}).",
                           f"The number of rows stays at {n}."],
           "caveat": HYPOTHETICAL}
    money = [c for c in df.columns if kind_of(df[c]) == "numeric" and
             any(w in c.lower() for w in ("charge", "fee", "revenue", "value", "spend", "price", "amount"))]
    if money:
        col = money[0]
        per = float(pd.to_numeric(df.loc[df[column].astype(str) == value, col], errors="coerce").mean())
        if per == per:
            out["value_column"] = col
            out["value_per_row"] = per
            out["value_difference"] = (new_rate * n - k) * per
            out["assumptions"].append(f"Each affected row is worth the observed average '{col}' of rows with "
                                      f"'{value}', {per:,.2f}.")
    return out
