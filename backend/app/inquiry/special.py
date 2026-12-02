"""Three summaries that are not a figure per record: how many, a price history's returns and risk, and actual
against budget. Each is reached through an ordinary ranking, total or single-figure question (app.inquiry.groups and
describe hand over by the kind of the plan's target)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from app.inquiry import measures
from app.inquiry.catalog import label
from app.inquiry.study import Study, level_strings, num, say
from app.stats.result import p_text

KINDS = measures.SPECIAL_KINDS
MAX_LISTED = 30
TRADING_DAYS = 252


def _distinct(what: str, n: int) -> str:
    """"distinct region code values" / "different customers": one wording, singular for one, never "different distinct"."""
    if what.startswith("distinct ") and what.endswith(" values"):
        return what if n != 1 else what[:-1]
    return f"different {what}"


def run(study: Study) -> None:
    {"count": tally, "market": market, "variance": variance, "entity": entity}[study.plan.target["kind"]](study)


def _bar(study: Study, title: str, names: list[str], values: list[float]) -> None:
    study.charts.append({"title": title, "plotly_json": {
        "data": [{"type": "bar", "x": names[:MAX_LISTED], "y": [num(v, 4) for v in values[:MAX_LISTED]]}],
        "layout": {"title": {"text": title}, "xaxis": {"type": "category"}}}})


# ------------------------------------------------------------------- counts --

def tally(study: Study) -> None:
    """Records, or the different values of an identifying column, in total or in each group."""
    plan, target = study.plan, study.plan.target
    column = target["columns"][0] if target["columns"] else None
    what = target["label"].removeprefix("number of ")
    frame = study.df
    ids = level_strings(frame[column]) if column else None
    total = int(ids.nunique()) if column else int(len(frame))
    method = f'count_distinct("{column}")' if column else "count()"
    check = {"type": "distinct", "columns": [column]} if column else {"type": "rows", "columns": []}
    if column:
        missing = int(ids.isna().sum())
        if missing:
            study.limit(f"{say(missing)} of {say(len(frame))} records have no '{column}', so they add nothing to the count.")
    if not plan.factor:
        study.record("count", f"Number of {what}", "The count asked for", {"value": total, "records": int(len(frame))},
                     method=method)
        study.kpi(f"Number of {what}", total, check)
        study.headline = (f"There {'is' if total == 1 else 'are'} {say(total)} {_distinct(what, total)} across {say(len(frame))} records."
                          if column else f"There are {say(total)} {what}.")
        study.finding(f"Number of {what}", study.headline, "descriptive", importance=3.0)
        study.verdict = ("descriptive", "A count")
        return
    factor = plan.factor
    groups = study.groups(factor).fillna("(missing)")
    counted = ids.groupby(groups).nunique() if column else groups.value_counts()
    counted = counted.sort_values(ascending=False, kind="stable")
    low = plan.direction == "low"
    named = counted.drop(labels=["(missing)"], errors="ignore")
    named = named if len(named) else counted
    pick = str(named.index[-1] if low else named.index[0])
    summed = int(counted.sum())
    rows = [[str(g), int(v), v / summed * 100 if summed else None] for g, v in counted.items()]
    study.record("count", f"Number of {what} by {label(factor)}", "The count in each group",
                 {"groups": [{"group": r[0], "value": r[1], "share_percent": r[2]} for r in rows], "total": total,
                  "sum_over_groups": summed, "group_count": len(rows)}, method=f"{method} by group")
    study.table(f"Number of {what} by {label(factor)}", [label(factor), f"number of {what}", "share of the groups' sum (%)"],
                rows[:MAX_LISTED], "Largest first." + (f" {len(rows) - MAX_LISTED} more groups are not listed." if
                                                       len(rows) > MAX_LISTED else ""))
    _bar(study, f"Number of {what} by {label(factor)}", [r[0] for r in rows], [r[1] for r in rows])
    value = int(counted[pick])
    text = (f"{pick} has the {'fewest' if low else 'most'} {what}: {say(value)}, {say(num(value / summed * 100, 1))}% of the "
            f"{say(summed)} counted over {say(len(rows))} {label(factor)} groups.")
    if column and summed > total:
        text += (f" There are {say(total)} {_distinct(what, total)} in all: some appear in more than one group, so the groups add to "
                 "more than that.")
    if 2 < len(rows) <= 6:
        text += " In full: " + "; ".join(f"{r[0]} {say(r[1])}" for r in rows) + "."
    study.headline = text
    study.finding(f"{'Fewest' if low else 'Most'} {what}: {pick}", text, "descriptive", importance=3.0)
    study.kpi(f"{pick}: number of {what}", value, {**check, "group": [factor, pick]} if pick != "(missing)" else None)
    study.verdict = ("descriptive", "Counts by group")
    study.limit("A count says how many, not whether a difference is more than chance or what lies behind it.")


# ------------------------------------------------------- returns and risk --

def _one_asset(price: pd.Series, volume: pd.Series | None) -> dict | None:
    """Return, volatility and drawdown of one price series already in date order."""
    p = price.dropna()
    p = p[p > 0]
    if len(p) < 3:
        return None
    step = p.pct_change().dropna()
    peak = p.cummax()
    fall = p / peak - 1
    trough = fall.idxmin()
    top = p.loc[:trough].idxmax()
    return {"records": int(len(p)), "from": str(p.index[0].date()), "to": str(p.index[-1].date()),
            "first_price": float(p.iloc[0]), "last_price": float(p.iloc[-1]),
            "total_return_percent": float(p.iloc[-1] / p.iloc[0] - 1) * 100, "mean_return_percent": float(step.mean()) * 100,
            "volatility_percent": float(step.std(ddof=1)) * 100, "max_drawdown_percent": float(fall.min()) * 100,
            "peak_date": str(top.date()), "trough_date": str(trough.date()),
            "average_volume": None if volume is None else float(volume.mean()), "steps": step}


def market(study: Study) -> None:
    plan, target, calc = study.plan, study.plan.target, study.plan.calculated
    asked = target["measure"]
    frame = study.df.assign(**{"__when": pd.to_datetime(study.df[calc["date"]], errors="coerce", format="mixed")})
    frame = frame.dropna(subset=["__when"])
    volumes = next((c for c in study.catalog.measures if "volume" in study.catalog.col(c).tokens), None)
    asset = calc.get("asset")
    parts = frame.groupby(level_strings(frame[asset])) if asset else [(label(calc["price"]), frame)]
    found = {}
    for name, part in parts:
        part = part.sort_values("__when", kind="stable").set_index("__when")
        one = _one_asset(pd.to_numeric(part[calc["price"]], errors="coerce"),
                         pd.to_numeric(part[volumes], errors="coerce") if volumes else None)
        if one is None:
            study.limit(f"{name} has fewer than 3 prices, so nothing is computed for it.")
        else:
            found[str(name)] = one
    if not found:
        study.headline = "There are too few prices to compute a return."
        study.verdict = ("inconclusive", "Too few prices")
        study.record("market", "Too few prices", "Why", {"records": int(len(frame))})
        return
    spacing = measures.RETURN if (pd.Series(sorted(frame["__when"].unique())).diff().median() <= pd.Timedelta(days=4)) \
        else "per-record return"
    keys = {"return": "total_return_percent", "mean": "mean_return_percent", "volatility": "volatility_percent",
            "drawdown": "max_drawdown_percent"}
    key = keys[asked]
    # a deeper drawdown is a more negative number: "largest drawdown" is the lowest value
    worst_first = asked == "drawdown"
    ordered = sorted(found.items(), key=lambda kv: kv[1][key], reverse=not worst_first)
    if plan.direction == "low":
        ordered = ordered[::-1]
    rows = [[n, d["records"], d["from"], d["to"], d["total_return_percent"], d["mean_return_percent"], d["volatility_percent"],
             d["volatility_percent"] * TRADING_DAYS ** 0.5 if spacing == measures.RETURN else None, d["max_drawdown_percent"],
             d["peak_date"], d["trough_date"], d["average_volume"]] for n, d in ordered]
    study.record("market", "Returns and risk", "Every figure for each asset",
                 {"assets": [{"asset": n, **{k: v for k, v in d.items() if k != "steps"},
                              "annualised_volatility_percent": r[7]} for (n, d), r in zip(ordered, rows)],
                  "asset_count": len(rows), "measure": asked, "trading_days_per_year": TRADING_DAYS}, method="price history")
    study.table("Returns and risk" + (f" by {label(asset)}" if asset else ""),
                [label(asset) if asset else "series", "records", "from", "to", "total return (%)", f"mean {spacing} (%)",
                 f"volatility of {spacing} (%)", "annualised volatility (%)", "largest drawdown (%)", "peak", "trough",
                 "average volume"], rows[:MAX_LISTED],
                f"Volatility is the standard deviation of the {spacing}; the annualised figure multiplies it by the square root "
                f"of {TRADING_DAYS} trading days.")
    name, d = ordered[0]
    word = {"return": "total return", "mean": f"average {spacing}", "volatility": f"volatility of the {spacing}",
            "drawdown": "largest drawdown"}[asked]
    place = "lowest" if plan.direction == "low" else "highest"
    if asked == "drawdown":
        place = "shallowest" if plan.direction == "low" else "deepest"
        word = "drawdown"
    span = f"from {d['from']} to {d['to']}"
    _bar(study, f"{word.capitalize()} (%)",
         [r[0] for r in rows], [d[key] for _, d in ordered])
    detail = {"return": f"{say(num(d[key], 2))}% {span} (price {say(num(d['first_price'], 2))} to {say(num(d['last_price'], 2))})",
              "mean": f"{say(num(d[key], 3))}% {span}",
              "volatility": f"a standard deviation of {say(num(d[key], 2))}% {span}",
              "drawdown": f"{say(num(d[key], 2))}%, from a peak on {d['peak_date']} to a low on {d['trough_date']}"}[asked]
    if len(ordered) > 1:
        other_name, other = ordered[-1]
        text = (f"{name} has the {place} {word}: {detail}. At the other end is {other_name} at "
                f"{say(num(other[key], 3 if asked == 'mean' else 2))}%.")
    else:
        text = f"The {word} of {name} is {detail}."
    study.headline = text
    study.finding(f"{word.capitalize()}: {name}", text, "descriptive", importance=3.0)
    study.kpi(f"{name}: {word} (%)", d[key], {"type": "market", "measure": asked, "columns": [calc["price"]],
                                               "date": calc["date"], "asset": [asset, name] if asset else None})
    study.verdict = ("descriptive", "Computed from the price history")
    steps = {n: d_["steps"].to_numpy(float) for n, d_ in found.items()}
    if len(steps) >= 2 and all(len(v) >= 10 for v in steps.values()) and asked in ("volatility", "return", "mean"):
        if asked == "volatility":
            test = st.levene(*steps.values(), center="median")
            what, method = "the spread of returns differs between assets", "Brown-Forsythe test"
        else:
            test = st.kruskal(*steps.values())
            what, method = f"the typical {spacing} differs between assets", "Kruskal-Wallis test"
        study.record("market_test", method, f"Whether {what}", {"statistic": float(test.statistic), "p": float(test.pvalue),
                                                                "assets": len(steps)}, method=method)
        study.finding(f"{method}", f"Whether {what}: {method}, {p_text(float(test.pvalue))}. Returns on the same date move "
                      "together across assets, which this test does not account for, so read it as a rough guide.",
                      "descriptive", importance=1.5)
    study.limit("Past returns, volatility and drawdowns describe this period only; they are not a forecast or advice.")
    starts = {d_["from"] for d_ in found.values()}
    if len(starts) > 1:
        study.limit("The assets do not all start on the same date, so their totals cover different periods.")


# ------------------------------------------------------- actual vs budget --

def variance(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    actual, budget = target["columns"][0], target["columns"][1]
    a = pd.to_numeric(study.df[actual], errors="coerce")
    b = pd.to_numeric(study.df[budget], errors="coerce")
    both = a.notna() & b.notna()
    if not both.any():
        study.headline = f"No record has both '{actual}' and '{budget}'."
        study.verdict = ("inconclusive", "Nothing to compare")
        study.record("variance", "No complete record", "Why", {"records": 0})
        return
    if int((~both).sum()):
        study.limit(f"{say(int((~both).sum()))} record(s) lack '{actual}' or '{budget}' and are left out of both totals.")
    frame = pd.DataFrame({"a": a[both], "b": b[both]})
    total = {"actual": float(frame.a.sum()), "budget": float(frame.b.sum())}
    total["variance"] = total["actual"] - total["budget"]
    total["percent"] = total["variance"] / total["budget"] * 100 if total["budget"] else None
    over = "over" if total["variance"] > 0 else "under"
    study.record("variance", f"{label(actual)} against {label(budget)}", "All records together",
                 {**total, "gap": abs(total["variance"]), "records": int(len(frame))},
                 method=f'sum("{actual}") - sum("{budget}")')
    study.kpi(f"Total {label(actual)} minus {label(budget)}", total["variance"],
              {"type": "gap", "columns": [actual, budget]})
    whole = (f"Overall, total {label(actual)} came to {say(num(total['actual'], 2))} against a total {label(budget)} of "
             f"{say(num(total['budget'], 2))}: {say(num(abs(total['variance']), 2))} {over}"
             + (f" ({say(num(abs(total['percent']), 2))}%)." if total["percent"] is not None else "."))
    factor = plan.factor
    if not factor:
        study.headline = whole
        study.finding("Variance to budget", whole, "descriptive", importance=3.0)
        study.verdict = ("descriptive", "Actual against budget")
        return
    groups = study.groups(factor)[both].fillna("(missing)")
    by = frame.groupby(groups).sum()
    by["variance"] = by.a - by.b
    by["percent"] = np.where(by.b != 0, by.variance / by.b.replace(0, np.nan) * 100, np.nan)
    low = plan.direction == "low"
    by = by.sort_values("variance", ascending=low, kind="stable")
    rows = [[str(g), float(r.a), float(r.b), float(r.variance), None if pd.isna(r.percent) else float(r.percent)]
            for g, r in by.iterrows()]
    study.record("variance", f"Variance by {label(factor)}", "Actual against budget in each group",
                 {"groups": [{"group": r[0], "actual": r[1], "budget": r[2], "variance": r[3], "percent": r[4],
                              "gap": abs(r[3])} for r in rows], "group_count": len(rows),
                  "over_budget": int(sum(r[3] > 0 for r in rows))}, method="sum by group, actual minus budget")
    study.table(f"{label(actual)} against {label(budget)} by {label(factor)}",
                [label(factor), label(actual), label(budget), "actual minus budget", "variance (%)"], rows[:MAX_LISTED],
                "A positive figure is above budget.")
    _bar(study, f"Actual minus budget by {label(factor)}", [r[0] for r in rows], [r[3] for r in rows])
    top = rows[0]
    side = "above" if top[3] > 0 else "below"
    text = (f"{top[0]} is {'furthest below' if low else 'furthest above' if top[3] > 0 else 'closest to'} budget: "
            f"{say(num(abs(top[3]), 2))} {side}" + (f" ({say(num(abs(top[4]), 2))}%)" if top[4] is not None else "")
            + f". {say(sum(r[3] > 0 for r in rows))} of {say(len(rows))} {label(factor)} groups are above budget. {whole}")
    study.headline = text
    study.finding(f"Variance to budget: {top[0]}", text, "descriptive", importance=3.0)
    study.verdict = ("descriptive", "Actual against budget")
    study.limit("A variance says how far spending or income was from the plan, not why.")


# ------------------------------------------------------- revenue per entity --

def entity(study: Study) -> None:
    """What each customer (or other repeating entity) is worth: the revenue of all of its records added up, then
    averaged, ranked or compared across entities. This is not the average per record, which a customer with many small
    orders would dominate. Exact repeated records of one transaction are counted once."""
    from app.inquiry import money  # noqa: PLC0415
    plan, target = study.plan, study.plan.target
    who, mode, period = target["columns"][0], target.get("mode", "average"), target.get("period")
    df = study.df
    got = money.amount_series(df)
    if got is None:
        study.headline = "This data has no revenue column, and none can be worked out from a quantity and a price."
        study.verdict = ("inconclusive", "No revenue to add up")
        study.limit(study.headline)
        study.record("entity", "Requirements", "Why no revenue per " + label(who).lower() + " was computed", {"records": int(len(df))},
                     status="unavailable")
        return
    amount, what = got
    frame = pd.DataFrame({"who": df[who], "amount": amount})
    if period:
        when = pd.to_datetime(df[plan.time_column or study.catalog.dates[0]], errors="coerce") if (plan.time_column or study.catalog.dates) else None
        if when is None:
            period = None
            study.limit("No date column exists, so revenue could not be split by period; it is added up over all records.")
        else:
            frame["when"] = when.dt.to_period({"month": "M", "week": "W", "quarter": "Q", "year": "Y", "day": "D"}[period])
    ids = [c for c in df.columns if c != who and c in study.catalog.columns and study.catalog.columns[c].kind == "identifier"
           and set(study.catalog.columns[c].tokens) & {"order", "transaction", "invoice", "receipt", "sale", "txn"}]
    removed = 0
    if ids:
        whole = df.assign(__who=df[who])
        removed = int(whole.duplicated(keep="first").sum())
        if removed:
            frame = frame[~whole.duplicated(keep="first")]
            study.limit(f"{say(removed)} record(s) are exact repeats of another record (same {label(ids[0])} and values) and are counted once.")
    missing_who = int(frame["who"].isna().sum())
    if missing_who:
        study.limit(f"{say(missing_who)} record(s) have no {label(who)} and cannot be assigned to anyone; they are left out.")
    no_amount = int(frame["amount"].isna().sum())
    if no_amount:
        study.limit(f"{say(no_amount)} record(s) have no revenue and add nothing to anyone's total.")
    per_record = float(frame["amount"].mean()) if frame["amount"].notna().any() else None
    frame = frame.dropna(subset=["who"])
    keys = ["who", "when"] if period else ["who"]
    totals = frame.groupby(keys)["amount"].sum(min_count=1).dropna()
    if not len(totals):
        study.headline = f"No {label(who)} has any recorded revenue."
        study.verdict = ("inconclusive", "Nothing to add up")
        study.record("entity", "No revenue", "Why", {"records": 0})
        return
    by_who = totals.groupby(level="who").sum() if period else totals
    count = int(by_who.size)
    low = plan.direction == "low"
    ordered = by_who.sort_values(ascending=low, kind="stable")
    grand = float(by_who.sum())
    records = frame.groupby("who").size()
    unit = f"{label(who)} per {period}" if period else label(who)
    facts = {"entities": count, "mean": float(totals.mean()), "median": float(totals.median()), "total": grand,
             "top": float(ordered.iloc[0]), "top_share": float(ordered.iloc[0] / grand * 100) if grand else None,
             "per_record_mean": per_record, "records": int(len(frame)), "what": what}
    study.record("entity", f"Revenue per {label(who)}", "Each one's records added up, then summarised", facts,
                 method=f"sum of revenue per {who}" + (f" and {period}" if period else ""))
    rows = [[str(g), float(v), float(v / grand * 100) if grand else None, int(records.get(g, 0))] for g, v in ordered.items()]
    study.table(f"Revenue per {label(who)}", [label(who), "total revenue", "share of total (%)", "records"], rows[:MAX_LISTED],
                "Each one's revenue is the total of their records, not an average per record.")
    _bar(study, f"Revenue per {label(who)}", [r[0] for r in rows], [r[1] for r in rows])
    top = rows[0]
    if mode == "average":
        study.headline = (f"Average revenue per {unit} is {say(num(facts['mean'], 2))} (median {say(num(facts['median'], 2))}), from "
                          f"{say(count)} {label(who)} values with a combined {say(num(grand, 2))}. "
                          + (f"The average per record is {say(num(per_record, 2))}, which is a different figure: it is per record, not per {label(who)}."
                             if per_record is not None and not period else ""))
    else:
        side = "lowest" if low else "highest"
        study.headline = (f"{top[0]} has the {side} revenue: {say(num(top[1], 2))}"
                          + (f" ({say(num(top[2], 2))}% of the total {say(num(grand, 2))})" if top[2] is not None else "")
                          + f". Across {say(count)} {label(who)} values the average is {say(num(facts['mean'], 2))} (median {say(num(facts['median'], 2))}).")
    study.finding(f"Revenue per {label(who)}", study.headline, "descriptive", importance=3.0)
    study.verdict = ("descriptive", f"Revenue added up per {label(who)}")
    study.limit(f"Revenue is {what}. A {label(who)} with records in only part of the period shows only that part.")
