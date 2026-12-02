"""Cohort retention and funnels, only when the data holds what they need: a repeating identifier and a date for
cohorts; ordered stages for a funnel."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app import config
from app.inquiry.catalog import funnel_stages, label
from app.inquiry.study import MIN_SEGMENT, Study, num, pct, say
from app.stats import methods as m
from app.stats import selector
from app.stats.result import p_text, with_adjustment

ENTITY_WORDS = ["customer", "client", "user", "member", "account", "subscriber", "buyer", "patient", "student", "employee"]
MAX_COHORTS = 18
MAX_PERIODS = 13


def entity_column(study: Study) -> str | None:
    catalog = study.catalog
    repeating = [c for c in catalog.identifiers
                 if catalog.col(c).unique < 0.95 * max(1, catalog.rows - catalog.col(c).missing)]
    if not repeating:
        return None
    return sorted(repeating, key=lambda c: next((i for i, w in enumerate(ENTITY_WORDS) if w in catalog.col(c).tokens), 99))[0]


def _asks_lifetime_value(study: Study) -> bool:
    return bool(re.search(r"lifetime value|\bltv\b|\bclv\b", study.plan.question or "", re.I))


def _lifetime_value(study: Study, entity: str) -> dict | None:
    """What each entity has been worth in the records so far: the same revenue as everywhere else (a recorded amount, or
    quantity x price less discount), added up per entity. None unless lifetime value was asked for and an amount exists."""
    if not _asks_lifetime_value(study):
        return None
    from app.inquiry import money  # noqa: PLC0415
    df = study.df
    got = money.amount_series(df)
    if got is None:
        return None
    amount, what = got
    totals = amount.groupby(df[entity]).sum(min_count=1).dropna()
    if not len(totals):
        return None
    return {"entities": int(len(totals)), "mean": float(totals.mean()), "median": float(totals.median()),
            "total": float(totals.sum()), "what": what}


def cohort(study: Study) -> None:
    entity = entity_column(study)
    time_column = study.plan.time_column or (study.catalog.dates[0] if study.catalog.dates else None)
    if not entity or not time_column:
        study.headline = "A cohort analysis needs a date column and an identifier that appears on more than one row."
        study.verdict = ("inconclusive", "Not possible on this data")
        study.limit(study.headline)
        study.record("cohort", "Requirements", "Why no cohort could be built", {"rows": int(len(study.df))}, status="unavailable")
        return
    dates = pd.to_datetime(study.df[time_column], errors="coerce")
    frame = pd.DataFrame({"e": study.df[entity], "d": dates}).dropna()
    if frame["e"].nunique() < MIN_SEGMENT:
        study.headline = f"Only {say(int(frame['e'].nunique()))} distinct {label(entity)} values have dates: too few for cohorts."
        study.verdict = ("inconclusive", "Too few entities")
        study.record("cohort", "Requirements", "Why no cohort could be built", {"entities": int(frame["e"].nunique())})
        return
    span = (frame["d"].max() - frame["d"].min()).days
    freq, word = ("M", "month") if span >= 90 else ("W", "week") if span >= 21 else ("D", "day")
    frame["p"] = frame["d"].dt.to_period(freq)
    first = frame.groupby("e")["p"].min()
    frame["c"] = frame["e"].map(first)
    frame["k"] = (frame["p"] - frame["c"]).apply(lambda x: x.n)
    active = frame.groupby(["c", "k"])["e"].nunique()
    sizes = first.value_counts().sort_index()
    cohorts = list(sizes.index)[-MAX_COHORTS:]
    last = frame["p"].max()
    horizon = min(MAX_PERIODS, int(frame["k"].max()) + 1)
    rows = []
    for c in cohorts:
        row = [str(c), int(sizes[c])]
        for k in range(1, horizon):
            observable = c + k <= last
            row.append(float(active.get((c, k), 0)) / sizes[c] * 100 if observable else None)
        rows.append(row)
    study.table(f"Retention by first {word} (% of the cohort active again)",
                [f"first {word}", f"{label(entity)} count"] + [f"+{k}" for k in range(1, horizon)], rows,
                f"A {label(entity)} belongs to the {word} of their first record. Blank cells have not happened yet.")
    pooled = []
    for k in range(1, horizon):
        eligible = [c for c in sizes.index if c + k <= last]
        base = int(sum(sizes[c] for c in eligible))
        if base:
            came = int(sum(active.get((c, k), 0) for c in eligible))
            pooled.append({"after": k, "base": base, "active": came, "retention_percent": came / base * 100,
                           "churn_percent": 100 - came / base * 100})
    records = frame.groupby("e").size()
    visits = frame.groupby("e")["d"].apply(lambda d: d.dt.normalize().nunique())
    total = int(len(visits))
    repeaters = int((visits > 1).sum())
    facts = {"entities": total, "repeat_entities": repeaters, "repeat_percent": repeaters / total * 100,
             "records_per_entity": float(records.mean()), "median_records": float(records.median()), "pooled": pooled,
             "cohorts": len(sizes)}
    lifetime = _lifetime_value(study, entity)
    if lifetime:
        facts["lifetime_value"] = lifetime
    study.record("cohort", "Retention and repeat activity", "How often entities come back", facts, method=f"cohorts by first {word}")
    study.kpi(f"{label(entity)} count", total)
    study.kpi("Active on more than one date (%)", repeaters / total * 100)
    text = (f"{say(repeaters)} of {say(total)} {label(entity)} values ({say(num(repeaters / total * 100, 1))}%) appear on more "
            f"than one date, with {say(num(records.mean(), 2))} records each on average.")
    study.finding("Repeat activity", text, "descriptive", importance=3.0)
    headline = text
    if lifetime:
        line = (f"Value to date per {label(entity)}: {say(num(lifetime['mean'], 2))} on average and {say(num(lifetime['median'], 2))} "
                f"typically ({lifetime['what']}). This is what has been recorded so far, not a forecast of what they will be worth.")
        study.finding("Lifetime value to date", line, "descriptive", importance=3.2)
        headline = line + " " + headline
    elif _asks_lifetime_value(study):
        line = ("Lifetime value could not be worked out: no column records an amount per record, so only repeat activity is "
                "shown.")
        study.limit(line)
        headline = line + " " + headline
    if pooled:
        p1 = pooled[0]
        line = (f"One {word} after their first, {say(num(p1['retention_percent'], 1))}% were active again "
                f"({say(p1['active'])} of {say(p1['base'])}); {say(num(p1['churn_percent'], 1))}% were not.")
        study.finding(f"Retention after one {word}", line, "descriptive", importance=2.8)
        if re.search(r"\bchurn|\battrition", study.plan.question or "", re.I):
            line = (f"No column records who churned, so churn is read as not being active again: {say(num(p1['churn_percent'], 1))}% "
                    f"of {label(entity)} values had no record one {word} after their first. ") + line
        headline += " " + line
        study.charts.append({"title": "Retention", "plotly_json": {
            "data": [{"type": "scatter", "mode": "lines+markers", "x": [p["after"] for p in pooled],
                      "y": [num(p["retention_percent"], 3) for p in pooled]}],
            "layout": {"title": {"text": f"Share active again, by {word}s since first record"},
                       "xaxis": {"title": {"text": f"{word}s since first record"}}, "yaxis": {"title": {"text": "percent"}}}}})
        comparable = [c for c in sizes.index if c + 1 <= last and sizes[c] >= MIN_SEGMENT]
        if len(comparable) >= 2:
            rates = [(str(c), float(active.get((c, 1), 0)) / sizes[c], int(sizes[c])) for c in comparable]
            best, worst = max(rates, key=lambda r: r[1]), min(rates, key=lambda r: r[1])
            came_back = set(frame.loc[frame["k"] == 1, "e"])
            ids = first[first.isin(comparable)]
            outcome = pd.Series(["returned" if e in came_back else "did not" for e in ids.index], index=ids.index)
            stat = selector.contingency(ids.astype(str), outcome, row_name=f"first {word}", col_name="returned")
            stat = study.test(stat, "Do cohorts differ in retention?", "Whether retention depends on the cohort", "primary")
            study.record("cohort_compare", "Best and weakest cohorts", "Range of retention",
                         {"best": best[1] * 100, "best_size": best[2], "worst": worst[1] * 100, "worst_size": worst[2]})
            sig = stat.get("significant")
            study.finding("Differences between cohorts",
                          f"Next-{word} retention ranges from {say(num(worst[1] * 100, 1))}% ({worst[0]}, n={say(worst[2])}) to "
                          f"{say(num(best[1] * 100, 1))}% ({best[0]}, n={say(best[2])})"
                          + (f"; {p_text(stat['test']['p_value'])}." if stat.get("test") else "."),
                          "supported" if sig else "not_supported", importance=2.4)
    revenue = [c for c in study.catalog.measures if study.catalog.col(c).additive
               and set(study.catalog.col(c).tokens) & {"revenue", "sale", "amount", "spend", "value", "payment"}]
    if revenue:
        col = revenue[0]
        money = pd.to_numeric(study.df[col], errors="coerce")
        per = money.groupby(study.df[entity]).sum()
        by_cohort = per.groupby(per.index.map(first)).mean()
        study.record("ltv", f"{label(col)} per {label(entity)} to date", "Observed value so far",
                     {"average": float(per.mean()), "median": float(per.median()),
                      "by_cohort": {str(c): float(v) for c, v in by_cohort.items()}}, method=f'sum("{col}") per {entity}')
        study.table(f"Observed {label(col)} per {label(entity)}, by first {word}", [f"first {word}", f"average {label(col)} to date"],
                    [[str(c), float(v)] for c, v in by_cohort.tail(MAX_COHORTS).items()])
        study.finding("Value to date",
                      f"Average {label(col)} per {label(entity)} so far is {say(num(per.mean(), 2))} (median "
                      f"{say(num(per.median(), 2))}).", "descriptive", importance=2.0)
        study.limit("Value to date is what has been recorded, not a lifetime value: newer cohorts have had less time to spend.")
    study.headline = headline
    study.verdict = ("descriptive", "Cohort retention")
    study.limit(f"'Active' means having at least one record in a {word}; an entity with no record may still be a customer.")
    study.limit("The earliest records may belong to entities that started before the data does.")


def funnel(study: Study) -> None:
    spec = funnel_stages(study.df, study.catalog.columns)
    if not spec:
        study.headline = "No ordered stage column or stage counts were found, so a funnel cannot be built."
        study.verdict = ("inconclusive", "Not possible on this data")
        study.limit(study.headline)
        study.record("funnel", "Requirements", "Why no funnel could be built", {"rows": int(len(study.df))}, status="unavailable")
        return
    entity = entity_column(study) or next(iter(study.catalog.identifiers), None)
    stages = spec["stages"]

    def counts(frame: pd.DataFrame) -> list[float]:
        if spec["type"] == "stage_counts":
            return [float(pd.to_numeric(frame[c], errors="coerce").sum()) for c in stages]
        col = frame[spec["column"]].astype(str).str.strip()
        if entity:
            return [float(frame.loc[col == s, entity].nunique()) for s in stages]
        return [float((col == s).sum()) for s in stages]

    total = counts(study.df)
    unit = (f"distinct {label(entity)}" if spec["type"] == "stage_column" and entity else
            "totals" if spec["type"] == "stage_counts" else "rows")
    rows = []
    for i, (s, v) in enumerate(zip(stages, total)):
        step = None if i == 0 or not total[i - 1] else v / total[i - 1] * 100
        overall = None if not total[0] else v / total[0] * 100
        rows.append([label(s), v, step, None if step is None else 100 - step, overall])
    study.record("funnel", "Stage counts and conversion", "How many reach each stage",
                 {"stages": [{"stage": r[0], "count": r[1], "from_previous_percent": r[2], "lost_percent": r[3],
                              "from_start_percent": r[4]} for r in rows]}, method=unit)
    study.table("Funnel", ["stage", unit, "from the previous stage (%)", "lost at this step (%)", "from the first stage (%)"], rows,
                f"Stage order: {spec['order_source']}.")
    study.assume(f"Stage order is {spec['order_source']}: {' → '.join(label(s) for s in stages)}.")
    study.charts.append({"title": "Funnel", "plotly_json": {
        "data": [{"type": "funnel", "y": [r[0] for r in rows], "x": [num(r[1], 4) for r in rows]}],
        "layout": {"title": {"text": "Funnel"}}}})
    steps = [r for r in rows[1:] if r[2] is not None]
    if not steps:
        study.headline = "The first stage is empty, so no conversion can be computed."
        study.verdict = ("inconclusive", "Empty funnel")
        return
    worst_i = min(range(1, len(rows)), key=lambda i: rows[i][2] if rows[i][2] is not None else np.inf)
    worst = rows[worst_i]
    end = rows[-1][4]
    study.kpi("Overall conversion (%)", end)
    study.kpi(f"Weakest step: to {worst[0]} (%)", worst[2])
    text = (f"The weakest step is from {rows[worst_i - 1][0]} to {worst[0]}: {say(num(worst[2], 1))}% continue and "
            f"{say(num(worst[3], 1))}% are lost. From first to last stage, {say(num(end, 1))}% convert.")
    study.finding("Bottleneck", text, "descriptive", importance=3.0)
    if any(r[2] is not None and r[2] > 100.0001 for r in rows):
        study.limit("A later stage holds more than an earlier one, so the stages may not be a strict sequence.")
    dims = study.capped([d for d in study.catalog.dimensions if d != spec.get("column") and d not in stages
                         and study.catalog.col(d).unique <= 8], 8, "The funnel by segment")
    if study.plan.factor and study.plan.factor in study.catalog.dimensions:
        dims = [study.plan.factor] + [d for d in dims if d != study.plan.factor]
    tests, seg_rows = [], []
    for d in dims:
        g = study.groups(d)
        found = []
        for lv in sorted(g.dropna().unique()):
            c = counts(study.df[g == lv])
            before, after = c[worst_i - 1], c[worst_i]
            if before >= MIN_SEGMENT and after <= before:
                found.append((str(lv), after, before))
                seg_rows.append([label(d), str(lv), before, after, after / before * 100,
                                 c[-1] / c[0] * 100 if c[0] else None])
        if len(found) >= 2:
            lo, hi = min(found, key=lambda f: f[1] / f[2]), max(found, key=lambda f: f[1] / f[2])
            stat = selector.proportions(int(hi[1]), int(hi[2]), int(lo[1]), int(lo[2]), what="conversion at the weakest step",
                                        labels=(hi[0], lo[0]))
            if stat.get("test"):
                tests.append((d, lo, hi, stat))
    if seg_rows:
        study.table(f"The weakest step by segment ({rows[worst_i - 1][0]} → {worst[0]})",
                    ["column", "segment", rows[worst_i - 1][0], worst[0], "continue (%)", "whole funnel (%)"], seg_rows)
        study.record("funnel_segments", "The weakest step by segment", "Segment conversion",
                     {"segments": [{"column": r[0], "segment": r[1], "percent": r[4]} for r in seg_rows]})
    if tests:
        qs = m.holm([s["test"]["p_value"] for *_, s in tests])
        for (d, lo, hi, stat), q in zip(tests, qs):
            stat = with_adjustment(stat, min(1.0, q), "Holm", "segment gaps at the weakest step", len(tests))
            study.test(stat, f"{lo[0]} against {hi[0]} at the weakest step", "Whether the segment gap is more than chance",
                       "supporting")
            if q < config.HYP_SIGNIFICANCE_ALPHA:
                a, b = lo[1] / lo[2], hi[1] / hi[2]
                study.record("funnel_gap", f"{label(d)} gap", "Segment gap", {"low_percent": a * 100, "high_percent": b * 100})
                study.finding(f"{label(d).capitalize()} segments differ at this step",
                              f"{lo[0]} continues at {pct(a)} against {pct(b)} for {hi[0]} (adjusted {p_text(q)}).", "supported",
                              importance=2.5)
    study.headline = text
    study.verdict = ("descriptive", "Funnel conversion")
    study.limit("A funnel shows where records stop, not why they stop.")
