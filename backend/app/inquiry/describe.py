"""How values are spread, what is unusual, how a total splits into segments, and single summary figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from app import config
from app.data_quality import ks_statistic
from app.inquiry import groups, money, special
from app.inquiry.catalog import label
from app.inquiry.study import Study, level_strings, num, say, stated_figures
from app.stats import methods as m
from app.stats.result import p_text

PERCENTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]
MAX_COLUMNS = 6
MIN_FOREST_ROWS = 50


def _columns_of(study: Study) -> list[tuple[str, pd.Series]]:
    """The measures a distribution or outlier question is about: the target (and its parts), else every measure."""
    target = study.plan.target
    out: list[tuple[str, pd.Series]] = []
    if target and target["kind"] == "composite":
        out.append((target["label"], study.values(target)))
        out += [(label(c), pd.to_numeric(study.df[c], errors="coerce")) for c in target["columns"]]
    elif target and target["kind"] in ("column", "rate"):
        out.append((target["label"], study.values(target)))
    else:
        names = [c for c in study.catalog.measures if study.is_numeric(c)][:MAX_COLUMNS]
        out = [(label(c), pd.to_numeric(study.df[c], errors="coerce")) for c in names]
    return out[:MAX_COLUMNS]


def _shape(d: dict, y: np.ndarray) -> str:
    skew = d["skewness"]
    if skew is None:
        return "too few values to describe the shape"
    if abs(skew) < 0.5:
        return "roughly symmetric"
    side = "long tail of high values" if skew > 0 else "long tail of low values"
    return f"{'moderately' if abs(skew) < 1 else 'strongly'} skewed, with a {side}"


def frequencies(study: Study) -> None:
    """How many records hold each value of a column that sorts records into kinds, codes included: there is no average."""
    target = study.plan.target
    column = target["columns"][0]
    counts = study.groups(column).dropna().value_counts()
    total = int(counts.sum())
    if not total:
        study.headline = f"There are no values of {target['label']}."
        study.verdict = ("inconclusive", "No values")
        study.record("frequencies", "No values", "Why", {"records": 0})
        return
    rows = [[str(k), int(v), float(v) / total * 100] for k, v in counts.items()]
    study.record("frequencies", f"{target['label']} by value", "How many records hold each value",
                 {"values": [{"value": r[0], "records": r[1], "share_percent": r[2]} for r in rows], "records": total,
                  "different_values": len(rows)}, method="count by value")
    study.table(f"Records by {target['label']}", [target["label"], "records", "share (%)"], rows, "Most common first.")
    study.charts.append({"title": f"Records by {target['label']}", "plotly_json": {
        "data": [{"type": "bar", "x": [r[0] for r in rows[:30]], "y": [r[1] for r in rows[:30]]}],
        "layout": {"title": {"text": f"Records by {target['label']}"}, "xaxis": {"type": "category"}}}})
    top = rows[0]
    study.headline = (f"{target['label'].capitalize()} takes {say(len(rows))} different values across {say(total)} records; "
                      f"the most common is {top[0]} ({say(top[1])} records, {say(num(top[2], 1))}%).")
    if len(rows) <= 6:
        study.headline += " In full: " + "; ".join(f"{r[0]} {say(num(r[2], 1))}% ({say(r[1])})" for r in rows) + "."
    study.finding("Most common value", study.headline, "descriptive", importance=3.0)
    study.verdict = ("descriptive", "Counts by value")
    missing = len(study.df) - total
    if missing:
        study.record("coverage", "Rows without a value", "How much of the data the counts leave out",
                     {"missing_rows": missing, "rows": len(study.df)}, method="count")
        study.limit(f"{say(missing)} of {say(len(study.df))} rows have no value for the {target['label']} and are not counted.")
    study.suggest(f"Which factors are associated with {column}?")


def distribution(study: Study) -> None:
    plan = study.plan
    if plan.target and plan.target["kind"] == "category":
        frequencies(study)
        return
    columns = _columns_of(study)
    if not columns:
        study.headline = "There is no numeric column whose distribution could be described."
        study.verdict = ("inconclusive", "No numeric column")
        return
    summary, notable = [], []
    for name, series in columns:
        y = series.dropna().to_numpy(float)
        if not len(y):
            study.limit(f"'{name}' has no numeric values.")
            continue
        d = m.describe(y)
        q = {f"p{p}": float(np.percentile(y, p)) for p in PERCENTILES}
        kurt = float(st.kurtosis(y, bias=False)) if len(y) > 3 and d["sd"] else None
        iqr = d["q3"] - d["q1"]
        low_fence, high_fence = d["q1"] - 1.5 * iqr, d["q3"] + 1.5 * iqr
        below, above = int((y < low_fence).sum()) if iqr > 0 else 0, int((y > high_fence).sum()) if iqr > 0 else 0
        normal_p = float(st.normaltest(y).pvalue) if len(y) >= 20 and d["sd"] else None
        facts = {**d, **q, "variance": None if d["sd"] is None else d["sd"] ** 2, "iqr": iqr, "excess_kurtosis": kurt,
                 "low_fence": low_fence, "high_fence": high_fence, "below_fence": below, "above_fence": above,
                 "normality_p": normal_p, "missing": int(series.isna().sum())}
        study.record("distribution", name, "Shape, spread and tails", facts, method="descriptive statistics")
        summary.append([name, d["n"], d["mean"], d["median"], d["sd"], d["min"], q["p5"], d["q1"], d["q3"], q["p95"], d["max"],
                        d["skewness"], kurt])
        text = (f"{say(d['n'])} values from {say(num(d['min'], 2))} to {say(num(d['max'], 2))}; average {say(num(d['mean'], 2))}, "
                f"median {say(num(d['median'], 2))}, standard deviation {say(num(d['sd'], 2))}; half lie between "
                f"{say(num(d['q1'], 2))} and {say(num(d['q3'], 2))}. The distribution is {_shape(d, y)}.")
        if below or above:
            text += (f" {say(below)} value(s) fall below {say(num(low_fence, 2))} and {say(above)} above "
                     f"{say(num(high_fence, 2))} (more than 1.5 interquartile ranges beyond the middle half).")
        else:
            text += " No value lies more than 1.5 interquartile ranges beyond the middle half."
        counts, edges = np.histogram(y, bins="auto") if len(np.unique(y)) > 1 else (np.array([len(y)]), np.array([y[0], y[0] + 1]))
        if len(counts) > 60:
            counts, edges = np.histogram(y, bins=60)
        peaks = [i for i in range(1, len(counts) - 1) if counts[i] > counts[i - 1] and counts[i] >= counts[i + 1]
                 and counts[i] >= 0.5 * counts.max()]
        study.charts.append({"title": f"Distribution of {name}", "plotly_json": {
            "data": [{"type": "bar", "x": [num((a + b) / 2, 4) for a, b in zip(edges, edges[1:])], "y": [int(c) for c in counts]}],
            "layout": {"title": {"text": f"Distribution of {name}"}, "bargap": 0.02, "xaxis": {"title": {"text": name}},
                       "yaxis": {"title": {"text": "records"}}}}})
        if len(peaks) > 1 and len(y) >= 100:
            text += " The histogram has more than one peak, which can mean distinct groups are mixed together."
        study.finding(f"Distribution of {name}", text, "descriptive", importance=3.0 if not study.findings else 2.0)
        notable.append((name, d, below, above, text))
    if not summary:
        study.headline = "None of the chosen columns has numeric values."
        study.verdict = ("inconclusive", "No values")
        return
    study.table("Summary of the distributions", ["column", "records", "mean", "median", "sd", "min", "5th percentile",
                                                  "25th", "75th", "95th percentile", "max", "skew", "excess kurtosis"], summary)
    factor = plan.factor
    dims = [factor] if factor else study.capped(
        [d for d in study.catalog.dimensions if study.catalog.col(d).unique <= 8
         and (not plan.target or d not in plan.target.get("columns", []))], 3, "The breakdown of the distribution by group")
    name, series = columns[0]
    for c in dims:
        g = study.groups(c)
        part = groups.group_rows(series, g, plan.levels if c == factor else None)
        if len(part) < 2:
            continue
        rows = []
        for r in part:
            y = series[(g == r["group"]) & series.notna()].to_numpy(float)
            d = m.describe(y)
            rows.append([r["group"], d["n"], d["mean"], d["median"], d["sd"], d["q1"], d["q3"], d["outliers"]])
        study.table(f"{name} by {label(c)}", [label(c), "records", "mean", "median", "sd", "25th", "75th", "outliers"], rows)
        big = sorted(part, key=lambda r: -r["n"])[:2]
        a = series[(g == big[0]["group"]) & series.notna()].to_numpy(float)
        b = series[(g == big[1]["group"]) & series.notna()].to_numpy(float)
        if min(len(a), len(b)) >= 10:
            dstat, p = ks_statistic(list(a), list(b))
            study.record("distribution_compare", f"{big[0]['group']} and {big[1]['group']}", "Whether the whole shapes differ",
                         {"ks_distance": dstat, "p": p, "n_first": len(a), "n_second": len(b)},
                         method="Kolmogorov-Smirnov test (large-sample p-value)")
            if c == factor:
                study.finding(f"Shape of {name}: {big[0]['group']} and {big[1]['group']}",
                              f"The largest gap between the two cumulative distributions is {say(num(dstat, 3))} "
                              f"({p_text(p)}).", "supported" if p < config.HYP_SIGNIFICANCE_ALPHA else "not_supported", importance=2.8)
        if len(study.charts) < 8:
            study.charts.append({"title": f"{name} by {label(c)}", "plotly_json": {
                "data": [{"type": "box", "name": r["group"],
                          "y": [num(v, 4) for v in series[(g == r["group"]) & series.notna()].head(2000)]} for r in part[:10]],
                "layout": {"title": {"text": f"{name} by {label(c)}"}, "showlegend": False, "xaxis": {"type": "category"}}}})
    first = notable[0]
    study.headline = f"{first[0].capitalize()}: {first[4]}"
    parts = notable[1:] if plan.target and plan.target["kind"] == "composite" else []
    if parts:
        # asked about several score columns: say which one is out of the ordinary, not only how their average looks
        name_, d_, below_, above_, _ = max(parts, key=lambda n: abs(n[1]["skewness"] or 0))
        if abs(d_["skewness"] or 0) >= 0.5:
            study.headline = (f"Among the single columns, {name_} departs most from a symmetric shape (skewness "
                              f"{say(num(d_['skewness'], 2))}; {say(below_)} value(s) below and {say(above_)} above the usual "
                              f"range). {study.headline}")
        else:
            study.headline = f"None of the single columns is clearly skewed. {study.headline}"
    study.verdict = ("descriptive", "Distribution described")
    study.suggest(f"Are there unusual values in {first[0]}?" if plan.target else "Are there any data-quality problems?",
                  f"Which factors are associated with {plan.target['label']}?" if plan.target else "")


# --------------------------------------------------------------- anomalies --

def _impossible(name: str, series: pd.Series) -> list[str]:
    toks = set(label(name).lower().split())
    y = series.dropna()
    out = []
    if y.empty:
        return out
    if toks & {"age", "price", "quantity", "units", "count", "hours", "score", "marks", "salary", "revenue", "orders", "visits"} \
            and (y < 0).any():
        out.append(f"{int((y < 0).sum())} negative value(s), which this kind of measure should not have")
    pctish = bool(toks & {"percent", "percentage", "pct"}) or "%" in name
    scoreish = bool(toks & {"score"}) and float(y.quantile(0.99)) <= 100
    if (pctish or scoreish) and (y > 100).any():
        out.append(f"{int((y > 100).sum())} value(s) above 100 on a scale that otherwise stays within 100")
    return out


def anomaly(study: Study) -> None:
    target = study.plan.target
    columns = _columns_of(study)
    if not columns:
        study.headline = "There is no numeric column to search for unusual values."
        study.verdict = ("inconclusive", "No numeric column")
        return
    rows, total_flagged, worst = [], 0, None
    ids = study.catalog.identifiers[:1]
    detail_rows = []
    for name, series in columns:
        y = series.dropna()
        if len(y) < 4:
            study.limit(f"'{name}' has too few values to judge what is unusual.")
            continue
        d = m.describe(y.to_numpy(float))
        iqr = d["q3"] - d["q1"]
        tukey = ((series < d["q1"] - 1.5 * iqr) | (series > d["q3"] + 1.5 * iqr)) if iqr > 0 else series.notna() & False
        z = ((series - d["mean"]) / d["sd"]).abs() > 3 if d["sd"] else series.notna() & False
        mad = float((y - y.median()).abs().median())
        robust = (0.6745 * (series - y.median()) / mad).abs() > 3.5 if mad > 0 else series.notna() & False
        agreed = (tukey.astype(int) + z.astype(int) + robust.astype(int)) >= 2
        n_t, n_z, n_r, n_a = int(tukey.sum()), int(z.sum()), int(robust.sum()), int(agreed.sum())
        rows.append([name, d["n"], n_t, n_z, n_r, n_a, d["min"], d["max"]])
        total_flagged += n_a
        problems = _impossible(name, series)
        for p in problems:
            study.finding(f"Impossible values in {name}", p.capitalize() + ".", "supported", importance=3.5)
        if n_a and (worst is None or n_a > worst[1]):
            worst = (name, n_a, d)
        if n_a:
            far = series[agreed]
            order = (far - y.median()).abs().sort_values(ascending=False).head(5)
            for idx in order.index:
                detail_rows.append([name, str(study.df.loc[idx, ids[0]]) if ids else f"row {int(idx) + 2}", float(series.loc[idx]),
                                    d["median"]])
    if not rows:
        study.headline = "There are too few values to judge what is unusual."
        study.verdict = ("inconclusive", "Too few values")
        return
    impossible = [f["detail"] for f in study.findings if f["title"].startswith("Impossible values in ")]
    study.record("outliers", "Unusual values per column", "Counts from three detection rules",
                 {"columns": [dict(zip(["column", "records", "beyond_iqr", "beyond_z3", "robust", "agreed", "min", "max"], r))
                              for r in rows], "total_agreed": total_flagged, "stated": stated_figures(impossible)}, method="1.5 x IQR, |z| > 3, robust z > 3.5")
    study.table("Unusual values", ["column", "records", "beyond 1.5×IQR", "beyond 3 standard deviations", "robust score > 3.5",
                                    "flagged by at least two", "min", "max"], rows,
                "A value is listed as unusual when at least two of the three rules agree. Unusual is not the same as wrong.")
    study.table("The most extreme records", ["column", ids[0] if ids else "file row", "value", "column median"], detail_rows)
    for r in rows:
        if r[5]:
            study.finding(f"{r[5]} unusual value(s) in {r[0]}",
                          f"{say(r[5])} of {say(r[1])} values are far from the rest (range {say(num(r[6], 2))} to {say(num(r[7], 2))}).",
                          "supported", importance=2.5)
    _multivariate(study, ids)
    _rare_combinations(study)
    if target and target["kind"] in ("column", "composite"):
        dims = study.capped([d for d in study.catalog.dimensions
                             if study.catalog.col(d).unique <= 20 and d not in target["columns"]], 30,
                            "The search for unusual groups")
        if dims:
            found = groups.segment_scan(study, dims, target, combos=False)
            odd = [s for s in found if s["q"] is not None and s["q"] < config.HYP_SIGNIFICANCE_ALPHA]
            if odd:
                odd.sort(key=lambda s: -abs(s["gap"]))
                study.table(f"Groups whose {target['label']} is unusual", ["segment", "records", "mean", "everyone else", "gap",
                                                                           "adjusted p (Holm)"],
                            [[s["segment"], s["n"], s["mean"], s["rest_mean"], s["gap"], s["q"]] for s in odd[:8]])
    if worst:
        name, k, d = worst
        study.headline = (f"{say(total_flagged)} unusual value(s) were found; the most are in {name}: {say(k)} of "
                          f"{say(d['n'])} lie far from the typical range.")
        study.verdict = ("supported", "Unusual values present")
    else:
        study.headline = ("No value is far from the rest by at least two of the three detection rules in "
                          + ", ".join(r[0] for r in rows) + ".")
        study.verdict = ("not_supported", "No clear outlier")
        study.finding("No clear outliers", study.headline, "not_supported", importance=3.0)
    study.limit("An unusual value may be correct. Check the record before removing or changing it.")
    study.suggest("Are there any data-quality problems?",
                  f"What is the distribution of {target['label']}?" if target else "")


def _multivariate(study: Study, ids: list[str]) -> None:
    names = study.capped([c for c in study.catalog.measures if study.is_numeric(c)], 30,
                         "The search for unusual combinations of values")
    if len(names) < 2:
        return
    frame = study.df[names].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < MIN_FOREST_ROWS:
        study.limit(f"Unusual combinations across columns were not searched: at least {MIN_FOREST_ROWS} complete records are "
                    "needed.")
        return
    from sklearn.ensemble import IsolationForest

    scaled = (frame - frame.median()) / frame.std(ddof=0).replace(0, 1)
    model = IsolationForest(n_estimators=200, random_state=config.STAT_SEED)
    model.fit(scaled)
    scores = pd.Series(-model.score_samples(scaled), index=frame.index)
    top = scores.sort_values(ascending=False).head(5)
    rows = []
    for idx, s in top.items():
        gaps = scaled.loc[idx].abs().sort_values(ascending=False)
        why = ", ".join(f"{label(c)} {say(num(frame.loc[idx, c], 2))}" for c in gaps.index[:3])
        rows.append([str(study.df.loc[idx, ids[0]]) if ids else f"row {int(idx) + 2}", float(s), why])
    study.record("isolation", "Unusual combinations of values", "Records that are unusual across several columns together",
                 {"records_scored": int(len(frame)), "columns": names, "highest_score": float(top.iloc[0])},
                 method="Isolation Forest (200 trees, fixed seed)")
    study.table("Records with the most unusual combination of values", [ids[0] if ids else "file row", "isolation score",
                                                                        "values furthest from typical"], rows,
                "Isolation Forest ranks records; it always ranks some first, so this is a list to check, not a list of errors.")


def _rare_combinations(study: Study) -> None:
    dims = study.capped([d for d in study.catalog.dimensions if study.catalog.col(d).unique <= 10], 12,
                        "The search for unexpected combinations")
    found = []
    for i, a in enumerate(dims):
        for b in dims[i + 1:]:
            t = pd.crosstab(study.groups(a), study.groups(b))
            if t.shape[0] < 2 or t.shape[1] < 2 or t.to_numpy().sum() < 50:
                continue
            obs = t.to_numpy(float)
            exp = m.expected_counts(obs)
            res = (obs - exp) / np.sqrt(np.where(exp > 0, exp, 1))
            for r, c in zip(*np.where((np.abs(res) > 3.5) & (exp >= 5))):
                found.append([f"{label(a)} = {t.index[r]} and {label(b)} = {t.columns[c]}", int(obs[r, c]), float(exp[r, c]),
                              float(res[r, c])])
    if found:
        found.sort(key=lambda x: -abs(x[3]))
        study.table("Combinations that occur far more or less often than expected",
                    ["combination", "records", "expected if unrelated", "standardised gap"], found[:10])
        study.record("combinations", "Unexpected combinations", "How many stand out", {"combinations": len(found)},
                     method="standardised residuals")


# ------------------------------------------------- contribution and totals --

def contribution(study: Study) -> None:
    """How a total splits across segments, and how concentrated it is."""
    plan, target = study.plan, study.plan.target
    if target["kind"] in special.KINDS:
        special.run(study)
        return
    dims = [plan.factor] if plan.factor else study.capped(
        [d for d in study.catalog.dimensions if d not in target["columns"] and study.catalog.col(d).unique <= 30], 8,
        "The split of the total")
    if target["kind"] == "ratio":
        groups.ratio_groups(study, dims[0], None, plan.focus)
        return
    column = target["columns"][0]
    values = pd.to_numeric(study.df[column], errors="coerce")
    total = float(values.sum())
    if not values.notna().any() or total == 0:
        study.headline = f"The total {label(column)} is zero or empty, so shares of it cannot be computed."
        study.verdict = ("inconclusive", "No total to split")
        study.record("total", "Total", "Why shares cannot be computed", {"total": total, "records": int(values.notna().sum())})
        return
    negative = bool((values < 0).any())
    study.record("total", f"Total {label(column)}", "The figure being split", {"total": total, "records": int(values.notna().sum())},
                 method=f'sum("{column}")')
    study.kpi(f"Total {label(column)}", total, {"type": "sum", "columns": [column], "level": None})
    study.coverage({"kind": "column", "columns": [column], "label": label(column)})
    best = None
    for i, c in enumerate(dims):
        g = level_strings(study.df[c]) if c == plan.factor and money.is_entity(c) else study.groups(c)
        by = values.groupby(g.fillna("(missing)")).agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
        rows, running = [], 0.0
        for name, r in by.iterrows():
            share = float(r["sum"]) / total
            running += share
            rows.append([str(name), int(r["count"]), float(r["sum"]), share * 100, running * 100, float(r["mean"])])
        need = next((k + 1 for k, r in enumerate(rows) if r[4] >= 80), len(rows))
        study.table(f"{label(column)} by {label(c)}", [label(c), "records", "total", "share (%)", "cumulative (%)",
                                                        "average per record"], rows,
                    "Shares add to 100% of the total." + (" Negative values are present, so shares can exceed 100%." if negative else ""))
        listed = [{"segment": r[0], "records": r[1], "total": r[2], "share_percent": r[3], "average": r[5]} for r in rows]
        ends = [r for r in listed if r["segment"] != "(missing)"] or listed
        study.record("contribution", f"{label(column)} by {label(c)}", "Each segment's part of the total",
                     # the ends and the unnamed records are listed apart, so a sentence naming them can always be checked
                     {"named_in_text": [ends[0], ends[-1], *(r for r in listed if r["segment"] == "(missing)")], "segments": listed,
                      "segments_for_80_percent": need, "segment_count": len(rows)}, method="sum by group")
        if i == 0:
            named = [r for r in rows if r[0] != "(missing)"] or rows
            low = plan.direction == "low" and bool(plan.factor)
            top = named[-1] if low else named[0]
            best = (c, rows, need)
            study.charts.append({"title": f"{label(column)} by {label(c)}", "plotly_json": {
                "data": [{"type": "bar", "x": [r[0] for r in rows[:25]], "y": [num(r[2], 4) for r in rows[:25]]}],
                "layout": {"title": {"text": f"{label(column)} by {label(c)}"}, "xaxis": {"type": "category"}}}})
            text = (f"{top[0]} accounts for {say(num(top[3], 1))}% of total {label(column)} ({say(num(top[2], 2))} of "
                    f"{say(num(total, 2))}). {say(need)} of {say(len(rows))} {label(c)} groups make up at least 80% of it.")
            unnamed = next((r for r in rows if r[0] == "(missing)"), None)
            if unnamed and top is not unnamed and unnamed[2]:
                text += (f" Records with no {label(c)} account for {say(num(unnamed[3], 1))}% ({say(num(unnamed[2], 2))}) and "
                         "are listed as (missing).")
            if low:
                text = (f"{top[0]} has the smallest total {label(column)}: {say(num(top[2], 2))}, {say(num(top[3], 1))}% of "
                        f"{say(num(total, 2))}, across {say(top[1])} records.")
            study.finding(f"{'Smallest' if low else 'Largest'} contributor: {top[0]}", text, "descriptive", importance=3.0)
            if plan.factor and top[0] != "(missing)":
                study.kpi(f"{top[0]}: total {label(column)}", top[2],
                          study.check_for({"kind": "column", "columns": [column]}, "sum", group=(c, top[0])))
            if len(named) > 1:
                last = named[0] if low else named[-1]
                study.finding(f"{'Largest' if low else 'Smallest'} contributor: {last[0]}", f"{last[0]} accounts for "
                              f"{say(num(last[3], 1))}% ({say(num(last[2], 2))}).", "descriptive", importance=2.0)
                study.finding("Size or level?",
                              f"{top[0]} has {say(top[1])} records averaging {say(num(top[5], 2))} each; {last[0]} has "
                              f"{say(last[1])} averaging {say(num(last[5], 2))}. A large share can come from many records or from "
                              "large ones.", "descriptive", importance=1.5)
            study.headline = text
        else:
            study.finding(f"By {label(c)}", f"{rows[0][0]} is largest at {say(num(rows[0][3], 1))}% of the total.",
                          "descriptive", importance=1.0)
    study.verdict = ("descriptive", "How the total splits")
    study.limit("Each breakdown splits the same total, so shares from different columns must not be added together.")
    if best:
        study.suggest(f"Is the difference in {label(column)} between {label(best[0])} groups statistically meaningful?")


def _overall_ratio(study: Study) -> None:
    """A ratio of totals over the whole file (average order value: total revenue over the number of orders), when there is
    no grouping column to list it by."""
    from app import metric_engine as me  # noqa: PLC0415
    target = study.plan.target
    top = me.evaluate(study.df, target["numerator"])["value"]
    bottom = me.evaluate(study.df, target["denominator"])["value"]
    if top is None or not bottom:
        study.headline = f"{target['label'].capitalize()} cannot be computed: its denominator is zero or missing."
        study.verdict = ("inconclusive", "No denominator")
        study.record("ratio", "No ratio", "Why", {"records": int(len(study.df))})
        return
    scale = 100 if target.get("percent") else 1
    value = top / bottom * scale
    study.record("ratio", target["label"], "Ratio of totals over all records",
                 {"overall": top / bottom, "overall_shown": value, "numerator": top, "denominator": bottom},
                 method=f"{target['numerator']} / {target['denominator']}")
    study.headline = (f"The {target['label']} is {say(num(value, 2))}{'%' if scale == 100 else ''}: a total of {say(num(top, 2))} "
                      f"over {say(num(bottom, 2))}.")
    study.finding(target["label"].capitalize(), study.headline, "descriptive", importance=3.0)
    study.verdict = ("descriptive", "A ratio of totals")


def aggregate(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    if target["kind"] in special.KINDS:
        special.run(study)
        return
    if target["kind"] == "ratio":
        if not plan.factor and (not study.catalog.dimensions or target.get("per_quantity")):
            _overall_ratio(study)
            return
        groups.ratio_groups(study, plan.factor or study.catalog.dimensions[0], None, None)
        return
    if target["kind"] == "category":
        frequencies(study)
        return
    agg = plan.aggregation or ("sum" if target.get("additive") else "mean")
    values = study.values(target)
    fn = {"mean": "mean", "median": "median", "sum": "sum", "max": "max", "min": "min", "count": "count"}[
        "mean" if agg == "rate" else agg]
    if agg == "sum" and not target.get("additive", False):
        study.limit(f"'{target['label']}' is a per-record level; its total may not mean anything. The average is usually the "
                    "figure wanted.")
    value = getattr(values, fn)()
    n = int(values.notna().sum())
    if n == 0:
        study.headline = f"There are no values of {target['label']}."
        study.verdict = ("inconclusive", "No values")
        study.record("aggregate", "No values", "Why", {"records": 0})
        return
    scale = 100 if target["kind"] == "rate" else 1
    word = {"mean": "average", "median": "median", "sum": "total", "max": "maximum", "min": "minimum", "count": "number of values of"}[fn]
    shown = float(value) * scale
    study.record("aggregate", f"{word} {target['label']}", "The figure asked for",
                 {"value": float(value), "shown": shown, "records": n}, method=f"{fn}")
    study.kpi(f"{word.capitalize()} {target['label']}", shown, study.check_for(target, "values" if fn == "count" else fn))
    unit = "%" if target["kind"] == "rate" else ""
    # a share is already a figure over the records: "the average share" would say it twice
    named = target["label"] if target["kind"] == "rate" else f"{word} {target['label']}"
    study.headline = f"The {named} is {say(num(shown, 2))}{unit} across {say(n)} records."
    study.finding(named[0].upper() + named[1:], study.headline, "descriptive", importance=3.0)
    study.verdict = ("descriptive", "A single figure")
    study.coverage(target)
    if plan.factor and plan.factor not in target["columns"]:
        labels = study.groups(plan.factor)
        rows = groups.group_rows(values, labels)
        groups._table(study, plan.factor, target, rows, target["kind"] == "rate")
        per = values.groupby(labels).agg(fn).dropna().sort_values(ascending=False) * scale
        if len(per) >= 2:                      # listed by a grouping: the answer is the figure per group
            study.record("aggregate_groups", f"{word} {target['label']} by {label(plan.factor)}", "The figure in each group",
                         {"groups": [{"group": str(g), "value": float(v)} for g, v in per.items()], "group_count": len(per)},
                         method=f"{fn} by group")
            study.headline = (f"The {word} {target['label']} by {label(plan.factor)} runs from {say(num(per.iloc[-1], 2))}{unit} "
                              f"({per.index[-1]}) to {say(num(per.iloc[0], 2))}{unit} ({per.index[0]}); overall it is "
                              f"{say(num(shown, 2))}{unit} across {say(n)} records.")
            study.findings[-1]["detail"] = study.headline
    study.suggest(f"Which factors are associated with {target['label']}?")
