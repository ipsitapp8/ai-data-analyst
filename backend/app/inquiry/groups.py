"""Group comparisons: do the groups differ, by how much, does it survive checks, and does it remain once other
columns are held fixed."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app import config, evidence
from app.inquiry import special
from app.inquiry.catalog import label
from app.inquiry.study import MIN_SEGMENT, Study, band, num, pct, say
from app.stats import methods as m
from app.stats import models, selector
from app.stats.result import p_text, with_adjustment

MAX_GROUPS_SHOWN = 25
MAX_CONTROLS = 6
Z_POWER = 2.802         # z(0.975) + z(0.80): the difference a comparison of this size would detect 80% of the time


def group_rows(values: pd.Series, labels: pd.Series, levels: list[str] | None = None) -> list[dict]:
    """One summary per group, highest mean first. Rows missing the value or the group are left out."""
    frame = pd.DataFrame({"y": values, "g": labels}).dropna()
    if levels:
        frame = frame[frame["g"].isin(levels)]
    out = []
    for g, part in frame.groupby("g", sort=True):
        y = part["y"].to_numpy(float)
        ci = m.mean_interval(y, config.STAT_CONFIDENCE_LEVEL) if len(y) > 1 else None
        out.append({"group": str(g), "n": int(len(y)), "mean": float(y.mean()), "median": float(np.median(y)),
                    "sd": float(y.std(ddof=1)) if len(y) > 1 else None, "low": ci[0] if ci else None,
                    "high": ci[1] if ci else None})
    return sorted(out, key=lambda r: -r["mean"])


def share_rows(values: pd.Series, labels: pd.Series, levels: list[str] | None = None) -> list[dict]:
    rows = group_rows(values, labels, levels)
    for r in rows:
        x = int(round(r["mean"] * r["n"]))
        ci = m.wilson(x, r["n"], config.STAT_CONFIDENCE_LEVEL)
        r.update(matching=x, low=ci[0] if ci else None, high=ci[1] if ci else None)
    return rows


def minimum_detectable(a: np.ndarray, b: np.ndarray) -> float | None:
    """The true difference this comparison would have found four times in five (two-sided 5%, normal approximation)."""
    if min(len(a), len(b)) < 2:
        return None
    return float(Z_POWER * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def mean_chart(study: Study, title: str, column: str, target: dict, rows: list[dict], share: bool = False) -> None:
    shown = rows[:MAX_GROUPS_SHOWN]
    scale = 100 if share else 1
    err = {"type": "data", "symmetric": False,
           "array": [num(((r["high"] if r["high"] is not None else r["mean"]) - r["mean"]) * scale, 4) for r in shown],
           "arrayminus": [num((r["mean"] - (r["low"] if r["low"] is not None else r["mean"])) * scale, 4) for r in shown]}
    study.charts.append({"title": title, "plotly_json": {
        "data": [{"type": "bar", "x": [r["group"] for r in shown], "y": [num(r["mean"] * scale, 4) for r in shown],
                  "error_y": err, "name": target["label"]}],
        "layout": {"title": {"text": title}, "xaxis": {"title": {"text": label(column)}, "type": "category"},
                   "yaxis": {"title": {"text": "percent" if share else target["label"]}}}}})


def _table(study: Study, column: str, target: dict, rows: list[dict], share: bool) -> None:
    if share:
        study.table(f"{target['label']} by {label(column)}", [label(column), "records", "matching", "share (%)",
                                                              "95% low (%)", "95% high (%)"],
                    [[r["group"], r["n"], r["matching"], r["mean"] * 100, _x(r["low"], 100), _x(r["high"], 100)] for r in rows],
                    "Intervals are Wilson score intervals for each share.")
    else:
        study.table(f"{target['label']} by {label(column)}",
                    [label(column), "records", "mean", "median", "sd", "95% low", "95% high"],
                    [[r["group"], r["n"], r["mean"], r["median"], r["sd"], r["low"], r["high"]] for r in rows],
                    "The interval is for each group's mean. Overlapping intervals do not by themselves mean 'no difference'.")


def _x(v, scale):
    return None if v is None else v * scale


def _arrays(values: pd.Series, labels: pd.Series, group: str) -> np.ndarray:
    return values[(labels == group) & values.notna()].to_numpy(float)


# ------------------------------------------------------------- robustness --

def outlier_check(study: Study, values: pd.Series, labels: pd.Series, groups: list[str], estimate: float) -> str | None:
    """The same difference with values far outside the usual range left out."""
    y = values[labels.isin(groups)].dropna()
    if len(y) < 8:
        return None
    q1, q3 = np.percentile(y, [25, 75])
    spread = q3 - q1
    if spread <= 0:
        return None
    extreme = (values < q1 - 3 * spread) | (values > q3 + 3 * spread)
    k = int((extreme & labels.isin(groups)).sum())
    if not k:
        return "No value lies far outside the usual range (3 interquartile ranges), so no single extreme record drives it."
    a = values[(labels == groups[0]) & ~extreme & values.notna()]
    b = values[(labels == groups[1]) & ~extreme & values.notna()]
    if min(len(a), len(b)) < 2:
        return None
    without = float(a.mean() - b.mean())
    study.record("robustness", "Without extreme values", "Whether a few extreme records produce the difference",
                 {"extreme_records": k, "difference_with": estimate, "difference_without": without}, method="3 x IQR rule")
    if estimate and (np.sign(without) != np.sign(estimate) or abs(without - estimate) > 0.25 * abs(estimate)):
        study.limit(f"The difference depends on extreme values: leaving out {say(k)} of them changes it from "
                    f"{say(num(estimate, 4))} to {say(num(without, 4))}.")
        return f"Fragile: without {say(k)} extreme record(s) the difference is {say(num(without, 4))}."
    return f"Without {say(k)} extreme record(s) the difference is {say(num(without, 4))}, so they do not drive it."


def missing_check(study: Study, values: pd.Series, labels: pd.Series, groups: list[str]) -> None:
    rates = {}
    for g in groups:
        part = values[labels == g]
        if len(part):
            rates[g] = float(part.isna().mean())
    if rates and max(rates.values()) - min(rates.values()) > 0.1:
        study.record("robustness", "Missing values by group", "Whether one group is missing more outcomes",
                     {"missing_percent": {g: r * 100 for g, r in rates.items()}}, method="count")
        study.limit("The share of records with no outcome differs between groups ("
                    + ", ".join(f"{g}: {pct(r)}" for g, r in rates.items())
                    + "), so the comparison may be biased by who is missing.")


# ----------------------------------------------------------- confounding --

def control_columns(study: Study, target: dict, factor: str, requested: list[str] | None = None,
                    first: list[str] | None = None) -> list[str]:
    """The columns to hold fixed: those asked for, or else the likeliest to overlap. `first` are columns that must be
    among them (the other grouping columns of a question that lists several)."""
    skip = study.related(target) | {factor} | set(target.get("columns", []))
    if not requested:
        skip |= study.near_copies(target)
    if requested:
        return [c for c in requested if c not in {factor} and c not in target.get("columns", [])][:MAX_CONTROLS * 2]
    pool = [c for c in study.factors(target) if c not in skip
            and (study.catalog.col(c).kind != "category" or study.catalog.col(c).unique <= config.STAT_MAX_CONTROL_LEVELS)]
    ahead = [c for c in first or [] if c != factor and c not in target.get("columns", []) and c not in study.related(target)]
    return (ahead + [c for c in pool if c not in ahead])[:max(MAX_CONTROLS, len(ahead))]


def adjusted_pair(study: Study, values: pd.Series, labels: pd.Series, a: str, b: str, controls: list[str],
                  target: dict, factor: str) -> list[dict]:
    """The a-minus-b difference before and after holding each control (and all of them) fixed."""
    keep = labels.isin([a, b]) & values.notna()
    y, later = values[keep], (labels[keep] == a).astype(float)
    sets = [[c] for c in controls] + ([controls] if len(controls) > 1 else [])
    out = []
    for cols in sets:
        stat = selector.adjusted_difference(y.to_numpy(), later.to_numpy(),
                                            {c: study.control(c).loc[keep].reset_index(drop=True) for c in cols},
                                            what=target["label"], groups=(b, a))
        name = ", ".join(label(c) for c in cols)
        if stat["status"] != "ok":
            out.append({"controls": cols, "name": name, "status": "unavailable", "reason": stat["reason"]})
            continue
        stat = study.test(stat, f"{target['label']}: {a} against {b}, holding {name} fixed",
                          "Whether the difference remains once other columns are held fixed",
                          role="adjusted")
        d = stat["details"]
        raw = d["unadjusted"]["estimate"]
        out.append({"controls": cols, "name": name, "status": "ok", "raw": raw, "adjusted": stat["estimate"],
                    "attenuation": d["attenuation"], "p": stat["test"]["p_value"], "n": d["n"],
                    "low": stat["interval"]["low"], "high": stat["interval"]["high"]})
    return out


def simpson_check(study: Study, values: pd.Series, labels: pd.Series, a: str, b: str, controls: list[str],
                  overall: float, target: dict) -> list[dict]:
    """Within every level of a third column, is the difference the other way round from the total?"""
    found = []
    for c in controls:
        strata = study.groups(c)
        signs, rows = [], []
        for s in sorted(strata.dropna().unique()):
            ya = values[(strata == s) & (labels == a)].dropna()
            yb = values[(strata == s) & (labels == b)].dropna()
            if min(len(ya), len(yb)) < MIN_SEGMENT:
                continue
            d = float(ya.mean() - yb.mean())
            signs.append(np.sign(d))
            rows.append([str(s), len(ya), len(yb), float(ya.mean()), float(yb.mean()), d])
        if len(signs) < 2 or not overall:
            continue
        if all(s == -np.sign(overall) for s in signs):
            found.append({"column": c, "kind": "reversal", "rows": rows})
        elif any(s == -np.sign(overall) for s in signs):
            found.append({"column": c, "kind": "varies", "rows": rows})
    for f in found:
        if f["kind"] == "reversal":
            c = f["column"]
            study.table(f"{target['label']} within each {label(c)}",
                        [label(c), f"records {a}", f"records {b}", f"mean {a}", f"mean {b}", "difference"], f["rows"])
            study.finding(f"The direction reverses within every {label(c)} group (Simpson's paradox)",
                          f"Overall {a} minus {b} is {say(num(overall, 4))}, but within each level of {label(c)} the "
                          f"difference has the opposite sign. The overall figure reflects how {label(c)} is mixed between "
                          "the groups and should not be read on its own.", "partly", importance=2.0)
            study.limit(f"The overall comparison is misleading on its own because of {label(c)}; read the figures within groups.")
    return found


def minimum_text(study: Study, a: np.ndarray, b: np.ndarray) -> str:
    mde = minimum_detectable(a, b)
    if mde is None:
        return ""
    study.record("power", "Smallest difference that would show", "What a non-significant result can and cannot rule out",
                 {"minimum_detectable_difference": mde}, method="two-sample power, 80% at 5%")
    return f" With these group sizes a true difference smaller than about {say(num(mde, 3))} would usually go unnoticed."


# ------------------------------------------------------------- comparison --

def compare(study: Study, factor: str | None = None, levels: list[str] | None = None, focus: str | None = None,
            deep: bool = True, also: list[str] | None = None) -> dict | None:
    """The main two-or-more group comparison. Returns what it concluded.

    `also` marks one of several comparisons a question lists: the other grouping columns, which are then among those
    held fixed, and every robustness check is run whatever the kind of outcome and the number of groups."""
    plan, target = study.plan, study.plan.target
    factor = factor or plan.factor
    levels, focus = levels if levels is not None else plan.levels, focus if focus is not None else plan.focus
    if target["kind"] == "ratio":
        return ratio_groups(study, factor, levels, focus)
    if target["kind"] == "category":
        from app.inquiry.relations import categorical_pair
        return categorical_pair(study, factor, target["columns"][0])
    share = target["kind"] == "rate"
    values = study.values(target)
    labels = study.groups(factor)
    if focus is not None and not levels:
        rest = f"all other {label(factor)}"
        labels = labels.map(lambda v: v if v == focus else rest, na_action="ignore")
        levels = [focus, rest]
    if levels and len(levels) == 1:
        rest = f"all other {label(factor)}"
        labels = labels.map(lambda v: v if v == levels[0] else rest, na_action="ignore")
        levels = [levels[0], rest]
    rows = (share_rows if share else group_rows)(values, labels, levels)
    small = [r for r in rows if r["n"] < 2]
    rows = [r for r in rows if r["n"] >= 2]
    if small:
        study.limit(f"Groups with fewer than 2 records are left out: {', '.join(r['group'] for r in small)}.")
    if len(rows) < 2:
        study.headline = f"{label(factor)} has fewer than two groups with enough records, so nothing can be compared."
        study.verdict = ("inconclusive", "There are not two groups with at least 2 records each.")
        study.limit("Not enough records per group for a comparison.")
        study.record("comparison", "Group sizes", "Whether there is anything to compare",
                     {"groups": {r["group"]: r["n"] for r in rows + small}}, method="count")
        return None
    if levels and len(levels) == 2:
        order = [next(r for r in rows if r["group"] == g) for g in levels if any(r["group"] == g for r in rows)]
    else:
        order = rows
    study.record("comparison", f"{target['label']} by {label(factor)}", "Group sizes and averages",
                 {"groups": [{**r, "percent": r["mean"] * 100} if share else r for r in rows]}, method="aggregation")
    _table(study, factor, target, rows, share)
    mean_chart(study, f"{target['label']} by {label(factor)}", factor, target, rows, share)
    for r in rows[:2]:
        study.kpi(f"{target['label']}: {r['group']}", r["mean"] * 100 if share else r["mean"],
                  study.check_for(target, group=(factor, r["group"])))
    names = [r["group"] for r in order]
    missing_check(study, values, labels, names)
    result = {"factor": factor, "rows": rows, "labels": labels, "values": values}

    if len(order) == 2:
        a, b = order[0]["group"], order[1]["group"]
        xa, xb = _arrays(values, labels, a), _arrays(values, labels, b)
        typical = False
        if share:
            stat = selector.proportions(int(xb.sum()), len(xb), int(xa.sum()), len(xa), what=target["label"], labels=(b, a))
        else:
            typical = bool(re.search(r"\btypical(?:ly)?\b|\bmedian\b", study.plan.question or "", re.I))
            stat = selector.two_groups(xb, xa, what=target["label"], labels=(b, a), **({"estimand": "typical"} if typical else {}))
        stat = study.test(stat, f"{a} against {b}", "Whether the gap is more than ordinary variation would produce", "primary")
        diff = float(xa.mean() - xb.mean())
        effect = None
        if share:
            effect = m.cramers_v(float(_chi(xa, xb)), len(xa) + len(xb), (2, 2)) if 0 < xa.sum() + xb.sum() < len(xa) + len(xb) else 0.0
            size = band(effect, "v")
        else:
            effect = m.hedges_g(xb, xa)
            size = band(effect, "g")
        iv = stat.get("interval")
        study.record("effect", "Size of the difference", "How large the gap is",
                     {"difference": diff, "difference_points": diff * 100, "standardised_effect": effect,
                      "interval_points": None if not iv else [iv["low"] * 100, iv["high"] * 100]}, method="difference")
        shown = (lambda v: say(num(v * 100, 2))) if share else (lambda v: say(num(v, 2)))
        unit = " percentage points" if share else ""
        per = "" if share or target["kind"] != "column" else \
            f"Average {target['label'].removeprefix('average ')} per record. "
        detail = (f"{per}{a}: {pct(order[0]['mean']) if share else shown(order[0]['mean'])} (n={say(order[0]['n'])}). "
                  f"{b}: {pct(order[1]['mean']) if share else shown(order[1]['mean'])} (n={say(order[1]['n'])}). "
                  f"Difference ({a} minus {b}): {shown(diff)}{unit}")
        if not share and typical:
            detail = (f"Typical (median) {target['label'].removeprefix('average ')} per record. "
                      f"{a}: {shown(order[0]['median'])} (n={say(order[0]['n'])}). "
                      f"{b}: {shown(order[1]['median'])} (n={say(order[1]['n'])}). "
                      f"Averages, for reference: {a} {shown(order[0]['mean'])}, {b} {shown(order[1]['mean'])}")
        elif iv:
            detail += f", 95% interval {shown(iv['low'])} to {shown(iv['high'])}"
        if stat["status"] == "ok" and stat.get("test"):
            detail += f"; {stat['method_label']}, {p_text(stat['test']['p_value'])}"
            if effect is not None and not (not share and typical):
                detail += f"; {size} effect ({'Cramér’s V' if share else 'Hedges’ g'} {say(num(effect, 2))})"
        detail += "."
        if not share and target["kind"] == "column" and target.get("additive"):
            study.record("totals", "Totals of the two groups", "What each group adds up to",
                         {a: float(xa.sum()), b: float(xb.sum())}, method="sum")
            detail += f" In total: {a} {say(num(float(xa.sum()), 2))}, {b} {say(num(float(xb.sum()), 2))}."
        sig = stat.get("significant")
        if sig and size != "negligible":
            verdict = "supported"
            title = f"{target['label'].capitalize()} is {'higher' if diff > 0 else 'lower'} for {a} than for {b}"
        elif sig:
            verdict = "partly"
            title = f"A real but very small difference between {a} and {b}"
            detail += " The gap is unlikely to be chance but is too small to matter much in practice."
        elif sig is False:
            verdict = "not_supported"
            title = f"No clear difference between {a} and {b}"
            detail += " This does not show the groups are equal." + ("" if share else minimum_text(study, xa, xb))
        else:
            verdict = "inconclusive"
            title = f"The difference between {a} and {b} could not be tested"
            detail += f" {stat.get('reason') or ''}"
        note = None
        problems = []
        if not share and stat["status"] != "ok":
            # a test of means could not be run (too skewed or too few): the other question, whether one group tends to be
            # higher, can often still be asked of the same records, and is reported as that question, not as a test of means
            ranked = selector.two_groups(xb, xa, what=target["label"], labels=(b, a), estimand="typical")
            if ranked["status"] == "ok":
                ranked = study.test(ranked, f"{a} against {b} (rank based)", "Whether one group tends to be higher, which needs "
                                    "no assumption about the shape of the values", "supporting")
                detail += (f" A different question can be tested: whether {a} or {b} tends to have the higher value. "
                           f"{ranked['method_label']} gives {p_text(ranked['test']['p_value'])}"
                           + (", so one group does tend to be higher (this says nothing about the size of the difference in means)."
                              if ranked.get("significant") else ", so there is no clear tendency for one group to be higher."))
        if not share and stat["status"] == "ok":
            ranked = selector.two_groups(xb, xa, what=target["label"], labels=(b, a), estimand="typical")
            if ranked["status"] == "ok":
                ranked = study.test(ranked, f"{a} against {b} (rank based)", "A check that does not depend on the mean", "robustness")
                if bool(ranked["significant"]) != bool(sig):
                    study.limit("A rank-based test, which looks at which group tends to be higher rather than at the mean, "
                                f"reaches a different conclusion ({p_text(ranked['test']['p_value'])}); the result is "
                                "sensitive to how the question is measured.")
                    verdict = "partly" if verdict == "supported" else verdict
                    problems.append("a rank-based test reaches a different conclusion")
        if not share:           # asked whether or not a test could run: extreme records are often why it could not
            note = outlier_check(study, values, labels, [a, b], diff)
            if note:
                detail += " " + note
            if note and note.startswith("Fragile"):          # a result that a few records make is not reported as settled
                problems.append("the result depends on a few extreme records")
                if verdict == "supported":
                    verdict = "partly"
                    title += ", but much of that rests on a few extreme records"
        if min(len(xa), len(xb)) < 20:
            study.limit(f"One group has only {say(min(len(xa), len(xb)))} records; the estimate is imprecise.")
            problems.append("one group has fewer than 20 records")
        study.finding(title, detail, verdict, importance=3.0)
        study.headline = detail if verdict != "supported" else f"{title}: {detail}"
        study.verdict = (verdict, title)
        result.update(a=a, b=b, difference=diff, stat=stat, verdict=verdict, effect=effect, size=size)
        if deep and (not share or also is not None) and len(xa) >= MIN_SEGMENT and len(xb) >= MIN_SEGMENT:
            _confounders(study, values, labels, a, b, diff, target, factor, sig, also)
        result["outlier_note"] = note
        status = {"supported": "Supported", "partly": "Weakened", "not_supported": "Inconclusive", "inconclusive": "Not testable"}[verdict]
        if verdict == "not_supported":
            mde = None if share else minimum_detectable(xa, xb)
            sd = float(np.std(np.concatenate([xa, xb]), ddof=1))
            status = "Weakened" if mde is not None and sd and mde <= 0.35 * sd else "Inconclusive"
        result["status"] = status
        if study.verdict[1] != title:                        # another column held fixed changed the reading
            problems.append(study.verdict[1][0].lower() + study.verdict[1][1:])
        study.hypothesis(f"{target['label'].capitalize()} differs between {a} and {b}", status, [detail],
                         effect=f"{shown(diff)}{unit}",
                         statistical="clear" if sig else "within_variation" if sig is False else "not_tested",
                         practical=evidence.practical_size(size), problems=problems)
        study.suggest(f"Does the difference in {target['label']} between {label(factor)} groups remain after controlling for "
                      "other variables?")
    else:
        if share:
            keep = labels.isin(names) & values.notna()
            stat = selector.contingency(labels[keep], values[keep].map({1.0: "yes", 0.0: "no"}), row_name=label(factor),
                                        col_name=target["label"])
            effect = stat.get("estimate")
            size = band(effect, "v")
        else:
            arrays = {g: _arrays(values, labels, g) for g in names}
            stat = selector.k_groups(arrays, what=target["label"], group_name=label(factor))
            large = {g: a for g, a in arrays.items() if len(a) >= MIN_SEGMENT}
            if stat["status"] != "ok" and 2 <= len(large) < len(arrays):
                retried = selector.k_groups(large, what=target["label"], group_name=label(factor))
                if retried["status"] == "ok":            # a handful of records must not leave the main groups untested
                    left = ", ".join(f"{g} (n={say(len(a))})" for g, a in arrays.items() if g not in large)
                    study.limit(f"The test leaves out {left}: fewer than {MIN_SEGMENT} records is too few to test. Those "
                                "records are still shown in the table.")
                    stat = retried
                    rows = [r for r in rows if r["group"] in large]
                    high, low = rows[0], rows[-1]
            effect = next((e["value"] for e in stat.get("effects", []) if e["name"].startswith("eta")), None)
            size = band(effect, "share")
        stat = study.test(stat, f"{target['label']} across {label(factor)} groups",
                          "Whether any group differs more than chance would produce", "primary")
        high, low = rows[0], rows[-1]
        fmt_ = pct if share else (lambda v: say(num(v, 2)))
        spread = high["mean"] - low["mean"]
        study.record("effect", "Spread between groups", "Gap between the highest and lowest group",
                     {"spread": spread, "spread_points": spread * 100, "effect": effect,
                      "effect_percent": None if effect is None else effect * 100}, method="difference")
        detail = (f"Highest: {high['group']} at {fmt_(high['mean'])} (n={say(high['n'])}). Lowest: {low['group']} at "
                  f"{fmt_(low['mean'])} (n={say(low['n'])}). Gap: "
                  f"{say(num(spread * (100 if share else 1), 2))}{' percentage points' if share else ''}.")
        sig = stat.get("significant")
        if stat["status"] == "ok" and stat.get("test"):
            detail += f" {stat['method_label']} across the {say(len(rows))} groups: {p_text(stat['test']['p_value'])}"
            if effect is not None:
                detail += (f"; {size} effect (Cramér’s V {say(num(effect, 2))})" if share else
                           f"; group membership accounts for {pct(effect)} of the variation (a {size} effect)")
            detail += "."
        else:
            detail += f" {stat.get('reason') or ''}"
        if sig and size != "negligible":
            verdict, title = "supported", f"{target['label'].capitalize()} differs between {label(factor)} groups"
        elif sig:
            verdict, title = "partly", f"{label(factor).capitalize()} groups differ, but only slightly"
        elif sig is False:
            verdict, title = "not_supported", f"No clear difference in {target['label']} between {label(factor)} groups"
            detail += " This does not show the groups are equal."
        else:
            verdict, title = "inconclusive", f"The {label(factor)} groups could not be tested"
        separated = [c for c in stat.get("comparisons", []) if c.get("p_adjusted") is not None
                     and c["p_adjusted"] < config.HYP_SIGNIFICANCE_ALPHA]
        if stat.get("comparisons"):
            study.table(f"Pairs of {label(factor)} groups", ["group", "compared with", "difference (second minus first)",
                                                            "p", "adjusted p (Holm)"],
                        [[c["groups"][0], c["groups"][1], c["estimate"], c["p_value"], c["p_adjusted"]] for c in stat["comparisons"]])
            study.record("pairs", "Pairs that differ", "Which pairs remain after correcting for many comparisons",
                         {"pairs_tested": len(stat["comparisons"]), "pairs_distinct": len(separated)}, method="Holm")
            detail += (f" {say(len(separated))} of {say(len(stat['comparisons']))} pairs of groups differ after correcting for "
                       "making several comparisons.")
        study.finding(title, detail, verdict, importance=3.0)
        count = (lambda r: f", n={say(r['n'])}" if r["n"] < MIN_SEGMENT or verdict == "inconclusive" else "")
        average = "" if share or target["kind"] != "column" or target["label"].startswith("average ") else \
            f" by average {target['label']}"
        study.headline = (f"{title}. Highest{average}: {high['group']} ({fmt_(high['mean'])}{count(high)}); lowest: "
                          f"{low['group']} ({fmt_(low['mean'])}{count(low)}).")
        if verdict == "inconclusive" and stat.get("reason"):
            study.headline += " No test was run: " + re.split(r"(?<=\.)\s+(?=[A-Z'])", str(stat["reason"]))[0]
        study.verdict = (verdict, title)
        result.update(stat=stat, verdict=verdict, effect=effect, size=size)
        status = {"supported": "Supported", "partly": "Weakened", "not_supported": "Inconclusive", "inconclusive": "Not testable"}[verdict]
        result["status"] = status
        claim = study.hypothesis(f"{target['label'].capitalize()} differs between {label(factor)} groups", status, [detail],
                                 effect="" if effect is None else f"effect size {say(num(effect, 3))}",
                                 statistical={True: "clear", False: "within_variation"}.get(stat.get("significant"), "not_tested"),
                                 practical=evidence.practical_size(size))
        study.suggest(f"Why is {target['label']} different in {low['group']}?")
        if also is not None:
            before = study.verdict[1]
            _spread_checks(study, result, target, factor, also, share)
            if result.get("fragile"):
                claim["grades"] = evidence.with_problem(claim["grades"], "the result depends on a few extreme records")
                if study.verdict[0] == "supported":
                    study.verdict = ("partly", f"{before}, but the result rests on a few extreme records")
                    claim["status"] = result["status"] = "Weakened"
            if study.verdict[1] != before and not study.verdict[1].startswith(before):
                claim["grades"] = evidence.with_problem(claim["grades"], study.verdict[1][0].lower() + study.verdict[1][1:])
    study.assume("Groups are compared on the records as they are; the differences are associations, not proof that "
                 f"{label(factor)} causes them.")
    return result


def _chi(xa: np.ndarray, xb: np.ndarray) -> float:
    table = np.array([[xa.sum(), len(xa) - xa.sum()], [xb.sum(), len(xb) - xb.sum()]], float)
    expected = m.expected_counts(table)
    return float(((table - expected) ** 2 / expected).sum())


def _spread_checks(study: Study, result: dict, target: dict, factor: str, also: list[str], share: bool) -> None:
    """For three or more groups: the same checks a pair of groups gets -- extreme records, other columns held fixed,
    and whether the order of the highest and lowest group reverses within another column."""
    values, labels, rows = result["values"], result["labels"], result["rows"]
    names = [r["group"] for r in rows]
    high, low, significant = rows[0]["group"], rows[-1]["group"], bool(result["stat"].get("significant"))
    title = study.verdict[1]
    if not share:
        y = values[labels.isin(names)].dropna()
        q1, q3 = np.percentile(y, [25, 75])
        extreme = (values < q1 - 3 * (q3 - q1)) | (values > q3 + 3 * (q3 - q1)) if q3 > q1 else values != values
        k = int((extreme & labels.isin(names)).sum())
        if not k:
            result["outlier_note"] = "No value lies far outside the usual range (3 interquartile ranges)."
        else:
            kept = values.where(~extreme)
            again = selector.k_groups({g: _arrays(kept, labels, g) for g in names}, what=target["label"], group_name=label(factor))
            again = study.test(again, f"{target['label']} across {label(factor)} groups without extreme values",
                               "Whether a few extreme records produce the difference", "robustness")
            changed = again["status"] == "ok" and bool(again["significant"]) != significant
            result["outlier_note"] = (f"Fragile: without {say(k)} extreme record(s) the result changes." if changed else
                                      f"Without {say(k)} extreme record(s) the result is the same.")
            if changed:
                study.limit(f"Whether the {label(factor)} groups differ depends on {say(k)} extreme record(s).")
                result["fragile"] = True
        study.record("robustness", f"Extreme values and {label(factor)}", "Whether extreme records produce the difference",
                     {"extreme_records": k}, method="3 x IQR rule")
    controls = control_columns(study, target, factor, first=also)
    if not controls:
        return
    held = {c: (pd.to_numeric(study.df[c], errors="coerce") if study.is_numeric(c) else study.groups(c)) for c in controls}
    names_held = ", ".join(label(c) for c in controls)
    before = models.added_term(values, factor, labels, {}, what=target["label"])
    after = models.added_term(values, factor, labels, held, what=target["label"])
    study.test(before, f"{label(factor)} on its own", "Share of variation explained before adjustment", "unadjusted")
    after = study.test(after, f"{label(factor)} holding {names_held} fixed", "Whether the groups still differ after adjustment",
                       "adjusted")
    if after["status"] != "ok" or before["status"] != "ok":
        study.limit(f"The {label(factor)} comparison could not be adjusted for {names_held}: "
                    f"{after.get('reason') or before.get('reason')}")
    elif before["significant"]:
        removed = None if not before["estimate"] else 1 - after["estimate"] / before["estimate"]
        gone = not after["significant"]
        overlap = removed is not None and removed >= config.STAT_ATTENUATION_SHARE
        word = "is no longer clear" if gone else "largely overlaps" if overlap else "remains"
        text = (f"{label(factor).capitalize()} accounts for {pct(before['estimate'])} of the variation on its own and "
                f"{pct(after['estimate'])} beyond {names_held} ({p_text(after['test']['p_value'])}).")
        study.finding(f"With {names_held} held fixed, the {label(factor)} difference {word}", text,
                      "partly" if gone or overlap else "supported", importance=2.4)
        result["adjusted_word"] = word
        if gone or overlap:
            study.verdict = ("partly", f"The difference {word} with {names_held} held fixed")
            study.headline += f" With {names_held} held fixed, the difference {word}."
            for f in study.findings:
                if f["title"] == title:
                    f.update(title=f"Before adjustment: {title}", verdict="partly")
    for found in simpson_check(study, values, labels, high, low, [c for c in controls if c in study.catalog.dimensions],
                               rows[0]["mean"] - rows[-1]["mean"], target):
        if found["kind"] == "reversal":
            study.verdict = ("partly", f"{high} and {low} reverse within {label(found['column'])} groups")
            study.headline += f" Within every {label(found['column'])} group, {high} and {low} are the other way round."


def _confounders(study: Study, values, labels, a, b, diff, target, factor, significant,
                 also: list[str] | None = None) -> None:
    controls = control_columns(study, target, factor, first=also)
    if not controls:
        return
    unadjusted_title = study.verdict[1]
    results = adjusted_pair(study, values, labels, a, b, controls, target, factor)
    ok = [r for r in results if r["status"] == "ok"]
    if ok:
        study.table("The same difference with other columns held fixed",
                    ["held fixed", "records", "unadjusted", "adjusted", "95% low", "95% high", "p", "share removed (%)"],
                    [[r["name"], r["n"], r["raw"], r["adjusted"], r["low"], r["high"], r["p"],
                      _x(r["attenuation"], 100)] for r in ok],
                    "Least-squares regression with robust standard errors, on complete rows.")
    simpson = simpson_check(study, values, labels, a, b, [c for c in controls if c in study.catalog.dimensions], diff, target)
    if not significant:
        return
    singles = [r for r in ok if len(r["controls"]) == 1]
    removed = [r for r in singles if r["attenuation"] is not None and r["attenuation"] >= config.STAT_ATTENUATION_SHARE]
    joint = next((r for r in ok if len(r["controls"]) > 1), None)
    for r in removed:
        c = r["controls"][0]
        study.finding(f"Much of the gap overlaps with {label(c)}",
                      f"Holding {label(c)} fixed changes the difference from {say(num(r['raw'], 2))} to "
                      f"{say(num(r['adjusted'], 2))}, removing {pct(r['attenuation'])} of it. The two columns are entangled, "
                      "so the gap cannot be attributed to either one from this data.", "partly", importance=2.5)
        study.hypothesis(f"The {label(factor)} gap is separate from {label(c)}", "Overlapping factor",
                         [f"Adjusting for {label(c)} removes {pct(r['attenuation'])} of the difference."])
    if joint:
        remains = joint["p"] < config.HYP_SIGNIFICANCE_ALPHA and np.sign(joint["adjusted"]) == np.sign(joint["raw"])
        study.finding(f"With all of {joint['name']} held fixed, the gap {'remains' if remains else 'is no longer clear'}",
                      f"Adjusted difference {say(num(joint['adjusted'], 2))} (95% interval {say(num(joint['low'], 2))} to "
                      f"{say(num(joint['high'], 2))}, {p_text(joint['p'])}), against {say(num(joint['raw'], 2))} unadjusted, "
                      f"on {say(joint['n'])} complete rows.", "supported" if remains and not removed else "partly",
                      importance=2.4)
    reversed_in = [s["column"] for s in simpson if s["kind"] == "reversal"]
    gone = [r for r in removed if r["p"] >= config.HYP_SIGNIFICANCE_ALPHA]
    unclear = joint is not None and not (joint["p"] < config.HYP_SIGNIFICANCE_ALPHA and np.sign(joint["adjusted"]) == np.sign(joint["raw"]))
    adjusted_title = None
    if reversed_in:
        adjusted_title = f"The difference reverses within {label(reversed_in[0])} groups"
    elif gone:
        r = min(gone, key=lambda r: abs(r["adjusted"]))
        adjusted_title = f"The apparent difference disappears once {label(r['controls'][0])} is held fixed"
    elif removed:
        r = min(removed, key=lambda r: abs(r["adjusted"]))
        adjusted_title = f"Much of the difference overlaps with {label(r['controls'][0])}"
    elif unclear:
        adjusted_title = f"The difference is no longer clear with {joint['name']} held fixed"
    if adjusted_title:
        study.verdict = ("partly", adjusted_title)
        for f in study.findings:
            if f["title"] == unadjusted_title:
                f.update(title=f"Before adjustment: {unadjusted_title}", verdict="partly")
    # the first sentence a reader sees must not stand without what undoes it
    if reversed_in:
        study.headline += (f" However, within every {label(reversed_in[0])} group the difference runs the other way, so the "
                           "overall figure should not be read on its own.")
    elif removed:
        r = min(removed, key=lambda r: abs(r["adjusted"]))
        if r["p"] >= config.HYP_SIGNIFICANCE_ALPHA:
            study.headline += f" This apparent difference disappears once {label(r['controls'][0])} is held fixed."
        study.headline += (f" However, much of this gap overlaps with {label(r['controls'][0])}: holding it fixed, the "
                           f"difference is {say(num(r['adjusted'], 2))}.")
    elif unclear:
        study.headline += (f" However, with {joint['name']} held fixed together the difference is no longer clear: it is "
                           f"{say(num(joint['adjusted'], 2))} ({p_text(joint['p'])}).")


def stratified(study: Study, factor: str, stratum: str, levels: list[str] | None = None) -> None:
    """The comparison repeated inside each level of another column, and a test of whether it changes between them."""
    target = study.plan.target
    values, labels, strata = study.values(target), study.groups(factor), study.groups(stratum)
    names = levels or [str(g) for g in labels.dropna().value_counts().index]
    if levels is None and len(names) > 6:
        names = names[:6]
        study.limit(f"Only the 6 largest {label(factor)} groups are broken down by {label(stratum)}.")
    rows, tests = [], []
    for s in sorted(strata.dropna().unique()):
        inside = strata == s
        part = group_rows(values[inside], labels[inside], names)
        if len(part) < 2:
            continue
        by = {r["group"]: r for r in part}
        if len(names) == 2 and all(n in by for n in names):
            a, b = names
            xa = values[inside & (labels == a)].dropna().to_numpy(float)
            xb = values[inside & (labels == b)].dropna().to_numpy(float)
            stat = selector.two_groups(xb, xa, what=target["label"], labels=(b, a))
            tests.append((str(s), stat))
            rows.append([str(s), len(xa), by[a]["mean"], len(xb), by[b]["mean"], by[a]["mean"] - by[b]["mean"]])
        else:
            for r in part:
                rows.append([str(s), r["group"], r["n"], r["mean"]])
    if not rows:
        study.limit(f"No level of {label(stratum)} holds enough records in two groups to repeat the comparison.")
        return
    if tests:
        ps = [t["test"]["p_value"] for _, t in tests if t.get("test")]
        adjusted = iter(m.holm(ps))
        a, b = names
        full = []
        for row, (s, stat) in zip(rows, tests):
            p = stat["test"]["p_value"] if stat.get("test") else None
            q = next(adjusted) if p is not None else None
            if p is not None:
                stat = with_adjustment(stat, q, "Holm", f"{label(factor)} within each {label(stratum)}", len(ps))
            study.test(stat, f"{a} against {b} within {label(stratum)} = {s}", "The comparison inside one group", "stratum")
            full.append(row + [p, q])
        study.table(f"{a} against {b} within each {label(stratum)}",
                    [label(stratum), f"records {a}", f"mean {a}", f"records {b}", f"mean {b}", "difference", "p",
                     "adjusted p (Holm)"], full)
        signs = {np.sign(r[5]) for r in full}
        gaps = [r[5] for r in full]
        study.finding(f"The comparison within each {label(stratum)}",
                      f"The difference ({a} minus {b}) ranges from {say(num(min(gaps), 2))} to {say(num(max(gaps), 2))} across "
                      f"the {say(len(full))} levels of {label(stratum)}"
                      + (", with the same direction in each." if len(signs) == 1 else ", and its direction is not the same in all."),
                      "supported" if len(signs) == 1 else "partly", importance=2.6)
    else:
        study.table(f"{target['label']} by {label(factor)} within each {label(stratum)}",
                    [label(stratum), label(factor), "records", "mean"], rows)
    _interaction_test(study, values, factor, labels, stratum, strata, names)
    series = []
    for g in names:
        part = pd.DataFrame({"y": values, "g": labels, "s": strata}).dropna()
        means = part[part["g"] == g].groupby("s")["y"].mean()
        series.append({"type": "bar", "name": g, "x": [str(i) for i in means.index], "y": [num(v, 4) for v in means]})
    study.charts.append({"title": f"{target['label']} by {label(stratum)} and {label(factor)}", "plotly_json": {
        "data": series, "layout": {"barmode": "group", "title": {"text": f"{target['label']} by {label(stratum)} and {label(factor)}"},
                                   "xaxis": {"title": {"text": label(stratum)}, "type": "category"},
                                   "yaxis": {"title": {"text": target["label"]}}}}})


def _interaction_test(study: Study, values, factor, labels, stratum, strata, names) -> dict:
    target = study.plan.target
    keep = labels.isin(names)
    stat = models.interaction(values[keep], label(factor), labels[keep], label(stratum), strata[keep], what=target["label"])
    stat = study.test(stat, f"Does the {label(factor)} difference depend on {label(stratum)}?",
                      "Test of the interaction between the two columns", "interaction")
    if stat["status"] != "ok":
        study.limit(f"Whether the difference changes with {label(stratum)} could not be tested: {stat['reason']}")
        study.hypothesis(f"The {label(factor)} difference depends on {label(stratum)}", "Not testable", [stat["reason"]])
        return stat
    p, share = stat["test"]["p_value"], stat["estimate"]
    if stat["significant"]:
        study.finding(f"The {label(factor)} difference changes with {label(stratum)}",
                      f"The interaction adds {pct(share)} of explained variation ({p_text(p)}), so a single overall "
                      "difference does not describe every group.", "supported", importance=2.2)
        study.hypothesis(f"The {label(factor)} difference depends on {label(stratum)}", "Supported",
                         [f"Interaction test {p_text(p)}."], effect=f"{pct(share)} of variation")
    else:
        study.finding(f"No clear evidence that the difference depends on {label(stratum)}",
                      f"Interaction test: {p_text(p)}. Interaction tests need many records to detect moderate effects, so "
                      "this does not show the difference is the same everywhere.", "not_supported", importance=1.0)
        study.hypothesis(f"The {label(factor)} difference depends on {label(stratum)}", "Inconclusive",
                         [f"Interaction test {p_text(p)}."])
    return stat


def interaction(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    factor = plan.factor
    moderators = ([plan.stratify] if plan.stratify not in (None, "*") else
                  study.capped([d for d in study.catalog.dimensions if d != factor and d not in target.get("columns", [])
                                and study.catalog.col(d).unique <= 8], 12, "The search for where the difference changes"))
    if not moderators:
        compare(study)
        study.limit("There is no other grouping column to compare the difference across.")
        return
    compare(study, deep=False)
    base_headline = study.headline
    if len(moderators) == 1:
        stratified(study, factor, moderators[0], plan.levels)
        stats = [s for s in study.statistics if s["role"] == "interaction"]
        depends = bool(stats and stats[-1].get("significant"))
    else:
        values, labels = study.values(target), study.groups(factor)
        results = []
        for mod in moderators:
            stat = models.interaction(values, label(factor), labels, label(mod), study.groups(mod), what=target["label"])
            results.append((mod, stat))
        ps = [s["test"]["p_value"] for _, s in results if s["status"] == "ok"]
        adjusted = iter(m.holm(ps))
        rows, hits = [], []
        for mod, stat in results:
            if stat["status"] != "ok":
                rows.append([label(mod), None, None, None, stat["reason"]])
                continue
            q = next(adjusted)
            stat = with_adjustment(stat, q, "Holm", "interaction tests across columns", len(ps))
            study.test(stat, f"{label(factor)} × {label(mod)}", "Test of one interaction", "interaction")
            rows.append([label(mod), stat["estimate"] * 100, stat["test"]["p_value"], q, ""])
            if q < config.HYP_SIGNIFICANCE_ALPHA:
                hits.append(mod)
        study.table(f"Does the {label(factor)} difference depend on another column?",
                    ["other column", "added variation (%)", "p", "adjusted p (Holm)", "note"], rows)
        for mod in hits:
            stratified(study, factor, mod, plan.levels)
        depends = bool(hits)
        if hits:
            study.finding("The difference is not the same everywhere",
                          f"It changes with {', '.join(label(h) for h in hits)} after correcting for several tests.",
                          "supported", importance=2.5)
        else:
            study.finding("No column clearly changes the difference",
                          f"None of {say(len(ps))} interaction tests holds after correcting for making several of them. Small "
                          "interactions would need far more records to detect.", "not_supported", importance=2.0)
    study.headline = (f"The association of {label(factor)} with {target['label']} "
                      + ("differs between groups." if depends else "shows no clear change between groups.")
                      + " " + base_headline)
    study.verdict = ("supported" if depends else "not_supported",
                     "The difference depends on another column" if depends else "No clear dependence on another column")


def controlled(study: Study) -> None:
    """Does the factor's association remain once the named columns are held fixed?"""
    plan, target = study.plan, study.plan.target
    factor = plan.factor
    controls = control_columns(study, target, factor, plan.controls)
    related = [c for c in controls if c in study.related(target)]
    if related:
        study.assume(f"{', '.join(label(c) for c in related)} is itself a measured outcome; holding it fixed asks whether "
                     "the difference goes beyond what that score already shows, not whether it is explained.")
    if target["kind"] in ("ratio", "category"):
        compare(study, deep=False)
        study.limit("Holding other columns fixed needs one numeric or yes/no outcome per record.")
        study.verdict = ("inconclusive", "This outcome cannot be adjusted")
        return
    base = compare(study, deep=False)
    if base is None:
        return
    unadjusted = (len(study.findings), len(study.hypotheses))      # what is recorded after this is not "before adjustment"
    base_headline = study.headline
    values, labels = study.values(target), study.groups(factor)
    if "a" in base:
        a, b, diff = base["a"], base["b"], base["difference"]
        labels = base["labels"]
        results = adjusted_pair(study, values, labels, a, b, controls, target, factor)
        ok = [r for r in results if r["status"] == "ok"]
        for r in results:
            if r["status"] != "ok":
                study.limit(f"Could not adjust for {r['name']}: {r['reason']}.")
                study.hypothesis(f"The difference remains holding {r['name']} fixed", "Not testable", [r["reason"]])
        if not ok:
            study.verdict = ("inconclusive", "The adjustment could not be estimated")
            study.headline = base_headline + " The difference could not be adjusted for the other columns."
            return
        study.table(f"{a} minus {b} with other columns held fixed",
                    ["held fixed", "records", "unadjusted", "adjusted", "95% low", "95% high", "p", "share removed (%)"],
                    [[r["name"], r["n"], r["raw"], r["adjusted"], r["low"], r["high"], r["p"], _x(r["attenuation"], 100)]
                     for r in ok], "Least-squares regression with robust standard errors, on complete rows.")
        simpson = simpson_check(study, values, labels, a, b, [c for c in controls if c in study.catalog.dimensions], diff, target)
        for c in [c for c in controls if c in study.catalog.dimensions][:2]:
            stratified(study, factor, c, [a, b])
        key = ok[-1]
        same_sign = np.sign(key["adjusted"]) == np.sign(key["raw"])
        att = key["attenuation"]
        clear = key["p"] < config.HYP_SIGNIFICANCE_ALPHA
        reversed_ = (not same_sign and clear) or any(s["kind"] == "reversal" for s in simpson)
        if reversed_:
            verdict, word, status = "not_supported", "reverses", "Weakened"
        elif clear and same_sign and (att is None or att < config.STAT_ATTENUATION_SHARE):
            verdict, word, status = "supported", "remains", "Supported"
        elif att is not None and att >= config.STAT_ATTENUATION_SHARE:
            verdict, word, status = "not_supported", "is largely accounted for" if clear else "disappears", "Overlapping factor"
        elif clear:
            verdict, word, status = "partly", "is reduced but still present", "Weakened"
        else:
            verdict, word, status = "inconclusive", "is no longer clearly distinguishable", "Inconclusive"
        if not base["stat"].get("significant") and not clear:
            verdict, word, status = "inconclusive", "was not clear before adjustment and is not after it", "Inconclusive"
        rate = target["kind"] == "rate"
        points = (lambda v: say(num(v * 100 if rate else v, 2)))
        unit = " percentage points" if rate else ""
        text = (f"Holding {key['name']} fixed, the difference ({a} minus {b}) is {points(key['adjusted'])}{unit} (95% interval "
                f"{points(key['low'])} to {points(key['high'])}, {p_text(key['p'])}) against "
                f"{points(key['raw'])}{unit} without adjustment, on {say(key['n'])} complete rows.")
        study.before_adjustment(*unadjusted, holds=verdict == "supported")
        study.finding(f"After adjustment the difference {word}", text, verdict, importance=4.0)
        study.hypothesis(f"The {label(factor)} difference in {target['label']} remains holding {key['name']} fixed", status,
                         [text], effect=f"{points(key['adjusted'])}{unit}")
        study.headline = f"After holding {key['name']} fixed, the difference {word}. {text}"
        study.verdict = (verdict, f"The difference {word} after adjustment")
    else:
        stat = models.added_term(values, factor, study.groups(factor), {c: study.control(c) for c in controls}, what=target["label"])
        raw = models.added_term(values, factor, study.groups(factor), {}, what=target["label"])
        study.test(raw, f"{label(factor)} on its own", "Share of variation explained before adjustment", "unadjusted")
        stat = study.test(stat, f"{label(factor)} holding {', '.join(label(c) for c in controls)} fixed",
                          "Whether the groups still differ after adjustment", "primary")
        if stat["status"] != "ok":
            study.verdict = ("inconclusive", "The adjustment could not be estimated")
            study.limit(f"The adjustment could not be estimated: {stat['reason']}")
            study.headline = base_headline
            return
        held = ", ".join(label(c) for c in stat["details"]["controls"])
        before, after = raw.get("estimate"), stat["estimate"]
        clear = stat["significant"]
        att = None if not before else 1 - after / before
        if clear and (att is None or att < config.STAT_ATTENUATION_SHARE):
            verdict, word, status = "supported", "remains", "Supported"
        elif att is not None and att >= config.STAT_ATTENUATION_SHARE:
            verdict, word, status = "not_supported", "is largely accounted for", "Overlapping factor"
        else:
            verdict, word, status = "inconclusive", "is no longer clearly distinguishable", "Inconclusive"
        if not raw.get("significant") and not clear:
            verdict, word, status = "inconclusive", "was not clear before adjustment and is not after it", "Inconclusive"
        text = (f"{label(factor).capitalize()} accounts for {pct(before)} of the variation on its own and {pct(after)} beyond "
                f"{held} ({p_text(stat['test']['p_value'])}).")
        study.before_adjustment(*unadjusted, holds=verdict == "supported")
        study.finding(f"After adjustment the group difference {word}", text, verdict, importance=4.0)
        study.hypothesis(f"{label(factor).capitalize()} groups differ in {target['label']} beyond {held}", status, [text])
        study.headline = f"After holding {held} fixed, the {label(factor)} difference {word}. {text}"
        study.verdict = (verdict, f"The difference {word} after adjustment")
    study.limit("Adjustment covers only the columns listed. Something the dataset does not record could still explain the difference.")


# --------------------------------------------------- ranking and segments --

def segment_scan(study: Study, dimensions: list[str], target: dict, combos: bool = True) -> list[dict]:
    """Every segment against everyone else, with one correction for having looked at all of them."""
    values = study.values(target)
    total = int(values.notna().sum())
    floor = max(MIN_SEGMENT, int(np.ceil(0.02 * total)))
    segments, skipped = [], 0

    def add(name: str, mask: pd.Series, cols: list[str]):
        nonlocal skipped
        inside, outside = values[mask].dropna().to_numpy(float), values[~mask].dropna().to_numpy(float)
        if len(inside) < floor or len(outside) < 2:
            skipped += 1
            return
        segments.append({"segment": name, "columns": cols, "n": int(len(inside)), "mean": float(inside.mean()),
                         "rest_mean": float(outside.mean()), "gap": float(inside.mean() - outside.mean()),
                         "inside": inside, "outside": outside})

    labelled = {d: study.groups(d) for d in dimensions}
    for d, g in labelled.items():
        for lv in sorted(g.dropna().unique()):
            add(f"{label(d)} = {lv}", g == lv, [d])
    if combos:
        eligible = [d for d in dimensions if labelled[d].nunique() <= 8]
        # pair up the columns whose own groups stand furthest apart, wherever they sit in the file
        widest = {d: max((abs(s["gap"]) for s in segments if s["columns"] == [d]), default=0.0) for d in eligible}
        strongest = set(sorted(eligible, key=lambda d: -widest[d])[:4])
        small = [d for d in eligible if d in strongest]
        if len(eligible) > len(small):
            study.limit(f"Columns were combined in pairs only among {', '.join(label(d) for d in small)}, those with the "
                        f"widest gaps on their own, out of {len(eligible)} that could be.")
        for i, a in enumerate(small):
            for b in small[i + 1:]:
                for la in sorted(labelled[a].dropna().unique()):
                    for lb in sorted(labelled[b].dropna().unique()):
                        add(f"{label(a)} = {la} and {label(b)} = {lb}", (labelled[a] == la) & (labelled[b] == lb), [a, b])
    ps = []
    for s in segments:
        if target["kind"] == "rate":
            stat = selector.proportions(int(s["outside"].sum()), len(s["outside"]), int(s["inside"].sum()), len(s["inside"]),
                                        what=target["label"], labels=("everyone else", s["segment"]))
        else:
            stat = selector.two_groups(s["outside"], s["inside"], what=target["label"], labels=("everyone else", s["segment"]))
        s["stat"] = stat
        s["p"] = stat["test"]["p_value"] if stat.get("test") else None
        ps.append(s["p"])
    tested = [p for p in ps if p is not None]
    adjusted = iter(m.holm(tested))
    for s in segments:
        s["q"] = next(adjusted) if s["p"] is not None else None
        s.pop("inside"), s.pop("outside")
    if skipped:
        study.limit(f"{say(skipped)} segment(s) with fewer than {say(floor)} records were not ranked: a very small group can "
                    "look extreme by chance.")
    study.record("segments", "Segments examined", "How many segments were compared",
                 {"segments_examined": len(segments), "smallest_segment_allowed": floor}, method="count")
    return segments


def rank(study: Study) -> None:
    """Which group is highest or lowest, and whether it really stands apart."""
    plan, target = study.plan, study.plan.target
    low = plan.direction != "high"
    if target["kind"] in special.KINDS:
        special.run(study)
        return
    if target["kind"] == "ratio":
        ratio_groups(study, plan.factor or study.catalog.dimensions[0], None, None, low=low)
        return
    if plan.factor is None:
        segments(study)
        return
    factor = plan.factor
    share = target["kind"] == "rate"
    values, labels = study.values(target), study.groups(factor)
    rows = [r for r in (share_rows if share else group_rows)(values, labels) if r["n"] >= 2]
    if len(rows) < 2:
        study.headline = f"{label(factor)} has fewer than two groups with enough records to rank."
        study.verdict = ("inconclusive", "Nothing to rank")
        return
    eligible = [r for r in rows if r["n"] >= MIN_SEGMENT] or rows
    if len(eligible) < len(rows):
        study.limit(f"Groups with fewer than {MIN_SEGMENT} records are listed but not named highest or lowest.")
    pick = min(eligible, key=lambda r: r["mean"]) if low else max(eligible, key=lambda r: r["mean"])
    word = "lowest" if low else "highest"
    study.record("ranking", f"{label(factor)} ranked by {target['label']}", "Group averages in order",
                 {"groups": [{**r, "percent": r["mean"] * 100} if share else r for r in rows]}, method="aggregation")
    ordered = sorted(rows, key=lambda r: r["mean"], reverse=not low)
    _table(study, factor, target, ordered, share)
    mean_chart(study, f"{target['label']} by {label(factor)}", factor, target, ordered, share)
    study.kpi(f"{word.capitalize()}: {pick['group']}", pick["mean"] * 100 if share else pick["mean"],
              study.check_for(target, group=(factor, pick["group"])))
    overall = float(values[labels.notna()].mean())
    study.kpi(f"All records: {target['label']}", overall * 100 if share else overall,
              study.check_for(target) if labels.notna().all() else None)
    mask = labels == pick["group"]
    inside, outside = values[mask].dropna().to_numpy(float), values[~mask & labels.notna()].dropna().to_numpy(float)
    if share:
        stat = selector.proportions(int(outside.sum()), len(outside), int(inside.sum()), len(inside), what=target["label"],
                                    labels=("everyone else", pick["group"]))
    else:
        stat = selector.two_groups(outside, inside, what=target["label"], labels=("everyone else", pick["group"]))
    # The group was picked because it is extreme, so its test is corrected for the number of groups it could have been.
    if stat.get("test"):
        stat = with_adjustment(stat, min(1.0, stat["test"]["p_value"] * len(eligible)), "Bonferroni",
                               "the group was chosen as the most extreme of the groups ranked", len(eligible))
    stat = study.test(stat, f"{pick['group']} against everyone else", "Whether the extreme group really stands apart", "primary")
    whole = selector.k_groups({r["group"]: values[labels == r["group"]].dropna().to_numpy(float) for r in rows},
                              what=target["label"], group_name=label(factor)) if not share else \
        selector.contingency(labels, values.map({1.0: "yes", 0.0: "no"}), row_name=label(factor), col_name=target["label"])
    whole = study.test(whole, f"All {label(factor)} groups together", "Whether the groups differ at all", "supporting")
    gap = float(inside.mean() - outside.mean())
    scale, unit = (100, " percentage points") if share else (1, "")
    study.record("effect", "Gap to everyone else", "How far the extreme group is from the rest",
                 {"group_mean": float(inside.mean()), "rest_mean": float(outside.mean()), "gap": gap, "gap_points": gap * 100,
                  "group_percent": float(inside.mean()) * 100, "rest_percent": float(outside.mean()) * 100}, method="difference")
    q = (stat.get("adjusted") or {}).get("p_value")
    value_text = pct(pick["mean"]) if share else say(num(pick["mean"], 2))
    rest_text = pct(float(outside.mean())) if share else say(num(float(outside.mean()), 2))
    average = "average " if target["kind"] == "column" and not target["label"].startswith("average ") else ""
    who = f"{label(factor)} {pick['group']}" if re.fullmatch(r"-?\d+(?:\.\d+)?", str(pick["group"])) else pick["group"]
    text = (f"{who} has the {word} {average}{target['label']}: {value_text} (n={say(pick['n'])}), against {rest_text} for "
            f"everyone else, a gap of {say(num(gap * scale, 2))}{unit}.")
    distinct = q is not None and q < config.HYP_SIGNIFICANCE_ALPHA
    if q is None:
        text += " The gap could not be tested."
        verdict = "descriptive"
    elif distinct:
        text += f" The gap holds after allowing for having picked the {word} of {say(len(eligible))} groups ({p_text(q)})."
        verdict = "supported"
    else:
        text += (f" After allowing for having picked the {word} of {say(len(eligible))} groups ({p_text(q)}) it is not clearly "
                 "separate from ordinary variation, so the ranking may not repeat on new data.")
        verdict = "inconclusive"
    study.finding(f"{pick['group']} ranks {word}", text, verdict, importance=3.0)
    study.headline = text
    study.verdict = (verdict, f"{pick['group']} ranks {word}" + ("" if distinct else ", but not clearly apart from the rest"))
    study.hypothesis(f"{pick['group']} differs from other {label(factor)} groups in {target['label']}",
                     "Supported" if distinct else "Inconclusive" if q is not None else "Not testable", [text])
    runner = ordered[1] if ordered[0]["group"] == pick["group"] and len(ordered) > 1 else None
    if runner:
        study.record("ranking", "Next group", "How close the next group is",
                     {"next_group_mean": runner["mean"], "next_group_percent": runner["mean"] * 100, "n": runner["n"]}, method="aggregation")
        study.finding("The next group", f"{runner['group']} follows at "
                      f"{pct(runner['mean']) if share else say(num(runner['mean'], 2))} (n={say(runner['n'])}).",
                      "descriptive", importance=1.0)
    others = [d for d in study.catalog.dimensions if d != factor and d not in target.get("columns", [])]
    if others and not share and pick["n"] >= MIN_SEGMENT:
        rest_labels = labels.map(lambda v: v if v == pick["group"] else "everyone else", na_action="ignore")
        _confounders(study, values, rest_labels, pick["group"], "everyone else", gap, target, factor, distinct)
        if study.verdict[0] == "partly" and distinct:
            study.verdict = ("partly", f"{pick['group']} ranks {word}, but the gap overlaps with another column")
    study.suggest(f"Why is {target['label']} {'low' if low else 'high'} in {pick['group']}?",
                  *(f"Compare the same groups by {label(d)}" for d in others[:1]))


def segments(study: Study) -> None:
    """Where the weakest (or strongest) segments are, across every grouping column."""
    plan, target = study.plan, study.plan.target
    low = plan.direction != "high"
    dims = [d for d in study.catalog.dimensions if d not in target.get("columns", [])
            and study.catalog.col(d).unique <= 20]
    asked = [d for d in plan.dimensions or [] if d in study.catalog.dimensions]
    dims = asked or study.capped(dims, 40, "The search for segments")
    found = segment_scan(study, dims, target)
    if not found:
        study.headline = "No segment has enough records to compare."
        study.verdict = ("inconclusive", "No segment large enough")
        return
    share = target["kind"] == "rate"
    scale = 100 if share else 1
    ordered = sorted(found, key=lambda s: s["gap"], reverse=not low)
    top = ordered[:10]
    study.table(f"{'Lowest' if low else 'Highest'} segments by {target['label']}",
                ["segment", "records", "segment average" + (" (%)" if share else ""), "everyone else" + (" (%)" if share else ""),
                 "gap", "p", "adjusted p (Holm)"],
                [[s["segment"], s["n"], s["mean"] * scale, s["rest_mean"] * scale, s["gap"] * scale, s["p"], s["q"]] for s in top],
                f"Adjusted for all {len(found)} segments examined.")
    study.charts.append({"title": f"{'Lowest' if low else 'Highest'} segments", "plotly_json": {
        "data": [{"type": "bar", "orientation": "h", "y": [s["segment"] for s in top][::-1],
                  "x": [num(s["mean"] * scale, 4) for s in top][::-1]}],
        "layout": {"title": {"text": f"{target['label']}: {'lowest' if low else 'highest'} segments"},
                   "yaxis": {"type": "category", "automargin": True}, "xaxis": {"title": {"text": target["label"]}}}}})
    clear = [s for s in ordered if s["q"] is not None and s["q"] < config.HYP_SIGNIFICANCE_ALPHA
             and (s["gap"] < 0 if low else s["gap"] > 0)]
    study.record("segments", "Segments that stand apart", "How many remain after correction",
                 {"segments_apart": len(clear), "segments_examined": len(found)}, method="Holm")
    pool = clear or ordered
    # one column at a time first: a combination of two columns is smaller and more extreme by construction
    shown = ([s for s in pool if len(s["columns"]) == 1][:2] + [s for s in pool if len(s["columns"]) > 1][:2])[:3] or pool[:3]
    for i, s in enumerate(shown):
        value = pct(s["mean"]) if share else say(num(s["mean"], 2))
        rest = pct(s["rest_mean"]) if share else say(num(s["rest_mean"], 2))
        apart = s in clear
        text = (f"{target['label']}: {value} (n={say(s['n'])}) against {rest} for everyone else, a gap of "
                f"{say(num(s['gap'] * scale, 2))}{' percentage points' if share else ''}"
                + (f" ({p_text(s['q'])} after correction)." if s["q"] is not None else ".")
                + ("" if apart else " This is not clearly more than chance."))
        study.record("segments", s["segment"], "One segment", {"mean": s["mean"], "percent": s["mean"] * 100,
                     "rest": s["rest_mean"], "rest_percent": s["rest_mean"] * 100, "gap": s["gap"], "gap_points": s["gap"] * 100,
                     "n": s["n"], "p_adjusted": s["q"]}, method="segment against the rest")
        study.finding(s["segment"], text, "supported" if apart else "inconclusive", importance=3.0 - i * 0.5)
        study.hypothesis(f"{s['segment']} has {'lower' if s['gap'] < 0 else 'higher'} {target['label']} than the rest",
                         "Supported" if apart else "Inconclusive", [text], effect=say(num(s["gap"] * scale, 2)))
        if i == 0:
            study.test(with_adjustment(s["stat"], s["q"], "Holm", "all segments examined", len(found)) if s["q"] is not None
                       else s["stat"], f"{s['segment']} against everyone else", "The most extreme segment", "primary")
    first = shown[0]
    written = (lambda v: pct(v)) if share else (lambda v: say(num(v, 2)))
    singles = [s for s in found if len(s["columns"]) == 1]
    if plan.intent == "rank" and singles:
        # "which group is highest" is answered by the group averages; whether it stands apart is said next to it
        pick = (min if low else max)(singles, key=lambda s: s["mean"])
        apart = pick in clear
        word = "lowest" if low else "highest"
        average = "" if target["label"].startswith("average ") else "average "
        text = (f"Of the single-column groups, {pick['segment']} has the {word} {average}{target['label']}: "
                f"{written(pick['mean'])} (n={say(pick['n'])}) against {written(pick['rest_mean'])} for everyone else")
        text += (f" ({p_text(pick['q'])} after correction)." if apart else
                 ", which is not clearly more than chance once every segment examined is allowed for.")
        study.record("segments", pick["segment"], f"The {word} single group", {
            "mean": pick["mean"], "percent": pick["mean"] * 100, "rest": pick["rest_mean"],
            "rest_percent": pick["rest_mean"] * 100, "n": pick["n"], "p_adjusted": pick["q"]}, method="group average")
        study.finding(f"{word.capitalize()} group: {pick['segment']}", text, "supported" if apart else "inconclusive",
                      importance=3.6)
        study.headline = text
        other = next((s for s in clear if len(s["columns"]) == 1 and s is not pick), None)
        if other and not apart:
            study.headline += (f" The clearest {'low' if low else 'high'} group is {other['segment']}: "
                               f"{written(other['mean'])} (n={say(other['n'])}).")
    elif clear:
        single = len(first["columns"]) == 1
        study.headline = (f"The {'lowest' if low else 'highest'} {'group' if single else 'combination'} that stands apart is "
                          f"{first['segment']}: {target['label']} {written(first['mean'])} (n={say(first['n'])}) against "
                          f"{written(first['rest_mean'])} for everyone else.")
        combo = next((s for s in shown if len(s["columns"]) > 1 and s in clear), None)
        if single and combo:
            study.headline += (f" The most extreme combination of two columns is {combo['segment']}: "
                               f"{written(combo['mean'])} (n={say(combo['n'])}).")
    else:
        study.headline = (f"No segment's {target['label']} is clearly apart from the rest once all {say(len(found))} segments "
                          "are allowed for.")
    study.verdict = ("supported" if clear else "inconclusive",
                     f"{len(clear)} segment(s) stand apart" if clear else "No segment clearly stands apart")
    if plan.intent == "rank" and singles and pick not in clear:
        study.verdict = ("partly" if clear else "inconclusive",
                         f"{pick['segment']} is {word} on average, but not clearly apart from the rest")
    study.limit("Segments overlap (one record belongs to several), so their gaps must not be added together.")
    study.suggest(f"Which factors are associated with {target['label']}?", f"Why is {target['label']} different in "
                  f"{first['segment'].split(' = ', 1)[-1].split(' and ')[0]}?")


def ratio_groups(study: Study, factor: str, levels, focus, low: bool = True) -> dict | None:
    """A ratio of totals (such as profit over revenue) per group. No per-record test exists for it."""
    from app import metric_engine as me

    target = study.plan.target
    labels = study.groups(factor)
    work = study.df.assign(**{"__group": labels})
    rows = []
    for g in sorted(labels.dropna().unique()):
        part = work[work["__group"] == g]
        top = me.evaluate(part, target["numerator"])["value"]
        bottom = me.evaluate(part, target["denominator"])["value"]
        if top is None or not bottom:
            continue
        rows.append({"group": str(g), "n": int(len(part)), "numerator": top, "denominator": bottom, "value": top / bottom})
    if levels:
        rows = [r for r in rows if r["group"] in levels] or rows
    if len(rows) < 2:
        study.headline = f"{target['label'].capitalize()} cannot be computed for two or more {label(factor)} groups."
        study.verdict = ("inconclusive", "Not enough groups with a non-zero denominator")
        study.limit("Groups whose denominator is zero have no ratio.")
        return None
    rows.sort(key=lambda r: r["value"], reverse=True)
    total_top = me.evaluate(study.df, target["numerator"])["value"]
    total_bottom = me.evaluate(study.df, target["denominator"])["value"]
    overall = total_top / total_bottom if total_top is not None and total_bottom else None
    scale = 100 if target.get("percent") else 1
    unit = "%" if target.get("percent") else ""
    study.record("ratio", f"{target['label']} by {label(factor)}", "Ratio of totals in each group",
                 {"groups": [{**r, "shown": r["value"] * scale, "weight_percent": r["denominator"] / total_bottom * 100 if total_bottom else None}
                             for r in rows], "overall": overall, "overall_shown": None if overall is None else overall * scale},
                 method=f"{target['numerator']} / {target['denominator']}")
    study.table(f"{target['label']} by {label(factor)}",
                [label(factor), "records", target["numerator"], target["denominator"], target["label"] + (" (%)" if unit else ""),
                 "share of denominator (%)"],
                [[r["group"], r["n"], r["numerator"], r["denominator"], r["value"] * scale,
                  r["denominator"] / total_bottom * 100 if total_bottom else None] for r in rows],
                "A ratio of totals: each group's total numerator over its total denominator, not an average of row ratios.")
    study.charts.append({"title": f"{target['label']} by {label(factor)}", "plotly_json": {
        "data": [{"type": "bar", "x": [r["group"] for r in rows[:MAX_GROUPS_SHOWN]],
                  "y": [num(r["value"] * scale, 4) for r in rows[:MAX_GROUPS_SHOWN]]}],
        "layout": {"title": {"text": f"{target['label']} by {label(factor)}"}, "xaxis": {"type": "category"}}}})
    if overall is not None:
        study.kpi(f"Overall {target['label']}", overall * scale,
                  {"type": "ratio", "numerator": target["numerator"], "denominator": target["denominator"], "scale": scale})
    pick = rows[-1] if low else rows[0]
    if focus:
        pick = next((r for r in rows if r["group"] == focus), pick)
    high, bottom_ = rows[0], rows[-1]
    text = (f"{target['label'].capitalize()} ranges from {say(num(bottom_['value'] * scale, 2))}{unit} ({bottom_['group']}) to "
            f"{say(num(high['value'] * scale, 2))}{unit} ({high['group']})"
            + (f"; overall it is {say(num(overall * scale, 2))}{unit}." if overall is not None else "."))
    study.finding(f"{target['label'].capitalize()} by {label(factor)}", text, "descriptive", importance=3.0)
    if overall is not None and total_bottom:
        pull = pick["denominator"] / total_bottom * (pick["value"] - overall)
        without = (total_top - pick["numerator"]) / (total_bottom - pick["denominator"]) if total_bottom != pick["denominator"] else None
        if without is not None:
            study.record("ratio", f"Weight of {pick['group']}", "How much one group moves the overall ratio",
                         {"overall_without": without * scale, "overall_with": overall * scale, "pull": pull * scale}, method="leave one group out")
            study.finding(f"Effect of {pick['group']} on the overall figure",
                          f"Leaving {pick['group']} out, the overall {target['label']} would be {say(num(without * scale, 2))}{unit} "
                          f"instead of {say(num(overall * scale, 2))}{unit}. This is arithmetic on the totals, not a prediction.",
                          "descriptive", importance=2.0)
    if study.plan.intent == "rank" or focus:
        # the question names a position or a group: answer it first
        shown = lambda r: f"{say(num(r['value'] * scale, 2))}{unit}"
        other = high if low else bottom_
        position = "the lowest" if pick is bottom_ else "the highest" if pick is high else None
        study.headline = (f"{pick['group']} has {position + ' ' if position else 'a '}{target['label']}"
                          f"{':' if position else ' of'} {shown(pick)}"
                          + (f"; the {'highest' if low else 'lowest'} is {other['group']} at {shown(other)}" if other is not pick else "")
                          + (f", and overall it is {say(num(overall * scale, 2))}{unit}." if overall is not None else "."))
    else:
        study.headline = text
    study.verdict = ("descriptive", "Ratio of totals compared across groups; no per-record significance test applies")
    study.limit("A ratio of totals has one value per group, so no significance test is reported for the differences.")
    return {"factor": factor, "rows": rows, "verdict": "descriptive", "status": "Inconclusive"}
