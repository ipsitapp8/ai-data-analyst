"""How two columns move together, and how two measurements of the same records differ."""
from __future__ import annotations

import numpy as np
import re

import pandas as pd

from app import config, evidence
from app.inquiry import groups
from app.inquiry.catalog import label
from app.inquiry.study import MIN_SEGMENT, Study, absence, band, num, pct, say
from app.stats import methods as m
from app.stats import models, selector, series as ts
from app.stats.result import p_text, with_adjustment

SCATTER_POINTS = 1500


def relationship(study: Study) -> None:
    plan = study.plan
    x_t, y_t = plan.other, plan.target
    x_cat = x_t["kind"] in ("category", "rate") and not study.is_numeric(x_t["columns"][0])
    y_cat = y_t["kind"] in ("category", "rate") and y_t["kind"] != "composite" and not study.is_numeric(y_t["columns"][0])
    if y_t["kind"] == "ratio" or x_t["kind"] == "ratio":
        study.headline = "A ratio of totals has no value per record, so it cannot be correlated record by record."
        study.verdict = ("inconclusive", "Not testable per record")
        study.limit("Ask how the ratio differs between groups instead.")
        study.record("relationship", "Not testable", "Why", {"records": int(len(study.df))}, method="count")
        return
    if x_cat and y_cat:
        categorical_pair(study, x_t["columns"][0], y_t["columns"][0])
        return
    if x_cat or y_cat:
        category, measure = (x_t, y_t) if x_cat else (y_t, x_t)
        plan.factor, plan.target, plan.levels, plan.focus = category["columns"][0], measure, None, None
        if plan.stratify and plan.stratify not in ("*", plan.factor):
            groups.compare(study, deep=False)
            groups.stratified(study, plan.factor, plan.stratify)
        else:
            groups.compare(study)
        return
    numeric_pair(study, x_t, y_t)


def _pearson_spearman(frame: pd.DataFrame, x_name: str, y_name: str) -> tuple[dict, dict]:
    linear = selector.correlation(frame["x"], frame["y"], x_name=x_name, y_name=y_name, estimand="linear")
    ranks = selector.correlation(frame["x"], frame["y"], x_name=x_name, y_name=y_name, estimand="monotonic")
    return linear, ranks


def _few_levels(frame: pd.DataFrame) -> bool:
    """Either variable takes only a handful of values: ranks tie in large blocks, which Kendall's tau-b allows for."""
    return int(min(frame["x"].nunique(), frame["y"].nunique())) <= 7


def numeric_pair(study: Study, x_t: dict, y_t: dict) -> None:
    plan = study.plan
    x, y = study.values(x_t), study.values(y_t)
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    xn, yn = x_t["label"], y_t["label"]
    linear, ranks = _pearson_spearman(frame, xn, yn)
    primary = study.test(linear, f"{xn} and {yn}", "The strength of the relationship", "primary")
    if primary["status"] != "ok":
        study.headline = f"The relationship between {xn} and {yn} cannot be measured: {primary['reason']}."
        study.verdict = ("inconclusive", "Not testable")
        study.limit(primary["reason"])
        study.hypothesis(f"{xn.capitalize()} is associated with {yn}", "Not testable", [primary["reason"]])
        return
    if ranks["status"] == "ok" and ranks["method"] != primary["method"]:
        study.test(ranks, f"{xn} and {yn} (ranks)", "A check that does not assume a straight line", "robustness")
    if _few_levels(frame) or re.search(r"kendall|\btau\b", study.plan.question or "", re.I):
        ties = selector.correlation(frame["x"], frame["y"], x_name=xn, y_name=yn, estimand="concordance")
        if ties["status"] == "ok":
            study.test(ties, f"{xn} and {yn} (pairs in agreement)", "A check for ordered levels with many ties", "robustness")
    r = float(frame["x"].corr(frame["y"]))
    rho = float(frame["x"].rank().corr(frame["y"].rank()))
    n = int(len(frame))
    slope = intercept = None
    spread = float(frame["x"].std())
    try:
        X = np.column_stack([np.ones(n), frame["x"].to_numpy(float)])
        fit = ts.ols(X, frame["y"].to_numpy(float), cov="HC3")
        c = ts.coefficient(fit, 1, config.STAT_CONFIDENCE_LEVEL)
        slope, intercept = c, float(fit["beta"][0])
    except ts.RegressionError:
        pass
    # without the records far from the usual range in either column
    keep = pd.Series(True, index=frame.index)
    for col in ("x", "y"):
        q1, q3 = frame[col].quantile([0.25, 0.75])
        if q3 > q1:
            keep &= frame[col].between(q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1))
    dropped = int((~keep).sum())
    r_without = float(frame[keep]["x"].corr(frame[keep]["y"])) if dropped and keep.sum() > 3 else None
    study.record("relationship", f"{xn} and {yn}", "Correlation, slope and the effect of extreme records",
                 {"records": n, "pearson_r": r, "spearman_rho": rho, "r_squared_percent": r * r * 100,
                  "slope": None if slope is None else slope["estimate"], "intercept": intercept,
                  "slope_size": None if slope is None else abs(slope["estimate"]), "x_standard_deviation": spread,
                  "change_per_standard_deviation": None if slope is None else abs(slope["estimate"]) * spread,
                  "slope_low": None if slope is None else slope["low"], "slope_high": None if slope is None else slope["high"],
                  "extreme_records": dropped, "pearson_r_without_extremes": r_without}, method="correlation and least squares")
    recipe = lambda t: {"columns": t["columns"], "level": t.get("level")}  # noqa: E731
    ranked = primary["method"] == "spearman"
    study.kpi(f"{'Rank correlation' if ranked else 'Correlation'} of {xn} and {yn}", rho if ranked else r,
              {"type": "correlation", "x": recipe(x_t), "y": recipe(y_t), "ranks": ranked})
    study.kpi("Complete records", n)
    headline_r = primary["estimate"]
    strength = band(headline_r, "r")
    sig = primary.get("significant")
    direction = "higher" if headline_r > 0 else "lower"
    method = "Spearman's rank correlation" if primary["method"] == "spearman" else "Pearson's correlation"
    iv = primary.get("interval")
    text = f"{method} is {say(num(headline_r, 3))}"
    if iv:
        text += f" (95% interval {say(num(iv['low'], 3))} to {say(num(iv['high'], 3))})"
    text += f" over {say(n)} records, {p_text(primary['test']['p_value'])}."
    if slope is not None and slope["low"] is not None:
        more = "more" if slope["estimate"] > 0 else "less"
        if abs(slope["estimate"]) >= 0.01:
            text += (f" On average, each additional unit of {xn} goes with {say(num(abs(slope['estimate']), 3))} {more} of "
                     f"{yn} in a straight-line fit.")
        else:          # a step of one unit is too small to read; one standard deviation of x is a step the data takes
            text += (f" On average, a difference of one standard deviation in {xn} ({say(num(spread, 3))}) goes with "
                     f"{say(num(abs(slope['estimate']) * spread, 6))} {more} of {yn} in a straight-line fit.")
    if sig and strength != "negligible":
        verdict = "supported"
        title = f"A {strength} relationship: {yn} is {direction} when {xn} is higher"
        status = "Supported"
    elif sig:
        verdict, title, status = "partly", f"A detectable but negligible relationship between {xn} and {yn}", "Weakened"
    else:
        verdict, title = "not_supported", f"No clear relationship between {xn} and {yn}"
        status, why = absence(study, n)
        text += " " + why
        if status == "Inconclusive":
            verdict = "inconclusive"
    study.finding(title, text, verdict, importance=3.0)
    study.verdict = (verdict, title)
    study.headline = f"{title}. {text}"
    claim = study.hypothesis(f"{xn.capitalize()} is associated with {yn}", status, [text], effect=f"r = {say(num(headline_r, 3))}",
                             statistical="clear" if sig else "within_variation", practical=evidence.practical_size(strength),
                             share=headline_r ** 2)
    if abs(rho) - abs(r) > 0.15:
        study.finding("The relationship is not a straight line",
                      f"The rank correlation ({say(num(rho, 3))}) is noticeably stronger than the linear one ({say(num(r, 3))}), "
                      "so the pattern bends or a few records distort the straight-line figure.", "partly", importance=2.0)
    if r_without is not None and abs(r_without - r) > 0.1:
        study.finding("Extreme records influence the result",
                      f"Leaving out {say(dropped)} extreme record(s) changes the linear correlation from {say(num(r, 3))} to "
                      f"{say(num(r_without, 3))}.", "partly", importance=2.2)
        study.limit("The linear correlation depends on a few extreme records.")
        claim["grades"] = evidence.with_problem(claim["grades"], "the linear correlation depends on a few extreme records")
    sample = frame.sample(min(len(frame), SCATTER_POINTS), random_state=config.STAT_SEED)
    data = [{"type": "scatter", "mode": "markers", "name": "records", "x": [num(v, 4) for v in sample["x"]],
             "y": [num(v, 4) for v in sample["y"]], "marker": {"opacity": 0.55}}]
    if slope is not None and intercept is not None:
        ends = [float(frame["x"].min()), float(frame["x"].max())]
        data.append({"type": "scatter", "mode": "lines", "name": "straight-line fit", "x": [num(v, 4) for v in ends],
                     "y": [num(intercept + slope["estimate"] * v, 4) for v in ends]})
    study.charts.append({"title": f"{yn} against {xn}", "plotly_json": {
        "data": data, "layout": {"title": {"text": f"{yn} against {xn}"}, "xaxis": {"title": {"text": xn}},
                                 "yaxis": {"title": {"text": yn}}}}})
    if plan.controls:
        controls = {c: study.control(c) for c in plan.controls if c not in x_t["columns"] + y_t["columns"]}
        held_y, held_x, held, base = y, x, controls, r
        if ranked:
            # hold fixed on the footing the relationship was measured on: switching from ranks to a straight line here
            # would make the relationship seem to shrink or grow for a reason that has nothing to do with the controls
            complete = pd.DataFrame({"__y": y, "__x": x, **{c: pd.to_numeric(v, errors="coerce") if study.is_numeric(c) else v
                                                          for c, v in controls.items()}}).dropna()
            for c in ["__y", "__x"] + [c for c in controls if study.is_numeric(c)]:
                complete[c] = complete[c].rank()
            held_y, held_x, held = complete["__y"], complete["__x"], {c: complete[c] for c in controls}
            base = float(held_x.corr(held_y)) if len(complete) > 2 else rho
        stat = models.added_term(held_y, xn, held_x, held, what=f"the rank of {yn}" if ranked else yn)
        stat = study.test(stat, f"{xn} and {yn} holding {', '.join(label(c) for c in controls)} fixed",
                          "Whether the relationship remains after adjustment", "adjusted")
        if stat["status"] == "ok":
            s = None if ranked else stat["details"].get("slope")
            names = ", ".join(label(c) for c in controls)
            partial = models.partial_correlation(held_y, held_x, held)
            told = ""
            kind = "partial rank correlation" if ranked else "partial correlation"
            if partial:
                study.record("relationship", f"{kind.capitalize()} of {xn} and {yn}", f"What remains once {names} is held fixed",
                             {"partial_r": partial["r"], "unadjusted_r": base, "pearson_r": r, "spearman_rho": rho,
                              "records": partial["n"], "controls": partial["controls"]},
                             method="correlation of least-squares residuals" + (" of the ranks" if ranked else ""))
                told = (f"The {kind} is {say(num(partial['r'], 3))}, against {say(num(base, 3))} without "
                        f"holding anything fixed{' (both on ranks)' if ranked else ''}. ")
            # the verdict, its title and the first sentence all come from the adjusted result
            left = None if not partial else partial["r"]
            title_, code, status = adjusted_verdict(bool(sig) and strength != "negligible", bool(stat["significant"]),
                                                    base, left, names, bool(sig))
            detail = (told + f"{xn.capitalize()} adds {pct(stat['estimate'])} of explained variation"
                      f"{' in the ranks' if ranked else ''} ({p_text(stat['test']['p_value'])})"
                      + (f"; slope {say(num(s['estimate'], 3))}" if s else "") + ".")
            study.before_adjustment(holds=code == "supported")
            study.finding(title_, f"Holding {names} fixed: {detail}", code, importance=3.2)
            study.hypothesis(f"{xn.capitalize()} is associated with {yn} holding {names} fixed", status, [detail],
                             effect="" if left is None else f"partial r = {say(num(left, 3))}")
            study.verdict = (code, title_)
            study.headline = f"{title_}. {detail} Without adjustment: {study.headline}"
        else:
            study.limit(f"The adjusted relationship could not be estimated: {stat['reason']}")
    strata = []
    if plan.stratify and plan.stratify != "*":
        strata = [plan.stratify]
    elif plan.stratify == "*" or plan.stratify is None:
        strata = study.capped([d for d in study.catalog.dimensions if d not in x_t["columns"] + y_t["columns"]
                               and study.catalog.col(d).unique <= 8], 12, "The check of the relationship within groups")
    by_group(study, x_t, y_t, x, y, strata, r, asked=plan.stratify is not None)
    if sig and strength != "negligible":
        study.limit("Two things moving together does not show that one causes the other; both may follow something else.")
    study.suggest(f"Does the relationship between {xn} and {yn} vary across groups?",
                  f"Which factors are associated with {yn}?")


def adjusted_verdict(held_before: bool, clear_after: bool, before: float, after: float | None, names: str,
                     significant_before: bool) -> tuple[str, str, str]:
    """(title, verdict code, hypothesis status) for a relationship once other columns are held fixed. `held_before`
    says there was a relationship of some size to begin with; `before` and `after` are on the same footing."""
    negligible = after is not None and band(after, "r") == "negligible"
    reverses = after is not None and clear_after and not negligible and before * after < 0
    if not held_before:
        if clear_after and not negligible:
            return f"A relationship appears only once {names} is held fixed", "partly", "Weakened"
        code = "partly" if significant_before else "not_supported"
        return f"No clear relationship remains once {names} is held fixed", code, "Inconclusive"
    if reverses:
        return f"The relationship reverses once {names} is held fixed", "partly", "Weakened"
    if not clear_after:
        return (f"The apparent relationship disappears once {names} is held fixed: no clear relationship remains", "partly",
                "Overlapping factor")
    if negligible:
        return (f"The apparent relationship all but disappears once {names} is held fixed: what remains is negligible", "partly",
                "Overlapping factor")
    if after is not None and abs(after) < (1 - config.STAT_ATTENUATION_SHARE) * abs(before):
        return f"Much of the relationship overlaps with {names}; a weaker one remains", "partly", "Weakened"
    return f"The relationship remains with {names} held fixed", "supported", "Supported"


def by_group(study: Study, x_t: dict, y_t: dict, x: pd.Series, y: pd.Series, strata: list[str], overall_r: float,
             asked: bool) -> None:
    """The relationship inside each group, with a test of whether its slope differs between groups."""
    if not strata:
        if asked:
            study.limit("There is no grouping column to compare the relationship across.")
        return
    xn, yn = x_t["label"], y_t["label"]
    tests = []
    for d in strata:
        stat = models.interaction(y, xn, x, label(d), study.groups(d), what=yn)
        tests.append((d, stat))
    ps = [s["test"]["p_value"] for _, s in tests if s["status"] == "ok"]
    adjusted = iter(m.holm(ps))
    rows, reversals, differing, summary = [], [], [], []
    for d, stat in tests:
        q = None
        if stat["status"] == "ok":
            q = next(adjusted)
            stat = with_adjustment(stat, q, "Holm", "slope differences across grouping columns", len(ps))
            study.test(stat, f"Does the {xn}–{yn} relationship differ by {label(d)}?", "Whether the slope differs by group",
                       "interaction")
        g = study.groups(d)
        within = []
        for lv in sorted(g.dropna().unique()):
            part = pd.DataFrame({"x": x[g == lv], "y": y[g == lv]}).dropna()
            if len(part) < MIN_SEGMENT or part["x"].nunique() < 2 or part["y"].nunique() < 2:
                continue
            r = float(part["x"].corr(part["y"]))
            within.append((str(lv), r, len(part)))
            rows.append([label(d), str(lv), len(part), r])
        if len(within) >= 2:
            summary.append((d, min(w[1] for w in within), max(w[1] for w in within), q))
            if overall_r and all(np.sign(w[1]) == -np.sign(overall_r) for w in within) and abs(overall_r) >= 0.1:
                reversals.append(d)
        if q is not None and q < config.HYP_SIGNIFICANCE_ALPHA:
            differing.append(d)
    study.table(f"Correlation of {xn} and {yn} within groups", ["grouping column", "group", "records", "correlation"], rows,
                "Pearson's (straight-line) correlation among the records of each group.")
    if not summary:
        study.limit("No group holds enough records to repeat the relationship inside it.")
        return
    d, lo, hi, q = max(summary, key=lambda s: s[2] - s[1])
    study.record("within", "Range of the within-group correlation", "How much the relationship changes between groups",
                 {"columns": [{"column": c, "lowest": a, "highest": b, "p_adjusted": p} for c, a, b, p in summary],
                  "columns_tested": len(summary)}, method="correlation within groups")
    for c in reversals:
        study.finding(f"The relationship reverses within every {label(c)} group (Simpson's paradox)",
                      f"Overall the correlation is {say(num(overall_r, 3))}, but inside each level of {label(c)} it has the "
                      "opposite sign. The overall figure reflects how the groups are mixed.", "not_supported", importance=3.5)
        study.verdict = ("partly", f"The relationship reverses within {label(c)} groups")
        study.limit(f"Read this relationship within {label(c)} groups, not overall.")
    if differing:
        study.finding("The relationship differs between groups",
                      f"The slope changes with {', '.join(label(c) for c in differing)} after correcting for several tests. "
                      f"Within {label(d)} groups the correlation ranges from {say(num(lo, 3))} to {say(num(hi, 3))}.",
                      "supported", importance=2.6)
    else:
        study.finding("The relationship is similar across groups" if not reversals else "Slopes are similar across groups",
                      f"No grouping column clearly changes the slope. The widest range is across {label(d)}: correlations from "
                      f"{say(num(lo, 3))} to {say(num(hi, 3))}.", "descriptive", importance=1.8 if asked else 1.2)
    for c, _, _, p in summary:
        study.hypothesis(f"The {xn}–{yn} relationship differs by {label(c)}",
                         "Supported" if p is not None and p < config.HYP_SIGNIFICANCE_ALPHA else
                         "Inconclusive" if p is not None else "Not testable",
                         [f"Slope-difference test: adjusted {p_text(p)}." if p is not None else "Too few records to test."])
    if reversals:
        study.headline += (f" However, within every {label(reversals[0])} group the relationship runs the other way "
                           "(Simpson's paradox), so the overall figure should not be read on its own.")
    if asked:
        named = study.plan.stratify if study.plan.stratify not in (None, "*") else None
        inside = [r for r in rows if named and r[0] == label(named)]
        if inside:          # the question named the grouping: answer for each of its groups
            study.headline += (f" Within {label(named)}: "
                               + "; ".join(f"{r[1]} {say(num(r[3], 3))} (n={say(r[2])})" for r in inside[:6])
                               + (". The slope differs between these groups." if named in differing else
                                  ". The slope does not clearly differ between these groups."))
        else:
            study.headline += (f" Across groups, the slope differs with {', '.join(label(c) for c in differing)}."
                               if differing else " No grouping column clearly changes the relationship.")


def categorical_pair(study: Study, a: str, b: str) -> dict:
    x, y = study.groups(a), study.groups(b)
    stat = selector.contingency(x, y, row_name=label(a), col_name=label(b))
    stat = study.test(stat, f"{label(a)} and {label(b)}", "Whether the two categories are associated", "primary")
    counts = pd.crosstab(x, y)
    if counts.shape[0] and counts.shape[1]:
        shares = counts.div(counts.sum(axis=1), axis=0) * 100
        cols = [str(c) for c in counts.columns[:8]]
        study.table(f"{label(b)} within each {label(a)} (%)", [label(a), "records"] + cols,
                    [[str(i), int(counts.loc[i].sum())] + [float(shares.loc[i, c]) for c in counts.columns[:8]]
                     for i in counts.index[:20]], "Each row adds to 100%.")
        study.charts.append({"title": f"{label(b)} by {label(a)}", "plotly_json": {
            "data": [{"type": "bar", "name": str(c), "x": [str(i) for i in counts.index[:20]],
                      "y": [num(shares.loc[i, c], 3) for i in counts.index[:20]]} for c in counts.columns[:8]],
            "layout": {"barmode": "stack", "title": {"text": f"{label(b)} within each {label(a)} (%)"}, "xaxis": {"type": "category"}}}})
    if stat["status"] != "ok":
        study.headline = f"The association could not be measured: {stat['reason']}."
        study.verdict = ("inconclusive", "Not testable")
        study.hypothesis(f"{label(a).capitalize()} is associated with {label(b)}", "Not testable", [stat["reason"]])
        return {"verdict": "inconclusive", "status": "Not testable"}
    v, p = stat["estimate"], stat["test"]["p_value"]
    n = stat["sample"]["n"]
    size = band(v, "v")
    study.record("association", "Strength of association", "How strongly the categories go together",
                 {"cramers_v": v, "records": n, "p": p}, method="contingency table")
    study.kpi("Cramér's V", v)
    text = f"Cramér's V is {say(num(v, 3))} ({size}) over {say(n)} records; {stat['method_label']}, {p_text(p)}."
    if stat["significant"] and size != "negligible":
        verdict, title, status = "supported", f"{label(a).capitalize()} and {label(b)} are associated", "Supported"
    elif stat["significant"]:
        verdict, title, status = "partly", f"A very weak association between {label(a)} and {label(b)}", "Weakened"
    else:
        verdict, title, status = "not_supported", f"No clear association between {label(a)} and {label(b)}", "Inconclusive"
    study.finding(title, text, verdict, importance=3.0)
    study.headline = f"{title}. {text}"
    study.verdict = (verdict, title)
    study.hypothesis(f"{label(a).capitalize()} is associated with {label(b)}", status, [text], effect=f"V = {say(num(v, 3))}",
                     statistical="clear" if stat["significant"] else "within_variation", practical=evidence.practical_size(size))
    return {"verdict": verdict, "status": status, "stat": stat}


def paired(study: Study) -> None:
    """Two measurements of the same records on one scale: how far apart, and for whom."""
    plan = study.plan
    first, second = plan.target, plan.other
    a, b = study.values(first), study.values(second)
    frame = pd.DataFrame({"a": a, "b": b}).dropna()
    an, bn = first["label"], second["label"]
    missing = int(len(a) - len(frame))
    stat = selector.paired(frame["b"].to_numpy(float), frame["a"].to_numpy(float), what=f"{an} and {bn}", unit_name="record",
                           unmatched=missing, contrast=(an, bn))
    stat = study.test(stat, f"{an} minus {bn}, record by record", "Whether the two measurements differ on average", "primary")
    if not len(frame):
        study.headline = "No record has both measurements, so they cannot be compared."
        study.verdict = ("inconclusive", "No complete pair")
        return
    d = frame["a"] - frame["b"]
    n = int(len(d))
    desc = m.describe(d.to_numpy(float))
    higher, lower, tied = float((d > 0).mean()), float((d < 0).mean()), float((d == 0).mean())
    corr = float(frame["a"].corr(frame["b"])) if frame["a"].nunique() > 1 and frame["b"].nunique() > 1 else None
    dz = None if not desc["sd"] else desc["mean"] / desc["sd"]
    study.record("paired", f"{an} and {bn}", "Both averages and the per-record difference",
                 {"records": n, "mean_first": float(frame["a"].mean()), "mean_second": float(frame["b"].mean()),
                  "mean_difference": desc["mean"], "median_difference": desc["median"], "first_higher_percent": higher * 100,
                  "second_higher_percent": lower * 100, "equal_percent": tied * 100, "correlation": corr, "standardised": dz},
                 method="paired comparison")
    study.kpi(f"Average {an}", float(frame["a"].mean()), study.check_for(first) if not missing else None)
    study.kpi(f"Average {bn}", float(frame["b"].mean()), study.check_for(second) if not missing else None)
    study.kpi(f"Average difference ({an} − {bn})", desc["mean"],
              {"type": "difference", "a": {"columns": first["columns"], "level": first.get("level")},
               "b": {"columns": second["columns"], "level": second.get("level")}})
    iv = stat.get("interval")
    size = band(dz, "g")
    text = (f"{an.capitalize()} averages {say(num(frame['a'].mean(), 2))} and {bn} {say(num(frame['b'].mean(), 2))}. "
            f"Record by record the difference averages {say(num(desc['mean'], 2))}")
    if iv:
        text += f" (95% interval {say(num(iv['low'], 2))} to {say(num(iv['high'], 2))})"
    if stat["status"] == "ok" and stat.get("test"):
        text += f"; {stat['method_label']}, {p_text(stat['test']['p_value'])}; {size} effect"
    text += f" over {say(n)} records. {an.capitalize()} is higher for {pct(higher)} of records and lower for {pct(lower)}."
    sig = stat.get("significant")
    if sig and size != "negligible":
        verdict, title, status = "supported", f"{an.capitalize()} is {'higher' if desc['mean'] > 0 else 'lower'} than {bn}", "Supported"
    elif sig:
        verdict, title, status = "partly", f"A very small difference between {an} and {bn}", "Weakened"
    elif sig is False:
        verdict, title, status = "not_supported", f"No clear difference between {an} and {bn}", "Inconclusive"
    else:
        verdict, title, status = "inconclusive", "The difference could not be tested", "Not testable"
        text += f" {stat.get('reason') or ''}"
    study.finding(title, text, verdict, importance=3.0)
    study.headline = f"{title}. {text}"
    study.verdict = (verdict, title)
    study.hypothesis(f"{an.capitalize()} differs from {bn} on the same records", status, [text],
                     effect=say(num(desc["mean"], 2)),
                     statistical="clear" if sig else "within_variation" if sig is False else "not_tested",
                     practical=evidence.practical_size(size))
    if corr is not None:
        study.finding("The two move together", f"Their correlation is {say(num(corr, 3))}: records high on one tend to be "
                      f"{'high' if corr > 0 else 'low'} on the other.", "descriptive", importance=1.4)
    study.charts.append({"title": f"{an} minus {bn}", "plotly_json": {
        "data": [{"type": "histogram", "x": [num(v, 4) for v in d.head(5000)]}],
        "layout": {"title": {"text": f"Difference per record: {an} minus {bn}"}, "xaxis": {"title": {"text": "difference"}}}}})
    named = plan.stratify if plan.stratify and plan.stratify != "*" else plan.factor
    strata = [named] if named else study.capped(
        [x for x in study.catalog.dimensions if x not in first["columns"] + second["columns"]
         and study.catalog.col(x).unique <= 8], 12, "The comparison of the difference between groups")
    delta = (a - b)
    rows, tests = [], []
    for c in strata:
        g = study.groups(c)
        part = groups.group_rows(delta, g)
        for r in part:
            rows.append([label(c), r["group"], r["n"], r["mean"], r["low"], r["high"]])
        usable = {r["group"]: delta[(g == r["group"]) & delta.notna()].to_numpy(float) for r in part if r["n"] >= 2}
        if len(usable) >= 2:
            names = list(usable)
            s = selector.two_groups(usable[names[1]], usable[names[0]], what=f"{an} minus {bn}", labels=(names[1], names[0])) \
                if len(names) == 2 else selector.k_groups(usable, what=f"{an} minus {bn}", group_name=label(c))
            if s.get("test"):
                tests.append((c, s))
    if rows:
        study.table(f"{an} minus {bn}, by group", ["grouping column", "group", "records", "average difference", "95% low", "95% high"], rows)
    if tests:
        qs = m.holm([s["test"]["p_value"] for _, s in tests])
        hits = []
        for (c, s), q in zip(tests, qs):
            study.test(with_adjustment(s, q, "Holm", "the gap across grouping columns", len(tests)),
                       f"Does the gap differ by {label(c)}?", "Whether the difference between the two depends on the group",
                       "interaction")
            study.hypothesis(f"The gap between {an} and {bn} differs by {label(c)}",
                             "Supported" if q < config.HYP_SIGNIFICANCE_ALPHA else "Inconclusive", [f"Adjusted {p_text(q)}."])
            if q < config.HYP_SIGNIFICANCE_ALPHA:
                hits.append(c)
        if hits:
            study.finding("The gap differs between groups",
                          f"The difference between {an} and {bn} depends on {', '.join(label(c) for c in hits)} (see the table).",
                          "supported", importance=2.4)
    study.suggest(f"Is there a relationship between {bn} and {an}?")
