"""Which columns are associated with an outcome, how strongly, whether they overlap, and what distinguishes one
group from the rest. Associations only: nothing here shows that a column causes the outcome."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app import config, evidence
from app.inquiry import groups
from app.inquiry.catalog import label
from app.inquiry.study import MIN_SEGMENT, Study, absence, band, num, pct, say
from app.stats import methods as m
from app.stats import models, selector
from app.stats.result import p_text, with_adjustment

MAX_FACTORS = 60            # tested in full; a wider table has the strongest chosen first, never the first by position
TOP_SHOWN = 4


def _screen_one(study: Study, values: pd.Series, name: str, target: dict) -> dict | None:
    """One factor against the outcome. `share` is the share of the outcome's variation the factor accounts for alone
    (R squared for a number, eta squared for categories), which makes the two comparable."""
    if study.is_numeric(name):
        x = pd.to_numeric(study.df[name], errors="coerce")
        stat = selector.correlation(x, values, x_name=label(name), y_name=target["label"])
        if stat["status"] != "ok":
            return {"factor": name, "kind": "numeric", "skipped": stat["reason"]}
        r = stat["estimate"]
        return {"factor": name, "kind": "numeric", "r": r, "share": r * r, "n": stat["sample"]["n"], "stat": stat,
                "direction": f"{'higher' if r > 0 else 'lower'} when {label(name)} is higher",
                "measure": "Spearman's rho" if stat["method"] == "spearman" else "Pearson's r"}
    labels = study.groups(name)
    rows = groups.group_rows(values, labels)
    sparse = [r for r in rows if r["n"] < 2]
    rows = [r for r in rows if r["n"] >= 2]
    if len(rows) < 2:
        return {"factor": name, "kind": "categorical", "skipped": "fewer than two groups with at least 2 records"}
    arrays = [values[(labels == r["group"]) & values.notna()].to_numpy(float) for r in rows]
    share = m.eta_squared(arrays)
    if share is None:
        return {"factor": name, "kind": "categorical", "skipped": "the outcome does not vary"}
    if len(arrays) == 2:
        stat = selector.two_groups(arrays[1], arrays[0], what=target["label"], labels=(rows[1]["group"], rows[0]["group"]))
    else:
        stat = selector.k_groups({r["group"]: a for r, a in zip(rows, arrays)}, what=target["label"], group_name=label(name))
    named = [r for r in rows if r["n"] >= MIN_SEGMENT] or rows
    high, low = named[0], named[-1]
    return {"factor": name, "kind": "categorical", "share": float(share), "n": int(sum(len(a) for a in arrays)), "stat": stat,
            "high": high, "low": low, "gap": high["mean"] - low["mean"], "rows": rows, "sparse": len(sparse),
            "direction": f"highest for {high['group']}, lowest for {low['group']}", "measure": "eta squared"}


def _promise(study: Study, values: pd.Series, name: str) -> float:
    """A quick measure of how closely a column goes with the outcome (share of variation, allowing for the number of
    groups). Used only to choose which columns of a very wide table get the full tests."""
    x = pd.to_numeric(study.df[name], errors="coerce") if study.is_numeric(name) else study.groups(name)
    pair = pd.DataFrame({"x": x, "y": values}).dropna()
    n = len(pair)
    total = float(((pair.y - pair.y.mean()) ** 2).sum()) if n > 2 else 0.0
    if total <= 0 or pair.x.nunique() < 2:
        return 0.0
    if study.is_numeric(name):
        straight, ranked = pair.x.corr(pair.y), pair.x.rank().corr(pair.y.rank())
        return float(np.nanmax([straight ** 2, ranked ** 2, 0.0]))
    k = pair.x.nunique()
    if n <= k:
        return 0.0
    between = float(((pair.groupby("x").y.transform("mean") - pair.y.mean()) ** 2).sum())
    return max(0.0, 1 - (1 - between / total) * (n - 1) / (n - k))


def screen(study: Study, values: pd.Series, target: dict, names: list[str]) -> list[dict]:
    """Every factor tested on its own, with one correction for having tried them all."""
    chosen = names
    if len(names) > MAX_FACTORS:
        chosen = sorted(names, key=lambda n: -_promise(study, values, n))[:MAX_FACTORS]
        study.limit(f"The {MAX_FACTORS} of {len(names)} candidate columns that go most closely with the outcome on a quick "
                    f"measure were tested in full; the adjusted p-values allow for all {len(names)}.")
    results = [r for r in (_screen_one(study, values, n, target) for n in chosen) if r]
    usable = [r for r in results if "share" in r]
    ps = [r["stat"]["test"]["p_value"] if r["stat"].get("test") else None for r in usable]
    tested = [p for p in ps if p is not None]
    # a column passed over by the quick measure still counts as a comparison that was made
    adjusted = iter(m.holm(tested + [1.0] * (len(names) - len(chosen)))[:len(tested)])
    for r, p in zip(usable, ps):
        r["p"] = p
        r["q"] = next(adjusted) if p is not None else None
    for r in results:
        if "share" not in r:
            study.hypothesis(f"{label(r['factor']).capitalize()} is associated with {target['label']}", "Not testable",
                             [r["skipped"]])
    return sorted(usable, key=lambda r: -r["share"])


def multivariable(study: Study, values: pd.Series, target: dict, names: list[str]) -> dict | None:
    """All explanatory columns in one linear model. For each, the share of variation that is lost when it alone is
    removed: what it adds that no other column already carries."""
    controls = {n: (pd.to_numeric(study.df[n], errors="coerce") if study.is_numeric(n) else study.groups(n)) for n in names}
    frame, usable, dropped, excluded = models.complete_frame(values, controls)
    for d in dropped:
        study.limit(f"'{d['column']}' is left out of the combined model: {d['reason']}.")
    if len(usable) < 2:
        return None
    kept: list[str] = []
    for name in usable:                                     # strongest first, while the data can support the model
        X, _ = models.matrix(frame, kept + [name])
        if len(frame) >= config.STAT_ROWS_PER_COEFFICIENT * X.shape[1]:
            kept.append(name)
    if len(kept) < len(usable):
        study.limit(f"The combined model uses {say(len(kept))} of {say(len(usable))} columns: the rows cannot support more "
                    f"({config.STAT_ROWS_PER_COEFFICIENT} are required per coefficient).")
    if len(kept) < 2:
        return None
    full = models.r_squared(frame, kept)
    if full is None:
        return None
    unique = {}
    for name in kept:
        others = models.r_squared(frame, [k for k in kept if k != name])
        unique[name] = max(0.0, full["r_squared"] - others["r_squared"]) if others else None
    out = {"columns": kept, "unique": unique, "r_squared": full["r_squared"], "adjusted_r_squared": full["adjusted_r_squared"],
           "n": full["n"], "rows_left_out": excluded}
    study.record("model", "All factors together", "How much variation the factors explain jointly, and what each adds alone",
                 {**{k: v for k, v in out.items() if k != "unique"}, "r_squared_percent": full["r_squared"] * 100,
                  "adjusted_r_squared_percent": None if full["adjusted_r_squared"] is None else full["adjusted_r_squared"] * 100,
                  "unique": unique, "unique_percent": {k: None if v is None else v * 100 for k, v in unique.items()}},
                 method="linear least squares, drop one column at a time")
    return out


def interactions_scan(study: Study, values: pd.Series, target: dict, names: list[str]) -> list[tuple]:
    cats = [n for n in names if n in study.catalog.dimensions and study.catalog.col(n).unique <= 8][:4]
    results = []
    for i, a in enumerate(cats):
        for b in cats[i + 1:]:
            stat = models.interaction(values, label(a), study.groups(a), label(b), study.groups(b), what=target["label"])
            if stat["status"] == "ok":
                results.append((a, b, stat))
    if not results:
        return []
    adjusted = m.holm([s["test"]["p_value"] for _, _, s in results])
    hits = []
    for (a, b, stat), q in zip(results, adjusted):
        stat = with_adjustment(stat, q, "Holm", "interactions among the leading factors", len(results))
        if q < config.HYP_SIGNIFICANCE_ALPHA:
            study.test(stat, f"{label(a)} × {label(b)}", "Whether two factors depend on each other", "interaction")
            hits.append((a, b, stat))
    study.record("interactions", "Interactions checked", "Whether pairs of factors depend on each other",
                 {"pairs_tested": len(results), "pairs_found": len(hits)}, method="nested F tests, Holm")
    return hits


def _lowest_quarter(study: Study, values: pd.Series, target: dict, top: list[dict], low: bool) -> None:
    """Who is in the weakest (or strongest) quarter of records."""
    present = values.dropna()
    if len(present) < 20:
        return
    cut = float(present.quantile(0.25 if low else 0.75))
    mask = (values <= cut) if low else (values >= cut)
    mask = mask.where(values.notna(), False)
    overall = float(mask[values.notna()].mean())
    rows = []
    for r in [t for t in top if t["kind"] == "categorical"][:TOP_SHOWN]:
        g = study.groups(r["factor"])
        for lv in sorted(g.dropna().unique()):
            inside = (g == lv) & values.notna()
            if inside.sum() < MIN_SEGMENT:
                continue
            share = float(mask[inside].mean())
            rows.append([label(r["factor"]), str(lv), int(inside.sum()), share * 100, overall * 100,
                         share / overall if overall else None])
    if not rows:
        return
    rows.sort(key=lambda x: -(x[5] or 0))
    word = "lowest" if low else "highest"
    study.record("tail", f"The {word} quarter", "The cut-off that defines it", {"cut_off": cut, "share_of_records_percent": overall * 100},
                 method="quartile")
    study.table(f"Who is in the {word} quarter of {target['label']}",
                ["column", "group", "records", f"in the {word} quarter (%)", "all records (%)", "times the usual share"], rows[:12],
                f"The {word} quarter is {target['label']} {'at or below' if low else 'at or above'} {say(num(cut, 2))}.")


def driver(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    if target["kind"] == "ratio":
        _ratio_driver(study)
        return
    if target["kind"] == "category":
        _categorical_driver(study)
        return
    values = study.values(target)
    if int(values.notna().sum()) < 4 or values.dropna().nunique() < 2:
        study.headline = f"The {target['label']} does not vary (or has fewer than 4 values), so nothing can be associated with it."
        study.verdict = ("inconclusive", "The outcome does not vary")
        study.limit("An outcome with one value cannot be explained by anything.")
        study.record("outcome", "The outcome", "Why nothing can be tested",
                     {"values": int(values.notna().sum()), "distinct": int(values.dropna().nunique())}, method="count")
        return
    focus = plan.focus if plan.factor else None
    _overview(study, values, target)
    if focus is not None:
        _focus(study, values, target)
    elif plan.factor and plan.factor not in study.related(target):
        groups.compare(study, deep=False)
    focus_headline = study.headline

    names = study.factors(target, plan.candidates)
    related = study.related(target)
    if not names:
        study.headline = focus_headline or "There is no other column that could be associated with the outcome."
        study.verdict = ("inconclusive", "No candidate factor")
        return
    ranked = screen(study, values, target, names)
    if not ranked:
        study.headline = focus_headline or "No candidate column has enough data to be tested."
        study.verdict = ("inconclusive", "Nothing could be tested")
        return
    tried = len(names) if len(names) > MAX_FACTORS else len(ranked)
    explanatory = [r for r in ranked if r["factor"] not in related]
    companions = [r for r in ranked if r["factor"] in related]
    model = multivariable(study, values, target, [r["factor"] for r in explanatory]) if len(explanatory) > 1 else None

    rows = []
    for r in ranked:
        name = r["factor"]
        uniq = (model or {}).get("unique", {}).get(name)
        rows.append([label(name), "number" if r["kind"] == "numeric" else "category", r["share"] * 100,
                     None if uniq is None else uniq * 100, r.get("r"), r["direction"], r["n"], r["p"], r["q"],
                     "another outcome" if name in related else ""])
    study.table(f"Columns associated with {target['label']}",
                ["column", "type", "variation accounted for alone (%)", "added beyond the others (%)", "correlation",
                 "direction", "records", "p", "adjusted p (Holm)", "note"], rows,
                f"p-values are adjusted for testing {tried} columns. 'Alone' ignores every other column.")
    chart = ranked[:12]
    series = [{"type": "bar", "orientation": "h", "name": "alone", "y": [label(r["factor"]) for r in chart][::-1],
               "x": [num(r["share"] * 100, 3) for r in chart][::-1]}]
    if model:
        series.append({"type": "bar", "orientation": "h", "name": "added beyond the others",
                       "y": [label(r["factor"]) for r in chart][::-1],
                       "x": [None if model["unique"].get(r["factor"]) is None else num(model["unique"][r["factor"]] * 100, 3)
                             for r in chart][::-1]})
    study.charts.append({"title": f"Share of variation in {target['label']}", "plotly_json": {
        "data": series, "layout": {"barmode": "group", "title": {"text": f"Share of variation in {target['label']} (%)"},
                                   "yaxis": {"type": "category", "automargin": True}}}})
    study.record("screen", "Factors screened", "How many columns were tested", {"columns_tested": len(ranked)}, method="count")

    meaningful = [r for r in explanatory if r["q"] is not None and r["q"] < config.HYP_SIGNIFICANCE_ALPHA and r["share"] >= 0.01]
    for i, r in enumerate(explanatory):
        status, reasons = _status(study, r, model)
        effect = f"{pct(r['share'])} of variation"
        study.hypothesis(f"{label(r['factor']).capitalize()} is associated with {target['label']}", status, reasons, effect=effect,
                         statistical="not_tested" if r["q"] is None else
                         "clear" if r["q"] < config.HYP_SIGNIFICANCE_ALPHA else "within_variation",
                         practical=evidence.practical_size(band(r["share"], "share")), share=r["share"])
        study.screened[r["factor"]] = {"entry": study.hypotheses[-1], "result": r, "columns_tested": tried}
        if r not in meaningful or (i >= TOP_SHOWN and r not in meaningful[:3]):     # every factor a sentence names
            continue
        study.record("factor", label(r["factor"]), "Detail of one leading factor", _factor_numbers(r, model), method=r["measure"])
        study.test(with_adjustment(r["stat"], r["q"], "Holm", "all columns screened", tried)
                   if r["q"] is not None and r["stat"].get("test") else r["stat"],
                   f"{label(r['factor'])} and {target['label']}", "A leading factor", "primary" if i == 0 else "supporting")
        study.finding(f"{label(r['factor']).capitalize()}", _factor_text(r, target, model),
                      "supported" if status == "Supported" else "partly", importance=3.0 - i * 0.4)
    if companions:
        top = companions[0]
        text = ", ".join(f"{label(c['factor'])} ({pct(c['share'])} of variation"
                         + (f", correlation {say(num(c['r'], 2))}" if c.get("r") is not None else "") + ")" for c in companions[:3])
        for c in companions[:3]:
            study.record("factor", label(c["factor"]), "A related outcome", _factor_numbers(c, None), method=c["measure"])
        study.finding("Related outcomes move together",
                      f"{text} {'is' if len(companions[:3]) == 1 else 'are'} strongly tied to {target['label']}. These are other "
                      "results of the same records, so they show who does well overall rather than why.", "descriptive",
                      importance=1.6 if meaningful else 3.0)
        study.hypothesis(f"{label(top['factor']).capitalize()} explains {target['label']}", "Overlapping factor",
                         ["It is another outcome measured on the same records, not a separate explanation."],
                         effect=f"{pct(top['share'])} of variation")

    if model:
        explained = model["r_squared"]
        study.finding("All factors together",
                      f"Together, {', '.join(label(c) for c in model['columns'][:6])}"
                      f"{' and others' if len(model['columns']) > 6 else ''} account for {pct(explained)} of the variation in "
                      f"{target['label']} (adjusted: {pct(model['adjusted_r_squared'])}) across {say(model['n'])} complete rows. "
                      f"The remaining {pct(1 - explained)} is not explained by these columns.", "descriptive", importance=2.1)
        study.record("model", "Variation not explained", "What the columns together leave unexplained",
                     {"unexplained": 1 - explained, "unexplained_percent": (1 - explained) * 100}, method="regression")
        study.kpi("Variation explained by all factors (%)", explained * 100)
        overlapping = [r for r in meaningful if model["unique"].get(r["factor"]) is not None
                       and model["unique"][r["factor"]] < 0.5 * r["share"]]
        if overlapping:
            study.finding("Overlapping factors",
                          f"{', '.join(label(r['factor']) for r in overlapping[:4])}: much of the association is shared with "
                          "other columns, so it cannot be credited to any one of them.", "partly", importance=1.8)
    elif len(explanatory) == 1:
        study.limit("Only one explanatory column is available, so overlap between factors could not be examined.")
    for a, b, stat in interactions_scan(study, values, target, [r["factor"] for r in explanatory]):
        study.finding(f"{label(a).capitalize()} and {label(b)} interact",
                      f"The association of one depends on the other: the interaction adds {pct(stat['estimate'])} of explained "
                      f"variation (adjusted {p_text(stat['adjusted']['p_value'])}).", "supported", importance=1.7)
        study.suggest(f"Does the effect of {label(a)} on {target['label']} depend on {label(b)}?")
    low = plan.direction != "high"
    _lowest_quarter(study, values, target, meaningful or explanatory, low)

    if meaningful:
        named = meaningful[:3]
        head = "; ".join(_headline_part(r, target) for r in named)
        many = len(named) > 1
        lead = (f"The column{'s' if many else ''} most strongly associated with {target['label']} "
                f"{'are' if many else 'is'}: {head}.")
        if re.match(r"\s*why\b", plan.question, re.IGNORECASE):
            lead += " These are associations in the records; they do not establish why."
        strength = band(named[0]["share"], "share")
        study.headline = (focus_headline + " " if focus is not None and focus_headline else "") + lead
        study.verdict = ("supported" if strength in ("moderate", "large") else "partly",
                         f"{len(meaningful)} column(s) associated; the strongest accounts for "
                         f"{pct(named[0]['share'])} of the variation")
        first = named[0]
        if first["kind"] == "categorical":
            study.suggest(f"Is the difference in {target['label']} between {first['low']['group']} and "
                          f"{first['high']['group']} for {label(first['factor'])} statistically meaningful?")
            study.suggest(f"Does the difference in {target['label']} between {label(first['factor'])} groups remain after "
                          "controlling for other variables?")
        else:
            study.suggest(f"Is there a relationship between {label(first['factor'])} and {target['label']}?")
    elif any(r["q"] is not None and r["q"] < config.HYP_SIGNIFICANCE_ALPHA for r in explanatory):
        study.headline = (focus_headline + " " if focus is not None and focus_headline else "") + (
            f"None of the {say(len(explanatory))} columns tested accounts for as much as 1% of the variation in "
            f"{target['label']}. Some are associated with it by more than chance would produce, but by amounts too small "
            "to matter in practice.")
        study.verdict = ("not_supported", "No association of practical size")
        study.limit("The columns in this dataset may simply not record what drives the outcome.")
    else:
        study.headline = (focus_headline + " " if focus is not None and focus_headline else "") + (
            f"None of the {say(len(explanatory))} columns tested is clearly associated with {target['label']} beyond what "
            "chance would produce." if explanatory else
            f"The only columns related to {target['label']} are other outcomes of the same records.")
        study.verdict = ("not_supported" if explanatory else "inconclusive", "No explanatory column stands out")
        study.limit("The columns in this dataset may simply not record what drives the outcome.")
    if plan.direction == "low" and focus is None:
        study.assume(f"'Why is it low' is read as: what distinguishes records with lower {target['label']} from higher ones. "
                     "The dataset has no target or benchmark, so whether the overall level is low is not judged.")
    if plan.claims_cause:
        study.limit("The question asks about causes. Recorded data can show which columns go together with the outcome, not "
                    "what produces it.")
    study.suggest(f"Which groups have the lowest {target['label']}?", f"Are there unusual values in {target['label']}?")


def _overview(study: Study, values: pd.Series, target: dict) -> None:
    present = values.dropna().to_numpy(float)
    d = m.describe(present)
    share = target["kind"] == "rate"
    d["percent"] = d["mean"] * 100 if share else None
    study.record("outcome", f"{target['label']} overall", "The level of the outcome", d, method="summary")
    study.kpi(f"{target['label'].capitalize()} (all records)" if not share else f"Share: {target['label']}",
              d["mean"] * 100 if share else d["mean"], study.check_for(target))
    study.kpi("Records with a value", d["n"], study.check_for(target, "values"))
    text = (f"{pct(d['mean'])} of {say(d['n'])} records." if share else
            f"Across {say(d['n'])} records the average is {say(num(d['mean'], 2))}, the median {say(num(d['median'], 2))}, and "
            f"half of the records lie between {say(num(d['q1'], 2))} and {say(num(d['q3'], 2))}.")
    study.finding(f"Overall {target['label']}", text, "descriptive", importance=1.2)
    study.coverage(target)


def _headline_part(r: dict, target: dict) -> str:
    """One leading factor in a few plain words."""
    share = target["kind"] == "rate"
    written = pct if share else (lambda v: say(num(v, 2)))
    if r["kind"] == "numeric":
        return (f"{label(r['factor'])} ({'higher' if r['r'] > 0 else 'lower'} {target['label']} with higher values; "
                f"{pct(r['share'])} of variation)")
    return (f"{label(r['factor'])} (lowest for {r['low']['group']} at {written(r['low']['mean'])}, highest for "
            f"{r['high']['group']} at {written(r['high']['mean'])}; {pct(r['share'])} of variation)")


def _factor_numbers(r: dict, model: dict | None) -> dict:
    out = {"factor": r["factor"], "share": r["share"], "share_percent": r["share"] * 100, "n": r["n"], "p": r["p"], "p_adjusted": r["q"]}
    if r["kind"] == "numeric":
        out["correlation"] = r["r"]
    else:
        out.update(high=r["high"], low=r["low"], gap=r["gap"], gap_points=r["gap"] * 100,
                   high_percent=r["high"]["mean"] * 100, low_percent=r["low"]["mean"] * 100)
    if model and model["unique"].get(r["factor"]) is not None:
        out["unique_percent"] = model["unique"][r["factor"]] * 100
    return out


def _factor_text(r: dict, target: dict, model: dict | None) -> str:
    share = target["kind"] == "rate"
    fmt_ = pct if share else (lambda v: say(num(v, 2)))
    if r["kind"] == "numeric":
        text = (f"{target['label'].capitalize()} tends to be {r['direction']} ({r['measure']} {say(num(r['r'], 2))}, "
                f"{say(r['n'])} records), accounting for {pct(r['share'])} of the variation: a {band(r['r'], 'r')} association.")
    else:
        hi, lo = r["high"], r["low"]
        text = (f"{hi['group']} averages {fmt_(hi['mean'])} (n={say(hi['n'])}) and {lo['group']} {fmt_(lo['mean'])} "
                f"(n={say(lo['n'])}), a gap of {say(num(r['gap'] * (100 if share else 1), 2))}"
                f"{' percentage points' if share else ''}. This column accounts for {pct(r['share'])} of the variation: a "
                f"{band(r['share'], 'share')} association.")
    text += f" Adjusted {p_text(r['q'])}."
    uniq = (model or {}).get("unique", {}).get(r["factor"])
    if uniq is not None:
        text += f" With the other columns held fixed it still adds {pct(uniq)}."
    return text


def _status(study: Study, r: dict, model: dict | None) -> tuple[str, list[str]]:
    if r["q"] is None:
        reason = r["stat"].get("reason") or "no test is supported by this data"
        return "Inconclusive", [f"Measured, but not tested: {reason}"]
    p = f"adjusted {p_text(r['q'])}, {pct(r['share'])} of variation"
    if r["q"] >= config.HYP_SIGNIFICANCE_ALPHA:
        status, why = absence(study, r["n"], max(1, len(r.get("rows", [])) - 1))
        return status, [f"{p}: not distinguishable from chance.", why]
    if r["share"] < 0.01:
        return "Weakened", [f"{p}: detectable, but too small to explain much."]
    uniq = (model or {}).get("unique", {}).get(r["factor"])
    if uniq is not None and uniq < (1 - config.STAT_ATTENUATION_SHARE) * r["share"]:
        return "Overlapping factor", [f"{p}, but only {pct(uniq)} once other columns are held fixed."]
    return "Supported", [p + ("" if uniq is None else f"; {pct(uniq)} beyond the other columns") + "."]


def _focus(study: Study, values: pd.Series, target: dict) -> None:
    """Why one group differs: the gap to everyone else, then how the group's make-up differs and how much of the
    gap each other column accounts for."""
    plan = study.plan
    factor, focus = plan.factor, plan.focus
    base = groups.compare(study, factor=factor, focus=focus, levels=None, deep=False)
    if not base or "a" not in base:
        return
    headline = study.headline
    if plan.direction == "low" and base["difference"] > 0 or plan.direction == "high" and base["difference"] < 0:
        study.record("premise", "Direction of the difference", "Whether the question's premise holds",
                     {"difference": base["difference"], "size": abs(base["difference"])}, method="difference of averages")
        study.finding("The premise does not hold",
                      f"{focus} is actually {'higher' if base['difference'] > 0 else 'lower'} than the rest on "
                      f"{target['label']} (difference {say(num(base['difference'], 2))}).", "not_supported", importance=3.8)
        headline = (f"{focus} is not {'lower' if plan.direction == 'low' else 'higher'} on {target['label']}: it is "
                    f"{'higher' if base['difference'] > 0 else 'lower'} than the rest by "
                    f"{say(num(abs(base['difference']), 2))}.")
    labels, a, b = base["labels"], base["a"], base["b"]
    inside, outside = labels == a, labels == b
    related = study.related(target)
    rows = []
    for name in study.factors(target):
        if name == factor or name in related:
            continue
        if study.is_numeric(name):
            x = pd.to_numeric(study.df[name], errors="coerce")
            xa, xb = x[inside].dropna(), x[outside].dropna()
            if len(xa) < 2 or len(xb) < 2:
                continue
            g = m.hedges_g(xb.to_numpy(float), xa.to_numpy(float))
            if g is not None and abs(g) >= 0.2:
                rows.append([label(name), "average", float(xa.mean()), float(xb.mean()), float(xa.mean() - xb.mean()), abs(g)])
        else:
            g = study.groups(name)
            for lv in g.dropna().unique():
                pa, pb = float((g[inside] == lv).mean()), float((g[outside] == lv).mean())
                if abs(pa - pb) >= 0.1:
                    rows.append([label(name), f"share with {lv} (%)", pa * 100, pb * 100, (pa - pb) * 100, abs(pa - pb) * 2])
    rows.sort(key=lambda r: -r[5])
    if rows:
        study.table(f"How {a} differs in make-up", ["column", "measure", a, b, "difference", "size"], [r for r in rows[:12]],
                    "Differences of at least 10 percentage points, or 0.2 standard deviations.")
        top = rows[0]
        study.record("composition", "Largest difference in make-up", "What else distinguishes the group",
                     {"column": top[0], "measure": top[1], "group": top[2], "rest": top[3], "difference": top[4]}, method="comparison")
        study.finding(f"{a} also differs in {top[0]}",
                      f"{top[1].capitalize()}: {say(num(top[2], 2))} for {a} against {say(num(top[3], 2))} for the rest.",
                      "descriptive", importance=2.0)
    else:
        study.finding(f"{a} is not very different in make-up", "On the other columns, this group looks much like the rest.",
                      "descriptive", importance=1.0)
    groups._confounders(study, values, labels, a, b, base["difference"], target, factor, base["stat"].get("significant"))
    study.headline = headline


def _ratio_driver(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    usable = [d for d in study.catalog.dimensions if d not in target["columns"]]
    few = [d for d in usable if study.catalog.col(d).unique <= 20]
    dims = study.capped(few or usable, 30, "The breakdown")       # many-valued groupings only when there is nothing else
    if plan.factor:
        dims = [plan.factor] + [d for d in dims if d != plan.factor]
    spreads = []
    for d in dims:
        result = groups.ratio_groups(study, d, None, None)
        if result:
            vals = [r["value"] for r in result["rows"]]
            weights = np.array([r["denominator"] for r in result["rows"]], float)
            if weights.sum() > 0 and (weights >= 0).all():
                centre = float(np.average(vals, weights=weights))
                spread = float(np.sqrt(np.average((np.array(vals) - centre) ** 2, weights=weights)))
                spreads.append((d, spread, result["rows"]))
    if not spreads:
        study.headline = f"{target['label'].capitalize()} could not be broken down by any column."
        study.verdict = ("inconclusive", "No usable breakdown")
        return
    scale = 100 if target.get("percent") else 1
    unit = "%" if target.get("percent") else ""
    spreads.sort(key=lambda s: -s[1])
    study.table(f"Which columns separate {target['label']} most", ["column", "weighted spread between groups"],
                [[label(d), s * scale] for d, s, _ in spreads],
                "The denominator-weighted standard deviation of the group ratios around their combined value.")
    d, s, rows = spreads[0]
    study.headline = (f"{target['label'].capitalize()} varies most across {label(d)}: from {say(num(rows[-1]['value'] * scale, 2))}{unit} "
                      f"({rows[-1]['group']}) to {say(num(rows[0]['value'] * scale, 2))}{unit} ({rows[0]['group']}).")
    study.findings.sort(key=lambda f: label(d) not in f["title"])
    study.verdict = ("descriptive", "Breakdown of a ratio of totals")
    study.limit("These are arithmetic breakdowns of a ratio of totals; no significance test applies to them.")
    study.limit("Only grouping columns are examined: what each total is made of (such as how many records an order has) is "
                "not tested as a driver.")


def _categorical_driver(study: Study) -> None:
    target = study.plan.target
    column = target["columns"][0]
    y = study.groups(column)
    results = []
    for name in study.factors(target, study.plan.candidates):
        stat = selector.contingency(study.groups(name), y, row_name=label(name), col_name=label(column))
        if stat["status"] == "ok":
            results.append((name, stat))
        else:
            study.hypothesis(f"{label(name).capitalize()} is associated with {label(column)}", "Not testable", [stat["reason"]])
    if not results:
        study.headline = "No column could be tested against the outcome."
        study.verdict = ("inconclusive", "Nothing could be tested")
        return
    qs = m.holm([s["test"]["p_value"] for _, s in results])
    ranked = sorted([(n, s, q) for (n, s), q in zip(results, qs)], key=lambda r: -(r[1]["estimate"] or 0))
    study.table(f"Columns associated with {label(column)}", ["column", "Cramér's V", "records", "p", "adjusted p (Holm)"],
                [[label(n), s["estimate"], s["sample"]["n"], s["test"]["p_value"], q] for n, s, q in ranked])
    meaningful = []
    for i, (n, s, q) in enumerate(ranked):
        good = q < config.HYP_SIGNIFICANCE_ALPHA and (s["estimate"] or 0) >= 0.1
        study.hypothesis(f"{label(n).capitalize()} is associated with {label(column)}", "Supported" if good else "Inconclusive",
                         [f"Cramér's V {say(num(s['estimate'], 2))}, adjusted {p_text(q)}."],
                         statistical="clear" if q < config.HYP_SIGNIFICANCE_ALPHA else "within_variation",
                         practical=evidence.practical_size(band(s["estimate"], "v")))
        if good and i < TOP_SHOWN:
            meaningful.append(n)
            study.test(with_adjustment(s, q, "Holm", "all columns screened", len(ranked)), f"{label(n)} and {label(column)}",
                       "A leading factor", "primary")
            study.finding(label(n).capitalize(), f"Associated with {label(column)}: Cramér's V {say(num(s['estimate'], 2))} "
                          f"({band(s['estimate'], 'v')}), adjusted {p_text(q)}.", "supported", importance=3.0 - i * 0.4)
    study.headline = (f"{', '.join(label(n) for n in meaningful)} {'is' if len(meaningful) == 1 else 'are'} associated with "
                      f"{label(column)}." if meaningful else f"No column is clearly associated with {label(column)}.")
    study.verdict = ("supported" if meaningful else "not_supported", "Association with a category")
