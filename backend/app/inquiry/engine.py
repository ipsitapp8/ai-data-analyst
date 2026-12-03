"""Run a validated plan on a dataset and assemble one report. Comparisons between two periods are not run here:
the plan's engine is then "temporal" and app.investigator does the work."""
from __future__ import annotations

import itertools
import json
import re
import time

import pandas as pd

from app import config, evidence, metric_engine as me, runtime
from app.inquiry import catalog as cat
from app.inquiry import cohorts, describe, drivers, groups, hypotheses, money, quality, relations, temporal
from app.inquiry.catalog import Catalog, label
from app.inquiry.planner import INTENTS, Plan
from app.inquiry.study import VERDICTS, Study, band, num, say
from app.stats import methods as m
from app.stats import selector
from app.stats.result import BIAS_NOTE, METHODS_VERSION, OBSERVATIONAL_NOTE, p_text, with_adjustment

RUNNERS = {
    "driver": drivers.driver, "rank": groups.rank, "segments": groups.segments, "relationship": relations.relationship,
    "paired": relations.paired, "controlled": groups.controlled, "interaction": groups.interaction,
    "distribution": describe.distribution, "anomaly": describe.anomaly, "contribution": describe.contribution,
    "aggregate": describe.aggregate, "quality": quality.quality, "cohort": cohorts.cohort, "funnel": cohorts.funnel,
    "trend": temporal.series_analysis, "seasonality": temporal.series_analysis, "change_point": temporal.series_analysis,
}
_DATE = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2}))?")
_FIGURE = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")
# Figures that belong to the methods themselves and may appear in a sentence about them.
METHOD_CONSTANTS = [95, 80, 1.5, 3, 3.5, 25, 75, 1]


class NotRunnable(ValueError):
    """The plan cannot be executed (it needs a clarification, or it belongs to another engine)."""


def _compare_separately(study: Study) -> None:
    """One comparison for each grouping column the question listed, each answered on its own and checked as fully as a
    single comparison: extreme records, reversals, and the other columns (the other groupings first) held fixed. Their
    p-values are corrected together, and how far the grouping columns overlap each other is measured. None is broken
    down within another."""
    plan = study.plan
    answered = []
    for factor in plan.separate:
        study.headline, study.verdict = "", ("inconclusive", "Not testable")
        first = (len(study.findings), len(study.hypotheses), len(study.statistics))
        result = groups.compare(study, factor=factor, also=[f for f in plan.separate if f != factor])
        primary = next((i for i in range(first[2], len(study.statistics)) if study.statistics[i]["role"] == "primary"), None)
        answered.append({"factor": factor, "headline": study.headline, "verdict": study.verdict, "result": result or {},
                         "primary": primary, "findings": study.findings[first[0]:], "hypotheses": study.hypotheses[first[1]:]})
    _correct_together(study, answered)
    overlaps = _grouping_overlap(study, plan.separate)
    codes = [a["verdict"][0] for a in answered]
    code = codes[0] if len(set(codes)) == 1 else "partly" if {"supported", "partly"} & set(codes) else \
        "not_supported" if "not_supported" in codes else "inconclusive"
    study.verdict = (code, "; ".join(f"By {label(a['factor'])}: {a['verdict'][1]}" for a in answered))
    study.headline = (f"{len(answered)} separate comparisons of {plan.target['label']}. "
                      + " ".join(f"By {label(a['factor'])}: {a['headline']}" for a in answered if a["headline"]) + overlaps)
    study.limit("These are separate comparisons: none is broken down within another. Each was re-checked with the other "
                "grouping columns held fixed, and their main p-values are corrected together for being several.")


def _correct_together(study: Study, answered: list[dict]) -> None:
    """Holm's correction across the main test of each comparison; a result that does not survive it is no longer
    reported as one."""
    tested = [a for a in answered if a["primary"] is not None and study.statistics[a["primary"]].get("test")]
    rows = []
    if len(tested) > 1:
        ps = [study.statistics[a["primary"]]["test"]["p_value"] for a in tested]
        for a, p, q in zip(tested, ps, m.holm(ps)):
            entry = study.statistics[a["primary"]]
            adjusted = with_adjustment({k: v for k, v in entry.items() if k not in ("analysis_id", "title", "role")}, q, "Holm",
                                       "the separate comparisons of this question", len(ps))
            study.statistics[a["primary"]] = {**adjusted, **{k: entry[k] for k in ("analysis_id", "title", "role")}}
            rows.append([label(a["factor"]), p, q])
            a["p"], a["q"] = p, q
            if p < config.HYP_SIGNIFICANCE_ALPHA <= q:
                note = (f"Alone this difference passes the usual criterion ({p_text(p)}), but not once the "
                        f"{len(ps)} comparisons are corrected together (adjusted {p_text(q)}).")
                title = a["verdict"][1]
                a["verdict"] = ("inconclusive", f"Not clear after correcting for {len(ps)} comparisons")
                a["headline"] = f"{note} {a['headline']}"
                for f in a["findings"]:
                    # nothing in a comparison that does not survive the correction keeps a supporting mark
                    unadjusted = f["title"].startswith("Before adjustment: ")
                    if f["verdict"] == "supported" or (f["verdict"] == "partly" and (unadjusted or f["title"].endswith(title))):
                        shown = f["title"].removeprefix("Before adjustment: ")
                        f.update(title=f"Before correction: {shown}", verdict="inconclusive", detail=f"{f['detail']} {note}")
                for h in a["hypotheses"]:
                    if h["status"] in ("Supported", "Weakened"):
                        grades = h["grades"]
                        h.update(status="Inconclusive", reasons=[note, *h["reasons"]],
                                 grades=evidence.grade(statistical="within_variation", practical=grades["practical"],
                                                       contribution=grades["contribution"], problems=grades["problems"]))
    if rows:
        study.table("The separate comparisons, corrected together", ["compared by", "p", "adjusted p (Holm)"], rows,
                    "One main test per grouping column.")


def _grouping_overlap(study: Study, factors: list[str]) -> str:
    """How far the grouping columns sort the same records the same way; a sentence for the headline when they do."""
    said = ""
    for first, second in itertools.combinations(factors, 2):
        a, b = study.groups(first), study.groups(second)
        keep = a.notna() & b.notna()
        stat = selector.contingency(a[keep], b[keep], row_name=label(first), col_name=label(second))
        stat = study.test(stat, f"{label(first)} against {label(second)}",
                          "Whether the two grouping columns overlap, so that their comparisons describe the same records", "overlap")
        v = stat.get("estimate")
        if stat["status"] != "ok" or v is None:
            continue
        if band(v, "v") in ("moderate", "large"):
            text = (f"{label(first).capitalize()} and {label(second)} are associated with each other (Cramér’s V "
                    f"{say(num(v, 2))}), so part of what one comparison shows may be the other's.")
            study.finding(f"{label(first).capitalize()} and {label(second)} overlap", text, "partly", importance=2.6)
            said += f" {text}"
        else:
            study.assume(f"{label(first).capitalize()} and {label(second)} overlap little (Cramér’s V {say(num(v, 2))}), so the "
                         "two comparisons largely describe different splits of the records.")
    return said


def _compare(study: Study) -> None:
    plan = study.plan
    if len(plan.separate) > 1:
        _compare_separately(study)
        return
    if plan.stratify and plan.stratify not in ("*", plan.factor) and plan.target["kind"] in ("column", "composite", "rate"):
        groups.compare(study, deep=False)
        head = study.headline
        groups.stratified(study, plan.factor, plan.stratify, plan.levels)
        within = next((f for f in study.findings if f["title"].startswith("The comparison within")), None)
        study.headline = (within["detail"] + " Overall: " + head) if within else head
    else:
        groups.compare(study)


def describe_plan(plan: Plan) -> str:
    """The question as the engine read it, in one sentence."""
    parts = [INTENTS.get(plan.intent, ("", plan.intent))[1] + "."]
    if plan.target and plan.intent not in ("quality", "funnel", "cohort"):
        parts.append(f"Outcome: {plan.target['label']}.")
    if plan.other:
        parts.append(f"Second variable: {plan.other['label']}.")
    if len(plan.separate) > 1:
        parts.append("Compared separately by " + " and by ".join(label(c) for c in plan.separate) + ".")
    elif plan.factor:
        parts.append(f"Groups: {label(plan.factor)}" + (f" ({' vs '.join(plan.levels)})" if plan.levels else "")
                     + (f", looking at {plan.focus}" if plan.focus else "") + ".")
    if plan.stratify and plan.stratify != "*":
        parts.append(f"Broken down by {label(plan.stratify)}.")
    if plan.calculated:
        parts.append(f"{plan.calculated['label']}, calculated for each record.")
    if plan.controls:
        parts.append(f"Holding fixed: {', '.join(label(c) for c in plan.controls)}.")
    if plan.time_column and plan.engine in ("series", "cohort"):
        parts.append(f"Time column: {plan.time_column}.")
    if plan.filters:
        parts.append("Only rows where " + " and ".join(f"{f['column']} {f['op']} {f['value']}" for f in plan.filters) + ".")
    return " ".join(parts)


def _data_notes(study: Study) -> list[dict]:
    """Problems in the columns this investigation used."""
    plan = study.plan
    used = list(dict.fromkeys(((plan.target or {}).get("columns") or []) + ((plan.other or {}).get("columns") or [])
                              + [c for c in (plan.factor, plan.stratify, plan.time_column) if c and c != "*"]
                              + plan.separate + plan.controls + [f["column"] for f in plan.filters]))
    notes = []
    for c in used:
        if c in study.full.columns:
            k = int(study.full[c].isna().sum())
            if k:
                notes.append({"column": c, "check": "missing values", "detail": f"{say(k)} of {say(len(study.full))} rows "
                              "have no value."})
    dup = int(study.full.duplicated().sum()) if len(study.full) else 0
    if dup:
        notes.append({"column": None, "check": "duplicate rows", "detail": f"{say(dup)} rows repeat another row exactly and "
                      "are counted each time."})
    return notes


def run(df: pd.DataFrame, plan: Plan, catalog: Catalog | None = None, *, proposals: list | None = None,
        propose: bool = False, notes: list[str] | None = None) -> dict:
    """The report for one question. With `propose`, a model is asked for explanations to test (`proposals` supplies
    them directly); if none can answer, the deterministic investigation stands and the report says so."""
    if not plan.ok:
        raise NotRunnable(plan.unanswerable or (plan.clarification or {}).get("reason") or "The question needs clarification.")
    if plan.intent not in RUNNERS and plan.intent != "compare":
        raise NotRunnable(f"'{plan.intent}' is not run by this engine.")
    started = time.monotonic()
    if plan.calculated:
        df, catalog = money.with_calculated(df, plan.calculated), None
    catalog = catalog or cat.understand(df)
    missing = [c for c in ((plan.target or {}).get("columns") or []) + [plan.factor, plan.time_column] if c and c not in df.columns]
    if missing:
        raise NotRunnable(f"The dataset no longer has the column(s) {', '.join(missing)}.")
    df, infinite = cat.finite(df)
    study = Study(df, catalog, plan)
    for note in notes or []:
        study.limit(note)
    for name, count in infinite.items():
        study.limit(f"{count} infinite value(s) in '{name}' are treated as missing.")
    if plan.filters:
        study.df = me.apply_filters(df, plan.filters).reset_index(drop=True)
        study.record("filter", "Rows analysed", "How many rows the filters leave",
                     {"rows_before": int(len(df)), "rows_after": int(len(study.df))}, method="filter")
    hypothesis_note = None
    if len(study.df) < 2 and plan.intent != "quality":
        study.headline = (f"Only {say(len(study.df))} row(s) match, so nothing can be compared or measured." if plan.filters
                          else "The dataset has fewer than 2 rows.")
        study.verdict = ("inconclusive", "Too few rows")
        study.limit("Remove or widen the filter.")
        study.record("rows", "Rows analysed", "Why nothing was run", {"rows": int(len(study.df))}, status="unavailable")
    else:
        if plan.filters and len(study.df) < 30:
            study.limit(f"The filters leave only {say(len(study.df))} rows; treat every figure as rough.")
        (_compare if plan.intent == "compare" else RUNNERS[plan.intent])(study)
        if (propose or proposals is not None) and plan.target and plan.target["kind"] in ("column", "composite", "rate"):
            try:
                items = proposals if proposals is not None else hypotheses.propose(study)
                counts = hypotheses.test_proposals(study, items)
                tested = sum(v for k, v in counts.items() if k not in ("Failed validation", "Not testable"))
                hypothesis_note = {"source": "model", "counts": counts,
                                   "text": "Explanations were proposed by an AI model and tested in code; the model supplied "
                                           "no figure." if tested else
                                           "An AI model proposed explanations, but none could be tested as written. The other "
                                           "hypotheses shown are the ones the deterministic analysis tested."}
            except Exception as e:  # noqa: BLE001 - the investigation must stand without a model
                if isinstance(e, runtime.RunAborted) and not isinstance(e, runtime.ProviderUnavailable):
                    raise            # cancelled, timed out or over budget: the job layer records that
                if isinstance(e, runtime.ProviderUnavailable) and e.failures:
                    reason = "No AI model could be reached. " + e.describe(e.failures)
                else:
                    reason = getattr(e, "user_message", None) or str(e) or type(e).__name__
                hypothesis_note = {"source": "rules", "counts": {}, "fallback": True,
                                   "text": "No AI model proposals could be used, so the hypotheses shown are the ones the "
                                           "deterministic analysis tested.", "reason": str(reason)[:600]}
                study.limit(hypothesis_note["text"])
        elif propose:
            hypothesis_note = {"source": "rules", "counts": {}, "fallback": True,
                               "text": "This kind of question has no single outcome to explain, so no model proposals were "
                                       "requested."}
    return assemble(study, hypothesis_note, time.monotonic() - started)


def _numbers_in_names(study: Study) -> list[int]:
    """Numbers that are part of a column's or a group's name ("Category 21"), which sentences repeat without
    computing them."""
    names = [c.name for c in study.catalog.columns.values()] + [v for c in study.catalog.columns.values() for v in c.values]
    return sorted({int(n) for name in names for n in re.findall(r"\d+", str(name)) if len(n) <= 9})[:2000]


def assemble(study: Study, hypothesis_note: dict | None, seconds: float) -> dict:
    plan = study.plan
    findings = sorted(study.findings, key=lambda f: -f["importance"])
    for note in (BIAS_NOTE,) + (() if plan.intent in ("quality", "distribution", "aggregate") else (OBSERVATIONAL_NOTE,)):
        study.limit(note)
    code, text = study.verdict
    if not study.headline:
        study.headline = findings[0]["detail"] if findings else "No conclusion could be drawn from this data."
        code = "inconclusive"
    status = "inconclusive" if code == "inconclusive" or not study.analyses else "complete"
    summary = [f"{f['title']}: {f['detail']}" for f in findings[:4] if f["detail"] not in study.headline]
    seen, rejected = set(), []
    for h in study.hypotheses:
        seen.add(h["statement"])
        if h["status"] in ("Failed validation", "Not testable"):
            rejected.append({"statement": h["statement"], "status": h["status"], "reasons": h["reasons"]})
    return {
        "status": status, "engine": "inquiry", "question": plan.question, "intent": plan.intent,
        "intent_label": INTENTS.get(plan.intent, ("", plan.intent))[1], "interpretation": describe_plan(plan),
        "headline": study.headline.strip(), "summary": summary,
        "verdict": {"code": code, "label": VERDICTS[code], "text": text},
        "findings": findings, "tables": study.tables, "charts": study.charts, "statistics": study.statistics,
        "hypotheses": study.hypotheses, "rejected_hypotheses": rejected, "hypothesis_source": hypothesis_note,
        "kpis": study.kpis, "limitations": study.limitations, "assumptions": study.assumptions,
        "data_quality": _data_notes(study), "follow_ups": study.follow_ups[:5], "analyses": study.analyses,
        "provenance": {"rows_in_dataset": int(len(study.full)), "rows_analysed": int(len(study.df)),
                       "filters": plan.filters, "target": plan.target, "factor": plan.factor,
                       "time_column": plan.time_column, "planner": plan.source},
        "reproducibility": {"seed": config.STAT_SEED, "methods_version": METHODS_VERSION,
                            "alpha": config.HYP_SIGNIFICANCE_ALPHA, "confidence_level": config.STAT_CONFIDENCE_LEVEL,
                            "plan": plan.as_dict(), "numbers_in_names": _numbers_in_names(study)},
        "budget": {"seconds": round(seconds, 3), "analyses": len(study.analyses), "tests": len(study.statistics)},
    }


def evidence_result(report: dict) -> dict:
    """The computed results a report's sentences are checked against: every analysis, the constants of the methods
    that sentences name (confidence level, quartiles, outlier multiples), and the parts of any computed date, which the
    number checker would otherwise read as figures of their own."""
    analyses = {a["id"]: a["result"] for a in report["analyses"]}
    parts = set()
    for found in _DATE.findall(json.dumps(analyses, default=str)):
        for part in found[1:]:
            if part:
                parts.update((int(part), -int(part)))
    # why a test was not run is written by the statistics engine, with the sample sizes it computed in the sentence
    reasons = " ".join(str(s.get("reason") or "") for s in report.get("statistics") or [])
    stated = [float(t.replace(",", "").rstrip("%")) for t in _FIGURE.findall(reasons)]
    return {"analyses": analyses, "date_parts": sorted(parts), "stated_by_methods": stated,
            "numbers_in_names": report["reproducibility"].get("numbers_in_names") or [],
            "method_constants": METHOD_CONSTANTS, "p_reported_floor": 0.001}


def plan_and_run(df: pd.DataFrame, question: str, parent: dict | None = None, **kwargs) -> tuple[Plan, dict | None]:
    """Convenience for tests and callers with a frame in hand: (plan, report or None if it cannot run)."""
    from app.inquiry.planner import make_plan

    catalog = cat.understand(df)
    plan = make_plan(question, df, catalog, parent=parent)
    if not plan.ok or plan.engine == "temporal":
        return plan, None
    return plan, run(df, plan, catalog, **kwargs)
