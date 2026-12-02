"""Graph node for a plain-English investigation that is not a comparison of two periods (app/inquiry).

Plans the question (or uses the plan validated at submission), runs it, stores every analysis and hypothesis, and
publishes a dashboard whose headline figures are recomputed from the CSV by an independent reference. On the
"inquiry_hypothesis" route a model proposes explanations; they are validated and tested by code, and the
investigation completes without them when no model answers."""
from __future__ import annotations

import hashlib
import uuid

from app import fastpath, runtime, verification
from app import metric_engine as me
from app.agents.dashboard import dataset_evidence_for, publish_dashboard
from app.agents.deterministic import _filter_text, _kpi, _record_step
from app.agents.state import AgentState, update_stage
from app.database import SessionLocal
from app.inquiry import catalog as cat
from app.inquiry import engine, reference
from app.inquiry.planner import Plan, make_plan
from app.models import Investigation, InvestigationAnalysis, InvestigationHypothesis, Question

MAX_CHARTS = 8


def _load_or_create(question_id: int) -> tuple[int, dict]:
    db = SessionLocal()
    try:
        row = db.query(Investigation).filter_by(question_id=question_id).first()
        if row is None:          # asked through the questions API rather than the investigations one
            question = db.get(Question, question_id)
            row = Investigation(team_id=question.team_id, dataset_id=question.dataset_id,
                                dataset_version_id=question.dataset_version_id, question_id=question_id,
                                params_json={"engine": "inquiry", "question": question.text}, report_json={}, status="running")
            db.add(row)
            db.commit()
            db.refresh(row)
        return row.id, dict(row.params_json or {})
    finally:
        db.close()


def _fail(investigation_id: int, question: str, reason: str) -> dict:
    db = SessionLocal()
    try:
        row = db.get(Investigation, investigation_id)
        row.report_json = {"engine": "inquiry", "status": "failed", "question": question, "headline": reason, "summary": []}
        row.status = "failed"
        db.commit()
    finally:
        db.close()
    return {"failed": True, "failure_reason": reason}


def _store(investigation_id: int, report: dict, evidence: dict) -> None:
    db = SessionLocal()
    try:
        row = db.get(Investigation, investigation_id)
        # a retried job replaces what its earlier attempt wrote, so nothing is shown twice
        db.query(InvestigationAnalysis).filter_by(investigation_id=row.id).delete()
        db.query(InvestigationHypothesis).filter_by(investigation_id=row.id).delete()
        for a in report["analyses"]:
            result = a["result"] if a["type"] == "statistical_test" else {"facts": a["result"]}
            db.add(InvestigationAnalysis(
                team_id=row.team_id, investigation_id=row.id, key=a["id"], op=a["type"],
                signature=hashlib.sha256(f"{a['id']}|{a['type']}|{a['title']}".encode()).hexdigest()[:32],
                params_json={"title": a["title"], "purpose": a["purpose"], "method": a["method"]},
                status="ok" if a["type"] == "statistical_test" or a["status"] == "ok" else "not_testable",
                result_json=result, requested_by="hypothesis" if a["type"] == "hypothesis" else "baseline"))
        for h in report["hypotheses"]:
            db.add(InvestigationHypothesis(
                team_id=row.team_id, investigation_id=row.id, key=h["id"], statement=h["statement"],
                status=h["status"].lower().replace(" ", "_"), spec_json={"source": h["source"]},
                assessment_json={"reasons": h["reasons"], "effect": h["effect"], "evidence": []}))
        row.params_json = {**(row.params_json or {}), "engine": "inquiry", "plan": report["reproducibility"]["plan"],
                           "evidence": evidence}
        row.report_json, row.status = report, report["status"]
        db.commit()
    finally:
        db.close()


def inquiry_node(state: AgentState) -> dict:
    question_id, question_text = state["question_id"], state["question_text"]
    update_stage(question_id, "investigating", "Reading the question and the dataset")
    investigation_id, params = _load_or_create(question_id)
    try:
        df = me.load_frame(state["csv_path"])
        catalog = cat.understand(df)
        stored = params.get("plan")
        plan = Plan.from_dict(stored) if stored else make_plan(question_text, df, catalog, metrics=state.get("metrics"))
        if not plan.ok or plan.engine == "temporal":
            reason = plan.unanswerable or (plan.clarification or {}).get("reason") or \
                "This question compares two periods; ask it on the Root cause page."
            options = [o["question"] for o in (plan.clarification or {}).get("options", [])]
            if options:
                reason += "\n\nTry asking:\n" + "\n".join(f"• {o}" for o in options)
            return _fail(investigation_id, question_text, reason)
        propose = state.get("route") == "inquiry_hypothesis"
        update_stage(question_id, "investigating", "Testing explanations" if propose else "Running the analyses")
        report = engine.run(df, plan, catalog, propose=propose)
        ctx = runtime.current()
        if propose and ctx and ctx.providers:          # which model proposed, so a reader need not take "a model" on trust
            report["reproducibility"]["models"] = list(ctx.providers)
    except (engine.NotRunnable, me.FormulaError, OSError, UnicodeDecodeError) as e:
        return _fail(investigation_id, question_text, f"The investigation could not run: {e}")

    update_stage(question_id, "verifying", "Recomputing the headline figures")
    figures = [{"label": "Rows analysed", "value": float(report["provenance"]["rows_analysed"]),
                "check": {"type": "rows", "filters": plan.filters}}]
    figures += [k for k in report["kpis"] if k["check"] and k["check"]["type"] != "rows"][:5]
    kpis: list[dict] = []
    structured: dict[str, dict] = {}
    for figure in figures:
        value, error = reference.compute(state["csv_path"], figure["check"])
        if error and figure["check"]["type"] == "period":
            continue         # dates the second computation cannot read: the figure stays in the report, unpublished
        kpi = _kpi(figure["label"], fastpath.format_value(figure["value"]))
        kpis.append(kpi)
        structured[kpi["element_id"]] = {
            "formula": f"{figure['check']['type']} ({figure['label']})", "filters": plan.filters, "group_by": [],
            "engine_value": figure["value"], "reference_value": value, "error": error}

    charts = [{"title": c["title"], "step_index": 0, "element_id": uuid.uuid4().hex, "plotly_json": c["plotly_json"]}
              for c in report["charts"][:MAX_CHARTS]]
    narrative = " ".join([report["headline"]] + report["summary"][:3])
    result = {"headline_figures": [f["value"] for f in figures], **engine.evidence_result(report)}
    formula_text = (f"{plan.intent}: {(plan.target or {}).get('label', 'whole dataset')}"
                    + (f" by {plan.factor}" if plan.factor else "") + f"  |  filters: {_filter_text(plan.filters)}")
    methods = sorted({s["method_label"] for s in report["statistics"] if s["status"] == "ok"})
    log_id = _record_step(
        question_id, report["intent_label"], report["interpretation"],
        "# Investigation engine (deterministic; no generated code was run).\n"
        f"# intent  : {plan.intent}\n# methods : {', '.join(methods) or 'descriptive summaries'}\n"
        f"# seed    : {report['reproducibility']['seed']}",
        result, formula_text, {"columns": [], "rows": []})
    steps = {0: {"result": result, "execution_log_id": log_id, "formula": formula_text}}
    dataset_ev = dataset_evidence_for(question_id)
    narrative_id = uuid.uuid4().hex
    records = verification.build_evidence(
        kpis=kpis, charts=charts, narrative=narrative, narrative_element_id=narrative_id, steps=steps,
        critic=None, dataset=dataset_ev, question_text=question_text, structured=structured, deterministic=True)
    for r in records:
        if r["claim_type"] == "chart":
            # chart series are not recomputed point by point, and are not reported as if they were
            for c in r["checks"]:
                if c["check"] == "independent_recomputation":
                    c.update(outcome=verification.NOT_RUN, reason_code="chart_values_not_recomputed",
                             detail="The values plotted in the chart were not recomputed individually.")
        if r["claim_type"] == "narrative" and plan.intent not in ("quality", "distribution", "aggregate"):
            r["limitations"].append("association_not_causal")
            if report["status"] != "complete":
                r["limitations"].append("investigation_inconclusive")
            r["validity"]["causal"] = "not_established"
        r["status"], r["reasons"] = verification.decide_status(r["checks"], r["limitations"])

    report["provenance"].update(dataset_version_id=dataset_ev.get("version_id"),
                                dataset_fingerprint=dataset_ev.get("fingerprint"), question_id=question_id,
                                execution_log_id=log_id)
    _store(investigation_id, report, {
        "state": "final", "dataset_version_id": dataset_ev.get("version_id"),
        "dataset_fingerprint": dataset_ev.get("fingerprint"), "engine_version": "inquiry-1",
        "methods_version": report["reproducibility"]["methods_version"]})
    dashboard = publish_dashboard(
        question_id=question_id, kpis=kpis, charts=charts, narrative=narrative, narrative_element_id=narrative_id,
        steps=steps, records=records, dataset_ev=dataset_ev, base_state="VERIFIED",
        verification_summary=("The headline figures were computed by the investigation engine and recomputed from the file "
                              "by an independent reference. Tests and intervals come from the statistics engine; they "
                              "describe associations and do not establish cause."),
        critic_note="Investigation engine: validated plan, statistics engine, no generated code.")
    return {"dashboard": dashboard, "evidence": records, "investigation_id": investigation_id}
