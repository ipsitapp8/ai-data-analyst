"""Investigations of a question about a dataset.

A question about a change between two periods goes to app/investigator.py (or the hypothesis engine); every other
question -- why a level is low, how groups differ, what is associated with what, distributions, outliers, data
quality, trends -- goes to app/inquiry. A date column is needed only by the questions that are about time."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import fallbacks, investigator, jobs, semantic
from app import metric_engine as me
from app.database import get_db
from app import config
from app.agents import llm_client
from app.agents.hypothesis import SUPERSEDED_MARK, split_provenance
from app.dataset_versions import latest_version
from app.inquiry import catalog as cat
from app.inquiry import engine as inquiry_engine
from app.inquiry import hypotheses as inquiry_hypotheses
from app.inquiry import planner as inquiry_planner
from app.models import (Dataset, Investigation, InvestigationAnalysis, InvestigationHypothesis, Question, RunEvent, Team,
                        User)
from app.routers._common import team_dataset
from app.security import get_current_team, get_current_user

router = APIRouter(prefix="/api/investigations", tags=["investigations"])


class HypothesisInvestigationCreate(BaseModel):
    dataset_id: int
    question: str = Field(min_length=4, max_length=2000)
    # a follow-up: what the question does not mention is carried over from this investigation of the same dataset
    parent_id: int | None = None


class InvestigationCreate(BaseModel):
    dataset_id: int
    formula: str = Field(min_length=1, max_length=me.MAX_FORMULA_CHARS)
    label: str = Field(default="", max_length=120)
    time_column: str = Field(min_length=1, max_length=200)
    filters: list[dict] = Field(default_factory=list, max_length=20)
    period_a: list[str] | None = Field(default=None, min_length=2, max_length=2)
    period_b: list[str] | None = Field(default=None, min_length=2, max_length=2)
    dimensions: list[str] | None = Field(default=None, max_length=12)


def _out(i: Investigation, with_report: bool = True, names: dict | None = None, questions: dict | None = None) -> dict:
    params, report = i.params_json or {}, i.report_json or {}
    summary = report.get("summary", "")
    if isinstance(summary, list):          # the inquiry engine keeps a headline and a list of supporting points
        summary = report.get("headline", "")
    out = {"id": i.id, "dataset_id": i.dataset_id, "dataset_version_id": i.dataset_version_id,
           "question_id": i.question_id, "status": i.status, "params": params,
           "engine": params.get("engine") or report.get("engine") or "decomposition",
           "summary": summary, "created_at": i.created_at,
           "dataset_filename": (names or {}).get(i.dataset_id),
           "question": (questions or {}).get(i.question_id) or params.get("question") or report.get("question") or "",
           "parent_id": params.get("parent_id"),
           "can_follow": i.status in ("complete", "inconclusive") and _followable(i) is not None}
    if with_report:
        out["report"] = i.report_json or {}
    return out


@router.post("", status_code=201)
def create_investigation(
    payload: InvestigationCreate,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """Queue an investigation with an explicit metric and periods. It runs as a
    normal durable job; the result is both a report and a dashboard."""
    dataset = team_dataset(db, team, payload.dataset_id)
    profile = dataset.profile_json or {}
    columns = {c["name"]: c.get("kind") for c in profile.get("columns", [])}
    try:
        formula = me.parse_formula(payload.formula)
        problems = me.validate_against_profile(formula, profile)
        filters = me.normalize_filters(payload.filters, list(columns))
    except me.FormulaError as e:
        raise HTTPException(400, str(e)) from e
    if problems:
        raise HTTPException(400, "; ".join(problems))
    if columns.get(payload.time_column) != "datetime":
        raise HTTPException(400, f"'{payload.time_column}' is not a date column of this dataset")
    if (payload.period_a is None) != (payload.period_b is None):
        raise HTTPException(400, "Give both periods or neither (neither = split the time range at its midpoint)")
    for d in payload.dimensions or []:
        if d not in columns:
            raise HTTPException(400, f"'{d}' is not a column of this dataset")
    label = payload.label.strip() or formula.text
    spec = {"formula": formula.text, "label": label, "filters": filters, "time_column": payload.time_column,
            "period_a": payload.period_a, "period_b": payload.period_b, "dimensions": payload.dimensions}
    try:
        question, job, created = jobs.submit_question(
            db, team_id=team.id, dataset=dataset, text=f"Why did {label} change?", created_by=user.id,
            idempotency_key=idempotency_key, route="root_cause", stage_detail="Investigation queued")
    except jobs.AdmissionRejected as e:
        raise HTTPException(429, str(e)) from e
    if created:
        inv = Investigation(team_id=team.id, dataset_id=dataset.id, dataset_version_id=question.dataset_version_id,
                            question_id=question.id, params_json=spec, report_json={}, status="queued",
                            created_by=user.id)
        db.add(inv)
        db.commit()
        db.refresh(inv)
    else:
        inv = db.query(Investigation).filter_by(question_id=question.id).first()
    return {"investigation_id": inv.id if inv else None, "question_id": question.id, "job_id": job.id,
            "created": created}


def _why_not(profile: dict, question: str) -> str:
    """Why this dataset cannot answer a "why did it change" question."""
    columns = profile.get("columns", [])
    numeric = [c["name"] for c in columns if c.get("kind") == "numeric"]
    if not any(c.get("kind") == "datetime" for c in columns):
        return "This dataset has no date column, so there are no two periods to compare."
    if not numeric:
        return "This dataset has no numeric column, so there is no metric whose change could be measured."
    named = ", ".join(numeric[:8])
    return (f"The question does not name exactly one numeric column of this dataset. Name one of: {named}"
            + (" …" if len(numeric) > 8 else "") + ", or specify the metric yourself.")


def _read_dataset(db: Session, dataset: Dataset):
    """(the latest version's frame, its catalogue), or a 422 that says why the file cannot be read."""
    version = latest_version(db, dataset)
    try:
        df = me.load_frame(version.filepath if version else dataset.filepath)
    except (OSError, UnicodeDecodeError, ValueError, me.FormulaError) as e:
        raise HTTPException(422, "The dataset file could not be read. Upload it again.") from e
    return df, cat.understand(df)


def _followable(inv: Investigation) -> dict | None:
    """The plan a follow-up of this investigation inherits: the one an inquiry ran, or, for a comparison of two periods
    (deterministic, model-driven or fallen back), the metric and periods its report actually used."""
    params, report = inv.params_json or {}, inv.report_json or {}
    if params.get("engine") == "inquiry":
        return params.get("plan")
    metric = report.get("metric") or {}
    if metric.get("formula"):
        question = report.get("question") or params.get("question") or ""
        return inquiry_planner.carried_plan(question, metric, report.get("periods"))
    return params.get("plan")


def _parent_plan(db: Session, team: Team, dataset: Dataset, parent_id: int | None) -> dict | None:
    if parent_id is None:
        return None
    parent = db.get(Investigation, parent_id)
    if parent is None or parent.team_id != team.id:
        raise HTTPException(404, "The investigation being followed up was not found")
    if parent.dataset_id != dataset.id:
        raise HTTPException(400, "A follow-up stays on the same dataset as the investigation it follows")
    return _followable(parent)


def _resolve_metrics(db: Session, team: Team, dataset: Dataset, question: str) -> dict:
    try:
        return semantic.resolve(db, team.id, dataset.id, question)
    except Exception:  # noqa: BLE001 - the semantic layer is an aid; planning works without it
        return {"metrics": [], "ambiguous": []}


def _carry_periods(spec: dict, parent: dict | None, question: str) -> dict:
    """A follow-up that names no period compares the same two as the question before, over the same date column."""
    periods = (parent or {}).get("periods")
    if periods and parent.get("time_column") == spec["time_column"] and not inquiry_planner.names_a_period(question):
        spec.update(period_a=periods["a"], period_b=periods["b"])
        spec["time_note"] = " ".join(x for x in (spec.get("time_note"), "The same two periods as the question before are "
                                                 "compared.") if x)
    return spec


def _temporal_spec(profile: dict, plan: inquiry_planner.Plan, question: str, parent: dict | None = None) -> dict | None:
    """The two-period investigation's inputs, from the plan: the metric it names (aggregated as that kind of column
    should be), the date column, and any filter the question states."""
    columns = profile.get("columns", [])
    time_columns = [c["name"] for c in columns if c.get("kind") == "datetime"]
    target = plan.target or {}
    if not time_columns:
        return None
    if target.get("kind") == "derived":                       # calculated record by record from the file's columns
        formula, label = target["formula"], target["metric_label"]
        if plan.aggregation == "mean" and formula.startswith("sum("):
            formula, label = "avg(" + formula[4:], f"Average {label[0].lower()}{label[1:]} per record"
    elif target.get("formula") and not plan.aggregation:      # carried over: measured exactly as before
        formula, label = target["formula"], target.get("metric_label") or target["label"]
    elif target.get("kind") == "column" and target["columns"][0] in {c["name"] for c in columns if c.get("kind") == "numeric"}:
        formula, label = investigator.metric_for(target["columns"][0], question, target.get("additive"))
    elif target.get("kind") == "ratio":
        formula, label = f'{target["numerator"]} / {target["denominator"]}', target["label"].capitalize()
    else:
        return investigator.infer_spec(profile, question)
    before = (parent or {}).get("time_column")
    time_column, note = (before, "") if before in time_columns and plan.time_column == before else \
        investigator.choose_time_column(time_columns, question)
    spec = {"formula": me.parse_formula(formula).text, "label": label, "filters": plan.filters, "time_column": time_column,
            "question": question}
    if note:
        spec["time_note"] = note
    return _carry_periods(spec, parent, question)


def _submit(db: Session, *, team: Team, user: User, dataset: Dataset, question: str, route: str, params: dict,
            idempotency_key: str | None) -> dict:
    try:
        row, job, created = jobs.submit_question(
            db, team_id=team.id, dataset=dataset, text=question, created_by=user.id,
            idempotency_key=idempotency_key, route=route, stage_detail="Investigation queued")
    except jobs.AdmissionRejected as e:
        raise HTTPException(429, str(e)) from e
    if created:
        inv = Investigation(team_id=team.id, dataset_id=dataset.id, dataset_version_id=row.dataset_version_id,
                            question_id=row.id, params_json=params, report_json={}, status="queued", created_by=user.id)
        db.add(inv)
        db.commit()
        db.refresh(inv)
    else:
        inv = db.query(Investigation).filter_by(question_id=row.id).first()
    return {"investigation_id": inv.id if inv else None, "question_id": row.id, "job_id": job.id, "created": created,
            "engine": params.get("engine")}


def _cannot(plan: inquiry_planner.Plan) -> str:
    return (plan.unanswerable or (plan.clarification or {}).get("reason")
            or "The question could not be read. Name a column of the dataset.")


@router.get("/datasets/{dataset_id}/profile")
def dataset_profile(
    dataset_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """What an investigation can use in this dataset: columns and their roles, measures, dimensions, dates, the
    kinds of analysis that are possible (and why others are not) and example questions made from its columns."""
    dataset = team_dataset(db, team, dataset_id)
    _, catalog = _read_dataset(db, dataset)
    return {"dataset_id": dataset.id, "filename": dataset.filename, **catalog.as_dict(),
            "model_available": llm_client.provider_available(inquiry_hypotheses.TOOL)}


@router.post("/plan")
def preview_plan(
    payload: HypothesisInvestigationCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """How a question would be read, without running anything: the intent, the columns chosen, assumptions, and a
    focused clarification when the question is ambiguous or the data cannot answer it. Uses no AI model."""
    dataset = team_dataset(db, team, payload.dataset_id)
    df, catalog = _read_dataset(db, dataset)
    plan = inquiry_planner.make_plan(payload.question.strip(), df, catalog,
                                     parent=_parent_plan(db, team, dataset, payload.parent_id),
                                     metrics=_resolve_metrics(db, team, dataset, payload.question.strip()).get("metrics"))
    return {"ok": plan.ok, "plan": plan.as_dict(),
            "interpretation": inquiry_engine.describe_plan(plan) if plan.intent else "",
            "clarification": plan.clarification, "unanswerable": plan.unanswerable}


@router.post("/ask", status_code=201)
def ask_investigation(
    payload: HypothesisInvestigationCreate,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """Queue an investigation of a plain-English question without a model. A question about a change between periods
    is decomposed over the dataset's own calendar; any other question is planned and analysed by app/inquiry."""
    dataset = team_dataset(db, team, payload.dataset_id)
    profile = dataset.profile_json or {}
    question_text = payload.question.strip()
    parent = _parent_plan(db, team, dataset, payload.parent_id)
    df, catalog = _read_dataset(db, dataset)

    def temporal(spec: dict, plan: dict | None) -> dict:
        params = {**spec, "engine": "deterministic", "question": question_text, "parent_id": payload.parent_id}
        if plan:
            params["plan"] = plan
        out = _submit(db, team=team, user=user, dataset=dataset, question=question_text, route="root_cause",
                      params=params, idempotency_key=idempotency_key)
        read_as = {"formula": spec["formula"], "label": spec["label"], "time_column": spec["time_column"]}
        if spec.get("time_note"):
            read_as["note"] = spec["time_note"]
        return {**out, "read_as": read_as}

    resolution = _resolve_metrics(db, team, dataset, question_text)
    if catalog.dates and inquiry_planner.is_temporal(question_text, catalog) and resolution.get("metrics"):
        spec = investigator.infer_spec(profile, question_text, resolution["metrics"])
        if spec is not None:             # an approved metric definition takes precedence over reading column names
            if parent:
                spec["filters"] = list(spec["filters"]) + [f for f in parent.get("filters") or [] if f not in spec["filters"]]
                spec = _carry_periods(spec, parent, question_text)
            return temporal(spec, None)
    plan = inquiry_planner.make_plan(question_text, df, catalog, parent=parent, metrics=resolution.get("metrics"))
    if not plan.ok:
        raise HTTPException(422, _cannot(plan))
    if plan.engine == "temporal":
        spec = _temporal_spec(profile, plan, question_text, parent)
        if spec is None:
            raise HTTPException(422, _why_not(profile, question_text))
        return temporal(spec, plan.as_dict())
    out = _submit(db, team=team, user=user, dataset=dataset, question=question_text, route="inquiry",
                  params={"engine": "inquiry", "question": question_text, "plan": plan.as_dict(),
                          "parent_id": payload.parent_id}, idempotency_key=idempotency_key)
    return {**out, "read_as": {"intent": plan.intent, "label": (plan.target or {}).get("label", ""),
                               "interpretation": inquiry_engine.describe_plan(plan)}}


@router.post("/hypothesis", status_code=201)
def create_hypothesis_investigation(
    payload: HypothesisInvestigationCreate,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """Queue an investigation in which a model proposes explanations; every analysis is executed and judged by
    deterministic code. A change between periods goes to the hypothesis engine; any other question is analysed by
    app/inquiry, which then tests the proposals. Runs as a normal durable job (cancel, retry, trace)."""
    dataset = team_dataset(db, team, payload.dataset_id)
    question_text = payload.question.strip()
    parent = _parent_plan(db, team, dataset, payload.parent_id)
    df, catalog = _read_dataset(db, dataset)
    plan = inquiry_planner.make_plan(question_text, df, catalog, parent=parent,
                                     metrics=_resolve_metrics(db, team, dataset, question_text).get("metrics"))
    over_time = plan.engine in ("temporal", "series") or inquiry_planner.is_temporal(question_text, catalog)
    has_date = any(c.get("kind") == "datetime" for c in (dataset.profile_json or {}).get("columns", []))
    if over_time and not (has_date or catalog.dates) and not (plan.ok and plan.engine == "rows"):
        raise HTTPException(400, "This dataset has no date column, so there are no two periods to compare. Questions "
                                 "about levels, groups and relationships can be investigated without one.")
    two_periods = has_date and (plan.engine == "temporal" or (not plan.ok and over_time))
    if not two_periods and not plan.ok:
        raise HTTPException(422, _cannot(plan))
    tool = "submit_understanding" if two_periods else inquiry_hypotheses.TOOL
    if not llm_client.provider_available(tool):
        raise HTTPException(503, "No AI model provider is configured, so a hypothesis-driven investigation cannot run. "
                                 "Investigate (POST /api/investigations/ask) needs no model.")
    if two_periods:
        params = {"engine": "hypothesis", "question": question_text, "parent_id": payload.parent_id}
        if plan.ok:
            params["plan"] = plan.as_dict()
        if parent and plan.ok and plan.engine == "temporal":
            carried = _temporal_spec(dataset.profile_json or {}, plan, question_text, parent)
            if carried:
                params["carried"] = carried
        out = _submit(db, team=team, user=user, dataset=dataset, question=question_text, route="hypothesis",
                      params=params, idempotency_key=idempotency_key)
    else:
        out = _submit(db, team=team, user=user, dataset=dataset, question=question_text, route="inquiry_hypothesis",
                      params={"engine": "inquiry", "question": question_text, "plan": plan.as_dict(),
                              "parent_id": payload.parent_id}, idempotency_key=idempotency_key)
    return {**out, "limits": {"model_calls": config.HYP_MAX_LLM_CALLS, "analyses": config.HYP_MAX_ANALYSES,
                              "seconds": config.HYP_MAX_SECONDS, "tokens": config.HYP_MAX_TOKENS}}


@router.get("")
def list_investigations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    q = db.query(Investigation).filter_by(team_id=team.id)
    total = q.count()
    rows = q.order_by(Investigation.id.desc()).offset(offset).limit(limit).all()
    names, questions = _names(db, rows)
    return {"total": total, "limit": limit, "offset": offset,
            "investigations": [_out(i, with_report=False, names=names, questions=questions) for i in rows]}


@router.get("/{investigation_id}")
def get_investigation(
    investigation_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    inv = db.get(Investigation, investigation_id)
    if inv is None or inv.team_id != team.id:
        raise HTTPException(404, "Investigation not found")
    names, questions = _names(db, [inv])
    out = _out(inv, names=names, questions=questions)
    # Live state, readable while the run is still going: what has been proposed,
    # what has actually been executed, and where each hypothesis stands.
    hyps = (db.query(InvestigationHypothesis).filter_by(investigation_id=inv.id)
            .order_by(InvestigationHypothesis.id).all())
    analyses = (db.query(InvestigationAnalysis).filter_by(investigation_id=inv.id)
                .order_by(InvestigationAnalysis.id).all())
    out["hypotheses"] = [{"id": h.key, "statement": h.statement, "status": h.status,
                          "prediction": (h.spec_json or {}).get("prediction"), "analysis": (h.spec_json or {}).get("analysis"),
                          "priority": (h.spec_json or {}).get("priority"),
                          "reasons": (h.assessment_json or {}).get("reasons") or [],
                          "evidence": (h.assessment_json or {}).get("evidence") or [], "updated_at": h.updated_at}
                         for h in hyps if SUPERSEDED_MARK not in h.key]
    out["analyses"] = [_analysis_out(a) for a in analyses if SUPERSEDED_MARK not in a.key]
    out["evidence"] = _evidence_status(db, inv, analyses)
    # None unless a model-driven investigation fell back to the deterministic one; then a display-safe account of why.
    out["fallback"] = fallbacks.describe(db, inv)
    out["ai"] = _ai_served(db, inv)
    return out


def _ai_served(db: Session, inv: Investigation) -> dict:
    """Which model providers actually answered during this investigation, from the run trace: each provider and model with
    the number of calls it served and the number that failed. Empty when no model was used (the engine alone)."""
    calls = (db.query(RunEvent).filter(RunEvent.question_id == inv.question_id, RunEvent.kind == "llm_call").all()
             if inv.question_id else [])
    served: dict[str, dict] = {}
    for e in calls:
        d = e.detail_json or {}
        row = served.setdefault(f"{d.get('provider')}:{d.get('model')}",
                                {"provider": d.get("provider"), "model": d.get("model"), "calls": 0, "failed_calls": 0,
                                 "as_fallback": False})
        row["calls"] += 1
        row["failed_calls"] += 0 if d.get("ok", True) else 1
        row["as_fallback"] = row["as_fallback"] or bool(d.get("fallback"))
    return {"used_model": bool(served), "providers": list(served.values())}


def _names(db: Session, rows: list[Investigation]) -> tuple[dict, dict]:
    """({dataset id: filename}, {question id: text}) for a page of investigations."""
    datasets = {i.dataset_id for i in rows}
    asked = {i.question_id for i in rows if i.question_id}
    names = dict(db.query(Dataset.id, Dataset.filename).filter(Dataset.id.in_(datasets)).all()) if datasets else {}
    questions = dict(db.query(Question.id, Question.text).filter(Question.id.in_(asked)).all()) if asked else {}
    return names, questions


def _analysis_out(a: InvestigationAnalysis) -> dict:
    result, provenance = split_provenance(a.result_json)
    return {"id": a.key, "op": a.op, "params": a.params_json or {}, "status": a.status, "signature": a.signature,
            "result": result, "error": a.error, "hypothesis_ids": list(a.hypothesis_keys_json or []),
            "requested_by": a.requested_by, "duration_ms": a.duration_ms, "created_at": a.created_at,
            "provenance": provenance}


_PARTIAL_REASONS = {
    "model_unavailable_before_hypotheses": "the model became unavailable before any hypothesis was proposed",
    "could_not_investigate": "the question could not be turned into a metric and two periods",
    "run_did_not_finish": "the run that computed them did not finish",
}


def _same_framing(framing: dict, report: dict) -> bool | None:
    """Does a report compare the same metric over the same periods as the
    evidence was computed for? None when the report does not say."""
    metric, periods = report.get("metric") or {}, report.get("periods") or {}
    if not metric.get("formula") or not periods.get("a") or not periods.get("b"):
        return None
    try:
        same_formula = me.parse_formula(str(metric["formula"])).text == me.parse_formula(str(framing.get("formula"))).text
    except me.FormulaError:
        return None
    day = lambda x: str(x)[:10]  # noqa: E731
    mine = [day(x) for x in (framing.get("period_a") or []) + (framing.get("period_b") or [])]
    theirs = [day(x) for x in list(periods["a"]) + list(periods["b"])]
    return same_formula and mine == theirs and (metric.get("filters") or []) == (framing.get("filters") or [])


def _evidence_status(db: Session, inv: Investigation, analyses: list[InvestigationAnalysis]) -> dict:
    """Whether the stored analyses of an investigation are the evidence of a
    completed run, of one still going, or left over from one that did not finish.

        complete     the engine finished and its report is built on these results
        in_progress  the run is still going
        partial      real results, but the run that computed them did not complete
                     (it fell back, failed or was cancelled); the report does not rest on them
        none         nothing was computed by the hypothesis engine
    """
    current = [a for a in analyses if SUPERSEDED_MARK not in a.key]
    superseded = len(analyses) - len(current)
    report, evidence = inv.report_json or {}, (inv.params_json or {}).get("evidence") or {}
    base = {"analyses": len(current), "superseded": superseded,
            "context": evidence.get("context"), "framing": evidence.get("framing"),
            "dataset_version_id": evidence.get("dataset_version_id", inv.dataset_version_id),
            "dataset_fingerprint": evidence.get("dataset_fingerprint"),
            "engine_version": evidence.get("engine_version"), "methods_version": evidence.get("methods_version"),
            "report_uses_evidence": False, "matches_report_framing": None}
    if not current:
        return {**base, "status": "none", "note": "No analysis results are stored for this investigation."}
    state, reason = evidence.get("state"), evidence.get("note") or ""
    if state is None:      # written before evidence states existed: complete if the engine's own report is there
        state = "final" if report.get("engine") in ("hypothesis", "inquiry") and report.get("analyses") else "running"
    if state == "running":
        question = db.get(Question, inv.question_id) if inv.question_id else None
        if question is not None and question.status in ("failed", "cancelled", "rejected", "unverified", "verified"):
            done = report.get("engine") in ("hypothesis", "inquiry") and report.get("analyses")
            state, reason = ("final", "") if done else ("partial", "run_did_not_finish")
    if state == "final":
        return {**base, "status": "complete", "report_uses_evidence": True, "matches_report_framing": True,
                "note": "These results were computed in this investigation and its report is built on them."}
    if state == "running":
        return {**base, "status": "in_progress", "note": "The investigation is still running; these results are not final."}
    why = _PARTIAL_REASONS.get(reason, reason or "the run that computed them did not finish")
    framing = evidence.get("framing") or {}
    same = _same_framing(framing, report) if framing else None
    note = (f"Partial evidence: {why}. These results are real computations on dataset version "
            f"{base['dataset_version_id']}, but they come from a run that did not complete, and the report shown for this "
            "investigation was produced separately and does not use them.")
    if framing:
        note += (f" They were computed for {framing.get('label')} = {framing.get('formula')}, "
                 f"{str((framing.get('period_a') or ['?'])[0])[:10]} to {str((framing.get('period_a') or ['?', '?'])[1])[:10]} against "
                 f"{str((framing.get('period_b') or ['?'])[0])[:10]} to {str((framing.get('period_b') or ['?', '?'])[1])[:10]}.")
    if same is False:
        note += " The report compares a different metric or different periods, so the two are not directly comparable."
    elif same is True:
        note += " The report compares the same metric over the same periods."
    return {**base, "status": "partial", "reason": reason or "run_did_not_finish", "matches_report_framing": same, "note": note}


@router.get("/{investigation_id}/statistics")
def get_investigation_statistics(
    investigation_id: int,
    include_superseded: bool = Query(default=False),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """Every statistical result of an investigation, each tied to the analysis
    that produced it and the hypotheses it was evidence for. Readable while
    the run is in progress. Values that could not be computed are null."""
    inv = db.get(Investigation, investigation_id)
    if inv is None or inv.team_id != team.id:
        raise HTTPException(404, "Investigation not found")
    rows = (db.query(InvestigationAnalysis).filter_by(investigation_id=inv.id)
            .order_by(InvestigationAnalysis.id).all())
    evidence = _evidence_status(db, inv, rows)
    results = []
    for a in rows:
        superseded = SUPERSEDED_MARK in a.key
        if superseded and not include_superseded:
            continue
        payload, provenance = split_provenance(a.result_json)
        result = (payload.get("facts") or {}).get("stat") if a.status == "ok" else None
        if result:
            results.append({"analysis_id": a.key.split(SUPERSEDED_MARK)[0], "op": a.op, "params": a.params_json or {},
                            "requested_by": a.requested_by, "hypothesis_ids": list(a.hypothesis_keys_json or []),
                            # complete | in_progress | partial | superseded: never implied, always stated
                            "evidence_status": "superseded" if superseded else evidence["status"],
                            "provenance": {**provenance, "investigation_id": inv.id, "analysis_row_id": a.id,
                                           "computed_at": provenance.get("computed_at") or a.created_at}, **result})
    report = inv.report_json or {}
    return {"investigation_id": inv.id, "status": inv.status, "evidence": evidence, "statistics": results,
            "multiplicity": report.get("multiplicity"), "practical_significance": report.get("practical_significance") or [],
            "how_to_read": report.get("how_to_read_statistics") or [],
            "settings": (report.get("reproducibility") or {}).get("statistics")}
