"""What-if scenarios (see app/scenarios.py)."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import metric_engine as me
from app import (provenance, scenario_evidence, scenario_library, scenario_nl, scenario_service, scenario_elasticity, scenario_model_store, scenario_models, scenario_segments, scenario_sensitivity,
                 scenario_sim, scenario_solve, scenario_time, scenario_verify, scenarios)
from app.database import get_db
from app.dataset_versions import latest_version
from app.models import DatasetVersion, Scenario, ScenarioEvidence, SemanticMetric, Team, User
from app.routers._common import team_dataset
from app.routers._text import refuse_nul
from app import rate_limit
from app.security import get_current_team, get_current_user

router = APIRouter(prefix="/api/scenarios", tags=["scenarios"], dependencies=[Depends(refuse_nul)])


class BaselineRequest(BaseModel):
    dataset_id: int
    model: str
    mapping: dict[str, str | None] = {}
    filters: list[dict] = Field(default_factory=list, max_length=20)
    overrides: dict[str, float] = Field(default_factory=dict, max_length=20)   # values you enter yourself for inputs the data lacks
    dataset_version: int | None = Field(default=None, ge=1)
    date_column: str | None = Field(default=None, max_length=200)
    period: dict[str, Any] | None = None


class EvaluateRequest(BaseModel):
    model: str
    baseline: dict[str, float]
    scenarios: dict[str, dict[str, dict[str, Any]]] = {}
    assumptions: dict[str, float] = {}
    # Where an assumption came from when it was not simply typed (for example a chosen elasticity estimate). Kept with
    # the scenario so its provenance survives; it never changes a calculation.
    assumption_sources: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=5)
    sensitivity_pct: float = 10.0
    spread_pct: float | None = None  # when set, adds standard optimistic / pessimistic scenarios


class SimulationOptions(BaseModel):
    """Monte Carlo settings (app/scenario_sim.py). `uncertainty` maps an input to a distribution; inputs left out are
    held fixed. A missing seed is drawn by the server and returned, so every run can be repeated."""
    adjustments: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)
    uncertainty: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)
    correlation: dict[str, Any] | None = None
    iterations: int = Field(default=scenario_sim.DEFAULT_ITERATIONS, ge=scenario_sim.MIN_ITERATIONS,
                            le=scenario_sim.MAX_ITERATIONS)
    seed: int | None = Field(default=None, ge=0, lt=2 ** 32)
    target_output: str | None = Field(default=None, max_length=60)
    target_value: float | None = None
    target_direction: str = Field(default="at_least", max_length=10)


class SimulateRequest(SimulationOptions):
    model: str
    baseline: dict[str, float]
    assumptions: dict[str, float] = {}


class ConstraintIn(BaseModel):
    metric: str = Field(max_length=60)
    op: str = Field(max_length=2)
    value: float


class GoalSeekRequest(BaseModel):
    model: str
    baseline: dict[str, float]
    assumptions: dict[str, float] = {}
    adjustments: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)
    target_output: str = Field(max_length=60)
    target_value: float
    solve_for: str = Field(max_length=60)
    lower: float | None = None
    upper: float | None = None
    constraints: list[ConstraintIn] = Field(default_factory=list, max_length=scenario_solve.MAX_CONSTRAINTS)


class ScenarioSave(EvaluateRequest):
    name: str = Field(min_length=1, max_length=120)
    dataset_id: int | None = None
    simulation: SimulationOptions | None = None
    # Where the baseline came from (dataset version, period, filters, mapping), kept with the scenario. `taken_with` may name the
    # metric versions the baseline was computed with ({input: {metric_id, metric_version}}); the server records its own lineage.
    baseline_source: dict[str, Any] | None = None
    # An update that carries an out-of-date baseline forward is refused unless this says it is meant.
    keep_outdated_baseline: bool = False


def resolve_model(db: Session, team: Team, ref: str):
    """A built-in model name, or the compiled spec of this team's custom model (pinned to a version)."""
    if not scenario_model_store.is_custom(ref):
        return ref
    try:
        return scenario_model_store.load_spec(db, team.id, ref)
    except scenario_model_store.ModelNotFound as e:
        raise HTTPException(404, str(e)) from e
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


def _evaluate(req: EvaluateRequest, model) -> dict:
    try:
        return scenario_service.evaluate(model, req.baseline, req.scenarios, req.assumptions, sensitivity_pct=req.sensitivity_pct,
                                         spread_pct=req.spread_pct, assumption_sources=req.assumption_sources)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


def _versioned_frame(db: Session, team: Team, dataset_id: int, version_number: int | None):
    """The dataset's rows at a chosen version (latest by default), with the provenance to record beside any result."""
    dataset = team_dataset(db, team, dataset_id)
    if version_number is None:
        version = latest_version(db, dataset)
    else:
        version = (db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id,
                                                   DatasetVersion.version_number == version_number).first())
        if version is None:
            raise HTTPException(404, "Dataset version not found")
    try:
        df = me.load_frame(version.filepath if version else dataset.filepath)
    except me.FormulaError as e:
        raise HTTPException(400, str(e)) from e
    except OSError as e:
        raise HTTPException(410, "The dataset file is no longer available") from e
    latest = latest_version(db, dataset)
    return dataset, version, df, {
        "dataset_id": dataset.id, "dataset_filename": version.filename if version else dataset.filename,
        "dataset_version": version.version_number if version else None, "dataset_version_id": version.id if version else None,
        "latest_version": latest.version_number if latest else None,
        "content_sha256": provenance.fingerprint(db, version) if version else None,
        "rows_in_dataset": int(len(df))}


def _simulate(model, baseline: dict, assumptions: dict, opts: SimulationOptions) -> dict:
    try:
        return scenario_service.simulate(model, baseline, assumptions, adjustments=opts.adjustments, uncertainty=opts.uncertainty,
                                         correlation=opts.correlation, iterations=opts.iterations, seed=opts.seed,
                                         target_output=opts.target_output, target_value=opts.target_value,
                                         target_direction=opts.target_direction)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


def _out(s: Scenario, full: bool = True, fresh: dict | None = None) -> dict:
    out = {"id": s.id, "name": s.name, "model": s.model, "dataset_id": s.dataset_id,
           "dataset_version_id": s.dataset_version_id, "created_at": s.created_at, "kind": "scenario",
           "revision": (s.adjustments_json or {}).get("revision", 1)}
    if fresh is not None:
        out["freshness"] = fresh
    if full:
        out.update({"baseline": s.baseline_json or {}, "request": s.adjustments_json or {},
                    "results": s.results_json or {}})
    else:
        r = s.results_json or {}
        out["primary_output"] = r.get("primary_output")
        out["baseline_primary"] = ((r.get("baseline") or {}).get("outputs") or {}).get(r.get("primary_output"))
    return out


@router.get("/models")
def list_models(user: User = Depends(get_current_user)):
    return {"models": scenarios.describe_models(), "disclaimer": scenarios.DISCLAIMER}


def _baseline_for(db: Session, team: Team, payload, model, dataset, df, version) -> dict:
    """A baseline for one period of the data (all of it by default), with its provenance and an independent check."""
    try:
        period = scenario_time.parse_period(payload.period)
        if period["start"] is not None:
            if not payload.date_column:
                raise scenario_time.TimeError("Choose the date column that the period applies to")
            scenario_time.date_column_of(df, payload.date_column)
        filters = [*scenario_time.period_filters(payload.date_column, period), *payload.filters]
        if isinstance(model, dict):
            out = scenario_model_store.derive_baseline(db, team.id, model, dataset.id, dataset.profile_json or {}, df, filters,
                                                       payload.overrides)
        else:
            out = scenarios.baseline_from_dataset(df, dataset.profile_json or {}, model, payload.mapping, filters)
            for name in list(out["missing"]):
                if name in payload.overrides:
                    out["inputs"][name] = float(payload.overrides[name])
                    out["sources"][name] = {"source": "override", "formula": None, "note": "entered by you"}
                    out["missing"].remove(name)
        scenario_time.require_rows(period, out["rows_used"], df, payload.date_column)
    except scenario_models.AmbiguousMetric as e:
        raise HTTPException(409, {"message": str(e), "candidates": e.candidates}) from e
    except (scenarios.ScenarioError, me.FormulaError) as e:
        raise HTTPException(400, str(e)) from e
    out["verification"] = scenario_verify.safe(scenario_verify.verify_baseline, version.filepath if version else dataset.filepath,
                                               out, filters)
    return {**out, "data_kind": "historical_actual", "data_kinds": scenario_time.DATA_KINDS,
            "period": scenario_time.describe_period(period, payload.date_column, out["rows_used"], df)}


@router.post("/baseline")
def derive_baseline(
    payload: BaselineRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    """Baseline inputs computed from dataset columns (built-in models) or from a custom model's bindings, for all of
    the data or one period of it, each with its formula, where it came from, the dataset version and an independent
    recomputation. This is recorded data (historical actuals), not a scenario or a forecast."""
    dataset, version, df, prov = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    model = resolve_model(db, team, payload.model)
    out = _baseline_for(db, team, payload, model, dataset, df, version)
    return {**out, "dataset_id": dataset.id, "dataset_version": prov["dataset_version"], "provenance": prov}


@router.get("/periods")
def periods(dataset_id: int = Query(...), date_column: str = Query(..., max_length=200),
            dataset_version: int | None = Query(default=None, ge=1), db: Session = Depends(get_db),
            user: User = Depends(get_current_user), team: Team = Depends(get_current_team)):
    """The periods of a dataset that have rows, from the dataset's own calendar."""
    _, _, df, prov = _versioned_frame(db, team, dataset_id, dataset_version)
    try:
        return {**scenario_time.available_periods(df, date_column), "provenance": prov}
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


class SegmentsRequest(BaseModel):
    dataset_id: int
    dataset_version: int | None = Field(default=None, ge=1)
    model: str
    mapping: dict[str, str | None] = {}
    segment_column: str = Field(max_length=200)
    date_column: str | None = Field(default=None, max_length=200)
    period: dict[str, Any] | None = None
    filters: list[dict] = Field(default_factory=list, max_length=20)
    assumptions: dict[str, float] = {}
    shared_adjustments: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)
    segment_adjustments: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict, max_length=scenario_segments.MAX_SEGMENTS)
    shared_inputs: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)     # totals to allocate across segments
    constant_inputs: dict[str, float] = Field(default_factory=dict, max_length=20)             # the same value in every segment


@router.get("/segment-values")
def segment_values(dataset_id: int = Query(...), segment_column: str = Query(..., max_length=200),
                   dataset_version: int | None = Query(default=None, ge=1), db: Session = Depends(get_db),
                   user: User = Depends(get_current_user), team: Team = Depends(get_current_team)):
    """The segments of a column (value and row count) so they can be chosen."""
    _, _, df, prov = _versioned_frame(db, team, dataset_id, dataset_version)
    try:
        return {**scenario_segments.segment_counts(df, segment_column), "provenance": prov}
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/segments")
def segments(payload: SegmentsRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
             team: Team = Depends(get_current_team)):
    """Change inputs for chosen segments (a region, product, campaign) and see each segment and the total. Segments
    partition the rows, so nothing is counted twice; the total is the sum of the segments."""
    dataset, version, df, prov = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    model = resolve_model(db, team, payload.model)
    try:
        period = scenario_time.parse_period(payload.period)
        if period["start"] is not None:
            if not payload.date_column:
                raise scenario_time.TimeError("Choose the date column that the period applies to")
            scenario_time.date_column_of(df, payload.date_column)
        filters = [*scenario_time.period_filters(payload.date_column, period), *payload.filters]
        scope = me.apply_filters(df, filters)
        scenario_time.require_rows(period, int(len(scope)), df, payload.date_column)
        profile = dataset.profile_json or {}
        if isinstance(model, dict):
            fn = lambda frame: scenario_model_store.derive_baseline(db, team.id, model, dataset.id, profile, frame)  # noqa: E731
        else:
            fn = lambda frame: scenarios.baseline_from_dataset(frame, profile, model, payload.mapping)  # noqa: E731
        out = scenario_segments.run(model, scope, fn, segment_column=payload.segment_column, assumptions=payload.assumptions,
                                    shared_adjustments=payload.shared_adjustments, segment_adjustments=payload.segment_adjustments,
                                    shared_inputs=payload.shared_inputs, constant_inputs=payload.constant_inputs,
                                    reference={"csv_path": version.filepath if version else dataset.filepath, "filters": filters})
    except scenario_models.AmbiguousMetric as e:
        raise HTTPException(409, {"message": str(e), "candidates": e.candidates}) from e
    except (scenarios.ScenarioError, me.FormulaError) as e:
        raise HTTPException(400, str(e)) from e
    return {**scenario_service.explained(out), "period": scenario_time.describe_period(period, payload.date_column, int(len(scope)), df), "provenance": prov,
            "data_kinds": scenario_time.DATA_KINDS}


class ComparePeriodsRequest(BaseModel):
    dataset_id: int
    dataset_version: int | None = Field(default=None, ge=1)
    model: str
    mapping: dict[str, str | None] = {}
    date_column: str = Field(max_length=200)
    period_a: dict[str, Any]
    period_b: dict[str, Any]
    filters: list[dict] = Field(default_factory=list, max_length=20)
    assumptions: dict[str, float] = {}
    overrides: dict[str, float] = Field(default_factory=dict, max_length=20)


@router.post("/compare-periods")
def compare_periods(payload: ComparePeriodsRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                    team: Team = Depends(get_current_team)):
    """What a model's inputs and outputs were in two recorded periods, the change, and what drove it. Historical
    actuals only: it neither adjusts anything nor looks forward."""
    dataset, version, df, prov = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    model = resolve_model(db, team, payload.model)
    sides = {}
    for key, spec in (("a", payload.period_a), ("b", payload.period_b)):
        req = BaselineRequest(dataset_id=payload.dataset_id, model=payload.model, mapping=payload.mapping, filters=payload.filters,
                              overrides=payload.overrides, dataset_version=payload.dataset_version, date_column=payload.date_column,
                              period=spec)
        sides[key] = _baseline_for(db, team, req, model, dataset, df, version)
    try:
        out = scenario_time.compare_periods(model, sides["a"]["inputs"], sides["b"]["inputs"], payload.assumptions)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e
    out["verification"] = scenario_verify.with_baselines(
        scenario_verify.safe(scenario_verify.verify_period_comparison, out, scenarios._model(model)),
        [(f"Period {k.upper()}", v) for k, v in sides.items()])
    out["periods"] = {k: {"period": v["period"], "sources": v["sources"], "rows_used": v["rows_used"],
                          "baseline_verification": v["verification"],
                          "reconciliation": v.get("reconciliation") or [], "caveats": v.get("caveats") or []} for k, v in sides.items()}
    return {**scenario_service.explained(out), "provenance": prov}


@router.post("/evaluate")
def evaluate(payload: EvaluateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
             team: Team = Depends(get_current_team)):
    return _evaluate(payload, resolve_model(db, team, payload.model))


class ElasticityRequest(BaseModel):
    dataset_id: int
    dataset_version: int | None = Field(default=None, ge=1)
    price_column: str = Field(max_length=200)
    quantity_column: str = Field(max_length=200)
    date_column: str | None = Field(default=None, max_length=200)
    segment_column: str | None = Field(default=None, max_length=200)
    granularity: str = Field(default="auto", max_length=10)
    filters: list[dict] = Field(default_factory=list, max_length=20)
    level: float = Field(default=0.95, ge=0.5, lt=1)
    exclude_outliers: bool = False


@router.post("/elasticity")
def estimate_elasticity(payload: ElasticityRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                        team: Team = Depends(get_current_team)):
    """A suggested price elasticity from the dataset's own history. A suggestion only: it changes nothing until the
    user chooses to use it."""
    _, _, df, prov = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    try:
        out = scenario_elasticity.estimate(df, payload.price_column, payload.quantity_column,
                                           date_column=payload.date_column, segment_column=payload.segment_column,
                                           granularity=payload.granularity, filters=payload.filters,
                                           exclude_outliers=payload.exclude_outliers, level=payload.level)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e
    return {**scenario_service.explained(out), "provenance": prov}


class GridRequest(BaseModel):
    model: str
    baseline: dict[str, float]
    assumptions: dict[str, float] = {}
    adjustments: dict[str, dict[str, Any]] = Field(default_factory=dict, max_length=20)
    x_input: str = Field(max_length=60)
    y_input: str = Field(max_length=60)
    output: str | None = Field(default=None, max_length=60)
    x_range: dict[str, Any] | None = None
    y_range: dict[str, Any] | None = None
    resolution: int = Field(default=scenario_sensitivity.DEFAULT_RESOLUTION, ge=scenario_sensitivity.MIN_RESOLUTION,
                            le=scenario_sensitivity.MAX_RESOLUTION)
    threshold: float | None = 0.0


@router.post("/sensitivity-grid")
def sensitivity_grid(payload: GridRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                     team: Team = Depends(get_current_team)):
    """One output over a grid of two inputs, with the best and worst cell, the current position and where the output
    crosses a threshold (break-even for profit at 0), independently verified."""
    model = resolve_model(db, team, payload.model)
    try:
        return scenario_service.grid(model, payload.baseline, payload.x_input, payload.y_input, payload.output,
                                     adjustments=payload.adjustments, assumptions=payload.assumptions, x_range=payload.x_range,
                                     y_range=payload.y_range, resolution=payload.resolution, threshold=payload.threshold)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


class InspectRequest(EvaluateRequest):
    scenario: str = Field(default="baseline", max_length=60)
    output: str | None = Field(default=None, max_length=60)
    persist: bool = False
    dataset_id: int | None = None
    dataset_version: int | None = Field(default=None, ge=1)
    note: str = Field(default="", max_length=500)


@router.post("/inspect")
def inspect_calculation(payload: InspectRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                        team: Team = Depends(get_current_team)):
    """"How was this calculated?" for one output of the baseline or one scenario: formula, substituted values, every step,
    inputs and their sources. The calculation is recomputed here from the request. With `persist`, a sealed evidence record
    is stored as well."""
    model = resolve_model(db, team, payload.model)
    result = _evaluate(payload, model)
    spec = scenarios._model(model)
    output = payload.output or result["primary_output"]
    if payload.scenario == "baseline":
        inputs, adjustments = result["baseline"]["inputs"], {}
    elif payload.scenario in result["scenarios"]:
        inputs, adjustments = result["scenarios"][payload.scenario]["inputs"], result["scenarios"][payload.scenario]["adjustments"]
    else:
        raise HTTPException(400, f"There is no scenario '{payload.scenario}'. Available: baseline, {', '.join(result['scenarios'])}")
    try:
        tr = scenario_evidence.trace(model, result["baseline"]["inputs"], inputs, result["assumptions"], output, scenario=payload.scenario,
                                     adjustments=adjustments, assumption_sources=result["assumption_sources"])
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e
    out = {"trace": tr, "verification": result["verification"], "explanation": result["explanation"]}
    if payload.persist:
        out["evidence"] = _persist(db, team, user, "scenario", model, _evaluation_request(payload), payload.dataset_id, payload.dataset_version, payload.note)
    return out


def _evaluation_request(p: EvaluateRequest) -> dict:
    return {"baseline": p.baseline, "scenarios": p.scenarios, "assumptions": p.assumptions, "sensitivity_pct": p.sensitivity_pct,
            "spread_pct": p.spread_pct, "assumption_sources": p.assumption_sources}


def _persist(db: Session, team: Team, user: User, kind: str, model, request: dict, dataset_id: int | None, dataset_version: int | None,
             note: str = "", scenario_id: int | None = None) -> dict:
    prov = None
    if dataset_id is not None:
        _, _, _, prov = _versioned_frame(db, team, dataset_id, dataset_version)
        prov = {"dataset_id": prov["dataset_id"], "dataset_version_id": prov["dataset_version_id"], "content_sha256": prov["content_sha256"]}
    try:
        row = scenario_evidence.create(db, team_id=team.id, user_id=user.id, kind=kind, model_ref=scenarios.model_key(model), model=model,
                                       request=request, scenario_id=scenario_id, dataset=prov, note=note)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e
    db.commit()
    db.refresh(row)
    return scenario_evidence.out(row)


class DatasetChangeRequest(BaseModel):
    dataset_id: int
    column: str = Field(min_length=1, max_length=200)
    change_pct: float
    aggregation: str = Field(default="sum", pattern="^(sum|mean|median|min|max)$")
    group_by: str | None = Field(default=None, max_length=200)
    dataset_version: int | None = Field(default=None, ge=1)


@router.post("/dataset-change")
def dataset_change(payload: DatasetChangeRequest, db: Session = Depends(get_db),
                   team: Team = Depends(get_current_team)):
    """Run a generic, dataset-backed percentage scenario. It changes only the named numeric column and
    reports recomputed aggregates; it does not claim causality or train a predictive model."""
    _, version, df, source = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    try:
        result = scenario_service.dataset_change(df, payload.column, payload.change_pct, payload.aggregation, payload.group_by)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e
    result["dataset"] = source
    return result


class DatasetPredictionRequest(BaseModel):
    dataset_id: int
    target: str = Field(min_length=1, max_length=200)
    features: list[str] = Field(min_length=1, max_length=30)
    task: str | None = Field(default=None, pattern="^(classification|regression)$")
    test_size: float = 0.25
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    rows: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    dataset_version: int | None = Field(default=None, ge=1)


@router.post("/dataset-predict")
def dataset_predict(payload: DatasetPredictionRequest, db: Session = Depends(get_db),
                    team: Team = Depends(get_current_team)):
    """Train/evaluate the shared ML engine on an explicitly selected target and predictor set.

    Optional rows are hypothetical input records for prediction. The report includes held-out metrics and
    a naive baseline; a model that does not beat that baseline is not presented as reliable.
    """
    from app.analyst import ml
    _, version, df, source = _versioned_frame(db, team, payload.dataset_id, payload.dataset_version)
    try:
        trained = ml.train(df, payload.target, task=payload.task, features=payload.features,
                           test_size=payload.test_size, seed=payload.seed)
        result = ml.public(trained)
        if payload.rows:
            result["predictions"] = ml.predict(trained, payload.rows)
    except ml.Unsuitable as e:
        raise HTTPException(400, str(e)) from e
    result["dataset"] = source
    result["prediction_note"] = ("Predictions use the selected features only. Held-out metrics are compared with a naive baseline; "
                                 "feature importance is not causal evidence.")
    return result


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=scenario_nl.MAX_MESSAGE)
    model: str
    baseline: dict[str, float]
    assumptions: dict[str, float] = {}
    context: dict[str, Any] | None = None
    use_model: bool = False


@router.post("/ask")
def ask(payload: AskRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
        team: Team = Depends(get_current_team)):
    """A what-if question in plain words. The sentence is read into a structured request, validated, and run through the same
    engines, checks and explanation as the form. Anything unclear comes back as a question. A language model is used only
    if `use_model` is set, only to translate a sentence the rules could not read, and never supplies a number."""
    model = resolve_model(db, team, payload.model)
    if payload.use_model:
        rate_limit.enforce(f"scenario-ask:{team.id}:{user.id}", 15, 60)
    try:
        return scenario_service.ask(model, payload.baseline, payload.assumptions, payload.message, payload.context,
                                    use_model=payload.use_model)
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/simulate")
def simulate(payload: SimulateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
             team: Team = Depends(get_current_team)):
    """Monte Carlo over one scenario: percentiles, probabilities, histogram, and an independent verification."""
    return _simulate(resolve_model(db, team, payload.model), payload.baseline, payload.assumptions, payload)


@router.post("/goal-seek")
def goal_seek(payload: GoalSeekRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user),
              team: Team = Depends(get_current_team)):
    """The value of one input that reaches a target output, found on the deterministic engine and verified."""
    model = resolve_model(db, team, payload.model)
    try:
        return scenario_service.goal_seek(model, payload.baseline, payload.target_output, payload.target_value, payload.solve_for,
                                          adjustments=payload.adjustments, assumptions=payload.assumptions, lower=payload.lower,
                                          upper=payload.upper, constraints=[c.model_dump() for c in payload.constraints])
    except scenarios.ScenarioError as e:
        raise HTTPException(400, str(e)) from e


def _same(a, b) -> bool:
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def _lineage(db: Session, team: Team, payload: ScenarioSave, model, dataset, df, version, source: dict,
             prior: tuple[dict, dict] | None) -> dict:
    """Which approved metric definitions gave the baseline inputs of a custom model, worked out on the server.

    A value that is unchanged from the scenario it comes from keeps the definition recorded there, so copying or editing a
    scenario never makes an old baseline look new. Otherwise an input counts as taken from a metric when the value matches what
    that metric gives on this data now, or when the caller says which version it was taken with."""
    if not isinstance(model, dict):
        return {}
    bound = {name: r["source"] for name, r in model["custom"]["definition"]["inputs"].items()
             if (r.get("source") or {}).get("type") in ("metric", "term")}
    if not bound:
        return {}
    old_lineage, old_baseline = prior or ({}, {})
    stated = source.pop("taken_with", None) or {}
    try:
        period = scenario_time.parse_period(source.get("period"))
        filters = [*scenario_time.period_filters(source.get("date_column"), period),
                   *[f for f in (source.get("filters") or []) if isinstance(f, dict)]]
        now = scenario_model_store.derive_baseline(db, team.id, model, dataset.id, dataset.profile_json or {}, df, filters)
    except (scenarios.ScenarioError, me.FormulaError, scenario_models.AmbiguousMetric, KeyError, TypeError, ValueError):
        now = {"inputs": {}, "sources": {}}          # a definition that cannot be computed now cannot be claimed as the source
    out = {}
    for name in bound:
        value = payload.baseline.get(name)
        if name in old_lineage and _same(value, old_baseline.get(name)):
            out[name] = old_lineage[name]
            continue
        given = stated.get(name) if isinstance(stated, dict) else None
        if isinstance(given, dict) and isinstance(given.get("metric_id"), int) and isinstance(given.get("metric_version"), int):
            metric = db.get(SemanticMetric, given["metric_id"])
            if metric is not None and metric.team_id == team.id:
                out[name] = {"metric_id": metric.id, "metric": metric.name, "metric_version": given["metric_version"]}
                continue
        found = (now["sources"] or {}).get(name) or {}
        if found.get("source") == "semantic_metric" and _same(value, now["inputs"].get(name)):
            out[name] = {k: found[k] for k in ("metric_id", "metric", "metric_version", "formula")}
    return out


def _prior(db: Session, team: Team, row: Scenario) -> tuple[dict, dict, dict]:
    """What a copy or an edit inherits about where a saved baseline came from: (lineage, baseline, unrecorded inputs)."""
    return (((row.adjustments_json or {}).get("baseline_source") or {}).get("lineage") or {}, row.baseline_json or {},
            scenario_library.unrecorded_inputs(db, team.id, row))


def _write(db: Session, team: Team, user: User, payload: ScenarioSave, row: Scenario | None, note: str,
           prior: tuple[dict, dict, dict] | None = None) -> Scenario:
    """Recompute a scenario on the server and store it, as a new row or as the next revision of `row`. Each write seals fresh evidence;
    the sealed records of earlier revisions stay exactly as they were."""
    model = resolve_model(db, team, payload.model)
    results = _evaluate(payload, model)
    sim_config = None
    if payload.simulation is not None:
        # Run it now and keep the seed the server used: the saved scenario can then be reproduced exactly.
        sim = _simulate(model, payload.baseline, results["assumptions"], payload.simulation)
        results["simulation"] = sim
        sim_config = {**payload.simulation.model_dump(), "seed": sim["config"]["seed"]}
    version_id = None
    source = None
    if payload.dataset_id is not None:
        dataset, version, df, prov = _versioned_frame(db, team, payload.dataset_id,
                                                      (payload.baseline_source or {}).get("dataset_version"))
        version_id = version.id if version else None
        source = {**(payload.baseline_source or {}), "provenance": prov}
        for key in ("lineage", "lineage_recorded", "unrecorded"):
            source.pop(key, None)                    # never taken from the caller
        if prior is None and row is not None:
            prior = _prior(db, team, row)
        lineage = _lineage(db, team, payload, model, dataset, df, version, source, prior[:2] if prior else None)
        if lineage:
            source["lineage"] = lineage
        bound = scenario_library.metric_bindings(db, team.id, scenarios.model_key(model))
        if bound:
            source["lineage_recorded"] = True
        if prior:
            # a number carried over from a scenario that never recorded its metric version stays unrecorded
            _, old_baseline, old_unrecorded = prior
            carried = {name: saved for name, saved in old_unrecorded.items()
                       if name in bound and name not in lineage and _same(payload.baseline.get(name), old_baseline.get(name))}
            if carried:
                source["unrecorded"] = carried
    if payload.baseline_source is not None and len(json.dumps(payload.baseline_source, default=str)) > 20_000:
        raise HTTPException(413, "The baseline source is too large")
    revision = ((row.adjustments_json or {}).get("revision", 1) + 1) if row is not None else 1
    adjustments = {"scenarios": payload.scenarios, "assumptions": results["assumptions"],
                   "sensitivity_pct": payload.sensitivity_pct, "spread_pct": payload.spread_pct,
                   "assumption_sources": results["assumption_sources"], "revision": revision,
                   **({"baseline_source": source} if source else {}),
                   **({"simulation": sim_config} if sim_config else {})}
    if row is None:
        row = Scenario(team_id=team.id, created_by=user.id)
        db.add(row)
    row.dataset_id, row.dataset_version_id, row.name = payload.dataset_id, version_id, payload.name.strip()
    row.model, row.baseline_json = scenarios.model_key(model), results["baseline"]["inputs"]
    row.adjustments_json, row.results_json = adjustments, results
    db.flush()
    prov = None
    if payload.dataset_id is not None:
        prov = {"dataset_id": source["provenance"]["dataset_id"], "dataset_version_id": source["provenance"]["dataset_version_id"],
                "content_sha256": source["provenance"]["content_sha256"]}
    scenario_evidence.create(db, team_id=team.id, user_id=user.id, kind="scenario", model_ref=scenarios.model_key(model), model=model,
                             request=_evaluation_request(payload), scenario_id=row.id, dataset=prov, note=note)
    if payload.simulation is not None:
        scenario_evidence.create(db, team_id=team.id, user_id=user.id, kind="simulation", model_ref=scenarios.model_key(model), model=model,
                                 request={"baseline": payload.baseline, "assumptions": results["assumptions"], **{
                                     **payload.simulation.model_dump(), "seed": sim_config["seed"]}},
                                 scenario_id=row.id, dataset=prov, note=note)
    return row


@router.post("", status_code=201)
def save_scenario(
    payload: ScenarioSave,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    row = _write(db, team, user, payload, None, "saved with the scenario")
    db.commit()
    db.refresh(row)
    return _out(row, fresh=scenario_library.freshness(db, team.id, row))


@router.get("")
def list_scenarios(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    # universal (multi-domain) scenarios share the table but have their own list (app/routers/whatif.py)
    q = db.query(Scenario).filter(Scenario.team_id == team.id, ~Scenario.model.like("universal:%"))
    total = q.count()
    rows = q.order_by(Scenario.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "limit": limit, "offset": offset, "scenarios": [_out(s, full=False, fresh=scenario_library.freshness(db, team.id, s)) for s in rows]}


def _owned(db: Session, team: Team, scenario_id: int) -> Scenario:
    s = db.get(Scenario, scenario_id)
    if s is None or s.team_id != team.id or (s.model or "").startswith("universal:"):   # universal ones: /api/whatif
        raise HTTPException(404, "Scenario not found")
    return s


@router.get("/compare")
def compare_scenarios(
    ids: str = Query(..., description="Comma-separated saved scenario ids (2 to 6)", max_length=100),
    format: str = Query(default="json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    try:
        wanted = [int(x) for x in ids.split(",") if x.strip()]
    except ValueError as e:
        raise HTTPException(400, "ids must be integers") from e
    if not 2 <= len(wanted) <= 6:
        raise HTTPException(400, "Compare between 2 and 6 scenarios")
    rows = [_owned(db, team, i) for i in wanted]
    if len({r.model for r in rows}) > 1:
        raise HTTPException(400, "Only scenarios of the same model can be compared")
    table, items = [], []
    for r in rows:
        res = r.results_json or {}
        fresh = scenario_library.freshness(db, team.id, r)
        version = db.get(DatasetVersion, r.dataset_version_id) if r.dataset_version_id else None
        table.append({"id": r.id, "name": r.name, "baseline_inputs": (res.get("baseline") or {}).get("inputs"),
                      "baseline_outputs": (res.get("baseline") or {}).get("outputs"),
                      "scenarios": {k: v.get("outputs") for k, v in (res.get("scenarios") or {}).items()},
                      "assumptions": res.get("assumptions"), "freshness": fresh})
        items.append({"id": r.id, "name": r.name, "results": res, "freshness": fresh, "dataset_id": r.dataset_id,
                      "dataset_version": version.version_number if version else None})
    analysis = scenario_library.compare(items)
    if format == "csv":
        return Response(scenario_library.comparison_csv(analysis), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="scenario-comparison.csv"'})
    return {"kind": "scenario", "disclaimer": scenarios.DISCLAIMER, "model": rows[0].model, "items": table, "analysis": analysis}


@router.get("/{scenario_id}")
def get_scenario(
    scenario_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    row = _owned(db, team, scenario_id)
    return _out(row, fresh=scenario_library.freshness(db, team.id, row))


class ScenarioRename(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@router.patch("/{scenario_id}")
def rename_scenario(scenario_id: int, payload: ScenarioRename, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                    team: Team = Depends(get_current_team)):
    """Rename only. Nothing that was calculated is touched."""
    row = _owned(db, team, scenario_id)
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "A scenario needs a name")
    row.name = name
    db.commit()
    return _out(row, fresh=scenario_library.freshness(db, team.id, row))


@router.put("/{scenario_id}")
def edit_scenario(scenario_id: int, payload: ScenarioSave, db: Session = Depends(get_db), user: User = Depends(get_current_user),
                  team: Team = Depends(get_current_team)):
    """Replace a saved scenario's settings. It is recalculated on the server, its revision number goes up, and new evidence is sealed.
    Evidence sealed for earlier revisions is kept as it was, so the history of what was saved stays checkable."""
    row = _owned(db, team, scenario_id)
    if not payload.keep_outdated_baseline:
        stale = scenario_library.freshness(db, team.id, row)
        marked = stale.get("baseline_outdated") or stale.get("baseline_unverified")
        if marked and _carries_old_baseline(db, team, payload, row):
            problem, kind = ("is out of date", "out-of-date") if stale.get("baseline_outdated") else ("cannot be verified", "unverified")
            raise HTTPException(409, f"The baseline of this scenario {problem}. " + " ".join(stale["reasons"])
                                + " Take the baseline again from the current data, or confirm that the old one is to be kept (in the "
                                f"app, tick 'Keep the {kind} baseline when updating'; through the API, set keep_outdated_baseline).")
    _write(db, team, user, payload, row, f"revision {(row.adjustments_json or {}).get('revision', 1) + 1}")
    db.commit()
    db.refresh(row)
    return _out(row, fresh=scenario_library.freshness(db, team.id, row))


def _carries_old_baseline(db: Session, team: Team, payload: ScenarioSave, row: Scenario) -> bool:
    """Whether an update would save the same starting numbers, from the same data version, as the scenario holds now. A baseline
    re-taken from newer data or newer definitions has different numbers or a different version."""
    old = row.baseline_json or {}
    same_numbers = set(payload.baseline) >= set(old) and all(_same(payload.baseline.get(k), v) for k, v in old.items())
    if payload.dataset_id != row.dataset_id:
        return same_numbers
    pinned = db.get(DatasetVersion, row.dataset_version_id) if row.dataset_version_id else None
    wanted = (payload.baseline_source or {}).get("dataset_version")
    if wanted is None:
        dataset = team_dataset(db, team, payload.dataset_id) if payload.dataset_id is not None else None
        latest = latest_version(db, dataset) if dataset else None
        wanted = latest.version_number if latest else None
    newer_data = pinned is not None and wanted is not None and wanted != pinned.version_number
    return same_numbers and not newer_data


class DuplicateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)


def _copy_name(db: Session, team: Team, base: str) -> str:
    taken = {n for (n,) in db.query(Scenario.name).filter(Scenario.team_id == team.id).all()}
    stem = f"Copy of {base}"[:112]
    if stem not in taken:
        return stem
    i = 2
    while f"{stem} ({i})" in taken:
        i += 1
    return f"{stem} ({i})"


@router.post("/{scenario_id}/duplicate", status_code=201)
def duplicate_scenario(scenario_id: int, payload: DuplicateRequest | None = None, db: Session = Depends(get_db),
                       user: User = Depends(get_current_user), team: Team = Depends(get_current_team)):
    """A new saved scenario from the stored settings. It stays pinned to the data version the original used; it is never re-based onto
    newer data. It is recalculated and sealed like any save."""
    src = _owned(db, team, scenario_id)
    adj = src.adjustments_json or {}
    source = dict(adj.get("baseline_source") or {})
    if src.dataset_id is not None:
        version = db.get(DatasetVersion, src.dataset_version_id) if src.dataset_version_id else None
        if version is None:
            raise HTTPException(410, "The dataset version this scenario was built from is no longer available, so it cannot be copied")
        source["dataset_version"] = version.version_number
        source.pop("provenance", None)
    name = (payload.name.strip() if payload and payload.name else "") or _copy_name(db, team, src.name)
    body = ScenarioSave(model=src.model, name=name, baseline=src.baseline_json or {}, scenarios=adj.get("scenarios") or {},
                        assumptions=adj.get("assumptions") or {}, assumption_sources=adj.get("assumption_sources") or {},
                        sensitivity_pct=adj.get("sensitivity_pct", 10.0), spread_pct=adj.get("spread_pct"), dataset_id=src.dataset_id,
                        simulation=SimulationOptions(**adj["simulation"]) if adj.get("simulation") else None,
                        baseline_source=source or None)
    row = _write(db, team, user, body, None, f"copied from scenario {src.id}",
                 prior=_prior(db, team, src))
    db.commit()
    db.refresh(row)
    return _out(row, fresh=scenario_library.freshness(db, team.id, row))


class RebaseRequest(BaseModel):
    dataset_version: int | None = Field(default=None, ge=1)   # default: the newest version
    name: str | None = Field(default=None, max_length=120)


def _differs_on_same_data(db: Session, team: Team, ask, model, src: Scenario, pinned: DatasetVersion,
                          derived: dict | None) -> dict | None:
    """The inputs that today's calculation gives differently from the saved ones on the very data the scenario was saved
    with: {input: {saved, recalculated}}. Empty when they agree; None when that data can no longer be worked from."""
    if derived is None:
        try:
            dataset, version, df, _ = _versioned_frame(db, team, src.dataset_id, pinned.version_number)
            derived = _baseline_for(db, team, ask, model, dataset, df, version)
        except HTTPException:
            return None
    return {k: {"saved": saved, "recalculated": float(now)} for k, saved in (src.baseline_json or {}).items()
            if (now := (derived["inputs"] or {}).get(k)) is not None and not _same(now, saved)}


def _definition_note(differs: dict | None, version: int) -> str | None:
    """What to say when a recalculation changes more than the data. The saved scenario holds numbers, not the formulas that
    produced them, so an earlier calculation cannot be reapplied to newer data."""
    if differs is None:
        return (f"Data version {version}, which the original was saved with, could not be worked from, so it cannot be said "
                "how much of any change comes from new data and how much from how the inputs are calculated.")
    if not differs:
        return None
    listed = "; ".join(f"{k}: saved {v['saved']:,.4g}, calculated today {v['recalculated']:,.4g}" for k, v in differs.items())
    return (f"On the same data (version {version}), today's calculation does not give the saved inputs ({listed}). Part of the "
            "change therefore comes from how these figures are obtained, not from new data: they were typed in, or worked out by "
            "an earlier definition (for example a price before discounts). A saved scenario keeps its numbers but not the "
            "formulas behind them, so the earlier definition cannot be reapplied to the newer data.")


@router.post("/{scenario_id}/rebase", status_code=201)
def rebase_scenario(scenario_id: int, payload: RebaseRequest | None = None, db: Session = Depends(get_db),
                    user: User = Depends(get_current_user), team: Team = Depends(get_current_team)):
    """Recalculate a saved scenario against another version of its dataset, as a NEW scenario. The original is not touched.

    The baseline is derived again from the chosen version with the mapping, date column and period the original recorded. An input the
    data cannot supply (one you typed) keeps the value you saved and is listed in `kept_from_saved`, never silently dropped or guessed. The
    same changes and assumptions are applied, and the response compares the two results."""
    src = _owned(db, team, scenario_id)
    adj = src.adjustments_json or {}
    if src.dataset_id is None:
        raise HTTPException(400, "This scenario was built from typed inputs, so there is no data to recalculate against")
    pinned = db.get(DatasetVersion, src.dataset_version_id) if src.dataset_version_id else None
    if pinned is None:
        raise HTTPException(410, "The dataset version this scenario was built from is no longer available")
    wanted = payload.dataset_version if payload else None
    dataset, version, df, prov = _versioned_frame(db, team, src.dataset_id, wanted)
    redefined = scenario_library.definition_changes(db, team.id, src) \
        or scenario_library.unverified_definitions(db, team.id, src)
    if version is None or (version.id == pinned.id and not redefined):
        raise HTTPException(400, f"This scenario already uses version {pinned.version_number}; choose another version")
    old_source = dict(adj.get("baseline_source") or {})
    old_source.pop("provenance", None)
    for key in ("lineage", "lineage_recorded", "unrecorded"):
        old_source.pop(key, None)                    # the baseline is derived afresh
    model = resolve_model(db, team, src.model)
    ask = SimpleNamespace(mapping=old_source.get("mapping") or {}, filters=[f for f in (old_source.get("filters") or []) if isinstance(f, dict)],
                          overrides={}, date_column=old_source.get("date_column"), period=old_source.get("period"))
    derived = _baseline_for(db, team, ask, model, dataset, df, version)
    differs = _differs_on_same_data(db, team, ask, model, src, pinned, derived if version.id == pinned.id else None)
    new_inputs, kept = {}, []
    for k, old in (src.baseline_json or {}).items():
        v = (derived["inputs"] or {}).get(k)
        if v is None:
            new_inputs[k] = old
            kept.append(k)
        else:
            new_inputs[k] = float(v)
    if len(kept) == len(new_inputs):
        raise HTTPException(400, "None of this scenario's inputs can be taken from the data (it records no mapping from columns to inputs), so "
                                 "there is nothing to recalculate. Take a new baseline from the data in the builder and save it as a new scenario.")
    name = (payload.name.strip() if payload and payload.name else "") or f"{src.name} (data v{version.version_number})"[:120]
    body = ScenarioSave(model=src.model, name=name, baseline=new_inputs, scenarios=adj.get("scenarios") or {}, assumptions=adj.get("assumptions") or {},
                        assumption_sources=adj.get("assumption_sources") or {}, sensitivity_pct=adj.get("sensitivity_pct", 10.0),
                        spread_pct=adj.get("spread_pct"), dataset_id=src.dataset_id,
                        simulation=SimulationOptions(**adj["simulation"]) if adj.get("simulation") else None,
                        baseline_source={**old_source, "dataset_version": version.version_number})
    row = _write(db, team, user, body, None, f"recalculated from scenario {src.id} on data version {version.version_number}")
    db.commit()
    db.refresh(row)
    items = []
    for r in (src, row):
        v = db.get(DatasetVersion, r.dataset_version_id) if r.dataset_version_id else None
        items.append({"id": r.id, "name": r.name, "results": r.results_json or {}, "freshness": scenario_library.freshness(db, team.id, r),
                      "dataset_id": r.dataset_id, "dataset_version": v.version_number if v else None})
    return {"scenario": _out(row, fresh=scenario_library.freshness(db, team.id, row)), "original_id": src.id, "kept_from_saved": kept,
            "inputs": {k: {"was": (src.baseline_json or {}).get(k), "now": new_inputs[k]} for k in new_inputs},
            "from_version": pinned.version_number, "to_version": version.version_number, "analysis": scenario_library.compare(items),
            "same_data_differences": differs, "definition_note": _definition_note(differs, pinned.version_number),
            "note": "The original scenario is unchanged. Inputs the data could not supply keep the values you saved."}


@router.get("/{scenario_id}/export")
def export_scenario(scenario_id: int, format: str = Query(default="json", pattern="^(json|csv|md)$"), db: Session = Depends(get_db),
                    user: User = Depends(get_current_user), team: Team = Depends(get_current_team)):
    """A file of the saved scenario as it was saved (never recalculated), with its disclaimer, data status, evidence records and a
    fingerprint of its own content. Sharing is this file; there are no public links."""
    row = _owned(db, team, scenario_id)
    doc = scenario_library.export_document(db, team.id, row, scenario_library.freshness(db, team.id, row))
    body, media, ext = scenario_library.render(doc, format)
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="scenario-{row.id}.{ext}"',
                                                     "X-Content-SHA256": doc["content_sha256"]})


@router.delete("/{scenario_id}", status_code=204)
def delete_scenario(
    scenario_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    row = _owned(db, team, scenario_id)
    # Evidence records are append-only and outlive the scenario they were sealed for: they are detached from it, never deleted. (The link is a
    # foreign key; Postgres refuses to delete a scenario that records still point at, SQLite does not check, so this is done explicitly.)
    db.query(ScenarioEvidence).filter(ScenarioEvidence.team_id == team.id, ScenarioEvidence.scenario_id == row.id).update(
        {ScenarioEvidence.scenario_id: None}, synchronize_session=False)
    db.delete(row)
    db.commit()
