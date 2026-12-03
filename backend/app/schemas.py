"""Pydantic response/request models for the FastAPI layer."""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

from pydantic import BaseModel, Field, field_validator


class SignupRequest(BaseModel):
    email: str
    password: str
    display_name: str


class LoginRequest(BaseModel):
    email: str
    password: str


class UserOut(BaseModel):
    id: int
    email: str
    display_name: str

    class Config:
        from_attributes = True


class GoogleExchange(BaseModel):
    email: str
    name: str = ""
    email_verified: bool = False


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class CommunityCreate(BaseModel):
    name: str


class TeamCreate(BaseModel):
    name: str
    group_id: int | None = None


class InviteRequest(BaseModel):
    email: str


class TeamOut(BaseModel):
    id: int
    community_id: int
    name: str
    role: str  # the caller's own role on this team
    group_id: int | None = None
    group_name: str | None = None

    class Config:
        from_attributes = True


class CommunityOut(BaseModel):
    id: int
    name: str
    role: str | None = None  # the caller's organization role
    teams: list[TeamOut] = []

    class Config:
        from_attributes = True


class MemberOut(BaseModel):
    id: int
    user_id: int | None
    email: str
    display_name: str | None
    role: str
    status: str


class InviteResponse(BaseModel):
    member: MemberOut
    email_sent: bool
    resent: bool = False


class BulkInviteRequest(BaseModel):
    emails: list[str]


class BulkInviteResult(BaseModel):
    email: str
    ok: bool
    message: str
    email_sent: bool = False


class BulkInviteResponse(BaseModel):
    results: list[BulkInviteResult]


class InspectResponse(BaseModel):
    code: str | None = None
    formula_explanation: str
    data_slice: dict[str, Any]
    # Fourth section: set only when this element's audit_trail row points at a
    # rejected Critic review.
    flagged: bool = False
    critic_reasoning: str | None = None
    critic_issues: list[str] = []
    # 1-based line in the uploaded CSV (header = line 1) for each data_slice
    # row; None where the row isn't a verbatim CSV row (e.g. an aggregate).
    csv_lines: list[int | None] = []
    csv_filename: str | None = None
    # The deterministic evidence record for this element, when one exists.
    evidence: dict[str, Any] | None = None


class ChartViewIn(BaseModel):
    chart_type: str | None = Field(None, max_length=40, pattern=r"^[a-z0-9_]+$")
    style: dict[str, Any] = {}

    @field_validator("style")
    @classmethod
    def _style_is_small(cls, v: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(v, default=str)) > 4000:
            raise ValueError("style is too large")
        return v


class DatasetProfile(BaseModel):
    id: int
    filename: str
    row_count: int
    col_count: int
    profile: dict[str, Any]
    uploaded_at: dt.datetime
    version: int = 1
    version_count: int = 1
    file_available: bool = True   # False when the file is gone and no saved copy exists
    already_existed: bool = False  # True when an upload matched a dataset the team already had

    class Config:
        from_attributes = True


class QuestionCreate(BaseModel):
    dataset_id: int
    question: str
    # Optional; the Idempotency-Key header takes precedence when both are sent.
    idempotency_key: str | None = Field(default=None, max_length=200)


class QuestionCreated(BaseModel):
    question_id: int
    status: str
    job_id: int | None = None
    job_state: str | None = None
    # False when an idempotency key matched an earlier submission.
    created: bool = True


class StatusResponse(BaseModel):
    question_id: int
    question_text: str = ""
    status: str
    current_stage: str
    stage_detail: str
    steps: list[dict[str, Any]] = []
    retry_count: int = 0
    error: str | None = None
    route: str | None = None
    clarification: dict[str, Any] | None = None
    job: dict[str, Any] | None = None
    # Set only when a model-driven investigation fell back to the deterministic investigator.
    fallback: dict[str, Any] | None = None
    # Set only when the results were published without an AI model (usage limit, outage).
    ai_notice: str | None = None


class CriticRejection(BaseModel):
    summary: str
    issues: list[str] = []
    created_at: dt.datetime | None = None


class DashboardResponse(BaseModel):
    id: int
    question_id: int
    verified: bool
    verdict_state: str = "VERIFIED"
    flagged_count: int = 0
    rejections: list[CriticRejection] = []
    narrative_flagged: bool = False
    narrative_element_id: str | None = None
    dataset_version: int | None = None
    verification_summary: str
    kpis: list[dict[str, Any]]
    charts: list[dict[str, Any]]
    narrative: str
    view_overrides: dict[str, Any] = {}
    created_at: dt.datetime | None = None
    evidence_summary: dict[str, Any] = {}
    # the charts the question named and what became of each; completeness = {requested, generated, complete, missing}
    chart_requests: list[dict[str, Any]] = []
    completeness: dict[str, Any] = {}
    # the plan as a whole: {planned, computed, complete, steps: [...], missing: [{step_index, description, status, reason}]}.
    # Empty when the run kept no plan (a deterministic route). Separate from every figure's own evidence_status.
    analysis_completeness: dict[str, Any] = {}
    ai_narrative: str = "available"          # "unavailable" when no AI wrote the text (it restates computed figures)
    narrative_evidence_status: str | None = None
    route: str | None = None
    dataset_fingerprint: str | None = None


class AuditEntry(BaseModel):
    id: int
    element_label: str
    element_type: str
    reasoning: str
    code: str | None = None
    stdout: str | None = None
    # The sandbox contract asks for a JSON object but doesn't enforce one --
    # step code legitimately prints a list too (e.g. one record per group),
    # so this must accept whatever JSON-serializable shape actually comes back.
    result: dict[str, Any] | list[Any] | None = None
    critic_verdict: str | None = None
    critic_summary: str | None = None
    created_at: dt.datetime


class AuditTrailResponse(BaseModel):
    question_id: int
    question_text: str
    plan: list[dict[str, Any]]
    entries: list[AuditEntry]


class ScheduledCreate(BaseModel):
    dataset_id: int
    question: str
    interval: str = "daily"  # daily|weekly
    change_threshold_pct: float = 10.0
    min_effect_abs: float | None = None
    comparison: str | None = None  # previous|same_weekday|rolling_mean
    window_runs: int | None = None
    suppress_on_dq: bool | None = None
    notify_email: bool | None = None


class ScheduledUpdate(BaseModel):
    is_active: bool | None = None
    interval: str | None = None
    change_threshold_pct: float | None = None
    min_effect_abs: float | None = None
    comparison: str | None = None
    window_runs: int | None = None
    suppress_on_dq: bool | None = None
    notify_email: bool | None = None


class ScheduledOut(BaseModel):
    id: int
    dataset_id: int
    question_text: str
    interval: str
    change_threshold_pct: float
    is_active: bool
    created_at: dt.datetime | None = None
    last_run_at: dt.datetime | None = None
    next_run_at: dt.datetime | None = None
    last_dashboard_id: int | None = None
    last_question_id: int | None = None
    last_verdict_state: str | None = None
    last_trend: str | None = None
    last_change_summary: str = ""
    min_effect_abs: float | None = None
    comparison: str = "previous"
    window_runs: int | None = None
    suppress_on_dq: bool = True
    notify_email: bool = True
