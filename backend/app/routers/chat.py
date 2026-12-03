"""POST /api/questions/{id}/chat -- see app/chat.py."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import chat, dashboard_requests, verification
from app.database import get_db
from app.models import Dashboard, Question, Team, User
from app.rate_limit import enforce as rate_limit
from app.security import get_current_team, get_current_user

router = APIRouter(prefix="/api/questions/{question_id}", tags=["chat"])


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=chat.MAX_MESSAGE_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=40)


@router.post("/chat")
def chat_with_dashboard(
    question_id: int,
    body: ChatRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    team: Team = Depends(get_current_team),
):
    rate_limit(f"chat:{user.id}", max_attempts=20, window_seconds=60)
    question = db.get(Question, question_id)
    if not question or question.team_id != team.id:
        raise HTTPException(404, "Question not found")
    dash = (
        db.query(Dashboard).filter(Dashboard.question_id == question_id)
        .order_by(Dashboard.created_at.desc()).first()
    )
    if dash is None:
        raise HTTPException(404, "Dashboard not ready yet")
    message = body.message.strip()
    if not message:
        raise HTTPException(422, "Message is empty")
    if dashboard_requests.edit_command(message):
        return _edit_dashboard(db, question, dash, message)
    try:
        return chat.answer_question(db, question, dash, message, [t.model_dump() for t in body.history])
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - provider/quota failures are the common case
        raise HTTPException(502, "The assistant is unavailable right now: the local analyst model is not running "
                                 "(start it with training/scripts/start_demo.sh) and the cloud providers did not answer "
                                 f"({type(e).__name__}).")


def _edit_dashboard(db: Session, question: Question, dash: Dashboard, message: str) -> dict:
    """"Add a rating distribution chart", "remove the company age chart", "change the employee size chart to a line
    chart": the dashboard's charts change in place; its KPI cards, summary and other charts stay as they are. Every
    chart added or redrawn is computed from the data and checked like the ones published with the dashboard."""
    from app.agents.dashboard import dataset_evidence_for  # noqa: PLC0415
    from app.storage.audit import record_audit_entry  # noqa: PLC0415
    _, frame = dashboard_requests.frame_for(question.id)
    reply = {"sources": [], "needs_new_analysis": False, "verified": None, "dashboard_changed": False}
    if frame is None:
        return {**reply, "answer": "The dataset file could not be read, so the charts were not changed."}
    dataset_ev = dataset_evidence_for(question.id)
    out = dashboard_requests.edit(message, {"charts": dash.charts_json or [], "chart_requests": dash.chart_requests_json or []},
                                  frame, dataset_ev)
    if not out["changed"]:
        return {**reply, "answer": out["answer"]}
    dash.charts_json = out["charts"]
    dash.chart_requests_json = out["chart_requests"]
    if out["records"]:
        dash.verdict_state = verification.combine_verdict(dash.verdict_state or "VERIFIED", out["records"])
        dash.verified = dash.verdict_state != "UNVERIFIED"
        verification.persist(db, out["records"], team_id=dash.team_id, question_id=question.id,
                             dashboard_id=dash.id, dataset=dataset_ev)
        for rec in out["records"]:
            record_audit_entry(db, question.id, element_label=rec["claim_text"], element_type="chart",
                               element_id=rec["element_id"],
                               reasoning=f"Changed by a follow-up ('{message[:160]}'); drawn by Silt from the dataset "
                                         f"rows and recomputed independently ({rec['status']}).",
                               execution_log_id=None, critic_review_id=None, team_id=dash.team_id)
    db.commit()
    return {**reply, "answer": out["answer"], "dashboard_changed": True,
            "sources": [c["title"] for c in out["charts"]][:8]}
