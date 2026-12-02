"""Thin requests-based client for the FastAPI backend.

Auth/team context is read directly from st.session_state rather than passed
into every call site -- that keeps every existing page (Datasets, Analyses,
Dashboards, Audit Trail, ...) working unchanged: they already call
list_datasets()/list_questions()/etc with no params, and now those calls are
scoped to whichever team the sidebar switcher has active.
"""
from __future__ import annotations

from typing import Any

import requests as _requests
import streamlit as st

from config import BACKEND_BASE_URL

TIMEOUT = 30
SESSION_EXPIRED_NOTICE = "Your session has expired. Please sign in again."
# Everything that makes up a signed-in session (see auth.logout).
_SESSION_KEYS = ("auth_user", "auth_token", "active_community_id", "active_team_id")


class ApiError(Exception):
    pass


class BackendUnreachable(ApiError):
    """No response at all: the server is down, refused the connection or timed out."""


class SessionExpired(ApiError):
    """The API rejected the session token (expired, signed with an old key, or
    the account no longer exists). Not a connectivity problem."""


class _Http:
    """`requests`, with transport failures raised as BackendUnreachable so that
    pages can tell "the server did not answer" from "the server said no"."""

    def __getattr__(self, name: str):
        fn = getattr(_requests, name)
        if name not in ("get", "post", "put", "patch", "delete", "request"):
            return fn

        def call(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except _requests.exceptions.RequestException as e:
                raise BackendUnreachable(f"no response from {BACKEND_BASE_URL} ({type(e).__name__})") from e

        return call


requests = _Http()


def _sent_token(resp) -> bool:
    request = getattr(resp, "request", None)
    if request is not None and getattr(request, "headers", None) is not None:
        return bool(request.headers.get("Authorization"))
    return bool(st.session_state.get("auth_token"))


def _expire_session() -> None:
    """Sign the visitor out and send them to the login form with an explanation.

    Only ever reached for a request that carried a token, and it removes that
    token, so the rerun lands on the login gate and cannot come back here."""
    for key in _SESSION_KEYS:
        st.session_state.pop(key, None)
    st.session_state["auth_notice"] = SESSION_EXPIRED_NOTICE
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is not None:
        st.rerun()


def client_ip() -> str | None:
    """The visitor's address, for the API's per-visitor rate limits. Behind the reverse proxy the browser's address is
    the last X-Forwarded-For entry -- the one the proxy itself added (Caddy replaces any the visitor sent); without
    a proxy it is the connection's own address. None outside a browser session."""
    import ipaddress
    try:
        fwd = st.context.headers.get("X-Forwarded-For")
        candidates = [str(fwd).split(",")[-1].strip()] if isinstance(fwd, str) and fwd.strip() else []
        if isinstance(st.context.ip_address, str):
            candidates.append(st.context.ip_address)
    except Exception:  # noqa: BLE001 - no browser session (tests, scripts)
        return None
    for ip in candidates:
        try:
            return str(ipaddress.ip_address(ip))
        except ValueError:
            continue
    return None


def _ip_header() -> dict:
    ip = client_ip()
    return {"X-Silt-Client-IP": ip} if ip else {}


def _headers(with_team: bool = True) -> dict:
    headers = _ip_header()
    token = st.session_state.get("auth_token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if with_team:
        team_id = st.session_state.get("active_team_id")
        if team_id:
            headers["X-Team-Id"] = str(team_id)
    return headers


def _handle(resp: _requests.Response) -> Any:
    if resp.status_code == 401 and _sent_token(resp):
        _expire_session()
        raise SessionExpired(SESSION_EXPIRED_NOTICE)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise ApiError(f"{resp.status_code}: {detail}")
    return resp.json()


def health() -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/health", timeout=TIMEOUT))


# --------------------------------------------------------------------- auth --

def signup(email: str, password: str, display_name: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/auth/signup",
        json={"email": email, "password": password, "display_name": display_name},
        headers=_ip_header(), timeout=TIMEOUT,
    )
    return _handle(resp)


def login(email: str, password: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/auth/login",
        json={"email": email, "password": password},
        headers=_ip_header(), timeout=TIMEOUT,
    )
    return _handle(resp)


def google_exchange(email: str, name: str, email_verified: bool, secret: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/auth/google-exchange",
        json={"email": email, "name": name, "email_verified": email_verified},
        headers={"X-Internal-Secret": secret, **_ip_header()}, timeout=TIMEOUT,
    )
    return _handle(resp)


def me() -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/auth/me", headers=_headers(with_team=False), timeout=TIMEOUT))


# ---------------------------------------------------------- communities/teams --

def my_workspaces() -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/me/workspaces", headers=_headers(with_team=False), timeout=TIMEOUT))


def my_invites() -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/me/invites", headers=_headers(with_team=False), timeout=TIMEOUT))


def accept_invite(team_id: int) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/teams/{team_id}/accept-invite",
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def list_communities() -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/communities", headers=_headers(with_team=False), timeout=TIMEOUT))


def create_community(name: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/communities", json={"name": name},
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def list_teams(community_id: int) -> list[dict]:
    resp = requests.get(
        f"{BACKEND_BASE_URL}/api/communities/{community_id}/teams",
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def create_team(community_id: int, name: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/communities/{community_id}/teams", json={"name": name},
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def invite_member(team_id: int, email: str) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/teams/{team_id}/invite", json={"email": email},
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def invite_members_bulk(team_id: int, emails: list[str]) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/teams/{team_id}/invite/bulk", json={"emails": emails},
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def revoke_invite(team_id: int, member_id: int) -> dict:
    resp = requests.delete(
        f"{BACKEND_BASE_URL}/api/teams/{team_id}/members/{member_id}",
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


def list_members(team_id: int) -> list[dict]:
    resp = requests.get(
        f"{BACKEND_BASE_URL}/api/teams/{team_id}/members",
        headers=_headers(with_team=False), timeout=TIMEOUT,
    )
    return _handle(resp)


# ------------------------------------------------- organization / invitations --

def _org_get(path: str, params: dict | None = None, with_team: bool = False) -> Any:
    return _handle(requests.get(f"{BACKEND_BASE_URL}{path}", params=params,
                                headers=_headers(with_team=with_team), timeout=TIMEOUT))


def _send(method: str, path: str, body: dict | None = None, with_team: bool = False) -> Any:
    return _handle(getattr(requests, method.lower())(f"{BACKEND_BASE_URL}{path}", json=body,
                                    headers=_headers(with_team=with_team), timeout=TIMEOUT))


def list_groups(community_id: int) -> list[dict]:
    return _org_get(f"/api/communities/{community_id}/groups")


def create_group(community_id: int, name: str) -> dict:
    return _send("POST", f"/api/communities/{community_id}/groups", {"name": name})


def create_team_in_group(community_id: int, name: str, group_id: int | None) -> dict:
    return _send("POST", f"/api/communities/{community_id}/teams", {"name": name, "group_id": group_id})


def org_members(community_id: int) -> list[dict]:
    return _org_get(f"/api/communities/{community_id}/members")


def set_org_role(community_id: int, user_id: int, role: str) -> dict:
    return _send("PUT", f"/api/communities/{community_id}/members/{user_id}/role", {"role": role})


def remove_org_member(community_id: int, user_id: int) -> dict:
    return _send("DELETE", f"/api/communities/{community_id}/members/{user_id}")


def org_audit_events(community_id: int, limit: int = 50) -> list[dict]:
    return _org_get(f"/api/communities/{community_id}/audit-events", {"limit": limit})


def set_team_role(team_id: int, member_id: int, role: str) -> dict:
    return _send("PUT", f"/api/teams/{team_id}/members/{member_id}/role", {"role": role})


def remove_team_member(team_id: int, member_id: int) -> dict:
    return _send("DELETE", f"/api/teams/{team_id}/members/{member_id}/membership")


def create_invitation(team_id: int, email: str, team_role: str = "member", org_role: str = "member") -> dict:
    return _send("POST", f"/api/teams/{team_id}/invitations",
                 {"email": email, "team_role": team_role, "org_role": org_role})


def list_invitations(team_id: int) -> list[dict]:
    return _org_get(f"/api/teams/{team_id}/invitations")


def revoke_invitation(team_id: int, invitation_id: int) -> dict:
    return _send("DELETE", f"/api/teams/{team_id}/invitations/{invitation_id}")


def accept_invitation(token: str) -> dict:
    return _send("POST", "/api/invitations/accept", {"token": token})


# --------------------------------------------------------------- discussion --

def list_comments(target_type: str | None = None, target_id: int | None = None,
                  status: str | None = None) -> list[dict]:
    params = {k: v for k, v in {"target_type": target_type, "target_id": target_id, "status": status}.items()
              if v is not None}
    return _org_get("/api/discussion", params, with_team=True)


def post_comment(body: str, target_type: str | None = None, target_id: int | None = None,
                 kind: str = "comment") -> dict:
    return _send("POST", "/api/discussion",
                 {"body": body, "target_type": target_type, "target_id": target_id, "kind": kind}, with_team=True)


def update_comment(comment_id: int, body: str | None = None, status: str | None = None) -> dict:
    payload = {k: v for k, v in {"body": body, "status": status}.items() if v is not None}
    return _send("PATCH", f"/api/discussion/{comment_id}", payload, with_team=True)


def delete_comment(comment_id: int) -> dict:
    return _send("DELETE", f"/api/discussion/{comment_id}", with_team=True)


# ----------------------------------------------------------------- datasets --

def upload_dataset(filename: str, file_bytes: bytes, sheet: str | None = None) -> dict:
    files = {"file": (filename, file_bytes, "text/csv")}
    data = {"sheet": sheet} if sheet else None
    resp = requests.post(f"{BACKEND_BASE_URL}/api/datasets/upload", files=files, data=data, headers=_headers(),
                         timeout=TIMEOUT)
    return _handle(resp)


def list_datasets() -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/datasets", headers=_headers(), timeout=TIMEOUT))


def get_dataset(dataset_id: int) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}", headers=_headers(), timeout=TIMEOUT))


def list_notes(dataset_id: int, kind: str | None = None) -> list[dict]:
    params = {"kind": kind} if kind else None
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/notes",
                                params=params, headers=_headers(), timeout=TIMEOUT))


def create_note(dataset_id: int, kind: str, text: str) -> dict:
    return _handle(requests.post(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/notes",
                                 json={"kind": kind, "text": text}, headers=_headers(), timeout=TIMEOUT))


def delete_note(dataset_id: int, note_id: int) -> None:
    resp = requests.delete(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/notes/{note_id}",
                           headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)


def list_questions() -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions", headers=_headers(), timeout=TIMEOUT))


def ask_question(dataset_id: int, question: str, idempotency_key: str | None = None) -> dict:
    """Queue an analysis. Pass an idempotency key so a double click or a retried
    request returns the first submission instead of starting a second run."""
    headers = _headers()
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/questions",
        json={"dataset_id": dataset_id, "question": question},
        headers=headers, timeout=TIMEOUT,
    )
    return _handle(resp)


def get_status(question_id: int) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions/{question_id}/status", headers=_headers(), timeout=TIMEOUT))


def get_dashboard(question_id: int) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions/{question_id}/dashboard", headers=_headers(), timeout=TIMEOUT))


def get_audit_trail(question_id: int) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions/{question_id}/audit-trail", headers=_headers(), timeout=TIMEOUT))


def get_critic_reviews(question_id: int) -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions/{question_id}/critic-reviews", headers=_headers(), timeout=TIMEOUT))


def inspect_element(dashboard_id: int, element_id: str) -> dict:
    resp = requests.get(
        f"{BACKEND_BASE_URL}/api/dashboards/{dashboard_id}/elements/{element_id}/inspect",
        headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


def replace_dataset_data(dataset_id: int, filename: str, file_bytes: bytes) -> dict:
    files = {"file": (filename, file_bytes, "text/csv")}
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/versions", files=files, headers=_headers(), timeout=TIMEOUT
    )
    return _handle(resp)


# ---------------------------------------------------------------- scheduled --

def list_scheduled() -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/scheduled-analyses", headers=_headers(), timeout=TIMEOUT))


def create_scheduled(dataset_id: int, question: str, interval: str = "daily",
                     change_threshold_pct: float = 10.0) -> dict:
    resp = requests.post(
        f"{BACKEND_BASE_URL}/api/scheduled-analyses",
        json={"dataset_id": dataset_id, "question": question, "interval": interval,
              "change_threshold_pct": change_threshold_pct},
        headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


def update_scheduled(scheduled_id: int, **fields) -> dict:
    resp = requests.patch(
        f"{BACKEND_BASE_URL}/api/scheduled-analyses/{scheduled_id}", json=fields,
        headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


def delete_scheduled(scheduled_id: int) -> dict:
    resp = requests.delete(
        f"{BACKEND_BASE_URL}/api/scheduled-analyses/{scheduled_id}", headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


# ------------------------------------------------------------- share links --

def create_share(question_id: int, expires_in_days: int = 7) -> dict:
    return _handle(requests.post(f"{BACKEND_BASE_URL}/api/questions/{question_id}/share",
                                 json={"expires_in_days": expires_in_days}, headers=_headers(), timeout=TIMEOUT))


def list_shares(question_id: int) -> list[dict]:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/questions/{question_id}/shares",
                                headers=_headers(), timeout=TIMEOUT))


def revoke_share(share_id: int) -> None:
    resp = requests.delete(f"{BACKEND_BASE_URL}/api/shares/{share_id}", headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)


def get_public_dashboard(token: str) -> dict:
    """No auth headers on purpose: this is what an anonymous viewer of a share link sees."""
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/public/shared/{token}", timeout=TIMEOUT))


# ---------------------------------------------------------- auto-insights --

def get_insights(dataset_id: int) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/insights",
                                headers=_headers(), timeout=TIMEOUT))


def generate_insights(dataset_id: int) -> dict:
    # Generous timeout: one LLM call, which may wait out a rate-limit backoff.
    return _handle(requests.post(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/insights",
                                 headers=_headers(), timeout=120))


# ------------------------------------------------------------------ alerts --

def list_alerts(unread_only: bool = False, limit: int = 50) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/alerts",
                                params={"unread_only": unread_only, "limit": limit},
                                headers=_headers(), timeout=TIMEOUT))


def mark_alert_read(alert_id: int) -> None:
    resp = requests.post(f"{BACKEND_BASE_URL}/api/alerts/{alert_id}/read", headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)


def mark_all_alerts_read() -> None:
    resp = requests.post(f"{BACKEND_BASE_URL}/api/alerts/read-all", headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)


# -------------------------------------------------------------------- chat --

def chat_dashboard(question_id: int, message: str, history: list[dict]) -> dict:
    # Two LLM calls (answer + independent check) -- allow for slow providers.
    return _handle(requests.post(f"{BACKEND_BASE_URL}/api/questions/{question_id}/chat",
                                 json={"message": message, "history": history},
                                 headers=_headers(), timeout=120))


# ------------------------------------------------------------ correlations --

def get_correlations(dataset_id: int, min_abs: float = 0.5) -> dict:
    return _handle(requests.get(f"{BACKEND_BASE_URL}/api/datasets/{dataset_id}/correlations",
                                params={"min_abs": min_abs}, headers=_headers(), timeout=TIMEOUT))


# -------------------------------------------------------------- chart studio --

def save_chart_view(dashboard_id: int, chart_key: str, chart_type: str | None, style: dict) -> dict:
    resp = requests.put(
        f"{BACKEND_BASE_URL}/api/dashboards/{dashboard_id}/charts/{chart_key}/view",
        json={"chart_type": chart_type, "style": style},
        headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


def reset_chart_view(dashboard_id: int, chart_key: str) -> dict:
    resp = requests.delete(
        f"{BACKEND_BASE_URL}/api/dashboards/{dashboard_id}/charts/{chart_key}/view",
        headers=_headers(), timeout=TIMEOUT,
    )
    return _handle(resp)


# ================================================================== platform ==
# Small helpers so the functions below stay one line each.

def _get(path: str, timeout: int = TIMEOUT, **params) -> Any:
    clean = {k: v for k, v in params.items() if v is not None}
    return _handle(requests.get(f"{BACKEND_BASE_URL}{path}", params=clean or None, headers=_headers(), timeout=timeout))


def _post(path: str, body: dict | None = None, timeout: int = TIMEOUT, extra_headers: dict | None = None) -> Any:
    resp = requests.post(f"{BACKEND_BASE_URL}{path}", json=body, headers={**_headers(), **(extra_headers or {})},
                         timeout=timeout)
    if resp.status_code == 204:
        return None
    return _handle(resp)


def _put(path: str, body: dict) -> Any:
    return _handle(requests.put(f"{BACKEND_BASE_URL}{path}", json=body, headers=_headers(), timeout=TIMEOUT))


def _delete(path: str) -> None:
    resp = requests.delete(f"{BACKEND_BASE_URL}{path}", headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)


# -------------------------------------------------------------------- jobs --

def list_jobs(state: str | None = None, limit: int = 50) -> dict:
    return _get("/api/jobs", state=state, limit=limit)


def job_metrics() -> dict:
    return _get("/api/jobs/metrics")


def cancel_question(question_id: int) -> dict:
    return _post(f"/api/questions/{question_id}/cancel")


def retry_job(job_id: int) -> dict:
    return _post(f"/api/jobs/{job_id}/retry")


def get_trace(question_id: int) -> dict:
    return _get(f"/api/questions/{question_id}/trace")


# ------------------------------------------------ evidence + reproducibility --

def get_evidence(question_id: int) -> dict:
    return _get(f"/api/questions/{question_id}/evidence")


def get_manifest(question_id: int) -> dict:
    return _get(f"/api/questions/{question_id}/manifest")


def rerun_question(question_id: int, dataset_version_id: int | None = None) -> dict:
    return _post(f"/api/questions/{question_id}/rerun", {"dataset_version_id": dataset_version_id})


def compare_questions(question_id: int, other_id: int) -> dict:
    return _get(f"/api/questions/{question_id}/compare/{other_id}")


def list_dataset_versions(dataset_id: int) -> list[dict]:
    return _get(f"/api/datasets/{dataset_id}/versions")


def compare_dataset_versions(dataset_id: int, a: int, b: int) -> dict:
    return _get(f"/api/datasets/{dataset_id}/versions/compare", a=a, b=b)


# ----------------------------------------------------------- investigations --

def create_investigation(payload: dict) -> dict:
    return _post("/api/investigations", payload)


def get_investigation_profile(dataset_id: int) -> dict:
    """Columns, roles, possible analyses and example questions for a dataset."""
    return _get(f"/api/investigations/datasets/{dataset_id}/profile", timeout=120)


def _question_payload(dataset_id: int, question: str, parent_id: int | None) -> dict:
    payload = {"dataset_id": dataset_id, "question": question}
    if parent_id:
        payload["parent_id"] = parent_id
    return payload


def preview_investigation(dataset_id: int, question: str, parent_id: int | None = None) -> dict:
    """How a question would be read, or what has to be clarified. Runs nothing."""
    return _post("/api/investigations/plan", _question_payload(dataset_id, question, parent_id))


def create_hypothesis_investigation(dataset_id: int, question: str, parent_id: int | None = None) -> dict:
    """Start an investigation in which a model proposes explanations and code tests them."""
    return _post("/api/investigations/hypothesis", _question_payload(dataset_id, question, parent_id))


def ask_investigation(dataset_id: int, question: str, parent_id: int | None = None) -> dict:
    """Start an investigation of a free-text question; no model is used."""
    return _post("/api/investigations/ask", _question_payload(dataset_id, question, parent_id))


def list_investigations(limit: int = 50) -> dict:
    return _get("/api/investigations", limit=limit)


def get_investigation(investigation_id: int) -> dict:
    return _get(f"/api/investigations/{investigation_id}")


def get_investigation_statistics(investigation_id: int) -> dict:
    return _get(f"/api/investigations/{investigation_id}/statistics")


# ------------------------------------------------------------- data quality --

def get_quality(dataset_id: int) -> dict:
    return _get(f"/api/datasets/{dataset_id}/quality")


def run_quality(dataset_id: int) -> dict:
    return _post(f"/api/datasets/{dataset_id}/quality/run", timeout=120)


def set_quality_config(dataset_id: int, baseline_version_id: int | None, thresholds: dict) -> dict:
    return _put(f"/api/datasets/{dataset_id}/quality/config",
                {"baseline_version_id": baseline_version_id, "thresholds": thresholds})


def update_incident(incident_id: int, action: str) -> dict:
    return _post(f"/api/quality/incidents/{incident_id}/{action}")


# ------------------------------------------------------------------ alerts --

def get_alert(alert_id: int) -> dict:
    return _get(f"/api/alerts/{alert_id}")


def update_alert(alert_id: int, action: str) -> dict:
    return _post(f"/api/alerts/{alert_id}/{action}")


# ----------------------------------------------------------------- copilot --

def create_copilot_session(dataset_id: int, title: str = "") -> dict:
    return _post("/api/copilot/sessions", {"dataset_id": dataset_id, "title": title})


def list_copilot_sessions() -> list[dict]:
    return _get("/api/copilot/sessions")


def get_copilot_session(session_id: int) -> dict:
    return _get(f"/api/copilot/sessions/{session_id}")


def send_copilot_message(session_id: int, message: str) -> dict:
    return _post(f"/api/copilot/sessions/{session_id}/messages", {"message": message}, timeout=120)


def delete_copilot_session(session_id: int) -> None:
    _delete(f"/api/copilot/sessions/{session_id}")


# --------------------------------------------------------------- scenarios --

def scenario_models() -> dict:
    return _get("/api/scenarios/models")


def dataset_what_if(dataset_id: int, column: str, change_pct: float, aggregation: str = "sum",
                    group_by: str | None = None, dataset_version: int | None = None) -> dict:
    body = {"dataset_id": dataset_id, "column": column, "change_pct": change_pct, "aggregation": aggregation}
    if group_by:
        body["group_by"] = group_by
    if dataset_version:
        body["dataset_version"] = dataset_version
    return _post("/api/scenarios/dataset-change", body, timeout=60)



def dataset_predict(dataset_id: int, target: str, features: list[str], *, task: str | None = None,
                    rows: list[dict] | None = None, test_size: float = 0.25, seed: int = 42,
                    dataset_version: int | None = None) -> dict:
    body = {"dataset_id": dataset_id, "target": target, "features": features,
            "test_size": test_size, "seed": seed, "rows": rows or []}
    if task:
        body["task"] = task
    if dataset_version:
        body["dataset_version"] = dataset_version
    return _post("/api/scenarios/dataset-predict", body, timeout=180)


def scenario_baseline(dataset_id: int, model: str, mapping: dict, *, date_column: str | None = None, period: dict | None = None,
                      dataset_version: int | None = None, overrides: dict | None = None) -> dict:
    body = {"dataset_id": dataset_id, "model": model, "mapping": mapping}
    if date_column:
        body.update(date_column=date_column, period=period or {"type": "all"})
    if dataset_version:
        body["dataset_version"] = dataset_version
    if overrides:
        body["overrides"] = overrides
    return _post("/api/scenarios/baseline", body)


def scenario_periods(dataset_id: int, date_column: str, dataset_version: int | None = None) -> dict:
    return _get("/api/scenarios/periods", dataset_id=dataset_id, date_column=date_column, dataset_version=dataset_version)


def segment_values(dataset_id: int, segment_column: str, dataset_version: int | None = None) -> dict:
    return _get("/api/scenarios/segment-values", dataset_id=dataset_id, segment_column=segment_column, dataset_version=dataset_version)


def run_segments(payload: dict) -> dict:
    return _post("/api/scenarios/segments", payload, timeout=120)


def compare_periods(payload: dict) -> dict:
    return _post("/api/scenarios/compare-periods", payload, timeout=60)


def evaluate_scenarios(payload: dict) -> dict:
    return _post("/api/scenarios/evaluate", payload)


def list_custom_models(include_archived: bool = False) -> dict:
    return _get("/api/scenario-models", include_archived=include_archived or None)


def get_custom_model(model_id: int) -> dict:
    return _get(f"/api/scenario-models/{model_id}")


def validate_custom_model(payload: dict) -> dict:
    return _post("/api/scenario-models/validate", payload)


def create_custom_model(payload: dict) -> dict:
    return _post("/api/scenario-models", payload)


def add_custom_model_version(model_id: int, payload: dict) -> dict:
    return _post(f"/api/scenario-models/{model_id}/versions", payload)


def archive_custom_model(model_id: int) -> dict:
    return _post(f"/api/scenario-models/{model_id}/archive")


def restore_custom_model(model_id: int) -> dict:
    return _post(f"/api/scenario-models/{model_id}/restore")


def estimate_elasticity(payload: dict) -> dict:
    return _post("/api/scenarios/elasticity", payload, timeout=120)


def sensitivity_grid(payload: dict) -> dict:
    return _post("/api/scenarios/sensitivity-grid", payload, timeout=60)


def ask_scenario(payload: dict) -> dict:
    return _post("/api/scenarios/ask", payload, timeout=60)


def inspect_calculation(payload: dict) -> dict:
    return _post("/api/scenarios/inspect", payload, timeout=60)


def list_evidence(scenario_id: int | None = None) -> dict:
    return _get("/api/scenario-evidence", scenario_id=scenario_id)


def reproduce_evidence(evidence_id: int) -> dict:
    return _post(f"/api/scenario-evidence/{evidence_id}/reproduce", timeout=120)


def simulate_scenario(payload: dict) -> dict:
    return _post("/api/scenarios/simulate", payload, timeout=120)


def goal_seek_scenario(payload: dict) -> dict:
    return _post("/api/scenarios/goal-seek", payload, timeout=60)


def save_scenario(payload: dict) -> dict:
    return _post("/api/scenarios", payload)


def list_scenarios() -> dict:
    return _get("/api/scenarios")


def compare_scenarios(ids: list[int]) -> dict:
    return _get("/api/scenarios/compare", ids=",".join(str(i) for i in ids))


def compare_scenarios_csv(ids: list[int]) -> bytes:
    resp = requests.get(f"{BACKEND_BASE_URL}/api/scenarios/compare", params={"ids": ",".join(str(i) for i in ids), "format": "csv"},
                        headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)
    return resp.content


def get_scenario(scenario_id: int) -> dict:
    return _get(f"/api/scenarios/{scenario_id}")


def rename_scenario(scenario_id: int, name: str) -> dict:
    return _handle(requests.patch(f"{BACKEND_BASE_URL}/api/scenarios/{scenario_id}", json={"name": name}, headers=_headers(), timeout=TIMEOUT))


def edit_scenario(scenario_id: int, payload: dict) -> dict:
    return _put(f"/api/scenarios/{scenario_id}", payload)


def duplicate_scenario(scenario_id: int, name: str | None = None) -> dict:
    return _post(f"/api/scenarios/{scenario_id}/duplicate", {"name": name} if name else None)


def rebase_scenario(scenario_id: int, dataset_version: int | None = None) -> dict:
    return _post(f"/api/scenarios/{scenario_id}/rebase", {"dataset_version": dataset_version} if dataset_version else None, timeout=120)


def export_scenario(scenario_id: int, fmt: str = "json") -> tuple[bytes, str]:
    """The file's bytes and the fingerprint the server sent with it."""
    resp = requests.get(f"{BACKEND_BASE_URL}/api/scenarios/{scenario_id}/export", params={"format": fmt}, headers=_headers(), timeout=TIMEOUT)
    if not resp.ok:
        _handle(resp)
    return resp.content, resp.headers.get("X-Content-SHA256", "")


def delete_scenario(scenario_id: int) -> None:
    _delete(f"/api/scenarios/{scenario_id}")


# ---------------------------------------------------------- semantic layer --

def list_metrics() -> list[dict]:
    return _get("/api/semantic/metrics")


def get_metric(metric_id: int) -> dict:
    return _get(f"/api/semantic/metrics/{metric_id}")


def create_metric(payload: dict) -> dict:
    return _post("/api/semantic/metrics", payload)


def add_metric_version(metric_id: int, payload: dict) -> dict:
    return _post(f"/api/semantic/metrics/{metric_id}/versions", payload)


def approve_metric_version(metric_id: int, version: int) -> dict:
    return _post(f"/api/semantic/metrics/{metric_id}/versions/{version}/approve")


def deprecate_metric(metric_id: int) -> dict:
    return _post(f"/api/semantic/metrics/{metric_id}/deprecate")


def validate_formula(formula: str, dataset_id: int | None) -> dict:
    return _post("/api/semantic/validate", {"formula": formula, "dataset_id": dataset_id})


def list_terms() -> list[dict]:
    return _get("/api/semantic/terms")


def create_term(payload: dict) -> dict:
    return _post("/api/semantic/terms", payload)


def semantic_graph() -> dict:
    return _get("/api/semantic/graph")


def semantic_search(query: str) -> dict:
    return _get("/api/semantic/search", q=query)


# ------------------------------------------------------------------- evals --

def list_eval_runs() -> list[dict]:
    return _get("/api/evals/runs")


def get_eval_run(run_id: int) -> dict:
    return _get(f"/api/evals/runs/{run_id}")


def compare_eval_runs(base: int, new: int) -> dict:
    return _get("/api/evals/compare", base=base, new=new)


def eval_suite() -> dict:
    return _get("/api/evals/suite")


# ----------------------------------------------------------------- analyst --

def analyst_status() -> dict:
    return _get("/api/analyst/status")


def analyst_ask(dataset_id: int | None, message: str, conversation_id: str = "default", use_model: bool | None = None,
                document_id: str | None = None) -> dict:
    return _post("/api/analyst/ask", {"dataset_id": dataset_id, "document_id": document_id, "message": message,
                                      "conversation_id": conversation_id, "use_model": use_model}, timeout=300)


def analyst_preview(dataset_id: int) -> dict:
    return _get(f"/api/analyst/datasets/{dataset_id}/preview")


def analyst_documents() -> list[dict]:
    return _get("/api/analyst/documents")


def analyst_upload_document(filename: str, file_bytes: bytes) -> dict:
    files = {"file": (filename, file_bytes, "application/pdf")}
    resp = requests.post(f"{BACKEND_BASE_URL}/api/analyst/documents", files=files, headers=_headers(), timeout=TIMEOUT)
    return _handle(resp)


# ---- universal what-if (app/routers/whatif.py) ----

def whatif_domains() -> list[dict]:
    return _get("/api/whatif/domains")["domains"]


def whatif_profile(dataset_id: int, domain: str | None = None) -> dict:
    return _post("/api/whatif/profile", {"dataset_id": dataset_id, "domain": domain})


def whatif_suggest(dataset_id: int | None, domain: str | None, mode: str) -> dict:
    """Rules-based scenarios: mode "explore" starts from the domain, "dataset" from the table's columns."""
    return _post("/api/whatif/suggest", {"dataset_id": dataset_id, "domain": domain, "mode": mode}, timeout=90)


def whatif_brainstorm(objective: str, dataset_id: int | None, domain: str | None) -> dict:
    # Generous timeout: one language-model call, which may wait out a rate-limit backoff or fail over to the backup.
    return _post("/api/whatif/brainstorm", {"objective": objective, "dataset_id": dataset_id, "domain": domain}, timeout=240)


def whatif_from_question(message: str, dataset_id: int | None, domain: str | None = None) -> dict:
    return _post("/api/whatif/from-question", {"message": message, "dataset_id": dataset_id, "domain": domain})


def whatif_run(scenario: dict, dataset_id: int | None) -> dict:
    return _post("/api/whatif/run", {"scenario": scenario, "dataset_id": dataset_id})


def whatif_save(scenario: dict, dataset_id: int | None, name: str) -> dict:
    return _post("/api/whatif/scenarios", {"scenario": scenario, "dataset_id": dataset_id, "name": name})


def whatif_saved() -> list[dict]:
    return _get("/api/whatif/scenarios")["scenarios"]


def whatif_get(scenario_id: int) -> dict:
    return _get(f"/api/whatif/scenarios/{scenario_id}")


def whatif_delete(scenario_id: int) -> None:
    _delete(f"/api/whatif/scenarios/{scenario_id}")


def whatif_compare(ids: list[int]) -> dict:
    return _post("/api/whatif/compare", {"ids": ids})


# ------------------------------------------------------- saved Copilot chats --

def copilot_list(q: str | None = None) -> list[dict]:
    return _get("/api/copilot/conversations", q=(q or None))["conversations"]


def copilot_get(conversation_id: str) -> dict:
    return _get(f"/api/copilot/conversations/{conversation_id}")


def copilot_save(conversation_id: str, dataset_id: int | None, document_id: str | None, title: str | None = None) -> dict:
    return _put(f"/api/copilot/conversations/{conversation_id}",
                {"dataset_id": dataset_id, "document_id": document_id, "title": title})


def copilot_save_message(conversation_id: str, position: int, question: str, response: dict | None,
                         answer_text: str = "") -> dict:
    return _put(f"/api/copilot/conversations/{conversation_id}/messages/{position}",
                {"question": question, "response": response, "answer_text": answer_text})


def copilot_rename(conversation_id: str, title: str) -> dict:
    resp = requests.patch(f"{BACKEND_BASE_URL}/api/copilot/conversations/{conversation_id}", json={"title": title},
                          headers=_headers(), timeout=TIMEOUT)
    return _handle(resp)


def copilot_delete(conversation_id: str) -> None:
    _delete(f"/api/copilot/conversations/{conversation_id}")
