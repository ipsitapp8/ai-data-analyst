"""The parts of the Root cause page that work on any dataset: the dataset summary, the question box, live progress,
and the report of an investigation that is not a comparison of two periods."""
from __future__ import annotations

import re
import time

import pandas as pd
import streamlit as st

from api_client import (ApiError, ask_investigation, cancel_question, create_hypothesis_investigation, get_investigation_profile,
                        get_status, preview_investigation, retry_job)
from style.theme import badge, esc, figure_from_json, html, plot

TERMINAL = ("verified", "unverified", "failed", "rejected", "cancelled", "needs_clarification")
RETRYABLE = ("failed", "cancelled", "timed_out")
FINDING = {"supported": ("Supported by the data", "verified"), "partly": ("Partly supported", "warn"),
           "not_supported": ("Not supported", "neutral"), "inconclusive": ("Inconclusive", "warn"),
           "descriptive": ("Measured", "neutral")}
HYPOTHESIS = {"Supported": "verified", "Weakened": "neutral", "Inconclusive": "warn", "Not testable": "warn",
              "Failed validation": "error", "Overlapping factor": "neutral"}
SLOW_AFTER_SECONDS = 90
# Scoped to this page's two main buttons: the shared theme paints a primary button's label dark on its dark fill.
_CSS = """<style>
.stApp .stMain :is(.st-key-inv_ask_go, .st-key-inv_go) button[kind="primary"],
.stApp .stMain :is(.st-key-inv_ask_go, .st-key-inv_go) button[kind="primary"] p { color: #fff !important; }
</style>"""


def page_styles() -> None:
    html(_CSS)


def bullets(title: str, lines: list, empty: str | None = None) -> None:
    if not lines and empty is None:
        return
    html(f'<div class="ds-section-title" style="margin-top:14px;">{esc(title)}</div>')
    for line in lines or [empty]:
        html(f'<div class="ds-row-meta" style="padding:4px 0;">• {esc(line)}</div>')


def _line(text: str) -> None:
    html(f'<div class="ds-row-meta" style="padding:4px 0;">{esc(text)}</div>')


# ------------------------------------------------------------------ dataset --

def dataset_profile(ds: dict) -> dict | None:
    """The dataset's investigation profile, kept for the session; None with the reason shown when it cannot be had."""
    key = (st.session_state.get("active_team_id"), ds["id"], ds.get("row_count"), ds.get("uploaded_at"))
    cache = st.session_state.setdefault("inv_profiles", {})
    if key not in cache:
        try:
            with st.spinner("Reading the dataset…"):
                cache[key] = get_investigation_profile(ds["id"])
        except ApiError as e:
            st.error(f"The dataset could not be described: {_plain(e)}")
            st.button("Retry", key="inv_retry_profile")
            return None
    return cache[key]


def _named(items: list[str], limit: int = 10) -> str:
    if not items:
        return "none"
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _subject(found: dict) -> None:
    """What the dataset appears to be about, and which columns suggested it. It only guides wording and examples."""
    if not found.get("label"):
        return
    seen = _named(found.get("evidence") or [], 6)
    if found.get("domain") == "unknown":
        st.caption("No single subject is recognised from the column names, so questions are read from the names alone.")
    elif found.get("domain") == "mixed":
        st.caption(f"The columns point to more than one subject ({', '.join(found.get('also') or [])}), from {seen}. Name the columns "
                   "you mean when a question could belong to either.")
    else:
        st.caption(f"Looks like {found['label'].lower()} data ({found.get('confidence', 'medium')} confidence), from {seen}. "
                   "This only guides wording; it never changes a calculation.")


def dataset_summary(profile: dict) -> None:
    _line(f"{profile['rows']:,} rows · {len(profile['columns'])} columns · Measures: {_named(profile['measures'])} · "
          f"Groups: {_named(profile['dimensions'])} · Date columns: {_named(profile['dates'])}")
    _subject(profile.get("domain") or {})
    if not profile["dates"]:
        st.caption("This dataset has no date column. Questions about levels, groups, relationships, distributions and data "
                   "quality work as usual; only comparisons between periods and trends need a date.")
    for warning in (profile.get("warnings") or [])[:4]:
        st.caption(f"Note: {warning}")
    if st.toggle("Show columns and what can be analysed", key="inv_schema"):
        st.dataframe(pd.DataFrame([{
            "Column": c["name"], "Read as": c["kind"], "Role": c["role"], "Kind of number": c.get("scale") or "",
            "Why": c.get("scale_reason") or "", "Distinct values": c["unique"], "Missing": c["missing"],
            "Summed or averaged": c.get("aggregation") or ""} for c in profile["columns"]]),
            use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame([{
            "Analysis": c["label"], "Available": "yes" if c["available"] else "no", "Why not": c.get("reason") or ""} for c in profile.get("capabilities") or []]),
            use_container_width=True, hide_index=True)


# ------------------------------------------------------------- the question --

def reset_question() -> None:
    """Switching datasets drops the question and any follow-up: neither belongs to the new file."""
    for key in ("inv_parent", "inv_clarify", "inv_preview"):
        st.session_state.pop(key, None)
    st.session_state["inv_question"] = ""


def _use(question: str) -> None:
    st.session_state["inv_question"] = question
    st.session_state.pop("inv_clarify", None)
    st.session_state.pop("inv_preview", None)


def _unfollow() -> None:
    st.session_state.pop("inv_parent", None)


def follow(investigation: dict, question: str = "") -> None:
    """Button callback: ask a follow-up of an investigation, on its dataset."""
    st.session_state["inv_parent"] = {"id": investigation["id"], "dataset_id": investigation["dataset_id"],
                                      "question": investigation.get("question") or ""}
    st.session_state["inv_follow_dataset"] = investigation["dataset_id"]
    st.session_state["investigation_id"] = None
    _use(question)


def _started(out: dict) -> None:
    st.session_state["active_question_id"] = out["question_id"]
    st.session_state["investigation_id"] = st.session_state["inv_show"] = out["investigation_id"]
    for key in ("inv_parent", "inv_clarify", "inv_preview"):
        st.session_state.pop(key, None)
    st.rerun()


def days(period: list) -> str:
    """The first and last day a period includes. An end is stored either as the first instant after the period or as its
    last instant; stepping back a microsecond reads both as the last day inside it."""
    first, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    return f"{first:%Y-%m-%d} → {max(first, end - pd.Timedelta(microseconds=1)):%Y-%m-%d}"


def _plain(error: ApiError) -> str:
    """The reason alone, without the status code and the API route that only a developer needs."""
    return re.sub(r" \(POST /api/[^)]*\)", "", re.sub(r"^\d{3}: ", "", str(error)))


def _submit(start, ds: dict, question: str, parent_id: int | None) -> None:
    try:
        with st.spinner("Reading the question…"):
            out = start(ds["id"], question, parent_id)
    except ApiError as e:
        st.error(_plain(e))
        if str(e).startswith("503"):
            st.info("Investigate (the first button) needs no AI model and answers the same question.")
        if str(e).startswith("422"):
            st.session_state.pop("inv_preview", None)          # the reason is on screen once, from this attempt
            try:
                st.session_state["inv_clarify"] = {"question": question, "dataset_id": ds["id"],
                                                   **preview_investigation(ds["id"], question, parent_id)}
            except ApiError:
                st.session_state.pop("inv_clarify", None)
        return
    _started(out)


def _clarification(ds: dict, question: str) -> None:
    asked = st.session_state.get("inv_clarify")
    if not asked or asked.get("dataset_id") != ds["id"] or asked.get("question") != question:
        return                                                    # choices for a question that has since been edited
    options = (asked.get("clarification") or {}).get("options") or []
    if options:
        _line("Choose what you meant, then investigate:")
        for i, option in enumerate(options[:16]):
            st.button(option["label"], key=f"inv_opt_{i}", on_click=_use, args=(option["question"],), help=option["question"])


def question_box(ds: dict, profile: dict | None) -> None:
    html('<div class="ds-section-title">Ask why</div>')
    parent = st.session_state.get("inv_parent")
    if parent and parent["dataset_id"] != ds["id"]:
        st.session_state.pop("inv_parent", None)
        parent = None
    if parent:
        st.info(f"Following up investigation #{parent['id']}: “{parent['question']}”. The measure, groups and filters you do "
                "not mention are carried over.")
        st.button("Start a new question instead", key="inv_unfollow", on_click=_unfollow)
    examples = (profile or {}).get("examples") or []
    question = st.text_area("Question", key="inv_question", height=80, label_visibility="collapsed",
                            placeholder="e.g. " + (examples[0] if examples else "Why did revenue drop in the last two months?"))
    if examples:
        st.caption("Examples from this dataset:")
        columns = st.columns(2)
        for i, example in enumerate(examples[:6]):
            columns[i % 2].button(example, key=f"inv_ex_{i}", on_click=_use, args=(example,), use_container_width=True)
    if profile and profile["dates"]:
        st.caption("For a change over time, name a numeric column and, if you like, a period: “last month”, “month over "
                   "month”, “between January and February”. Periods are read against the dataset's own dates.")
    text = (question or "").strip()
    too_short = len(text) < 8
    parent_id = parent["id"] if parent else None
    if st.button("Investigate  →", type="primary", key="inv_ask_go", disabled=too_short):
        _submit(ask_investigation, ds, text, parent_id)
    note = ("The button above uses no AI model: every figure is computed from your data. The one below also has a "
            "model propose competing explanations, each tested by a fixed analysis; it needs a configured model provider.")
    if profile and profile.get("model_available") is False:
        note += " None is configured at the moment."
    st.caption(note)
    if st.button("Investigate with hypotheses  →", key="inv_why_go", disabled=too_short):
        _submit(create_hypothesis_investigation, ds, text, parent_id)
    if st.button("Check how the question will be read", key="inv_check", disabled=too_short):
        try:
            st.session_state["inv_preview"] = {"question": text, "dataset_id": ds["id"],
                                               **preview_investigation(ds["id"], text, parent_id)}
        except ApiError as e:
            st.error(_plain(e))
    preview = st.session_state.get("inv_preview")
    if preview and preview["question"] == text and preview["dataset_id"] == ds["id"]:
        if preview["ok"]:
            st.success(preview["interpretation"])
            bullets("Assumptions", preview["plan"].get("assumptions") or [])
        else:
            st.warning(preview.get("unanswerable") or (preview.get("clarification") or {}).get("reason") or "Unclear question.")
            st.session_state["inv_clarify"] = preview
    _clarification(ds, text)


# ----------------------------------------------------------------- progress --

def _retry_button(job: dict) -> None:
    if job.get("state") in RETRYABLE and st.button("Retry this investigation", key="inv_retry"):
        try:
            retry_job(job["id"])
            st.rerun()
        except ApiError as e:
            st.error(f"Could not retry: {e}")


@st.fragment(run_every="2s")
def _watch(inv: dict) -> None:
    try:
        status = get_status(inv["question_id"])
    except ApiError as e:
        st.error(f"Could not fetch progress: {e}. It will be tried again in a moment.")
        return
    if status["status"] in TERMINAL:
        st.rerun(scope="app")
    job = status.get("job") or {}
    state = str(job.get("state") or "queued").replace("_", " ")
    _line(f"Job #{job.get('id', '—')} · {state} · {status.get('stage_detail') or status.get('current_stage') or ''}")
    since = st.session_state.setdefault(f"inv_since_{inv['id']}", time.monotonic())
    if time.monotonic() - since > SLOW_AFTER_SECONDS:
        st.warning("This is taking longer than usual. If the job stays queued, the backend's job worker is not running. "
                   "You can cancel it and retry.")
    if job and not job.get("cancel_requested") and st.button("Cancel", key="inv_cancel"):
        try:
            cancel_question(inv["question_id"])
            st.rerun(scope="app")
        except ApiError as e:
            st.error(f"Could not cancel: {e}")


def progress(inv: dict) -> bool:
    """For an investigation that has not finished: live progress, or why the run ended without a report and a way to
    run it again. True when the run is over."""
    try:
        status = get_status(inv["question_id"])
    except ApiError as e:
        st.error(f"Could not fetch progress: {e}")
        st.button("Retry", key="inv_retry_status")
        return False
    if status["status"] in TERMINAL:
        st.error(status.get("error") or f"The run ended as '{status['status']}' without a report.")
        _retry_button(status.get("job") or {})
        return True
    st.info("This investigation is still running. This page updates when it finishes.")
    _watch(inv)
    return False


ENDED = {"cancelled": ("Cancelled", "neutral"), "failed": ("Failed", "error"), "rejected": ("Failed", "error")}


def ended_without_a_report(inv: dict) -> tuple[str, str] | None:
    """The badge for a run that is over although no report was ever written, or None while it may still arrive."""
    try:
        return ENDED.get(get_status(inv["question_id"])["status"]) if inv.get("question_id") else None
    except ApiError:
        return None


def failed(inv: dict) -> None:
    report = inv.get("report") or {}
    st.error(report.get("error") or report.get("headline") or "No report was produced.")
    if inv.get("question_id"):
        try:
            _retry_button(get_status(inv["question_id"]).get("job") or {})
        except ApiError:
            pass


# ------------------------------------------------------------------- report --

def _value(v: float) -> str:
    a = abs(v)
    if a >= 1000 or float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.2f}" if a >= 1 else f"{v:.3f}"


def _cell(v):
    """A table cell: decimals to four places without trailing zeros, everything else as it is."""
    return f"{v:,.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else v


def _findings(inv: dict, report: dict) -> None:
    kpis = report.get("kpis") or []
    for start in range(0, len(kpis), 3):
        columns = st.columns(3)
        for column, k in zip(columns, kpis[start:start + 3]):
            column.metric(k["label"], _value(k["value"]))
    # the summary repeats the leading findings, so it is listed on its own only when there is something else in it
    stated = {f"{f['title']}: {f['detail']}" for f in report.get("findings") or []}
    bullets("Main points", [line for line in report.get("summary") or [] if line not in stated])
    if report.get("findings"):
        html('<div class="ds-section-title" style="margin-top:14px;">Findings</div>')
    for f in report.get("findings") or []:
        text, kind = FINDING.get(f["verdict"], (f["verdict"], "neutral"))
        html(f'<div style="padding:8px 0;border-top:1px solid var(--border);"><div style="display:flex;gap:10px;align-items:center;">'
             f'{badge(text, kind)}<span class="ds-row-title">{esc(f["title"])}</span></div>'
             f'<div class="ds-row-meta" style="margin-top:3px;">{esc(f["detail"])}</div></div>')
    for i, chart in enumerate(report.get("charts") or []):
        html(f'<div class="ds-row-title" style="margin-top:14px;">{esc(chart.get("title") or "")}</div>')
        plot(figure_from_json(chart["plotly_json"]), height=320, showlegend=len(chart["plotly_json"].get("data") or []) > 1)
    for table in report.get("tables") or []:
        html(f'<div class="ds-section-title" style="margin-top:14px;">{esc(table["title"])}</div>')
        frame = pd.DataFrame(table["rows"], columns=table["columns"])
        st.dataframe(frame.style.format(_cell, na_rep="—") if frame.isna().any().any() else frame,
                     use_container_width=True, hide_index=True)
        if table.get("note"):
            st.caption(table["note"])
    _hypotheses(report)
    if report.get("follow_ups"):
        html('<div class="ds-section-title" style="margin-top:14px;">Follow-up questions</div>')
        for i, question in enumerate(report["follow_ups"]):
            st.button(f"↳ {question}", key=f"inv_fu_{i}", on_click=follow, args=(inv, question))


def _hypotheses(report: dict) -> None:
    source = report.get("hypothesis_source")
    if source:
        models = ", ".join((report.get("reproducibility") or {}).get("models") or [])
        (st.warning if source.get("fallback") else st.info)(
            source["text"] + (f" Reason: {source['reason']}" if source.get("reason") else "")
            + (f" Model: {models}." if models else ""))
    if not report.get("hypotheses"):
        return
    html('<div class="ds-section-title" style="margin-top:14px;">Hypotheses tested</div>')
    for h in report["hypotheses"]:
        proposed = "proposed by the model" if h.get("source") == "model" else "tested by fixed rules"
        reasons = "<br>".join(esc(r) for r in h.get("reasons") or [])
        grades = h.get("grades") or {}
        label, kind = h["status"], HYPOTHESIS.get(h["status"], "neutral")
        # "Supported" says how strong the evidence is, and is green only when it is strong
        if h["status"] == "Supported" and grades:
            label = f"{label} · {grades.get('label', '')}"
            kind = kind if grades.get("reliability") == "high" else "warn"
        if grades.get("summary"):
            reasons += f"<br><b>Evidence:</b> {esc(grades['summary'])}"
        html(f'<div style="padding:8px 0;border-top:1px solid var(--border);"><div style="display:flex;gap:10px;align-items:center;">'
             f'{badge(label, kind)}<span class="ds-row-title">{esc(h["id"])} · '
             f'{esc(h["statement"])}</span></div><div class="ds-row-meta" style="margin-top:3px;">{reasons}'
             + (f'<br>{esc(h["effect"])}' if h.get("effect") else "") + f'<br><i>{proposed}</i></div></div>')


def _evidence(inv: dict, report: dict, technical) -> None:
    evidence = inv.get("evidence") or {}
    if evidence.get("note"):
        st.caption(evidence["note"])
    stats = report.get("statistics") or []
    html('<div class="ds-section-title" style="margin-top:14px;">Statistical tests</div>')
    if not stats:
        _line("No statistical test was needed for this question: the figures above are counts and summaries of the records.")
    for s in stats:
        lines = " ".join(s.get("interpretation") or []) if s.get("status") == "ok" else f"Not tested: {s.get('reason')}"
        html(f'<div class="ds-row-meta" style="padding:4px 0;">• <b>{esc(s["analysis_id"])} · {esc(s.get("title") or "")}</b> — '
             f'{esc(lines)}</div>')
    if stats:
        technical(stats)
    unsettled = report.get("rejected_hypotheses") or []
    if unsettled:
        bullets("Hypotheses that could not be tested", [f"{h['statement']} — {h['status']}: {'; '.join(h['reasons'])}"
                                                         for h in unsettled])
    bullets("Assumptions made", report.get("assumptions") or [])
    bullets("Limitations", report.get("limitations") or [])
    bullets("Data quality of the columns used",
            [f"{n['column'] or 'Whole table'}: {n['detail']}" for n in report.get("data_quality") or []],
            "No missing value or duplicate row affects the columns used.")
    analyses = report.get("analyses") or []
    if analyses:
        html('<div class="ds-section-title" style="margin-top:14px;">Calculations</div>')
        st.dataframe(pd.DataFrame([{"ID": a["id"], "Calculation": a["title"], "Method": a.get("method") or "",
                                    "Status": a.get("status") or ""} for a in analyses]),
                     use_container_width=True, hide_index=True)
        with st.expander(f"The numbers behind every calculation ({len(analyses)})"):
            st.json({a["id"]: {"title": a["title"], "result": a["result"]} for a in analyses if a["type"] != "statistical_test"},
                    expanded=False)


def report_view(inv: dict, technical) -> None:
    """The report of an investigation run by the investigation engine. `technical` draws the table of method output."""
    report = inv["report"]
    verdict = report.get("verdict") or {}
    show = st.success if verdict.get("code") == "supported" else st.warning if verdict.get("code") in ("partly", "inconclusive") else st.info
    show(f"{verdict.get('label', '')}: {verdict.get('text', '')}" if verdict.get("text") != verdict.get("label")
         else str(verdict.get("label", "")))
    st.caption(f"Read as: {report.get('interpretation', '')}")
    # how the question was read when it did not spell a column out: said beside the answer, not only at the bottom
    for note in report.get("assumptions") or []:
        if note.startswith(("Read “", "Read as ")):
            st.info(note)
    findings_tab, evidence_tab = st.tabs(["Findings", "Evidence"])
    with findings_tab:
        _findings(inv, report)
    with evidence_tab:
        _evidence(inv, report, technical)
    provenance, repro = report.get("provenance") or {}, report.get("reproducibility") or {}
    st.caption(f"{provenance.get('rows_analysed', 0):,} of {provenance.get('rows_in_dataset', 0):,} rows analysed in "
               f"{(report.get('budget') or {}).get('seconds', 0)}s · seed {repro.get('seed')} · dataset fingerprint "
               f"{(provenance.get('dataset_fingerprint') or '')[:12]}…")
