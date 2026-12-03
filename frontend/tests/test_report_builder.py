"""The professional audit report: built from stored records only, safe against odd input, self-contained."""
from __future__ import annotations

import plotly.graph_objects as go
import pytest

import report_builder as rb


def _chart(title: str) -> dict:
    fig = go.Figure(go.Bar(x=["North", "South"], y=[120, 95]))
    return {"title": title, "step_index": 1, "element_id": "c1", "plotly_json": fig.to_plotly_json()}


def _dash(**over) -> dict:
    base = {
        "id": 1, "question_id": 7, "verified": True, "verdict_state": "VERIFIED", "flagged_count": 0,
        "dataset_version": 2, "verification_summary": "All figures matched.", "narrative": "Sales rose 12%.\nNorth led.",
        "kpis": [{"label": "Revenue", "value": "$1.2M", "evidence_status": "verified"}],
        "charts": [_chart("Sales by region")], "evidence_summary": {"claims": 2, "verified": 2},
    }
    base.update(over)
    return base


EVIDENCE = {"records": [{"claim_text": "Revenue is $1.2M", "status": "verified", "recomputed_value": "1200000",
                         "checks": [{"check": "recompute", "outcome": "pass", "required": True, "detail": "matched"}]}]}
MANIFEST = {"dataset": {"filename": "sales.csv", "version_number": 2, "content_sha256": "ab" * 32},
            "versions": {"app": "1.0", "git_sha": "abc123"}, "environment": {"python": "3.11", "pandas": "2.3"},
            "models": {"gemini": {}}, "executions": [1, 2], "question": {"route": "analysis"}}
TRAIL = {"plan": [{"description": "Group revenue by region", "goal": "find the leader"}],
         "entries": [{"element_label": "KPI: Revenue", "element_type": "kpi", "reasoning": "from step 1",
                      "code": "print(1)"}]}


def test_report_has_every_section_and_the_numbers():
    html = rb.build_report_html({"id": 7, "text": "How did sales do?"}, _dash(), EVIDENCE, MANIFEST, TRAIL)
    for part in ("Executive summary", "Key metrics", "Charts", "How the result was verified",
                 "Method and reproducibility", "Audit trail", "$1.2M", "Fully verified", "sales.csv", "print(1)",
                 "Figure 1. Sales by region"):
        assert part in html, part
    assert html.startswith("<!DOCTYPE html>")


def test_report_is_self_contained():
    html = rb.build_report_html({"id": 7, "text": "q"}, _dash(), EVIDENCE, MANIFEST, TRAIL)
    assert "<script src=" not in html and len(html) > 1_000_000  # the chart library is embedded, not fetched


def test_everything_is_escaped():
    html = rb.build_report_html({"id": 7, "text": "<script>alert(1)</script>"},
                                _dash(narrative="<img src=x onerror=alert(1)>", kpis=[{"label": "<b>x", "value": "<i>"}]),
                                None, None, None)
    assert "<script>alert(1)</script>" not in html and "<img src=x" not in html


def test_missing_sections_do_not_break_the_report():
    html = rb.build_report_html({"id": 7, "text": "q"}, _dash(charts=[], kpis=[], narrative=""), None, None, None)
    assert "no charts" in html.lower() and "not available" in html.lower()


def test_unverified_verdict_is_stated_plainly():
    html = rb.build_report_html({"id": 7, "text": "q"}, _dash(verdict_state="UNVERIFIED", verified=False,
                                rejections=[{"summary": "Totals disagree", "issues": ["row count"]}]), None, None, None)
    assert "Not verified" in html and "Totals disagree" in html and "row count" in html


def test_an_unreadable_chart_is_skipped_not_fatal():
    bad = {"title": "Broken", "step_index": 1, "plotly_json": {"data": [{"type": "nonsense"}]}}
    html = rb.build_report_html({"id": 7, "text": "q"}, _dash(charts=[bad, _chart("Good")]), None, None, None)
    assert "could not be drawn" in html and "Figure 2. Good" in html


def test_collect_survives_a_failing_fetch():
    def boom(_):
        raise RuntimeError("down")

    html = rb.collect_and_build({"id": 7, "text": "q"}, get_dashboard=lambda _: _dash(), get_evidence=boom,
                                get_manifest=boom, get_audit_trail=boom)
    assert "Executive summary" in html


@pytest.mark.parametrize("state", ["VERIFIED", "VERIFIED_WITH_CAVEATS", "UNVERIFIED", "SOMETHING_NEW"])
def test_every_verdict_renders(state):
    assert rb.build_report_html({"id": 1, "text": "q"}, _dash(verdict_state=state), None, None, None)
