"""The dashboard page reports figures, charts, the narrative and the plan each on their own, from the fields the API
returns (backend/tests/test_verification_independence.py checks those fields against the saved evidence)."""
from style.theme import status_breakdown, status_breakdown_lines

# shaped like GET /api/questions/{id}/dashboard for an analysis that computed 2 of 7 steps with every provider down
DASH = {
    "verdict_state": "UNVERIFIED", "ai_narrative": "unavailable", "narrative_evidence_status": "verified",
    "evidence_summary": {"claims": 10, "verified": 6, "verified_with_caveats": 1, "unverified": 3, "by_type": {
        "kpi": {"claims": 6, "verified": 5, "verified_with_caveats": 1}, "chart": {"claims": 2, "verified": 2},
        "narrative": {"claims": 1, "verified": 1}, "analysis_completeness": {"claims": 1, "unverified": 1}}},
    "analysis_completeness": {"planned": 7, "computed": 2, "complete": False, "missing": [
        {"step_index": i, "description": f"step {i + 1}", "status": "not_run", "reason": "no model"} for i in range(2, 7)]},
}


def test_each_kind_of_claim_is_reported_on_its_own():
    b = status_breakdown(DASH)
    assert b["figures"] == {"claims": 6, "verified": 5, "with_caveats": 1, "unverified": 0}
    assert b["charts"]["verified"] == 2 and b["ai_narrative"] == "unavailable"
    assert b["analysis"] == {"planned": 7, "computed": 2, "complete": False, "missing": DASH["analysis_completeness"]["missing"]}


def test_the_lines_keep_a_verified_figure_verified_and_the_analysis_incomplete():
    lines = status_breakdown_lines(DASH)
    assert any(line.startswith("Figures: 5 of 6 fully verified") for line in lines)
    assert any("AI narrative unavailable" in line for line in lines)
    assert "Analysis: INCOMPLETE - 2 of 7 planned steps computed" in lines


def test_a_complete_analysis_with_a_written_narrative_says_so():
    done = {**DASH, "ai_narrative": "available", "analysis_completeness": {"planned": 3, "computed": 3, "complete": True}}
    lines = status_breakdown_lines(done)
    assert "Analysis: complete" in lines and not any("unavailable" in line for line in lines)


def test_a_run_with_no_plan_has_no_analysis_line():
    assert status_breakdown({"evidence_summary": {}})["analysis"] is None
    assert not any(line.startswith("Analysis") for line in status_breakdown_lines({"evidence_summary": {}}))
