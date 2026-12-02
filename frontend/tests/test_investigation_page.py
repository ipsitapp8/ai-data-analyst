"""The Root cause page on datasets with and without dates, run headlessly against the real API: asking, watching,
reading findings and evidence, following up, history, switching datasets and every way it can fail."""
from __future__ import annotations

import pytest

from test_pages import api, healthy, page, text_of, ws  # noqa: F401  (api and ws are fixtures)

import inquiry_data as data
from platform_helpers import run_job

WHY = "Why are students performing poorly in mathematics?"
OLD_BLOCK = "so two periods cannot be compared"


def upload(api, ws, frame, name: str) -> int:
    r = api.post("/api/datasets/upload", files={"file": (name, data.csv_bytes(frame), "text/csv")}, headers=ws["h"])
    assert r.status_code == 200, r.text
    return r.json()["id"]


def open_page(ws, **state):
    return healthy(page("13_Investigations.py", ws, **state))


def pick_dataset(at, name: str):
    box = at.selectbox(key="inv_ds")
    return healthy(box.select_index(list(box.options).index(name)).run())


def education(api, ws):
    """The page with the undated education dataset chosen."""
    dataset = upload(api, ws, data.education(), "education.csv")
    at = open_page(ws)
    if at.selectbox(key="inv_ds").value["id"] != dataset:
        at = pick_dataset(at, "education.csv")
    return at, dataset


def investigations(api, ws) -> list[dict]:
    return api.get("/api/investigations", headers=ws["h"]).json()["investigations"]


def ask_through_the_page(api, ws, at, question: str, button: str = "inv_ask_go") -> dict:
    at.text_area(key="inv_question").set_value(question).run()
    before = {r["id"] for r in investigations(api, ws)}
    at = at.button(key=button).click().run()
    healthy(at)
    new = [r for r in investigations(api, ws) if r["id"] not in before]
    assert len(new) == 1, text_of(at)
    return new[0]


def job_of(api, ws, investigation: dict) -> int:
    status = api.get(f"/api/questions/{investigation['question_id']}/status", headers=ws["h"]).json()
    return status["job"]["id"]


def keys(at) -> set[str]:
    return {b.key for b in at.button if b.key}


def test_an_undated_dataset_can_be_investigated(api, ws):
    at, _ = education(api, ws)
    text = text_of(at)
    assert OLD_BLOCK not in text
    assert "no date column" in text and "work as usual" in text
    assert "math score" in text and "Date columns: none" in text
    assert at.text_area(key="inv_question")
    assert {"inv_ask_go", "inv_why_go", "inv_ex_0"} <= keys(at)
    assert "inv_go" not in keys(at), "comparing two periods is only offered when there is a date"
    assert at.button(key="inv_ask_go").disabled, "no question yet"


def test_the_schema_and_what_can_be_analysed_are_shown_on_request(api, ws):
    at, _ = education(api, ws)
    at = healthy(at.toggle(key="inv_schema").set_value(True).run())
    tables = {tuple(d.value.columns)[0]: d.value for d in at.dataframe}
    assert set(tables["Column"]["Column"]) >= {"math score", "lunch"}
    available = dict(zip(tables["Analysis"]["Analysis"], tables["Analysis"]["Available"]))
    assert available["Data quality"] == "yes" and available["Compare two periods"] == "no"


def test_an_example_fills_the_question(api, ws):
    at, _ = education(api, ws)
    example = at.button(key="inv_ex_0").label
    at = healthy(at.button(key="inv_ex_0").click().run())
    assert at.text_area(key="inv_question").value == example


def test_preview_shows_how_the_question_is_read(api, ws):
    at, _ = education(api, ws)
    at.text_area(key="inv_question").set_value("Does lunch make a difference to math score?").run()
    at = healthy(at.button(key="inv_check").click().run())
    assert at.success and "lunch" in str(at.success[0].value)
    assert investigations(api, ws) == []


def test_asking_watching_and_reading_the_report(api, ws):
    at, _ = education(api, ws)
    inv = ask_through_the_page(api, ws, at, WHY)
    waiting = open_page(ws, investigation_id=inv["id"])
    assert "still running" in text_of(waiting) and "queued" in text_of(waiting)
    assert "inv_cancel" in keys(waiting)

    assert run_job(job_of(api, ws, inv)) == "succeeded"
    at = open_page(ws, investigation_id=inv["id"])
    text = text_of(at)
    report = api.get(f"/api/investigations/{inv['id']}", headers=ws["h"]).json()["report"]
    assert report["headline"].split(" (")[0] in text
    assert f"Question: {WHY}" in text and "Dataset: education.csv" in text
    assert [t.label for t in at.tabs] == ["Findings", "Evidence"]
    for section in ("Findings", "Hypotheses tested", "Statistical tests", "Limitations", "Assumptions made",
                    "Calculations", "Data quality of the columns used", "Follow-up questions"):
        assert section in text, section
    assert [m.value for m in at.metric][0] == "71.21" or len(at.metric) >= 2
    assert any("ID" in d.value.columns and "Calculation" in d.value.columns for d in at.dataframe)
    assert any("Analysis" in d.value.columns and "Method" in d.value.columns for d in at.dataframe), "test output"
    assert "inv_dash" in keys(at) and "inv_follow" in keys(at)


def test_a_follow_up_keeps_the_context(api, ws):
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, "Why are mathematics scores low?")
    run_job(job_of(api, ws, first))
    at = open_page(ws, investigation_id=first["id"])
    at = healthy(at.button(key="inv_follow").click().run())
    assert f"Following up investigation #{first['id']}" in text_of(at)
    second = ask_through_the_page(api, ws, at, "Compare students who completed test preparation with those who did not.")
    assert second["parent_id"] == first["id"]
    stored = api.get(f"/api/investigations/{second['id']}", headers=ws["h"]).json()["params"]["plan"]
    assert stored["factor"] == "test preparation course" and stored["target"]["columns"] == ["math score"]
    run_job(job_of(api, ws, second))
    assert f"Follow-up of #{first['id']}" in text_of(open_page(ws, investigation_id=second["id"]))


def test_a_suggested_follow_up_is_one_click(api, ws):
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, WHY)
    run_job(job_of(api, ws, first))
    at = open_page(ws, investigation_id=first["id"])
    suggestion = at.button(key="inv_fu_0").label.removeprefix("↳ ")
    at = healthy(at.button(key="inv_fu_0").click().run())
    assert at.text_area(key="inv_question").value == suggestion
    assert f"Following up investigation #{first['id']}" in text_of(at)
    at = healthy(at.button(key="inv_unfollow").click().run())
    assert "Following up" not in text_of(at)


def test_an_unclear_question_offers_choices(api, ws):
    at, _ = education(api, ws)
    at.text_area(key="inv_question").set_value("Why is this the way?").run()
    at = at.button(key="inv_ask_go").click().run()
    assert not at.exception
    assert any("Name one of: math score, reading score, writing score" in str(e.value) for e in at.error), "no guessed outcome"
    choice = at.button(key="inv_opt_0")
    wanted = choice.help
    at = at.button(key="inv_opt_0").click().run()
    assert not at.exception and at.text_area(key="inv_question").value == wanted
    assert investigations(api, ws) == []


def test_the_reason_is_shown_once_when_a_preview_is_followed_by_an_attempt(api, ws):
    at, _ = education(api, ws)
    at.text_area(key="inv_question").set_value("Why is this the way?").run()
    at = at.button(key="inv_check").click().run()
    assert len(at.warning) >= 1 and "inv_opt_0" in keys(at)
    at = at.button(key="inv_ask_go").click().run()
    shown = [e.value for e in list(at.error) + list(at.warning) if "Name one of" in str(e.value)]
    assert not at.exception and len(shown) == 1 and "inv_opt_0" in keys(at)


def test_choices_are_dropped_once_the_question_is_edited(api, ws):
    at, _ = education(api, ws)
    at.text_area(key="inv_question").set_value("Why is this the way?").run()
    at = at.button(key="inv_ask_go").click().run()
    assert "inv_opt_0" in keys(at)
    at = healthy(at.text_area(key="inv_question").set_value("Why is reading score low?").run())
    assert "inv_opt_0" not in keys(at)


def test_a_time_question_on_undated_data_says_why(api, ws):
    at, _ = education(api, ws)
    at.text_area(key="inv_question").set_value("Why did math score drop last month?").run()
    at = at.button(key="inv_ask_go").click().run()
    assert not at.exception and any("no date column" in str(e.value) for e in at.error)


def test_without_a_model_the_page_points_to_the_deterministic_button(api, ws):
    at, _ = education(api, ws)
    assert "None is configured at the moment" in text_of(at)
    at.text_area(key="inv_question").set_value(WHY).run()
    at = at.button(key="inv_why_go").click().run()
    assert not at.exception and any("No AI model provider" in str(e.value) for e in at.error)
    assert "needs no AI model" in text_of(at)


def test_history_lists_and_reopens(api, ws):
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, WHY)
    run_job(job_of(api, ws, first))
    second = ask_through_the_page(api, ws, open_page(ws), "Check the data quality")
    run_job(job_of(api, ws, second))
    at = open_page(ws)
    labels = list(at.selectbox(key="inv_pick").options)
    assert len(labels) == 2 and all("education.csv" in x for x in labels)
    assert any(WHY[:40] in x for x in labels) and any("Check the data quality" in x for x in labels)
    older = next(i for i, x in enumerate(labels) if WHY[:40] in x)
    at = healthy(at.selectbox(key="inv_pick").select_index(older).run())
    assert f"Question: {WHY}" in text_of(at)


def test_switching_datasets_drops_the_question_and_the_follow_up(api, ws):
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, WHY)
    run_job(job_of(api, ws, first))
    at = open_page(ws, investigation_id=first["id"])
    at = healthy(at.button(key="inv_follow").click().run())
    at.text_area(key="inv_question").set_value("a question about students").run()
    at = pick_dataset(at, "sales.csv")
    assert at.text_area(key="inv_question").value == "" and "Following up" not in text_of(at)
    assert "inv_go" in keys(at), "the sales data has a date, so periods can be compared"
    assert "math score" not in " ".join(b.label for b in at.button if (b.key or "").startswith("inv_ex_"))


def test_a_cancelled_run_is_explained_and_can_be_retried(api, ws):
    at, _ = education(api, ws)
    inv = ask_through_the_page(api, ws, at, WHY)
    at = open_page(ws, investigation_id=inv["id"])
    at = at.button(key="inv_cancel").click().run()
    assert not at.exception
    assert any("cancel" in str(e.value).lower() for e in at.error), "not a spinner that never ends"
    assert "still running" not in text_of(at)
    again = page("13_Investigations.py", ws, investigation_id=inv["id"])
    assert not again.exception
    shown = "\n".join(str(m.value) for m in again.markdown)
    assert "Cancelled" in shown and "No report was produced." in shown
    assert "Queued" not in shown and "Not finished yet." not in shown, "the badge agrees with the explanation under it"
    at = healthy(at.button(key="inv_retry").click().run())
    assert "still running" in text_of(at)
    assert run_job(job_of(api, ws, inv)) == "succeeded"
    assert [t.label for t in open_page(ws, investigation_id=inv["id"]).tabs] == ["Findings", "Evidence"]


def test_a_dataset_that_cannot_be_described_is_reported_with_a_retry(api, ws, monkeypatch):
    import investigation_view
    from api_client import ApiError

    def broken(dataset_id):
        raise ApiError("422: The dataset file could not be read. Upload it again.")

    monkeypatch.setattr("api_client.get_investigation_profile", broken)
    monkeypatch.setattr(investigation_view, "get_investigation_profile", broken)
    at = page("13_Investigations.py", ws)
    assert not at.exception
    assert any("could not be read" in str(e.value) for e in at.error)
    assert "inv_retry_profile" in keys(at) and at.text_area(key="inv_question")


def test_a_model_proposed_investigation_is_shown_with_every_status(api, ws, monkeypatch):
    from app.agents import llm_client

    upload(api, ws, data.education(), "education.csv")
    monkeypatch.setattr(llm_client, "provider_available", lambda tool_name=None: True)
    ds = next(d for d in api.get("/api/datasets", headers=ws["h"]).json() if d["filename"] == "education.csv")
    out = api.post("/api/investigations/hypothesis", headers=ws["h"], json={"dataset_id": ds["id"], "question": WHY}).json()
    script = {"propose_hypotheses": [{"hypotheses": [
        {"statement": "Lunch type goes with math scores", "test": "association", "column": "lunch"},
        {"statement": "Attendance explains math scores", "test": "association", "column": "attendance"}]}]}
    assert run_job(out["job_id"], script) == "succeeded"
    text = text_of(open_page(ws, investigation_id=out["investigation_id"]))
    for expected in ("Lunch type goes with math scores", "Supported", "Failed validation", "no column named",
                     "proposed by the model", "Hypotheses that could not be tested"):
        assert expected in text, expected


def shown(at) -> str:
    return next(str(c.value) for c in at.caption if str(c.value).startswith("Question: "))


def test_the_page_moves_to_the_investigation_just_started(api, ws):
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, WHY)
    run_job(job_of(api, ws, first))
    at = open_page(ws, investigation_id=first["id"])
    assert WHY in shown(at)
    # the same session: follow up, and the report on screen must be the new one, not the one being read before
    at = healthy(at.button(key="inv_follow").click().run())
    at.text_area(key="inv_question").set_value("Now compare lunch groups on math score").run()
    at = healthy(at.button(key="inv_ask_go").click().run())
    assert "Now compare lunch groups on math score" in shown(at), shown(at)
    assert "still running" in text_of(at)


def test_a_history_choice_survives_the_next_rerun(api, ws):
    at, _ = education(api, ws)
    for question in (WHY, "Check the data quality"):
        run_job(job_of(api, ws, ask_through_the_page(api, ws, open_page(ws), question)))
    at = open_page(ws)
    older = next(i for i, x in enumerate(at.selectbox(key="inv_pick").options) if WHY[:40] in x)
    at = healthy(at.selectbox(key="inv_pick").select_index(older).run())
    at = healthy(at.toggle(key="inv_schema").set_value(True).run())
    assert WHY in shown(at)


@pytest.mark.parametrize("period,shown", [
    (["2011-10-01T00:00:00", "2011-11-01T00:00:00"], "2011-10-01 → 2011-10-31"),
    (["2011-11-01T00:00:00", "2011-11-30T23:59:59.999999"], "2011-11-01 → 2011-11-30"),
    (["2025-03-01", "2025-03-01T00:00:00"], "2025-03-01 → 2025-03-01"),
])
def test_both_periods_are_labelled_with_the_days_they_include(period, shown):
    import investigation_view

    assert investigation_view.days(period) == shown


def test_an_approved_metric_is_compared_with_the_whole_of_its_definition(api, ws):
    sales = data.sales()
    dataset = upload(api, ws, sales, "dated.csv")
    made = api.post("/api/semantic/metrics", headers=ws["h"], json={
        "name": "West revenue", "formula": 'sum("revenue")', "dataset_id": dataset,
        "filters": [{"column": "region", "op": "==", "value": "West"}]})
    assert made.status_code == 201, made.text
    assert api.post(f"/api/semantic/metrics/{made.json()['id']}/versions/1/approve", headers=ws["h"]).status_code == 200
    at = open_page(ws)
    if at.selectbox(key="inv_ds").value["id"] != dataset:
        at = pick_dataset(at, "dated.csv")
    at = healthy(at.radio(key="inv_src").set_value("An approved metric").run())
    assert "region == West" in at.selectbox(key="inv_metric").options[0]
    at = healthy(at.button(key="inv_go").click().run())
    inv = investigations(api, ws)[0]
    assert run_job(job_of(api, ws, inv)) == "succeeded"
    done = api.get(f"/api/investigations/{inv['id']}", headers=ws["h"]).json()
    assert [f["value"] for f in done["report"]["metric"]["filters"]] == ["West"]
    whole = float(sales["revenue"].sum())
    assert 0 < done["report"]["totals"]["a"] + done["report"]["totals"]["b"] < whole
    assert "Only rows where region == West" in text_of(open_page(ws, investigation_id=inv["id"]))


def test_the_page_names_the_provider_that_answered_and_says_nothing_when_none_did(api, ws):
    from app import runtime
    at, _ = education(api, ws)
    first = ask_through_the_page(api, ws, at, WHY)
    run_job(job_of(api, ws, first))
    assert "AI model used for this investigation" not in text_of(open_page(ws, investigation_id=first["id"]))
    runtime.record_event("llm_call", "reply", {"provider": "groq", "model": "openai/gpt-oss-120b", "ok": True, "fallback": True},
                         question_id=first["question_id"], team_id=ws["team"] if "team" in ws else None)
    text = text_of(open_page(ws, investigation_id=first["id"]))
    assert "AI model used for this investigation: groq (openai/gpt-oss-120b): 1 answered, as the backup" in text
