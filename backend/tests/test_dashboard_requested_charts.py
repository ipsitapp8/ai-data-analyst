"""Charts the user names in a dashboard request are the dashboard's charts (app/dashboard_requests.py).

The reported defect: a request listing six charts published KPI cards and a narrative only. The writer model was told
to pick "the most relevant chart(s) ... not more than 4" from whatever the analysis steps drew, and nothing recorded
what was missing. Every test here checks the published dashboard against pandas, on both the model path and the
no-model (fallback) path."""
from __future__ import annotations

import io
import json
import re
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
from platform_helpers import ask, job_row, question_row, run_job, workspace
from test_ai_outage import Gemini, Llama, daily_quota, llama_429, providers  # noqa: F401 - the fixture is used

from app import dashboard_requests as R
from app.analyst.data import load_table

SIZES = ["1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", "5001-10000", "10000+"]


def companies(n: int = 120, seed: int = 7, *, with_age: bool = True, founded: bool = False) -> bytes:
    """A company-ratings table as it is often exported: pandas' row index saved as an unnamed first column, review
    counts written as text, company types spelled inconsistently, and some size bands typed into the age column."""
    rng = np.random.default_rng(seed)
    cols = {"Company_Name": [f"Company {i:03d}" for i in range(n)],
            "Company_Rating": rng.choice([3.1, 3.4, 3.6, 3.8, 3.9, 4.0, 4.1, 4.2, 4.4, 4.6], n),
            "Reviews": [f"({int(r)} reviews)" if r < 1000 else f"({r / 1000:.1f}k reviews)"
                        for r in rng.integers(5, 9000, n)],
            "Company_Type": rng.choice(["Private", "Public", "private", "PUBLIC ", "MNC", "Startup"], n),
            "Employee_Size": rng.choice(SIZES, n)}
    if with_age:
        cols["Company_Age"] = [f"{int(a)} years old" if i % 9 else rng.choice(SIZES)
                               for i, a in enumerate(rng.integers(2, 80, n))]
    if founded:
        cols["Founded_Year"] = rng.integers(1950, 2020, n)
    cols["Headquarters"] = rng.choice(["Bengaluru", "Mumbai", "Pune", "Delhi"], n)
    buf = io.StringIO()
    pd.DataFrame(cols).to_csv(buf, index=True)
    return buf.getvalue().encode()


def frame(raw: bytes, tmp_path) -> pd.DataFrame:
    p = tmp_path / "companies.csv"
    p.write_bytes(raw)
    return load_table(str(p))


BRIEF = ("Create an interactive **Company Ratings & Workforce Insights Dashboard** using the Ambition Box dataset. "
         "Include these sections: 1. **Overview KPIs:** Total companies, average company rating, total reviews, "
         "companies rated 4.0+, and highest-rated company. 2. **Ratings Analysis:** Rating distribution, top 10 and "
         "bottom 10 companies, and relationship between ratings and review counts. 3. **Company Type:** Compare "
         "Private vs Public companies by average rating and company count. 4. **Workforce Insights:** Compare ratings "
         "across employee-size categories. Identify which size groups have the highest average ratings. 5. **Company "
         "Age:** Analyze how company age relates to ratings. 6. **Company Explorer:** An interactive company table with "
         "filters. Data cleaning: - Convert the review strings into numbers. - Remove the Unnamed index column. - Clean "
         "inconsistent company type and age values. - Keep missing values as Unknown. Use KPI cards, bar charts, "
         "distribution charts and sortable tables. Add a brief data-backed insight below each visualization.")
FIVE = ("Build a dashboard with these charts:\n- Rating distribution\n- Private vs Public company comparison\n"
        "- Employee size vs average rating\n- Company age vs rating\n- Top 10 and bottom 10 companies by rating")


# ------------------------------------------------------------------------------- the published dashboard --

CODE = {"reasoning": "r", "formula_explanation": "count and mean", "code": (
    'import pandas as pd, json\n'
    'df = pd.read_csv("/workspace/data/input.csv")\n'
    'out = {"total_companies": int(len(df)), "average_rating": float(df.Company_Rating.mean())}\n'
    'print("RESULT_JSON:" + json.dumps(out))\n')}
PLAN = {"reasoning": "r", "steps": [{"id": 1, "description": "Count companies and average rating", "goal": "KPIs"},
                                    {"id": 2, "description": "Same figures, checked", "goal": "KPIs"}]}
REVIEW = {"verdict": "verified", "confidence": 0.9, "issues": [], "summary": "Recomputed."}
# what the writer model did in the reported defect: KPI cards and a narrative, no chart
KPIS_ONLY = {"kpis": [{"label": "Total companies", "value": "120", "source_step_index": 0}], "charts": [],
             "narrative": "There are 120 companies."}
PIPELINE = {"submit_triage": {"is_analyzable": True, "reason": "", "suggestions": []}, "submit_plan": PLAN,
            "submit_code": CODE, "submit_verification_code": {"what_it_checks": "totals", "code": CODE["code"]},
            "submit_review": REVIEW, "compile_dashboard": KPIS_ONLY}


def analyse(client, ws, question: str) -> NS:
    created = ask(client, ws, question)
    run_job(created["job_id"])
    dash = client.get(f"/api/questions/{created['question_id']}/dashboard", headers=ws["h"])
    return NS(job=job_row(created["job_id"]), question=question_row(created["question_id"]),
              dashboard=dash.json() if dash.status_code == 200 else None, ids=created)


@pytest.fixture
def company_ws(client):
    return workspace(client, companies(), "companies.csv")


def _run(client, ws, providers, path: str, question: str) -> NS:
    if path == "model":
        providers(Gemini(daily_quota, PIPELINE), Llama(llama_429, PIPELINE))
    else:
        providers(Gemini(daily_quota), Llama(llama_429))            # no model can be reached: the fallback path
    run = analyse(client, ws, question)
    assert run.job.state == "succeeded", run.question.error
    assert run.dashboard is not None
    return run


def _chart(dash: dict, text: str) -> dict:
    hits = [c for c in dash["charts"] if text.lower() in (c.get("requested") or "").lower()]
    assert len(hits) == 1, [(c.get("requested"), c["title"]) for c in dash["charts"]]
    return hits[0]


def _xy(chart: dict) -> dict:
    t = chart["plotly_json"]["data"][0]
    return dict(zip(t["x"], t["y"]))


# 1, 3, 9 -- five named charts, each built, each value equal to pandas; KPI cards do not stand in for any of them
@pytest.mark.parametrize("path", ["model", "fallback"])
def test_a_dashboard_with_five_named_charts_publishes_all_five_with_pandas_values(client, providers, tmp_path, path):
    raw = companies(founded=True, with_age=False)
    ws = workspace(client, raw, "companies.csv")
    run = _run(client, ws, providers, path, FIVE)
    dash, df = run.dashboard, frame(raw, tmp_path)
    assert dash["completeness"] == {"requested": 5, "generated": 5, "complete": True, "missing": []}
    assert [c["request_id"] for c in dash["charts"]] == ["r1", "r2", "r3", "r4", "r5"]
    assert all(c["evidence_status"] in ("verified", "verified_with_caveats") for c in dash["charts"])
    if path == "model":
        assert [k["label"] for k in dash["kpis"]] == ["Total companies"]       # the writer's cards are kept ...
    assert len(dash["charts"]) == 5                                            # ... and are not counted as charts

    rating = df["Company_Rating"]
    dist = _chart(dash, "Rating distribution")
    assert dist["kind"] == "histogram"
    assert _xy(dist) == {float(k): int(v) for k, v in rating.value_counts().sort_index().items()}

    typ = df["Company_Type"].str.strip().str.lower()
    cmp_ = _chart(dash, "Private vs Public")
    want = {t: rating[typ == t].mean() for t in ("private", "public")}
    got = {k.lower(): v for k, v in _xy(cmp_).items()}
    assert got.keys() == want.keys() and all(got[k] == pytest.approx(want[k]) for k in want)
    assert "MNC" not in json.dumps(cmp_["plotly_json"]), "only the two compared groups"

    size = _chart(dash, "Employee size vs average rating")
    assert size["kind"] == "bar"
    want = df.groupby("Employee_Size")["Company_Rating"].mean()
    assert _xy(size) == pytest.approx(want.to_dict())

    age = _chart(dash, "Company age vs rating")
    pts = age["plotly_json"]["data"][0]
    this_year = pd.Timestamp.today().year
    assert age["kind"] == "scatter" and "Founded_Year" in json.dumps(age["plotly_json"]["layout"])
    assert sorted(zip(pts["x"], pts["y"])) == sorted(zip((this_year - df["Founded_Year"]).astype(float),
                                                         rating.astype(float)))

    rank = _chart(dash, "Top 10 and bottom 10")
    top, bottom = rank["plotly_json"]["data"]
    order = df.sort_values(["Company_Rating", "Company_Name"], ascending=[False, True])
    assert top["y"][::-1] == order["Company_Name"].head(10).tolist()
    assert bottom["y"][::-1] == order["Company_Name"].tail(10).iloc[::-1].tolist()


# 4, 10 -- a chart the data cannot support is named, explained, and the dashboard is not complete
@pytest.mark.parametrize("path", ["model", "fallback"])
def test_a_chart_the_data_cannot_support_is_explained_and_the_dashboard_is_incomplete(client, providers, path):
    ws = workspace(client, companies(with_age=False), "companies.csv")       # no age, no founding year
    run = _run(client, ws, providers, path, FIVE)
    dash = run.dashboard
    c = dash["completeness"]
    assert c["requested"] == 5 and c["generated"] == 4 and c["complete"] is False
    (missing,) = c["missing"]
    assert missing["text"] == "Company age vs rating" and missing["status"] == "unsupported"
    assert "founding year" in missing["reason"] and "age" in missing["reason"]
    assert "Dashboard incomplete: 4 of 5 requested charts were built" in dash["verification_summary"]
    assert "Company age vs rating" in dash["verification_summary"]
    assert dash["verdict_state"] != "VERIFIED", "an incomplete dashboard is never shown as fully verified"
    assert not any(re.search(r"\bage\b", ch.get("requested") or "", re.I) for ch in dash["charts"])


def test_the_long_brief_builds_its_six_sections_charts_and_skips_kpis_and_instructions(tmp_path):
    df = frame(companies(), tmp_path)
    reqs = R.extract(BRIEF, df)
    assert [(r.kind, r.measure, r.measure2, r.dimension) for r in reqs] == [
        ("histogram", "Company_Rating", None, None),
        ("ranking", "Company_Rating", None, "Company_Name"),          # the measure comes from "Ratings Analysis"
        ("scatter", "Reviews", "Company_Rating", None),
        ("bar", "Company_Rating", None, "Company_Type"),
        ("bar", "Company_Rating", None, "Employee_Size"),
        ("scatter", "Company_Rating", "Company_Age", None),
        ("table", None, None, "Company_Name")]
    assert reqs[3].values and {v.lower() for v in reqs[3].values} == {"private", "public"} and reqs[3].extra_count
    # the "Overview KPIs" items, the cleaning rules and "Use KPI cards, bar charts ..." are not charts
    assert not any(re.search(r"total companies|remove|unnamed|insight|kpi cards", r.text, re.I) for r in reqs)


# 2 -- charts the analysis chose on its own do not replace, or sit beside, the charts the user named
def test_charts_the_analysis_chose_do_not_replace_the_requested_ones(tmp_path):
    df = frame(companies(), tmp_path)
    step_chart = {"title": "Revenue by month", "element_id": "step-chart", "step_index": 1,
                  "plotly_json": {"data": [{"type": "bar", "x": ["a"], "y": [1]}]}}
    step_record = {"element_id": "step-chart", "claim_type": "chart", "status": "verified", "checks": []}
    kpi_record = {"element_id": "kpi-1", "claim_type": "kpi", "status": "verified", "checks": []}
    charts, records, reqs, summary = R.reconcile("Dashboard: rating distribution and a pie chart of company type",
                                                 df, [step_chart], [step_record, kpi_record], {})
    assert [c["request_id"] for c in charts] == ["r1", "r2"] and "step-chart" not in {c["element_id"] for c in charts}
    assert kpi_record in records and step_record not in records
    assert charts[1]["kind"] == "pie" and charts[1]["plotly_json"]["data"][0]["type"] == "pie"
    assert summary == ""
    # with no chart named, the analysis keeps its own charts: nothing is invented
    assert R.reconcile("What is the average rating by company type?", df, [step_chart], [step_record], {})[0] == [step_chart]


# 5 -- a chart without a named type gets one that fits its data; a named type is kept
@pytest.mark.parametrize("words,kind", [
    ("Employee size vs average rating", "bar"), ("relationship between ratings and review counts", "scatter"),
    ("Rating distribution", "histogram"), ("a pie chart of company type", "pie"),
    ("average rating by employee size as a line chart", "line"), ("box plot of rating by company type", "box"),
    ("number of companies by headquarters", "bar")])
def test_the_chart_type_is_chosen_from_the_data_unless_the_user_named_one(tmp_path, words, kind):
    df = frame(companies(), tmp_path)
    (req,) = R.extract("Dashboard with: " + words, df)
    assert req.kind == kind and req.status == "pending"
    entry = R.build(req, df)
    ok, detail = R.recheck(entry, df)
    assert ok, detail


# 8 -- a ranking uses the value the user named, or asks which one
def test_a_ranking_uses_the_requested_metric_or_asks_for_one(tmp_path):
    df = frame(companies(), tmp_path)
    (req,) = R.extract("Dashboard: top 5 and bottom 5 companies by reviews", df)
    assert (req.kind, req.measure, req.top, req.bottom) == ("ranking", "Reviews", 5, 5)
    entry = R.build(req, df)
    top, bottom = entry["plotly_json"]["data"]
    reviews = df["Reviews"].astype(float)                 # the upload already read "(3.9k reviews)" as 3,900
    order = df.assign(r=reviews).sort_values(["r", "Company_Name"], ascending=[False, True])
    assert top["y"][::-1] == order["Company_Name"].head(5).tolist()
    assert top["x"][::-1] == pytest.approx(order["r"].head(5).tolist())
    assert bottom["y"][::-1] == order["Company_Name"].tail(5).iloc[::-1].tolist()
    (ask_,) = R.extract("Dashboard: top 10 companies chart", df)
    assert ask_.status == "needs_input" and "which value to rank by" in ask_.reason and "`Company_Rating`" in ask_.reason


# 6, 7 -- follow-ups change only what they name; KPIs, narrative and the other charts stay as they were
# An ordinary follow-up is answered by the chat path (app/chat.py): its answer and the independent check are scripted,
# and the local analyst model is ruled out, so the test runs the same way with or without a model server on the machine.
CHAT = {"submit_answer": {"answer": "This dashboard shows the average company rating by employee size and by company age.",
                          "sources": ["Charts"], "needs_new_analysis": False, "suggested_question": ""},
        "submit_check": {"supported": True, "unsupported_claims": []}}


def test_follow_ups_add_change_and_remove_one_chart_and_keep_the_rest(client, providers, tmp_path, monkeypatch):
    from app import chat
    monkeypatch.setattr(chat, "_local_url", lambda: None)
    raw = companies()
    ws = workspace(client, raw, "companies.csv")
    run = _run(client, ws, providers, "model", "Dashboard: employee size vs average rating, and company age vs rating")
    providers(Gemini(daily_quota, {**PIPELINE, **CHAT}), Llama(llama_429, {**PIPELINE, **CHAT}))
    qid, df = run.ids["question_id"], frame(raw, tmp_path)
    before = run.dashboard
    assert [c["request_id"] for c in before["charts"]] == ["r1", "r2"]

    def say(message):
        r = client.post(f"/api/questions/{qid}/chat", json={"message": message, "history": []}, headers=ws["h"])
        assert r.status_code == 200, r.text
        return r.json(), client.get(f"/api/questions/{qid}/dashboard", headers=ws["h"]).json()

    reply, dash = say("Add a rating distribution chart")
    assert reply["dashboard_changed"] and "Added" in reply["answer"]
    assert [c["element_id"] for c in dash["charts"][:2]] == [c["element_id"] for c in before["charts"]]
    assert dash["kpis"] == before["kpis"] and dash["narrative"] == before["narrative"]
    assert _xy(dash["charts"][2]) == {float(k): int(v) for k, v in df["Company_Rating"].value_counts().sort_index().items()}

    reply, dash = say("Also compare private and public companies")
    assert reply["dashboard_changed"] and len(dash["charts"]) == 4
    assert {k.lower() for k in _xy(dash["charts"][3])} == {"private", "public"}

    reply, dash = say("Change the employee size chart to a line chart")
    assert reply["dashboard_changed"]
    changed = dash["charts"][0]
    assert changed["kind"] == "line" and changed["plotly_json"]["data"][0]["type"] == "scatter"
    assert changed["element_id"] == before["charts"][0]["element_id"]
    assert _xy(changed) == pytest.approx(df.groupby("Employee_Size")["Company_Rating"].mean().to_dict())
    reply, unchanged = say("What is this?")                                # an ordinary question changes nothing
    assert not reply.get("dashboard_changed") and reply["answer"] == CHAT["submit_answer"]["answer"]
    assert unchanged["charts"] == dash["charts"]

    reply, dash = say("Remove the company age chart")
    assert reply["dashboard_changed"] and "Removed" in reply["answer"]
    assert len(dash["charts"]) == 3 and not any(re.search(r"\bage\b", c["title"], re.I) for c in dash["charts"])
    assert dash["kpis"] == before["kpis"] and dash["narrative"] == before["narrative"]
    assert dash["completeness"]["complete"] is True, "a chart removed by the user is no longer a missing one"

    reply, dash2 = say("Remove the revenue chart")
    assert not reply["dashboard_changed"] and "Nothing was changed" in reply["answer"] and dash2["charts"] == dash["charts"]
    reply, _ = say("Add a chart of office locations by parking spaces")
    assert not reply["dashboard_changed"] and "No chart was added" in reply["answer"]


# 6 -- the cleaning the brief asks for: an exported index is not a column; a real id is
def test_an_exported_index_column_is_dropped_and_a_real_one_is_kept(tmp_path):
    df = frame(companies(), tmp_path)
    assert list(df.columns) == ["Company_Name", "Company_Rating", "Reviews", "Company_Type", "Employee_Size",
                                "Company_Age", "Headquarters"]
    assert any("row numbers" in n for n in df.attrs["ingestion"]["notes"])
    p = tmp_path / "ids.csv"
    p.write_text("id,score\n1,5\n2,6\n3,7\n")
    assert list(load_table(str(p)).columns) == ["id", "score"]                # a named column is data
    p.write_text(",score\n7,5\n3,6\n9,7\n")
    assert len(load_table(str(p)).columns) == 2                              # not row numbers: kept (as column_1)


def test_size_bands_typed_into_an_age_column_are_not_read_as_ages(tmp_path):
    df = frame(companies(), tmp_path)
    (req,) = R.extract("Dashboard: company age vs rating", df)
    entry = R.build(req, df)
    ages = entry["plotly_json"]["data"][0]["x"]
    raw = df["Company_Age"].astype(str)
    assert len(ages) == int(raw.str.fullmatch(r"\d+ years old").sum())
    assert any("not numbers" in n and "51-200" in n for n in entry["notes"])
