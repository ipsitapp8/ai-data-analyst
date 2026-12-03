# Silt: Complete Technical Audit & University Viva Guide

> **Audit basis.** This guide was written on 2026-12-03 from branch `fix/rca-completion-final` at commit `d3f7fc91`, with a clean working tree apart from the untracked `.venv311/` and `silt-targeted-patch.zip`. I read the code, configuration, training data and evaluation reports directly. Every claim is labelled where it matters:
> - **[Verified]**: read in code or config, or reproduced by running code read-only.
> - **[Measured]**: a number from a saved evaluation report or test run.
> - **[Not verified]**: I could not confirm it from the repository.
> - **[Recommendation]**: a future idea, not implemented.
>
> No code was changed while writing it.

---

## Table of contents

1. [Project overview & architecture](#part-1-project-overview--architecture)
2. [Data ingestion & preparation](#part-2-data-ingestion--preparation)
3. [Dashboards](#part-3-dashboards)
4. [Analysis engine (Analyses page)](#part-4-analysis-engine-analyses-page)
5. [What-If scenarios](#part-5-what-if-scenarios)
6. [Root-cause analysis (RCA)](#part-6-root-cause-analysis-rca)
7. [Copilot & the fine-tuned local model](#part-7-copilot--the-fine-tuned-local-model)
8. [Predictive ML & forecasting](#part-8-predictive-ml--forecasting)
9. [Verification & trust](#part-9-verification--trust)
10. [Database, backend & API](#part-10-database-backend--api)
11. [Security, scalability & deployment](#part-11-security-scalability--deployment)
12. [40+ critical professor questions](#part-12-critical-professor-questions)
13. [Glossary & cheat sheet](#part-13-glossary--cheat-sheet)
14. [Honest limitations & roadmap](#part-14-honest-limitations--roadmap)
15. [Final revision guide & mock viva](#part-15-final-revision-guide--mock-viva)

---

# Part 1: Project overview & architecture

## 1.1 What Silt is (one paragraph)

Silt is an AI data-analyst web application. A user uploads a CSV or Excel file and can then:
- ask analytical questions in plain English (**Analyses**);
- get a **Dashboard** of charts;
- run deterministic **What-If** scenarios;
- ask *why* a metric changed (**root-cause analysis**);
- chat with a **Copilot**.

The central design rule, repeated in the code and in the model's own system prompt, is **"You plan; the backend computes. Never write a number that a tool did not return."** Language models decide *what* to compute. Deterministic Python (pandas, numpy, scipy, scikit-learn) does the computing, and an independent check recomputes the results before they are labelled "verified".

> Hinglish one-liner: *"LLM sirf plan banata hai, number hamesha code se aata hai, aur phir doosra code usko dobara check karta hai."*

## 1.2 Verified technology stack

| Layer | Technology (version from requirements) | Where |
|---|---|---|
| Backend API | **FastAPI** 0.141.1, uvicorn, pydantic 2 | `backend/app/main.py`, `backend/app/routers/*` |
| ORM / migrations | **SQLAlchemy** 2.0.52, **Alembic** 1.19.2 | `backend/app/models.py`, `backend/alembic/` |
| Database | **SQLite** locally (`backend/data/app.db`); **PostgreSQL** with **pgvector** in production (Neon on Render; `pgvector/pgvector:pg16` on Vultr) | `backend/app/database.py` |
| Data / stats | pandas 2.3.3, numpy, **scipy** 1.17.1 | throughout |
| ML | **scikit-learn** 1.9.1 (Random Forest) | `backend/app/analyst/ml.py` |
| Charts | **Plotly** 6.9.0 (JSON figures), matplotlib | backend builds figures, frontend renders them |
| Agent workflow | **LangGraph** 1.2.11 | `backend/app/agents/graph.py` |
| Cloud LLMs | **Google Gemini** (`google-genai`, primary model `gemini-3.6-flash`); an **OpenAI-compatible** backup (Groq `openai/gpt-oss-120b` when only a Groq key is set) | `backend/app/config.py`, `backend/app/llm_gateway.py` |
| Local LLM | **Qwen3-4B-Instruct-2507 (4-bit MLX)** with two **LoRA** adapters, served by `mlx_lm server` 0.32.2 on Apple Silicon | `training/scripts/serve_analyst_hybrid.sh` |
| Embeddings / RAG | `gemini-embedding-001`, 768-dim, stored with pgvector | `backend/app/memory.py`, `config.py:224-228` |
| Scheduling | APScheduler (scheduled analyses) | `backend/app/scheduler*` (not opened in detail) |
| Auth | **bcrypt** hashing, **PyJWT** (HS256) | `backend/app/security.py` |
| Excel / PDF | openpyxl (Excel); **pypdf** (PDF text extraction for the Copilot's document Q&A) | `ingest.py`, `analyst/documents.py` |
| Frontend | **Streamlit** 1.62 (multi-page), requests, Authlib (Google sign-in) | `frontend/` |
| Marketing site | Next.js 16 + Tailwind v4, a static site named "DataSage" with no backend calls | `web/` |
| Deployment | Dockerfile (HF Spaces / Render single container), `render.yaml`, Vultr VM (Caddy + systemd + docker-compose Postgres) | repo root, `deploy/vultr/` |

## 1.3 Architecture diagram

```mermaid
flowchart LR
  U[User browser] -->|HTTP| ST[Streamlit frontend<br/>frontend/pages/*]
  ST -->|REST + JWT| API[FastAPI backend<br/>app/main.py + routers]
  API --> ING[Ingestion<br/>app/ingest.py]
  API --> AG[Analyses agent graph<br/>LangGraph: router→planner→executor→critic→compile→verify→publish]
  API --> CP[Copilot<br/>app/analyst/orchestrator.py]
  API --> WI[What-If engine<br/>scenarios / scenario_sim / scenario_solve / scenario_verify]
  API --> RC[Root cause<br/>investigator.py + root_cause.py]
  API --> JOB[Durable job queue<br/>app/jobs.py (DB table)]
  AG --> GW[LLM gateway<br/>deadline, fallback reserve, circuit breaker]
  GW --> GEM[Gemini (primary)]
  GW --> BK[Backup: Groq gpt-oss-120b]
  CP --> MLX[Local MLX server :8080<br/>Qwen3-4B + LoRA v4]
  CP --> MLX2[Local MLX server :8081<br/>Qwen3-4B + LoRA P1 decomposer]
  AG --> SB[Sandbox<br/>generated pandas code]
  API --> DB[(SQLite / Postgres + pgvector)]
  API --> FS[(DATA_DIR: uploads, documents)]
```

## 1.4 The three "AI" paths: an important distinction

| Path | Who plans | Who computes | Model |
|---|---|---|---|
| **Analyses** (agent graph) | Cloud LLM writes a plan and pandas code | The sandbox runs that code; the critic writes its *own* verification code | Gemini primary, backup Groq; the critic prefers the *other* family |
| **Copilot** (`/api/analyst/ask`) | Local fine-tuned Qwen3-4B emits a JSON tool plan, *or* deterministic rules | Fixed Python tools (`analyst/tools.py`): no generated code | Local MLX only; deterministic rules when it is down |
| **What-If / Dashboards / RCA** | Mostly deterministic parsing | Deterministic formulas and statistics | LLM only for narration and summaries |

> **Viva trap:** "Does the Copilot call Gemini?" The Copilot's planner (`analyst/planner.py: model_chat`) and decomposer call only the local OpenAI-compatible MLX endpoint (`ANALYST_MODEL_URL`, default `http://127.0.0.1:8080/v1`, `temperature=0.0`, `max_retries=0`, timeout `ANALYST_MODEL_TIMEOUT`=60 s). When that endpoint is unavailable, the **deterministic rule planner** answers. [Verified] (Other modules such as `app/chat.py` and `app/copilot.py` can use the cloud gateway; that path is separate from the analyst Copilot.)

---

# Part 2: Data ingestion & preparation

## 2.1 Upload flow

`POST /api/datasets/upload` → `_save_and_profile_upload` (`backend/app/main.py`):

1. **Extension check:** only `.csv`, `.xlsx` and `.xls` are accepted as datasets; anything else gets HTTP **400** "Only .csv, .xlsx and .xls files are supported as datasets." [Verified]
2. **Streaming size check:** the file is copied in 1 MB chunks. Above `MAX_UPLOAD_BYTES` (default **200 MB**, `config.py:186`) it returns HTTP **413**. [Verified]
3. **Safe filename:** `uuid4().hex + "_" + basename` inside `UPLOADS_DIR`, so there is no path traversal and no collisions. [Verified]
4. **Excel sheet:** an optional `sheet` parameter. A missing sheet gets 400 with the list of available sheets. [Verified]
5. **`ingest.read_table`** reads and validates the file (§2.2). An `IngestError` becomes a 400 with a plain-English reason.
6. **Normalisation:** if the file was Excel, used a non-comma delimiter, was not UTF-8, or had structural fixes, the cleaned frame is re-saved as a standard **UTF-8 comma CSV**, so every downstream module reads one format. [Verified]
7. **Profiling:** `load_and_profile_csv` → `profile_dataframe` (`app/profiling.py`) computes row/column counts and per-column type and statistics.
8. **Duplicate upload detection:** a SHA-256 of the stored file (`provenance.file_sha256`) is compared with the latest version of any same-named dataset in the team. On a match the new copy is deleted and the existing dataset is returned with `already_existed = True`. [Verified]
9. **Persist:** a `Dataset` row plus a `DatasetVersion` row (`add_version`) holding `content_sha256`. Re-uploading changed data creates a **new version**, which is what data-quality drift compares against.

PDFs are **not datasets**. `POST /api/analyst/documents` stores a PDF (max **25 MB**) under `DATA_DIR/analyst_documents/<team>/<id>.pdf`. Text is extracted per page with `pypdf.PdfReader`. Pages with under 25 characters are reported as scanned (no OCR available). Answers quote passages with page numbers. "A document is not a dataset: it is never fed to statistics or machine learning." [Verified, `analyst/documents.py`]

## 2.2 What `read_table` detects (`backend/app/ingest.py`)

| Problem | What Silt does | Verified |
|---|---|---|
| Encoding | UTF-8 (with or without BOM), UTF-16 (BOM), else Windows-1252 / Latin-1, and reports it when not UTF-8 | ✔ |
| Delimiter | Tries `,` `;` tab `\|` and picks the one that splits lines into the same number of fields **most consistently** | ✔ |
| Decimal comma | "3,5" in a `;`-separated file is read as 3.5 (detected from values, reported) | ✔ |
| Header | A first row of numbers is treated as data, not names: names are generated and the change reported | ✔ |
| Bad lines | Rows with the wrong field count are **skipped and counted**, never silently merged | ✔ |
| Numbers as text | "$1,200", "12%", "1 200" are converted **when nearly all values parse**, and reported | ✔ |
| Dates | Text columns whose values are dates are parsed | ✔ |
| Exported index | An unnamed first column holding exactly 0..n−1 or 1..n is **dropped** (`_is_exported_index`), with a note | ✔ (reproduced on `Ambition Box.csv`) |
| Invalid result | A single column whose name still contains another delimiter, no data rows, or mostly unparseable rows raise `IngestError` | ✔ |
| Excel header not on row 1 | Located per sheet | ✔ (docstring and code path; not separately tested by me) |

**Reproduced example:** `Ambition Box.csv` loads as **4,468 rows × 7 columns**, UTF-8, comma-delimited. Note produced: *"The first column had no name and held only the row numbers 0, 1, 2, … (an index saved with the file); it was dropped."* Columns: `name, rating, review, company_type, Head_Quarters, Company_Age, No_of_Employee`.

## 2.3 Raw vs cleaned vs schema vs profile vs analytical data

| Term | Meaning in Silt |
|---|---|
| **Raw data** | The uploaded bytes, kept on disk under `UPLOADS_DIR` with a SHA-256 fingerprint |
| **Cleaned data** | The output of `read_table`: correct encoding and delimiter, index dropped, text-numbers converted; stored as a normalised UTF-8 CSV |
| **Schema** | Column names plus types (numeric, categorical, datetime) and sample values; this is what the LLM sees (e.g. `- rating (numeric)`) |
| **Profile** | `profile_json`: per-column statistics, missing counts, ingestion report and notes; stored on the `Dataset` and the version |
| **Semantic roles** | `analyst/semantics.py` assigns each column a role (identifier, datetime, year, flag, amount, rate, count, measurement, constant) **with evidence and a confidence**; "Names alone never decide a role when the values contradict them" |
| **Analytical data** | The scoped subset a question actually uses (filters, time window, one logical table of a multi-table sheet) |

## 2.4 Missing values & duplicates

- **Missing values** are counted per column in the profile and overview. They are *not* globally imputed at ingestion. Each method handles them: statistics drop NaN pairwise, and the Random Forest uses `SimpleImputer` (median for numbers, most frequent for categories) inside its pipeline. [Verified]
- **Duplicate rows** are counted with `df.duplicated()` and reported as a data-quality issue, e.g. "N duplicated rows (x%)". They are **not removed automatically**. The Copilot may *offer* "exclude duplicates" as a follow-up action (`conversation.py` offers). [Verified]
- **Data-quality snapshots** (`app/data_quality.py`) are taken per version and cover schema changes, missing, duplicates (warn 1%, high 10%), range, staleness and distribution drift. **Numeric drift needs two signals: PSI above threshold AND a Kolmogorov–Smirnov test rejecting at 1%.** [Verified]

## 2.5 Viva Q&A: ingestion

1. **How do you detect the delimiter?** Each candidate (`,` `;` tab `|`) is tried, and the one that gives the most consistent number of fields per line wins. It is reported to the user.
2. **What if the file is Windows-1252?** UTF-8 decoding is tried first, then UTF-16 by BOM, then Windows-1252 / Latin-1. The encoding is reported.
3. **How do you know the first row is a header?** If the first row is numbers, it is data. Names are generated and the change is reported.
4. **What happens to malformed rows?** They are skipped and counted, never merged silently.
5. **"$1,200" in a column: is it a string?** It is converted to a number when nearly all values parse, and reported.
6. **What is an exported index column?** An unnamed first column that equals 0..n−1 or 1..n. It is dropped with a note.
7. **Do you impute missing values at upload?** No. Each analysis handles them explicitly (e.g. RF median or mode imputation inside the pipeline).
8. **Do you delete duplicates?** No, they are reported. Deleting data silently would change results without consent.
9. **Max upload size?** 200 MB by default (`MAX_UPLOAD_BYTES`), enforced while streaming, with HTTP 413.
10. **Can I upload a PDF as a dataset?** No. PDFs are documents for quoted Q&A with page numbers, never statistics.
11. **Scanned PDF?** Pages with too little text are reported as scanned. OCR is not available.
12. **Why re-save as CSV?** So every downstream module reads one canonical format.
13. **Same file uploaded twice?** The SHA-256 matches and the existing dataset is returned with `already_existed`.
14. **Changed file with the same name?** It becomes a new `DatasetVersion`, and drift checks compare versions.
15. **How are column types decided?** pandas parsing plus numeric-text conversion, then semantic roles from values *and* names with a confidence score.

---

# Part 3: Dashboards

## 3.1 Pipeline

A dashboard is produced by the same LangGraph run as an analysis (Part 4). The final `publish` node calls `publish_dashboard` (`app/agents/dashboard.py`).

## 3.2 The requested-chart system (commit `d3f7fc91`)

**Root cause it fixed:** previously the dashboard showed whatever charts the agent's analysis steps happened to produce. A user who asked for "a pie chart of company type and a histogram of rating" might get different charts, with no statement that anything was missing.

**Design** (`backend/app/dashboard_requests.py`):

```mermaid
flowchart TD
  Q[User question] --> W{wants_charts?<br/>visual-word regex}
  W -- no --> OLD[Agent chooses charts<br/>old behaviour]
  W -- yes --> IT[_items: split on numbers, bullets,<br/>sentences, commas, 'and a <chart>']
  IT --> P[parse_item: kind, measure, measure2,<br/>dimension, agg, top/bottom, values]
  P --> S[Schema.columns_in: distinctive-token<br/>matching against real columns]
  S --> B[build: deterministic pandas → Plotly JSON]
  B --> R[recheck: plain-Python recomputation]
  R --> V[verification record per chart:<br/>artifact_validated, provenance, independent_recomputation]
  V --> C[completeness record:<br/>FAIL if a build failed, NOT_RUN if unsupported]
  C --> D[Dashboard = exactly the requested charts<br/>+ 'Dashboard incomplete…' if any missing]
```

Key behaviours [Verified in code and 17 tests in `backend/tests/test_dashboard_requested_charts.py`]:
- **Chart kinds:** bar, line, pie, box, scatter (Pearson r note, at most 5,000 points), histogram (one bar per value if there are 12 or fewer distinct values, else `np.histogram` with Sturges-like bins capped at 30), ranking (mean per entity, sorted), table (up to 2,000 rows, 500 shown in the figure), and a derived **age = as-of year − founding year**. Grouped bars are capped at 40, with an optional count on a second y-axis.
- **Numbers stored as text** are read by `numeric()` (k/m/b suffixes). Bands such as "51-200" and "10000+" are rejected as numbers.
- **Label merging:** `labels()` merges case and spacing variants under the most common spelling.
- **When requests exist, the dashboard is exactly those charts.** Agent step charts and their records are dropped, so the dashboard's verdict covers only what is shown.
- **Missing column:** the request is marked `unsupported` with a reason, e.g. *"No column in the dataset matches 'company size'."* The summary is prefixed "Dashboard incomplete…" and the page shows a warning listing each missing chart and why. The completeness check gives **NOT_RUN** for unsupported and **FAIL** for a failed build, so the dashboard cannot be "verified".
- **Follow-up edits** ("add a pie chart of X", "remove the histogram", "change the bar to a line") are parsed by `edit_command` and applied in place by `routers/chat.py:_edit_dashboard`. The verdict is recomputed with `combine_verdict` and audit entries are written. The chat shows a "Dashboard updated" badge.
- **Storage:** `Dashboard.chart_requests_json` (an additive SQLite column, plus Alembic revision `a7c9e1f3b5d2` for Postgres).

## 3.3 Real trace on the company dataset (`Ambition Box.csv`, read-only)

Request (8 numbered lines):
```
1. Average rating by company type (bar chart)
2. Histogram of rating
3. Pie chart of company type
4. Scatter plot of rating vs review
5. Table of the top 10 companies by rating
6. Average rating by headquarters
7. Company age distribution
8. Bar chart of average salary by city
```

| # | Parsed as | Outcome |
|---|---|---|
| 1 | bar, mean(rating) by `company_type` | ✔ correct |
| 2 | histogram(rating) | ✔ correct |
| 3 | pie by `company_type` | ✔ correct |
| 4 | **bar**, mean(rating) by `review` | ✖ **defect**: the scatter was silently turned into a bar (see below) |
| 5 | ranking, top 10 `name` by rating | ✔ correct |
| 6 | parsed as histogram(rating), then **de-duplicated away** | ✖ **defect**: the request disappeared without a "missing" note |
| 7 | histogram(`Company_Age`) | ✔ correct ("53 years old" is read as a number) |
| 8 | unsupported: "No column in the dataset matches 'salary city'." | ✔ honest: the dataset has no salary |

### Defects found during this audit (not fixed, because this was a documentation-only task)

1. **An unmatched grouping becomes a histogram.** "Average rating by headquarters" (the column is `Head_Quarters`) and "bar chart of average rating by industry" (there is no industry column) both parse to *histogram(rating)*. They are not marked unsupported. Because `extract()` de-duplicates identical pending requests (`_same`), such an item can vanish entirely when the user also asked for a real histogram. "Average rating by **Head Quarters**" (two words) does match correctly. This breaks the promise "say which could not be built" for this case.
2. **Scatter against a text-encoded number.** `review` holds values like "(26.3k Reviews)". `numeric()` does not parse the parenthesised and worded form, so `review` is not numeric, and the scatter request is downgraded to a bar grouped by `review`.
3. **Inline numbering on one line.** "1. a bar chart … 2. a histogram …" written on one line splits correctly, but it hits defect 1 for items whose grouping is unknown.

> **How to say this in the viva:** "Our audit reproduced two parser gaps on the real dataset. They are listed as known limitations, with the fix noted: report an unmatched grouping as unsupported instead of falling back, and extend the numeric reader to '(26.3k Reviews)'."

## 3.4 Dashboard Q&A (20+)

1. **How does Silt know which charts I asked for?** A deterministic parser (`dashboard_requests.extract`) splits the question into items and reads chart kind, measure, grouping, aggregation and top-N against the real column names. It uses no LLM.
2. **Why not let the LLM pick the charts?** LLM output varies and can ignore a request. A parser plus a completeness check makes "every requested chart is present or explicitly missing" testable.
3. **What if a column doesn't exist?** The chart is marked unsupported with the reason, the dashboard says "incomplete", and its verdict cannot be verified. (Exception: defect 1 above.)
4. **How are columns matched?** Distinctive tokens. A token found in 40% or more of column names is treated as generic, so matching relies on the distinctive words.
5. **How is each chart verified?** `recheck()` recomputes the plotted values in plain Python and compares them. Three required checks: the artifact is valid, provenance (dataset fingerprint), and independent recomputation.
6. **What makes a dashboard "unverified"?** Any required check FAIL, including a failed build in the completeness record.
7. **What does "verified with caveats" mean?** No required check failed, but something did not run or only warned (e.g. an unsupported chart gives NOT_RUN).
8. **Histogram bins?** One bar per value if there are 12 or fewer distinct values, else numpy histogram bins (Sturges-like), capped at 30.
9. **Why cap bars at 40?** Readability. The note says what was cut.
10. **Scatter with 100k points?** Sampled to at most 5,000 points. The Pearson r is computed and shown as a note.
11. **"10000+" employees: is that a number?** No. Bands are rejected as numbers, because treating "10000+" as 10000 would be invented precision.
12. **How do follow-up edits work?** `edit_command` detects add, change or remove, and `_edit_dashboard` modifies the stored charts, recomputes the verdict and writes an audit entry.
13. **Where are requests stored?** `dashboards.chart_requests_json`.
14. **Why both an additive column and Alembic?** SQLite dev databases use `create_all` plus `_ADDITIVE_COLUMNS` at startup. Postgres uses `alembic upgrade head`. The two paths are mutually exclusive.
15. **Was the migration tested?** Yes, on a throwaway Postgres: upgrade, downgrade, upgrade, then a repeat run, for this revision only.
16. **Derived age?** If a founding-year column exists, age = as-of year − founding year, and the chart says so.
17. **Merged labels?** "Mumbai" and "mumbai " are merged under the most common spelling.
18. **Interactive table?** Yes: a text filter plus up to 3 multiselect filters on the Dashboards page.
19. **What happens to the agent's own charts when I request charts?** They are dropped from the dashboard so the verdict covers only what is shown.
20. **Can a dashboard show a chart that failed its recheck?** It is shown, but the record fails and the dashboard becomes UNVERIFIED.
21. **Known gap?** Unmatched groupings fall back to a histogram (§3.3).
22. **Tests?** 17 backend tests and 1 frontend page test. Full suite at `d3f7fc91`: **4,663 passed, 19 skipped**. [Measured in this session]

---

# Part 4: Analysis engine (Analyses page)

## 4.1 Pipeline (LangGraph, `backend/app/agents/graph.py`)

```mermaid
flowchart LR
  R[router] -->|ambiguous| CL[clarify]
  R -->|simple| F[fast path]
  R -->|why did X change| RC[root_cause / investigate]
  R -->|A vs B| CMP[comparison]
  R -->|hypothesis| HY[hypothesis engine]
  R -->|open inquiry| INQ[inquiry]
  R -->|otherwise| T[triage] --> P[planner]
  P --> E[executor<br/>sandbox code, ≤ MAX_EXECUTOR_RETRIES=3]
  E --> C[critic<br/>own verification code,<br/>other model family]
  C -->|revise ≤ MAX_CRITIC_REVISIONS=1| P
  C --> CO[compile] --> V[verify<br/>deterministic checks] --> PUB[publish<br/>dashboard + evidence]
  R -->|no model reachable| OFF[offline node]
```

- **Planner** (Gemini primary): writes a step plan. It is given retrieved context from similar past analyses (RAG over `AnalysisMemory`, `gemini-embedding-001`, 768-dim), marked as context only. "The Planner is told to recompute from the data, and the Critic never sees it, so an old number cannot vouch for a new one."
- **Executor:** generates pandas code and runs it in the sandbox. It retries up to 3 times on errors.
- **Critic:** "an independent verifier with its own sandbox context". It writes its own verification code against the raw data and prefers a **different model family** from the planner.
- **Verify** (`app/verification.py`): deterministic checks that produce evidence records.
- **Jobs:** long runs go through a **durable job queue stored in a DB table** (`app/jobs.py`). States: `queued → running → succeeded | failed | cancelled | timed_out`. Claims use a compare-and-set update, leases are renewed, there is a per-team active-job limit, and submission is idempotent by key. No Redis or Celery is needed.

## 4.2 LLM gateway behaviour (`app/llm_gateway.py`, `config.py`)

- Per-request deadline **120 s**.
- Gemini request timeout **75 s**; backup (Llama/Groq slot) timeout **60 s**.
- **Fallback reserve 15 s:** a slow Gemini failure can never consume the time the backup needs. Gemini's attempt is capped at the remaining time minus 15 s (`Deadline.attempt_timeout(..., reserve=...)`).
- Minimum attempt 5 s, plus a circuit breaker (an open circuit skips a failing provider).
- Hybrid routing is **off** (`LLM_HYBRID_ROUTING_ENABLED=false`).
- Configured backup: the `.env` names `LLAMA_MODEL=Llama-4-Maverick…`, but with only a Groq key the backup actually served `openai/gpt-oss-120b`. [Verified by live probe in this session]

## 4.3 Example questions & which path takes them

| Question | Path |
|---|---|
| "How many rows and columns?" | fast path |
| "Why did revenue drop in March vs February?" | root_cause (investigator + root_cause.diagnose) |
| "Compare average rating of MNC vs Startup" | comparison (stats selector: Welch t-test etc.) |
| "Does company age affect rating?" | hypothesis / inquiry |
| "Build a dashboard with a pie of company type and a histogram of rating" | triage → planner → … → publish with requested charts |

The router's exact regex and classifier rules are **[Not verified]** line by line here. The node names come from `graph.py`.

## 4.4 UI detail (commit `dd9428e9`)

Long questions show a **short heading** (`theme.short_question(text, 120)`: first sentence if it fits, else cut at a word boundary with "…") and a **"Full question" expander**. The history list uses 64 characters.

## 4.5 Analysis Q&A (20+)

1. **Why LangGraph?** The workflow is a graph with conditional edges and loops (critic → planner revision). LangGraph gives explicit state, nodes and bounded cycles.
2. **What is in the state?** The question, dataset context, plan, code, execution logs, critic review and evidence records (`agents/state.py`).
3. **Why a separate critic?** The same model re-checking itself tends to repeat its mistakes. A separate context and a different model family catch different errors.
4. **How many revisions?** At most 1 critic revision and 3 executor retries (configurable), so a run always terminates.
5. **What if both LLMs are down?** The offline node gives a deterministic fallback. Such narratives can end up UNVERIFIED (known limitation).
6. **Is generated code safe?** In Docker, the subprocess sandbox is explicitly *not* a security boundary and refuses to run unless `SANDBOX_ALLOW_UNSAFE_SUBPROCESS=true`. On Vultr it runs in rootless Docker with `--network none`, `--read-only`, dropped capabilities and pids, memory and CPU limits.
7. **What is RAG used for?** Retrieving similar past dashboards as planning context, never as evidence.
8. **What if Gemini is slow?** The 15 s reserve guarantees the backup still gets time.
9. **Why durable jobs in the DB?** A single dependency, durability across restarts, exactly one owner via compare-and-set, and it works on SQLite and Postgres.
10. **What is idempotency here?** The same Idempotency-Key from the same team returns the first job and never starts a second run.
11. **Lease expiry?** A crashed worker's job goes back to `queued` if attempts remain and nothing was published.
12. **How is the final answer verified?** `verification.py` checks; any required FAIL → UNVERIFIED.
13. **Can the LLM invent a number in the narrative?** Narrative numbers are checked against computed evidence. Unsupported numbers cause failures or caveats (e.g. offline narratives quoting ingestion notes became UNVERIFIED).
14. **What is the fast path?** Simple descriptive questions answered without the full plan/critic loop.
15. **What is "triage"?** It classifies a general question before planning.
16. **Why is hybrid routing off?** It is a configuration choice. Gemini is primary and the backup is used on failure.
17. **What is the circuit breaker?** After repeated failures a provider is skipped for a hold period, instead of every request paying for timeouts.
18. **Long question display?** A short heading plus an expander, as in §4.4.
19. **Where are runs audited?** `AuditTrail`, `RunEvent`, `RunManifest`, `EvidenceRecord` tables.
20. **Scheduled analyses?** The `ScheduledAnalysis` table plus APScheduler. Details are [Not verified] beyond the model and the dependency.
21. **Can two users see each other's analyses?** No. Queries filter by team, and roles are derived server-side (`authz.py`).

---

# Part 5: What-If scenarios

## 5.1 What a scenario is

From `app/scenarios.py`: *"A scenario is arithmetic on stated inputs under stated assumptions. It is not a forecast: nothing here estimates how customers, costs or competitors would actually respond."* Every result is labelled `kind: "scenario"`, carries its formulas, and lists the assumptions the data does not support.

## 5.2 Built-in models (exact formulas from code)

**unit_economics**
```
revenue        = price × volume
variable_cost  = unit_cost × volume
gross_profit   = revenue − variable_cost
profit         = gross_profit − fixed_cost
margin_pct     = profit ÷ revenue × 100
volume responds to price ONLY via price_elasticity (default 0):
   new_volume = max(0, volume × (1 + elasticity × price_change))
```

**funnel**
```
orders            = visitors × conversion_rate
revenue           = orders × average_order_value
acquisition_cost  = visitors × cost_per_visitor
profit            = revenue − acquisition_cost
cost_per_order    = acquisition_cost ÷ orders
```

**Break-even (unit economics):** contribution per unit = price − unit_cost; break-even quantity = fixed_cost ÷ contribution; break-even revenue = quantity × price; safety margin % = (units − BE qty) ÷ units × 100. **Funnel break-even conversion** = cost_per_visitor ÷ AOV.

**Adjustments:** `pct` → base × (1 + v/100), and a fall below −100% is rejected; `abs` → base + v; `set` → v. **Validation:** no negative prices, rates within 0..1, impossible inputs rejected with a reason and never clamped silently.

There is also a **universal What-If** (`app/whatif/`, `whatif_bridge.py`) with templates for other domains (education, healthcare, travel, …). Its templates are **[Not verified]** in detail here.

## 5.3 Worked example (price ₹20, volume 1,000, unit cost ₹12, fixed ₹3,000)

| | Baseline | Price +10% (elasticity 0) | Price +10%, elasticity −1.5 (user assumption) |
|---|---|---|---|
| Price | 20 | 22 | 22 |
| Volume | 1,000 | 1,000 | 1,000 × (1 − 1.5 × 0.10) = **850** |
| Revenue | 20,000 | 22,000 | 18,700 |
| Variable cost | 12,000 | 12,000 | 10,200 |
| Gross profit | 8,000 | 10,000 | 8,500 |
| **Profit** | **5,000** | **7,000** (+2,000, +40%) | **5,500** |
| Margin | 25.0% | 31.8% | 29.4% |
| Break-even qty | 3,000 ÷ 8 = **375** | 3,000 ÷ 10 = **300** | 300 |
| Safety margin | 62.5% | 70.0% | 64.7% |

> Key insight: a 10% price rise gives **40%** more profit only *if volume doesn't change*. The elasticity column shows why that assumption matters, and Silt makes the user state it.

## 5.4 Natural-language parsing (`app/scenario_nl.py`)

The sentence is normalised and split into clauses. Each amount is classified as `pct` ("by 10%"), `pp` (percentage points, e.g. conversion +2 pp), `abs` ("+₹5"), `set` ("to ₹25"), or flagged `conflict`, `repeat` or `unclear_multiple`. An unclear amount is asked about, never guessed. Month spans ("March to May") are matched against **exact month names and abbreviations** (a bug where "decrease" matched "dec" was fixed in this branch).

## 5.5 Beyond one number

- **Sensitivity / Shapley contributions:** which input drove the change (the engine averages permutations; the verifier recomputes with the subset formula).
- **Monte Carlo** (`scenario_sim.py`): the user states a distribution per input (normal, uniform or triangular). A Gaussian copula handles correlation, draws are truncated to physical limits, and low/high are the **5th/95th percentiles** of the draws, which "are not guaranteed bounds". No uncertain input means the simulation is refused; default ranges are never invented.
- **Goal seek** (`scenario_solve.py`): solves for the input that reaches a target. The verifier confirms the solution and runs an independent bisection scan for missed solutions.

## 5.6 Verification (`app/scenario_verify.py`)

The results are recomputed *a second way, in plain Python* with its own copy of the formulas. Checked: the arithmetic, Shapley values, the sensitivity table, break-even, the simulation's draws and statistics, distributions and correlation, seed reproducibility, and goal-seek. **Not verified, and stated:** whether the user's inputs are realistic. "A check that did not run is never reported as passed."

## 5.7 Scenario vs forecast vs causal claim

| | Scenario | Forecast | Causal claim |
|---|---|---|---|
| Question | "If price were 22, what is profit?" | "What will next month be?" | "Raising price *causes* X" |
| Basis | Stated formula plus assumptions | Historical pattern (backtested) | Experiment or causal identification |
| Silt | ✔ What-If | ✔ `analyst/forecasting.py` | ✖ never claimed; RCA caps at "plausible contributor" |

## 5.8 What-If Q&A (20+)

1. **Is What-If machine learning?** No. It is deterministic arithmetic on stated formulas.
2. **Why is elasticity 0 by default?** The data cannot estimate it reliably, so the user must state it, and it is listed as an assumption.
3. **Price +10%: why does profit rise 40%?** Profit is a small difference of large numbers: +2,000 on a 5,000 base.
4. **Break-even formula?** Fixed cost ÷ (price − unit cost) = 3,000 ÷ 8 = 375 units.
5. **What if price < unit cost?** Contribution ≤ 0, so break-even is unreachable, and the result says so.
6. **pp vs %?** Conversion 5% "+2 pp" → 7%; "+2%" → 5.1%.
7. **Change by −150%?** Rejected: an input cannot fall by more than 100%.
8. **Conversion rate 1.3?** Rejected: rates must be within 0..1.
9. **How is it verified?** An independent plain-Python recomputation with separate formulas.
10. **Monte Carlo low/high?** The 5th and 95th percentiles of the simulation, not guarantees.
11. **Why a Gaussian copula?** To correlate inputs with different marginal distributions.
12. **Why truncate rather than clip?** Clipping piles probability mass at the limit. Truncation reports the mass that was cut.
13. **Seeds?** A seed reproduces a run, and reproducibility is a verified check.
14. **Shapley?** It fairly splits the output change among the changed inputs. The verifier uses the subset formula.
15. **Goal seek correctness?** The solution reaches the target, and a bisection scan confirms none were missed.
16. **Scenario vs forecast?** A scenario is conditional arithmetic. A forecast is an extrapolation of history with a backtest.
17. **Can What-If prove causation?** No.
18. **Ambiguous sentence ("increase price and volume by 10 and 5")?** Flagged unclear or multiple and asked about.
19. **Does the Copilot use the same engine?** Yes. `scenario_bridge.try_answer` and `whatif_bridge.try_answer` call the shared What-If service.
20. **Funnel example?** 10,000 visitors × 2% = 200 orders × ₹500 AOV = ₹100,000 revenue − 10,000 × ₹5 = ₹50,000 → ₹50,000 profit.
21. **Where are scenarios stored?** `Scenario`, `ScenarioModel`, `ScenarioModelVersion`, `ScenarioEvidence` tables.

---

# Part 6: Root-cause analysis (RCA)

## 6.1 Two layers

1. **`app/investigator.py`: *where* did the change happen?** It is a bounded, deterministic decomposition of a metric's change between two periods by segment, plus a **price-versus-volume** split when price and quantity columns exist. Contributions are ranked and evidence graded. Its stated caveat: *"This is a descriptive decomposition: it shows where the change is located, not what caused it."* Dimensions, segments, drill-downs, engine calls and wall-clock time are all capped, so it always terminates.
2. **`app/root_cause.py` (version `rc-1`): is that location a believable contributor?**
   - **Numeric drivers:** a level shift tested with **Mann–Whitney U** (`scipy.stats.mannwhitneyu`, two-sided) and change by value band. A column with Spearman ρ ≥ **0.9** to the outcome row by row is treated as *part of the metric*, not a driver (`MECHANICAL_RHO`).
   - **Stratification:** every leading candidate is tested holding each other candidate fixed. If less than 25% of the gap survives (`VANISHES`), it is "absorbed" (a proxy). If 50% or more survives (`HOLDS`), it holds.
   - **Robustness:** the change is re-measured with extreme rows pulled in, and recording artefacts are checked (a column recorded far less often in one period).
   - **Intervals:** a normal interval with `z = Φ⁻¹(1 − 0.025/family)`, which is a Bonferroni-style family correction. P-values across candidates are **Holm-adjusted**.
   - **Evidence ladder set by code, never by the model:** `plausible_contributor` → `association` → `overlapping`, and **never above "plausible contributor"**, because an observational table cannot show causation. There are no confidence percentages; the evidence is the list of checks passed and failed.

### Tier rules (from `_tier`): a candidate is demoted if
- its evidence quality is low, or its consistency across halves could not be checked;
- it accounts for less than **20%** of the change (`MIN_MATERIAL_SHARE`);
- it moved against the overall change;
- its change is not distinct from the rest of the data (the gap is under max(4 points, half the overall change), or the CI includes 0);
- it is absorbed by or overlaps another factor;
- the overall change is within ordinary variation, depends on a few extreme rows, the periods are not comparable, or there is a recording artefact.

Other constants: at least 8 rows per period per stratum, at least 20 values for a numeric factor, at most 6 numeric factors and 6 candidates.

## 6.2 Association measures (Copilot "what is associated with X?", `analyst/associations.py`)

| Pair | Measure | p-value |
|---|---|---|
| numeric–numeric | **Spearman ρ** | from `spearmanr` |
| category–numeric | **eta²** = SS_between ÷ SS_total | **Kruskal–Wallis** |
| category–category | **Cramér's V** = √(χ² ÷ (n·(min(r,c)−1))) | χ² contingency |

P-values are **Holm-adjusted** across all factors tested. At least 10 complete records and at most 30 levels are required. Every answer says these are associations, not causes. [Verified]

## 6.3 Group-comparison test selection (`app/stats/selector.py`)

- **Two means:** **Welch's t-test** with **Hedges' g**. When Cochran's rule is not met, a **permutation test** is used instead. **Paired data** (the same units in both periods) are not treated as independent groups.
- **Several means:** **Welch's one-way ANOVA**, or a permutation test on the Welch F statistic. Kruskal–Wallis is explicitly rejected *for a means question* ("it tests rank ordering, not the mean").
- **Proportions or categories:** **χ²**, or **Fisher's exact test** when the χ² approximation's condition fails, with **Cramér's V**.
- Rejected methods are recorded *with reasons* in the result.

## 6.4 Example trace (illustrative structure, not a stored run)

"Why did revenue fall in March vs February?"
1. The investigator finds revenue fell 12%, with region *North* accounting for 70% of the fall, split mostly into volume rather than price.
2. `root_cause.diagnose`: is North's fall distinct from the rest? Yes (−25% vs −3%). Does it hold within product category? 60% of the gap survives → holds. Within noise? No. Driven by outliers? No.
3. Tier: **Plausible contributor**, with checks listed, plus "next steps" such as checking stock-outs in North, which the data cannot show.

*(Numbers in this trace are illustrative. The structure and rules are verified from code.)*

## 6.5 RCA Q&A (20+)

1. **Does Silt find the cause?** No. It finds where the change is and grades contributors up to "plausible contributor", never "cause".
2. **Why Mann–Whitney?** It compares two periods' values without assuming normality.
3. **Why Spearman?** It measures monotonic association and is robust to outliers.
4. **What is eta²?** The share of an outcome's variance that lies between category groups (0–1).
5. **What is Cramér's V?** The strength of association between two categoricals (0–1), derived from χ².
6. **Why Holm?** Testing many factors finds false positives by chance. Holm controls the family-wise error rate and is less conservative than Bonferroni.
7. **What is stratification?** Comparing within levels of another factor, to see whether an effect survives holding it fixed.
8. **Proxy factor?** A candidate whose effect vanishes (under 25% survives) when another is held fixed is "absorbed".
9. **Why the 0.9 ρ rule?** A column that tracks the outcome almost perfectly row by row is part of the metric (e.g. units vs revenue), not an explanation.
10. **Price vs volume decomposition?** Revenue change is split into the part due to price and the part due to quantity.
11. **Why no confidence percentage?** An invented "87% confident" would be false precision. The checks themselves are the evidence.
12. **What if the change is within noise?** The candidate is demoted and the report says so ("inconclusive" is allowed).
13. **Outlier sensitivity?** The change is re-measured with extremes pulled in. If the conclusion depends on a few rows, it is flagged.
14. **Recording artefact?** A column missing far more often in one period may cause the "change".
15. **Why must a candidate explain at least 20%?** To exclude trivially small contributions.
16. **Can contributions from two dimensions be added?** No. They may describe the same rows, and the caveat says so.
17. **Why is everything capped?** To guarantee termination and bounded time.
18. **Welch vs Student t?** Welch does not assume equal variances, so it is a safer default.
19. **When Fisher instead of χ²?** When expected counts are too small for the χ² approximation.
20. **Hedges' g?** A standardised mean difference with a small-sample correction.
21. **Is any of this done by the LLM?** No. The ladder, tests and numbers are code. The LLM may phrase the narrative only.

---

# Part 7: Copilot & the fine-tuned local model

## 7.1 Lifecycle of one message (`POST /api/analyst/ask`)

```mermaid
sequenceDiagram
  participant UI as Streamlit Copilot page
  participant API as /api/analyst/ask
  participant O as orchestrator.ask
  participant C as conversation.resolve
  participant D as _dispatch_turn
  participant M as Local MLX (Qwen3-4B+LoRA)
  participant T as Deterministic tools
  participant V as verify.check_answer
  UI->>API: message, dataset_id, conversation_id (JWT)
  API->>O: memory_for(key) under memory_lock(key)
  O->>O: intake check (unreadable input → ask to rephrase, memory untouched)
  O->>C: resolve against open task (yes / answer / correction / forget)
  O->>D: dispatch (ordered handlers)
  D->>M: (single task) build_prompt → JSON plan, temp 0
  M-->>D: {"type":"tools","calls":[...]}
  D->>D: parse_plan + plan_checks.contradiction (1 retry with reason)
  D->>T: run tools (pandas/scipy/sklearn)
  T-->>O: results
  O->>V: independent recomputation, scope check
  V-->>O: verified / partially / not independently verified / withheld / failed
  O-->>API: answer + plan + trace + verification
```

**Memory:** per conversation, keyed by team, user, dataset, document and conversation (`memory_key`), held in an in-process LRU (`MAX_CONVERSATIONS`). One turn runs at a time per conversation (`memory_lock`). The result register and open objective are persisted to a per-key file and restored after a restart (`analyst/persist.py`).

**Dispatch order inside `_dispatch_turn` (abridged, verified):**
0. What-If follow-up ("why did profit change?") → shared What-If service.
1. **Compound request** (several deliverables: summary + stats + chart + forecast …) → `compound.answer`, *before* single-intent handlers, so each deliverable keeps its own scope and one failure never erases the others.
2. Reconcile ("does profit equal revenue − cost?"), dataset description, value bands, per-period record counts.
3. Conversation about the previous answer, and charts that are their own analysis.
4. Scope established once (named entities, periods); investigation; "which measure do you mean?" clarifications; multi-clause questions; comparisons with earlier results; multi-step objectives (target feasibility, programs); NL program planner.
5. Single handlers: metric, lookup, associations, compare values, distributions, refinement, next record, **forecast**.
6. What-If bridges (built-in model, then universal templates).
7. `router.route` (deterministic router).
8. **`_ask_planned`:** the local model's JSON plan, *or* `planner.rule_plan` when the model is off, invalid or contradictory.
9. Verification (`_verify_answer`), then completeness (every named statistic present, or the missing one stated).

**Model plan safety (`_model_plan`):** the model's raw output → `parse_plan` (first JSON object; must be type chat, clarify, decline, tools or explain_previous) → `plan_checks.contradiction` against the dataset. On a problem, **one** reconsideration is made with the reason. If that also fails, the **deterministic planner answers and the notes say so**.

## 7.2 The tools the model may call (from the training system prompt)

`describe_dataset, compute_metric, describe_column, compare_groups, correlation, linear_regression, business_performance, recommend, budget_scenario, random_forest, feature_importance, predict`. [Verified in `mix_v4/train.jsonl`]

Example training pair (real):
- **User:** "Dataset schema: 140 rows, temperature c (raw value) (numeric), PressureBarPerRecord (numeric) … *[question]*"
- **Assistant:** `{"type":"tools","intent":"correlation","calls":[{"tool":"correlation","args":{"x":"temperature c (raw value)","y":"PressureBarPerRecord"}}]}`

## 7.3 Model & LoRA setup [Verified from `adapter_config.json`, safetensors and the serve script]

| Item | Value |
|---|---|
| Base model | `mlx-community/Qwen3-4B-Instruct-2507-4bit` (4-bit quantised, MLX) |
| Server | `mlx_lm server` 0.32.2, OpenAI-compatible `/v1` |
| Adapter v4 (planner + narration) | `exp_v4_fresh_4b_r16_eval_it4000`, sha256 prefix `1f62f22e5e3bcd32`, port **8080** (`ANALYST_MODEL_URL`) |
| Adapter P1 (compound decomposer) | `exp_p1_decomp_4b_r16_eval_it3400`, sha256 prefix `fc6824efc4268391`, port **8081** (`ANALYST_DECOMPOSER_URL`) |
| Method | **LoRA**, rank **16**, scale (α-like) **20.0**, dropout **0.0** |
| Layers adapted | **16** (the last 16 of 36: layers 20–35) |
| Target modules | q, k, v, o projections + gate, up, down MLP projections |
| Trainable parameters | **14,680,064** (~0.36% of ~4B), 224 tensors |
| Optimiser | Adam, lr **1e-4**, 50 warmup steps from 1e-6, then effectively constant |
| Batch | 1 × grad-accumulation 4 = effective **4** |
| Other | gradient checkpointing; **mask_prompt = true** (loss only on the assistant JSON); max seq 2,400; seed 0; full validation |
| v4 data | `mix_v4`: train **4,989** (v1 replay 3,170, multidomain 964, targeted 581, narration 274), valid 440, test 455; 4,988 iterations, **served checkpoint 4,000** |
| P1 data | `mix_p1b`: train **9,929**, valid 700; 9,928 iterations, **served checkpoint 3,400** |
| Scripts | `start_demo.sh`, `stop_demo.sh`, `rollback_to_v1.sh`, `serve_analyst_hybrid.sh` (checks adapter hashes) |

**LoRA in one line:** freeze the base weights W and learn a low-rank update ΔW = B·A (rank r = 16), scaled by α/r, so only ~14.7M parameters train instead of 4 billion.

## 7.4 Measured results (honest) [Measured: `data/training_expansion/p1_decomp/REPORT_P1_FINAL.md`, `p2_hybrid/REPORT_P2_FINAL.md`]

- P1 alone failed the 66-check regression gate (19 checks failed) because it damaged single-question planning. **It must not replace v4 as the planner.**
- **Hybrid (v4 plans and narrates, P1 decomposes) passes the 66/66 gate.**
- End-to-end success on frozen test sets (scorer v1 / v2): `final_test2` (192 q) **0.948 / 0.979**; `final_test3` (90 q) 0.611 / 0.622; `final_test4` (62 q, new schemas) **0.339 / 0.435**.
- The P2 report's own verdict: **"NOT production-ready."** Single-task requests on unseen schemas are the blocker (~0.44–0.64).
- A key lesson from the reports: a 17-crash problem was a *product* defect (type assumptions in `nl_planner.check`), not a model defect, and was fixed in code.

## 7.5 Provider fallback summary

| Copilot component | If it fails |
|---|---|
| MLX planner (:8080) down or circuit open | Deterministic `rule_plan` answers; the notes say so |
| Model plan invalid or contradicts the data | One retry with the reason, then rules |
| Decomposer (:8081) | Defaults to the planner's server if `ANALYST_DECOMPOSER_URL` is unset; rule deliverables otherwise |
| Gemini / Groq | **Not used by the analyst Copilot planner** |

## 7.6 Copilot Q&A (25+)

1. **Which model?** Qwen3-4B-Instruct-2507, 4-bit MLX, with Silt's LoRA adapters, served locally.
2. **Why a small local model?** Privacy (data stays local), cost, latency and offline capability. The task is *planning JSON*, not writing prose.
3. **Why does the model output JSON?** It is machine-checkable: typed shape checks, column validation and execution by deterministic tools.
4. **Can it hallucinate numbers?** It is trained and prompted never to write numbers. Numbers come from tools, and verification recomputes them.
5. **What is LoRA?** Low-Rank Adaptation: frozen base weights plus trainable low-rank matrices.
6. **Rank 16 means?** ΔW = B(d×16)·A(16×k).
7. **Why mask_prompt?** The loss is computed only on the answer tokens. The model shouldn't learn to reproduce schemas.
8. **Why two adapters?** Interference: one adapter trained on both tasks lost planning accuracy (P1 failed the gate). The hybrid keeps each specialised.
9. **Why checkpoint 4000, not the final?** The checkpoint was chosen on dev/validation evaluation.
10. **Effective batch size?** 4 (1 × 4 accumulation).
11. **Learning rate?** 1e-4 with 50 warmup steps.
12. **How many trainable parameters?** 14,680,064, about 0.36%.
13. **Which layers?** The last 16 transformer layers (20–35): attention and MLP projections.
14. **Training data source?** Synthetic and multidomain chat records: v1 replay, targeted repairs and multidomain planning and narration. Seed 20261123 for the mix.
15. **How do you prevent test leakage?** Frozen test sets (`final_test2/3/4`) with new schemas, separate from dev selection data.
16. **What is the 66-check gate?** A regression suite against the v1 behaviour, run on the product path.
17. **What does temperature 0 give you?** Deterministic, repeatable plans.
18. **What if the model is down?** Rules answer, and the UI notes it.
19. **What is the decomposer?** A model that splits a compound request into tasks with quoted spans. Grounding then checks every field against the data.
20. **What is `cover_omissions`?** A completeness check: every analytical clause must be covered by some task, otherwise the rule reader's deliverable is added.
21. **What is `conversation.resolve`?** A deterministic follow-up reader: "yes", answers to a clarification, corrections and "forget that". It needs no model, so an outage can't lose the task.
22. **What are the verification statuses?** verified, partially verified, not independently verified, withheld, failed. A failed answer is withheld.
23. **PDF questions?** Passages are retrieved with page numbers. The model writes 2–5 sentences only from those passages, and the numbers are checked against them.
24. **Is the model production-ready?** By its own reports, no: ~0.44–0.64 success on unseen single-task schemas.
25. **Why MLX?** Apple Silicon's unified memory makes local 4-bit inference practical. MLX is Apple's array framework.
26. **Concurrency?** One turn per conversation via a lock. Concurrent runs should not share a model server, because timeouts silently fall back to rules (a lesson from the reports).
27. **Rollback?** `rollback_to_v1.sh` restores the v1 adapter setup.

---

# Part 8: Predictive ML & forecasting

## 8.1 Random Forest (`backend/app/analyst/ml.py`) [Verified]

**Order:** suitability → feature screening → split → fit → metrics vs a naive baseline → permutation importance.

- **Task inference:** a numeric target with more than 10 distinct values is regression; otherwise classification.
- **Suitability:** at least **40 rows** (5 folds × 8 held-out rows); each class at least **8** (folds + 3); at most 20 classes.
- **Feature screening:** removes identifiers, dates, free text (cardinality over 50) and possible **leakage**. Explicitly chosen predictors that are unusable are refused, never substituted.
- **Pipeline:** `ColumnTransformer`: numeric → `SimpleImputer(median)`; categorical → `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`. Then `RandomForestClassifier/Regressor(n_estimators=300, min_samples_leaf=2, random_state=seed)`.
- **Validation:** stratified random hold-out, or a **time-ordered** split (most recent rows held out) when one date column has 10 or more distinct dates. 5-fold **(Stratified)KFold** CV with 100 trees per fold, skipped above 20,000 rows.
- **Metrics:** classification uses accuracy, **balanced accuracy**, macro-F1, per-class precision, recall and F1, and the confusion matrix, against a **majority baseline**. Regression uses **R², MAE, RMSE** against the **mean-prediction MAE baseline**. The report says whether the model **beats the baseline**.
- **Importance:** permutation importance on held-out rows (10 repeats). It reports *what the model relied on*, not causes.
- **Class imbalance** is flagged, with advice to read balanced accuracy and per-class F1.

## 8.2 Forecasting (`backend/app/analyst/forecasting.py`) [Verified]

- It reads the data's **grain** first (monthly totals are not days).
- **Candidates:** naive, historical mean, moving average, drift, linear trend, simple exponential smoothing (α chosen on the backtest), and seasonal naive (when two full seasons exist).
- **Rolling-origin backtests** with chronological splits and no leakage. The lowest-MAE method wins, but it replaces naive only if it is **at least 5% better** (`MIN_SKILL`).
- **Prediction range:** the empirical **80%** quantiles of backtest errors per horizon, shown only if there are at least 5 errors per step.
- With fewer than **6 periods** there is no forecast, and it says why.
- There is **no ARIMA, Prophet or LSTM** in this module.

## 8.3 ML Q&A (15+)

1. **Why Random Forest?** It handles non-linear effects and mixed feature types, needs little tuning, is robust, and gives a natural importance measure.
2. **Why compare with a baseline?** A model that can't beat "predict the majority" or "predict the mean" has learned nothing useful.
3. **Why balanced accuracy?** Plain accuracy is misleading with imbalanced classes.
4. **Why permutation importance rather than impurity importance?** It is computed on held-out data, and impurity importance is biased towards high-cardinality features.
5. **Does importance mean cause?** No, and every result says so.
6. **What is leakage?** A feature that encodes the target, e.g. "profit" when predicting "revenue − cost". Such features are screened out.
7. **Why time-ordered splits?** A model must predict later records from earlier ones. A random split leaks the future.
8. **Why 40 rows minimum?** 5-fold CV needs at least 8 held-out rows per fold. This is a computability floor, not a reliability guarantee.
9. **Missing values?** Imputed inside the pipeline (median or mode), fitted on training data only.
10. **Unknown category at prediction time?** `handle_unknown="ignore"` encodes it as all zeros.
11. **Hyperparameter tuning?** None beyond fixed settings (300 trees, min_samples_leaf=2). [Verified, as there is no grid search]
12. **Why is SES alpha chosen on the backtest?** It is chosen out-of-sample, which avoids overfitting the fit.
13. **What is a rolling-origin backtest?** Repeatedly forecasting from successive cut-off points using only the past.
14. **Why must a method beat naive by 5%?** To avoid choosing a complex model for a negligible gain.
15. **Prediction interval?** Empirical quantiles of past forecast errors, not a parametric assumption.
16. **Is deep learning used for prediction?** No.

---

# Part 9: Verification & trust

| Feature | Mechanism | Statuses |
|---|---|---|
| Analyses / dashboards | `app/verification.py`: evidence records with checks (pass, fail, not_run, warn, not_applicable); provenance via the dataset fingerprint and execution log; critic re-verification | verified / verified_with_caveats / unverified |
| Requested charts | `recheck()` plain-Python recomputation + completeness record | same |
| Copilot | `analyst/verify.py check_answer`: independent pandas recomputation, scope check, chart-data check | verified / partially verified / not independently verified / withheld / failed |
| What-If | `scenario_verify.py`: second implementation in plain Python | verified / unverified (any required check failed or **not run**) |
| RCA | evidence ladder set by code; checks listed | plausible contributor / association / overlapping |

**`combine_verdict` rule:** any required FAIL → UNVERIFIED. Otherwise, if any record is not fully verified → VERIFIED_WITH_CAVEATS. Otherwise VERIFIED. **A check that did not run is never reported as passed.**

**Why two implementations agree = evidence:** if the pandas or numpy engine and a separately written plain-Python recomputation produce the same number, a bug would have to exist identically in both.

Viva phrase: *"Trust is earned per number: provenance, independent recomputation, and an explicit statement of what was not checked."*

---

# Part 10: Database, backend & API

## 10.1 Main entities (`backend/app/models.py`) [Verified class list]

- **Identity & org:** User, Community, Team, TeamMember, CommunityMember, Group, Invitation, OrgAuditEvent, WorkspaceComment
- **Data:** Dataset, DatasetVersion, StoredFile, DatasetInsight, DQSnapshot, DQConfig, DQIncident
- **Analysis:** Question, Plan, ExecutionLog, CriticReview, Dashboard (+ `chart_requests_json`), AnalysisMemory (embeddings), KnowledgeNote, ShareLink, Alert, AuditTrail, AnalysisJob, RunEvent, EvidenceRecord, RunManifest, ScheduledAnalysis
- **RCA:** Investigation, InvestigationHypothesis, InvestigationAnalysis
- **Copilot:** CopilotSession, CopilotTurn, CopilotConversation, CopilotMessage
- **What-If:** Scenario, ScenarioModel, ScenarioModelVersion, ScenarioEvidence
- **Semantic layer:** SemanticMetric, SemanticMetricVersion, SemanticTerm, SemanticRelationship
- **Evaluation:** EvalRun, EvalResult

```mermaid
erDiagram
  TEAM ||--o{ DATASET : owns
  DATASET ||--o{ DATASET_VERSION : has
  DATASET ||--o{ QUESTION : asked_on
  QUESTION ||--o| PLAN : has
  QUESTION ||--o{ EXECUTION_LOG : runs
  QUESTION ||--o{ CRITIC_REVIEW : reviewed_by
  QUESTION ||--o| DASHBOARD : publishes
  QUESTION ||--o{ EVIDENCE_RECORD : proves
  DASHBOARD ||--o| ANALYSIS_MEMORY : embedded_as
  TEAM ||--o{ TEAM_MEMBER : has
  USER ||--o{ TEAM_MEMBER : is
```
(Relationships are drawn from model names and foreign keys as read; exact cardinalities beyond these are **[Not verified]**.)

## 10.2 Schema management
- **SQLite (local):** `create_all` plus `_ADDITIVE_COLUMNS` (adds new nullable columns at startup).
- **Postgres:** `init_db` runs `alembic upgrade head`. The latest revision on this branch is `a7c9e1f3b5d2` (down revision `f4b6d8a0c2e3`).
- `JSONVariant` = JSON on SQLite, JSONB on Postgres.

## 10.3 Key endpoints (sample) [Verified where listed]
- `POST /api/datasets/upload`, the dataset list and detail endpoints
- `/api/analyst/status`, `/datasets/{id}/schema`, `/datasets/{id}/preview`, `POST /documents`, `GET /documents`, `POST /ask`
- Chat and question routes (`routers/chat.py`) that run analyses and handle dashboard edits; dashboard response with `chart_requests` and `completeness`
- Copilot input limits (pydantic): message 1–1000 characters, conversation_id ≤ 64, document_id ≤ 32

## 10.4 Q&A
1. **Why FastAPI?** Async, pydantic validation, automatic OpenAPI docs, fast.
2. **Why SQLAlchemy plus Alembic?** One ORM for SQLite and Postgres, and versioned migrations.
3. **Why pgvector?** Vector similarity search inside the same Postgres, with no separate vector DB.
4. **What does RAG need on SQLite?** It degrades to "no memory". The memory code never breaks a run.
5. **Why not Redis for jobs?** A DB table with compare-and-set gives durability without another service.
6. **How is multi-tenancy enforced?** Every query filters by the current team, and roles are checked server-side.

---

# Part 11: Security, scalability & deployment

## 11.1 Verified protections
- **Passwords:** bcrypt hashes.
- **Tokens:** JWT HS256, 7-day expiry (`JWT_EXPIRE_MINUTES`). ⚠ If `JWT_SECRET` is unset, a random secret is generated, so tokens are invalidated on restart; production must set it.
- **Authorisation:** org roles (owner, admin, member) and team roles (owner, admin, leader, member), derived server-side (`authz.py`).
- **Rate limiting:** `app/rate_limit.py` (`enforce`, `client_ip`). The `APP_PASSWORD` site gate allows 8 failures per 600 s by default.
- **Uploads:** an extension allow-list, a streaming 200 MB cap, UUID filenames and validation errors returned as 400.
- **Sandbox:** in the Docker image, generated code is refused unless explicitly allowed. On Vultr it uses rootless Docker, `--network none`, a read-only filesystem, dropped capabilities and pids, memory and CPU limits, and the unprivileged user uid 1001. The data dir is mode 700.
- **Network (Vultr):** Caddy on :80 → Streamlit 127.0.0.1:8501 → API 127.0.0.1:8000 → Postgres 127.0.0.1:5433, loopback only. UFW allows SSH, 80 and 443. There is a nightly backup timer.
- **Secrets:** read from the environment / `.env`; never printed.

## 11.2 Weaknesses (stated honestly)
- **CORS default `*`** (`CORS_ALLOWED_ORIGINS`), which should be restricted in production.
- **Vultr serves plain HTTP until a domain is configured** (Caddy can then obtain TLS).
- The Copilot's conversation memory is **in-process**, so multiple API replicas would not share it. Persisted registers mitigate restarts only.
- The local MLX model requires Apple Silicon. Cloud deployments (Render, HF) run the Copilot in **rules-only** mode unless a model endpoint is configured.
- Render uses the free plan: cold starts and limited resources.

## 11.3 Deployment targets
| Target | How |
|---|---|
| Local dev | `start.sh` / separate uvicorn (:8000) + Streamlit (:8501) + `training/scripts/start_demo.sh` for MLX (:8080/:8081) |
| HF Spaces / Render | Single Dockerfile container: API on loopback :8000, Streamlit :7860; `render.yaml` with Neon Postgres via `DATABASE_URL` |
| Vultr VM | `deploy/vultr/`: systemd services, docker-compose Postgres pgvector:pg16, Caddy |

## 11.4 Recommendations [Recommendation: not implemented]
Restrict CORS; enforce HTTPS; set a fixed `JWT_SECRET`; move conversation memory to the DB or Redis for horizontal scaling; host the local model behind an authenticated inference server; add per-user upload quotas; run the sandbox in gVisor or Firecracker for stronger isolation.

---

# Part 12: Critical professor questions

Each answer is short, followed by a likely follow-up (→).

1. **What problem does Silt solve that ChatGPT doesn't?** Numbers are computed by code on your data and independently re-verified, with a status per answer. → *Couldn't ChatGPT run code too?* Yes, but it gives no independent recomputation, provenance or completeness guarantee.
2. **Where can the AI still lie?** In narrative wording, and in plans that compute the wrong thing correctly. Mitigated by plan validation, critic re-verification, scope checks and completeness checks. → *Example?* A wrong column choice; `plan_checks.contradiction` catches some cases.
3. **Why fine-tune instead of prompting a big model?** A small local model gives privacy and cost benefits, and fine-tuning teaches the exact JSON tool contract. → *Did it work?* The hybrid passes the 66-check gate, but on unseen schemas success is only ~0.44–0.64, so it is not production-ready.
4. **Is your evaluation fair?** Frozen test sets with new schemas, two scorers reported, and like-for-like baselines on the same code. → *Scorer bias?* Scorer v2 permits only three documented patterns.
5. **Why LoRA rank 16?** A trade-off between capacity and efficiency (~0.36% of parameters trained). → *Did you ablate it?* No rank ablation is in the reports. **[Not verified]**
6. **What is your statistical-significance policy?** Holm-adjusted p-values with effect sizes reported, and Welch by default. → *Why not Bonferroni?* Holm is uniformly more powerful while still controlling the FWER.
7. **Correlation vs causation in RCA?** It is capped at "plausible contributor", with stratification against proxies. → *How could you get causation?* With experiments or causal-inference designs (DiD, IV), which are not implemented.
8. **Why Spearman, not Pearson, for associations?** Robust to outliers, and it captures monotonic relationships. → *Where is Pearson used?* The scatter chart's r note and the correlation tool (both).
9. **How does the system degrade when providers fail?** The 15 s reserve leaves time for the backup, the circuit breaker skips a failing provider, the offline node answers deterministically, and the Copilot uses rules. → *Tested?* Yes, outage tests with fake providers (`test_ai_outage`).
10. **How do you know a dashboard is complete?** A completeness record per requested chart. → *Any gap?* Yes: the unmatched-grouping fallback found in this audit.
11. **What's your test coverage?** The full suite has 4,663 passing tests. → *Coverage %?* **[Not verified]**: no coverage report was run.
12. **Explain profit +40% from price +10%.** Contribution rises from 8 to 10 per unit × 1,000 = +2,000 on a 5,000 base. → *With elasticity −1.5?* 850 units → profit 5,500.
13. **Why not impute missing values at upload?** Imputation is analysis-specific, and silent changes are untraceable.
14. **What if the CSV has 10 million rows?** The 200 MB upload cap and pandas in memory set the limit. → *Scale?* Chunked processing or DuckDB [Recommendation].
15. **Why Streamlit?** Fast to build a data UI in Python. → *Limitations?* Rerun model and limited custom interactivity.
16. **Why a Next.js site called DataSage?** It is a separate static marketing site from an earlier naming; it doesn't call the backend.
17. **Security of generated code?** Sandbox isolation per deployment, refused by default in the single-container image.
18. **JWT stored where?** In the Streamlit session state on the server side; the exact storage is **[Not verified]** in detail.
19. **What is provenance?** The dataset fingerprint (SHA-256) plus the execution log, which tie each number to the data version.
20. **Forecast method choice?** Backtest MAE, and it must beat naive by 5%. → *Why not ARIMA?* Small series, and simple methods often win; not implemented.
21. **What does "verified" not mean?** That inputs or assumptions are realistic, or that a cause is proven.
22. **Why two LoRA adapters?** Multi-task interference was measured: P1 failed 19 gate checks.
23. **How was the checkpoint selected?** On dev/validation scoring, never on the frozen tests.
24. **What was the biggest bug you fixed?** E.g. Gemini 504s consuming the whole budget, fixed with a fallback reserve; or crashes in `nl_planner.check` caused by type assumptions.
25. **How do you handle ambiguity?** Clarify (asked once) with options, e.g. "which measure do you mean?".
26. **What if the user says "yes"?** `conversation.resolve` continues the pending task deterministically.
27. **Why temperature 0?** Reproducible plans.
28. **Data privacy?** Copilot planning is local. The Analyses path sends schema and context to cloud LLMs (Gemini or Groq). → *Exactly what is sent?* Prompts include schema and sample values; the full prompt contents are **[Not verified]** per call.
29. **Multi-tenancy?** Team-scoped queries and server-side roles.
30. **Durable jobs?** A DB queue with leases and idempotency keys.
31. **What does the critic do if it disagrees?** One revision via the planner, then the verdict reflects the remaining failures.
32. **Why Welch ANOVA?** It works with unequal variances.
33. **Permutation test when?** When Cochran's rule fails (skewed or small samples).
34. **What is eta² telling you?** The fraction of outcome variance explained by group membership.
35. **What is the PSI + KS rule?** Drift is flagged only if both agree, which reduces false alarms.
36. **What is pgvector for?** Similar-analysis retrieval for the planner.
37. **Why is Hybrid routing off?** A configuration choice; Gemini is primary.
38. **Your model is 4-bit: does quantisation hurt?** Some accuracy loss, traded for memory. A comparison is **[Not verified]**.
39. **Reproducibility of training?** Seeds, data hashes in MANIFEST.json and adapter hashes checked at serve time.
40. **What would you do with 3 more months?** Fix the parser gaps, improve unseen-schema planning, add HTTPS and CORS hardening, and scale memory.
41. **What is the difference between the investigator and root_cause?** Where the change is vs whether that location is a believable contributor.
42. **Why not show confidence %?** It would be false precision. Checks are listed instead.
43. **How do you prevent the model using a non-existent column?** The plan is checked against the schema, with one retry, then rules.

---

# Part 13: Glossary & cheat sheet

| Term | Meaning | Used in Silt? |
|---|---|---|
| FastAPI | Python web framework with pydantic validation | ✔ |
| Streamlit | Python UI framework | ✔ |
| LangGraph | Graph-based LLM workflow library | ✔ Analyses |
| LoRA | Low-rank adapter fine-tuning | ✔ Copilot |
| MLX / mlx_lm | Apple Silicon ML framework and LLM server | ✔ local model |
| Qwen3-4B | 4B-parameter open LLM (Alibaba) | ✔ base model |
| Gemini | Google LLM (primary cloud) | ✔ |
| Groq / gpt-oss-120b | Backup OpenAI-compatible provider and model | ✔ (as configured) |
| pgvector | Vector extension for Postgres | ✔ |
| RAG | Retrieval-augmented generation | ✔ (past analyses as context) |
| Welch t / ANOVA | Mean tests without equal variances | ✔ |
| Mann–Whitney U | Rank test for two samples | ✔ RCA |
| Kruskal–Wallis | Rank test for k groups | ✔ (eta² p-value) |
| Spearman ρ | Rank correlation | ✔ |
| eta² | Between-group variance share | ✔ |
| Cramér's V | Categorical association | ✔ |
| χ² / Fisher | Contingency tests | ✔ |
| Holm | Multiple-testing correction | ✔ |
| Hedges' g | Effect size | ✔ |
| PSI / KS | Drift metrics | ✔ data quality |
| Random Forest | Tree ensemble | ✔ |
| Permutation importance | Model-agnostic importance | ✔ |
| SES / drift / seasonal naive | Simple forecast methods | ✔ |
| Monte Carlo / Gaussian copula | Uncertainty simulation | ✔ What-If |
| Shapley values | Fair attribution | ✔ What-If |
| *Alternatives not used* | ARIMA, Prophet, XGBoost, LSTM, Celery, Redis, Pinecone, React frontend for the app | ✖ (alternatives only) |

**Formula cheat sheet**
- Profit = P·Q − c·Q − F; break-even Q* = F ÷ (P − c); margin = profit ÷ revenue.
- Elastic volume: Q' = Q·(1 + e·ΔP/P).
- eta² = SS_between ÷ SS_total; Cramér's V = √(χ² ÷ (n·(k−1))), with k = min(rows, cols).
- Holm: sort the p-values; adj_i = max over j ≤ i of min(1, (m − j + 1)·p_(j)).
- LoRA: W' = W + (α/r)·B·A.

---

# Part 14: Honest limitations & roadmap

**Limitations (verified):**
1. The dashboard parser turns unmatched groupings into a histogram, and a request can vanish by de-duplication (§3.3).
2. Text-encoded counts like "(26.3k Reviews)" are not numeric, so a scatter can be downgraded.
3. Fallback/offline narratives that quote ingestion notes ("k = 1,000") make dashboards UNVERIFIED.
4. The Copilot's fine-tuned model is **not production-ready** on unseen schemas (~0.44–0.64 single-task success).
5. The local model needs Apple Silicon; cloud deployments fall back to rules.
6. CORS defaults to `*`; Vultr runs plain HTTP until a domain is set; a random JWT secret is used if unset.
7. In-process Copilot memory limits horizontal scaling.
8. No OCR for scanned PDFs.
9. RCA cannot show causation, by design.
10. Healthcare real-CSV validation and real-browser UI validation of the latest dashboard change were **not completed** in this session.
11. Gemini returned 503/504 throughout recent testing, so the backup carried live traffic.

**Roadmap [Recommendation]:** report unmatched groupings as unsupported; parse "(26.3k Reviews)"; HTTPS and CORS hardening; shared memory store; improved unseen-schema planning data; coverage reporting; OCR; experiment and causal modules.

---

# Part 15: Final revision guide & mock viva

## 15.1 Two-minute introduction
"Silt is an AI data analyst. You upload a CSV or Excel file; Silt cleans it carefully (encoding, delimiter, index columns, numbers stored as text) and lets you ask questions, build dashboards, run what-if scenarios and investigate why a metric changed. The core rule is that language models only plan; every number is computed by deterministic Python and then recomputed independently before it is called verified. We use a LangGraph pipeline with Gemini and a backup provider for open analyses, and a locally fine-tuned Qwen3-4B with LoRA for the Copilot, which emits JSON tool plans that our tools execute. Every answer carries a verification status, and anything missing is stated, not hidden."

## 15.2 Five-minute technical explanation
1. **Ingestion:** detection of encoding, delimiter, header, bad lines and text numbers, then a normalised CSV, profile, SHA-256 and versions.
2. **Analyses:** router → planner → executor (sandbox) → critic (different model, own code) → verify → publish. Gateway: 120 s deadline, 15 s fallback reserve, circuit breaker.
3. **Dashboards:** deterministic requested-chart parser; each chart is rechecked; a completeness record; "incomplete" is stated.
4. **What-If:** explicit formulas, validation, Monte Carlo, goal seek and Shapley, verified by a second plain-Python implementation.
5. **RCA:** decomposition → Mann–Whitney, Spearman, stratification, Holm → an evidence ladder capped at "plausible contributor".
6. **Copilot:** ordered deterministic handlers plus the local LoRA planner (temperature 0, validated JSON, one retry, rules fallback), then verification.
7. **ML:** a Random Forest pipeline with baselines, CV and permutation importance. Forecasting by backtested simple methods.

## 15.3 Top 30 questions (short answers)
1. Core principle? LLM plans, code computes, verification recomputes.
2. Base model? Qwen3-4B-Instruct-2507, 4-bit MLX.
3. LoRA rank? 16, scale 20, 16 layers, 14.7M parameters.
4. Primary cloud LLM? Gemini `gemini-3.6-flash`.
5. Backup? Groq `openai/gpt-oss-120b` (as configured).
6. Fallback reserve? 15 s of the 120 s deadline.
7. Profit formula? P·Q − c·Q − F.
8. Example profit? 5,000 → 7,000 with +10% price.
9. Break-even? 375 units.
10. RCA top tier? Plausible contributor.
11. Multiple testing? Holm.
12. Cat–num association? eta², with a Kruskal p-value.
13. Cat–cat? Cramér's V.
14. Two-group mean test? Welch t, or permutation.
15. RF trees? 300, min_samples_leaf 2.
16. RF minimum rows? 40.
17. Importance? Permutation on held-out rows.
18. Forecast choice? Lowest backtest MAE, at least 5% better than naive.
19. Forecast minimum? 6 periods.
20. Verification statuses? verified / with caveats / unverified.
21. Upload limit? 200 MB; CSV, XLSX and XLS only.
22. Duplicate rows? Reported, not removed.
23. DB? SQLite locally, Postgres + pgvector in production.
24. Jobs? A DB-table queue with leases.
25. Auth? bcrypt + JWT HS256, 7 days.
26. Dashboard missing chart? Marked unsupported, "Dashboard incomplete".
27. Hybrid gate? 66/66 pass.
28. Production-ready model? No (per its own reports).
29. PDF? Quoted Q&A with pages, never statistics.
30. Biggest known gap? Unseen-schema planning, and the dashboard grouping fallback.

## 15.4 Mistakes to avoid
- Do **not** say "Silt finds the cause". Say it locates and grades contributors.
- Do **not** say the Copilot uses Gemini. Its planner is the local model or rules.
- Do **not** claim ARIMA, XGBoost or deep learning for prediction.
- Do **not** claim the model is production-ready, or quote any accuracy without naming the test set.
- Do **not** say a What-If is a forecast.
- Do **not** call the app "DataSage"; that is the marketing site's old name.
- Do **not** claim HTTPS or locked-down CORS by default.

## 15.5 Mock viva (5 rounds)
**Q:** Walk me through what happens when I ask "Why did sales drop last month?"
**A:** The router sends it to root cause. The investigator decomposes the change by segment and price versus volume. `root_cause.diagnose` tests candidates with Mann–Whitney, stratifies against other candidates, checks noise, outliers and artefacts, Holm-adjusts the p-values, and places each on the ladder. Narration is written from that evidence, and verification checks the numbers.
**Follow-up:** And if one region is just large? → It fails the "not distinct from the rest" check and is demoted to association.

**Q:** Your model hallucinates a column. What happens?
**A:** `plan_checks.contradiction` rejects it, the model gets one retry with the reason, and then the deterministic planner answers, with a note.

**Q:** Defend the 15-second reserve.
**A:** Without it, two slow Gemini 504s consumed the whole budget and the backup got no time. The reserve caps Gemini's attempt at the remaining time minus 15 s.

**Q:** Prove your What-If numbers are right.
**A:** A second, independently written plain-Python implementation recomputes every output; agreement is required for "verified".

**Q:** What is the weakest part of your system?
**A:** Planning on unseen schemas (~0.44–0.64 success) and the dashboard parser's grouping fallback. Both are documented with fixes planned.
