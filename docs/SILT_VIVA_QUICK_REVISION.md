# Silt: Viva Quick Revision

> This is the short version of `SILT_COMPLETE_TECHNICAL_AUDIT_AND_VIVA_GUIDE.md`. It matches commit `d3f7fc91` on branch `fix/rca-completion-final`, audited on 2026-12-03.

## 1. Introduction (say this first)

Silt is an AI data analyst. You upload a CSV or Excel file, and Silt reads and cleans it carefully. You can then:
- ask questions;
- get dashboards;
- run what-if scenarios;
- ask why a metric changed.

The core rule is **"LLM plans, code computes, verification recomputes."** Every answer has a verification status, and anything missing is said out loud.

## 2. Architecture in 8 lines

1. **Streamlit** UI → **FastAPI** backend (JWT, team-scoped), with **SQLite** locally and **Postgres + pgvector** in production.
2. **Ingestion** (`ingest.py`): detects encoding, delimiter, header, decimal comma, bad lines, numbers stored as text, dates and exported index columns. The cleaned file is stored as a UTF-8 CSV with its profile, SHA-256 hash and version.
3. **Analyses** run on a **LangGraph** pipeline: router → planner → executor (sandbox) → critic (other model family, its own code) → compile → verify → publish.
4. **LLM gateway:**
   - Gemini `gemini-3.6-flash` is primary, with Groq `openai/gpt-oss-120b` as backup.
   - Each request has a 120 s deadline, of which **15 s is reserved for the fallback**.
   - A circuit breaker stops calling a failing provider for a while.
5. **Copilot:** ordered deterministic handlers, plus a **local Qwen3-4B (4-bit MLX) with LoRA** that emits JSON tool plans.
   - The plan is validated, the model gets one retry, and the rules take over if that fails.
   - The planner never calls a cloud model.
6. **What-If** uses explicit formulas, Monte Carlo, goal-seek and Shapley attribution, all verified by a second implementation in plain Python.
7. **Root-cause analysis (RCA):**
   - A decomposition shows where the change happened.
   - Mann–Whitney, Spearman, stratification and Holm correction test each candidate.
   - The strongest verdict is **plausible contributor**.
8. **Dashboards:**
   - A deterministic parser reads the requested charts.
   - Each chart is rechecked in plain Python.
   - A completeness record notes anything missing, and the dashboard then says "Dashboard incomplete".

## 3. Formulas

| What | Formula |
|---|---|
| Revenue | price × volume |
| Profit | price·Q − unit_cost·Q − fixed_cost |
| Margin % | profit ÷ revenue × 100 |
| Break-even quantity | fixed_cost ÷ (price − unit_cost) |
| Safety margin % | (Q − BE) ÷ Q × 100 |
| Elastic volume | Q' = Q·(1 + e·ΔP/P), where e is an assumption the user types |
| Funnel | orders = visitors × conversion; revenue = orders × AOV; profit = revenue − visitors × CPV |
| eta² | SS_between ÷ SS_total (p-value from Kruskal–Wallis) |
| Cramér's V | √(χ² ÷ (n·(min(r,c) − 1))) |
| Holm | sort the p-values, multiply by (m − rank + 1), take the running maximum, cap at 1 |
| LoRA | W' = W + (α/r)·B·A, with r = 16 and scale 20 |

**Worked example:** price ₹20, volume 1,000, unit cost ₹12, fixed cost ₹3,000.
- **Baseline:** revenue 20,000, profit **5,000**, margin 25%, break-even **375** units.
- **Price +10%, volume unchanged:** revenue 22,000, profit **7,000**. That is +40%, margin 31.8%, break-even 300 units.
- **Same price rise with elasticity −1.5:** volume falls to 850, so profit is **5,500**.

## 4. Key technologies

- **Backend:** FastAPI, SQLAlchemy, Alembic, pandas, numpy, scipy, scikit-learn, Plotly, LangGraph, APScheduler, bcrypt, PyJWT, pypdf, openpyxl.
- **Frontend:** Streamlit.
- **LLMs:**
  - Gemini (`google-genai`) is primary.
  - An OpenAI-compatible backup (Groq) takes over when it fails.
  - The local model is Qwen3-4B-Instruct-2507 (4-bit) served by `mlx_lm server`, with two LoRA adapters:
    - **v4** on port 8080 plans and narrates.
    - **P1** on port 8081 breaks compound requests into parts.
- **LoRA training settings:**
  - rank 16, scale 20, dropout 0, applied to the last 16 of 36 layers;
  - all attention and MLP projections are adapted: 14.68M parameters, about 0.36% of the model;
  - Adam, learning rate 1e-4, effective batch size 4;
  - `mask_prompt` on, so loss is counted only on the answer;
  - maximum sequence length 2400;
  - v4 trained on 4,989 rows and is served at checkpoint 4000;
  - P1 trained on 9,929 rows and is served at checkpoint 3400.
- **Embeddings:** `gemini-embedding-001`, 768 dimensions, stored with pgvector. They give past-analysis context only and are never used as evidence.
- **Not used (mention only as alternatives):** ARIMA, Prophet, XGBoost, LSTM, Redis, Celery, a separate vector database.

## 5. Thirty high-priority Q&A

1. **What is the core principle?** LLMs only plan. Deterministic code computes, and an independent recomputation verifies.
2. **Which file types can a dataset be, and how large?** CSV, XLSX and XLS, up to 200 MB. Size is checked while streaming, and a larger file gets HTTP 413.
3. **How is the delimiter detected?** It is whichever of `, ; tab |` gives the most consistent field count per line.
4. **What happens to duplicate rows?** They are counted and reported, never removed silently.
5. **What about missing values?** They are reported. Each method then handles them itself; for example, the Random Forest imputes the median or mode inside its pipeline.
6. **What is an exported index column?** An unnamed first column holding 0..n−1. It is dropped, with a note. This was reproduced on the Ambition Box file, which loads as 4,468 × 7 afterwards.
7. **Can a PDF be analysed?** It can be queried as a document, with quoted passages and page numbers. It is never treated as a dataset, and there is no OCR.
8. **What does the Analyses pipeline look like?** router → planner → executor → critic → compile → verify → publish.
9. **Why use a separate critic?** It has its own context, writes its own verification code, and runs on a different model family, so it does not repeat the planner's mistakes.
10. **What limits keep the loop bounded?** At most 3 executor retries and 1 critic revision.
11. **Why reserve 15 seconds?** So that a slow Gemini failure cannot use up the time the backup provider needs.
12. **Does the Copilot use Gemini?** No. Its planner and decomposer use the local MLX models, and deterministic rules take over when those are down.
13. **What happens if a model plan names a column that does not exist?** The contradiction check rejects it, the model gets one retry with the reason, and then the rule planner answers. The answer's notes say this happened.
14. **Why does the model use temperature 0?** So the same question gives the same plan every time.
15. **Why use two adapters?** One adapter doing both jobs (P1) failed 19 of the 66 gate checks. The hybrid passes all 66.
16. **Is the model production-ready?** No. On unseen schemas, about 0.44–0.64 of single-task requests succeed; the project's own reports say so.
17. **What are the verification statuses?** Verified, verified with caveats, or unverified. Any required check that fails makes the answer unverified, and a check that did not run never counts as passed.
18. **How does the dashboard handle a column that does not exist?** The chart is marked unsupported with the reason, and the dashboard says "Dashboard incomplete" and cannot be marked verified.
19. **What gap did this audit find?** Two, both in the dashboard parser:
    - An unmatched grouping (for example "by headquarters" or "by industry") becomes a histogram, and that request can then be lost when duplicate requests are merged.
    - Counts like "(26.3k Reviews)" are not read as numbers, so a scatter chart on them is downgraded.
20. **Is a What-If a forecast?** No. It is arithmetic on stated assumptions; a forecast is history-based and backtested.
21. **Why is price elasticity 0 by default?** The data cannot estimate it, so the user has to state it, and it is listed as an assumption.
22. **What do the Monte Carlo low and high values mean?** They are the 5th and 95th percentiles of the simulated draws, not guaranteed bounds.
23. **Can RCA prove a cause?** No. Its strongest verdict is "plausible contributor", reached only after stratification and noise, outlier and recording-artefact checks.
24. **Which association measures are used?** Spearman for number–number, eta² for category–number, and Cramér's V for category–category, all Holm-adjusted.
25. **Which test compares group means?** Welch's t-test (with Hedges' g) for two groups and Welch's ANOVA for more. A permutation test is used if Cochran's rule fails, and χ² or Fisher's exact test for proportions.
26. **How is the Random Forest set up?** 300 trees, minimum 2 samples per leaf, at least 40 rows, 5-fold cross-validation, results compared with a baseline, and permutation importance.
27. **How is a forecast chosen?** By rolling-origin backtest; a method must beat the naive forecast by at least 5%. The prediction range is 80% empirical, and at least 6 periods are needed.
28. **How are jobs run?** Through a queue stored in a database table, with compare-and-set claims, leases and idempotency keys.
29. **What security is in place?** bcrypt passwords, HS256 JWTs valid for 7 days, server-side roles, rate limits, and sandbox isolation on Vultr. The weak points are a default CORS of `*`, plain HTTP until a domain is set, and the need to set `JWT_SECRET`.
30. **What would you do next?** Fix the parser gaps, improve planning on unseen schemas, harden HTTPS and CORS, share the Copilot's memory across servers, and add OCR.

## 6. Never say

- "Silt finds the cause."
- "The Copilot uses Gemini."
- "We use ARIMA or XGBoost."
- "The model is production-ready."
- "What-If predicts the future."
- "The app is called DataSage."
