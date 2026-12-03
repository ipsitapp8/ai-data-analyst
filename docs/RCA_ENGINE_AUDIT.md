# Root Cause engine: architecture audit, gap analysis and design

Stages 1–3 of the upgrade. No code was changed.

Evidence labels used below: **Reproduced** = run on synthetic data during this audit. **Code** = established by reading the source, not run.

Audit depth: `investigator.py` read in full, `root_cause.py` almost in full; `analysis_ops.py`, `hypothesis_engine.py`, `stats/`, `analyst/`, routing and routes outlined and read in the relevant parts. `whatif/` and `scenario_*` were not audited.

## 1. Current architecture

```mermaid
flowchart TD
  U[Root cause page 13_Investigations.py] -->|POST /investigations/ask| A[routers/investigations.py]
  U -->|POST /investigations/hypothesis| A
  U -->|POST /investigations manual spec| A
  Q[Analyses page: free question] --> R[agents/router.py]
  A --> J[jobs.py] --> R
  R -->|no model| D[agents/deterministic.py]
  R -->|model available| H[agents/hypothesis.py]
  D --> I[investigator.py: periods, segments, rate/mix, price/volume]
  I --> RC[root_cause.py: numeric scan, stratification, tiers]
  I --> OPS
  H --> HE[hypothesis_engine.py: bounded loop]
  HE --> OPS[analysis_ops.py: closed set of 18 operations]
  H -->|model unreachable at step 1| D
  I --> ME[metric_engine.py]
  OPS --> ME
  OPS --> ST[stats/: method selection and inference]
  I --> REP[Investigation.report_json] --> U
  HE --> REP

  subgraph Copilot [Separate engine, not used by Root cause]
    SEM[analyst/semantics.py: column roles, safe aggregation]
    MET[analyst/metrics.py: derived metric catalogue]
    AI[analyst/investigate.py: whole-dataset discovery]
    PRG[analyst/program.py: typed analysis steps]
    ML[analyst/ml.py: random forest with validation]
  end
```

### The main structural finding

Silt has **two analytical stacks**. The Copilot (`app/analyst/`) already infers column roles, refuses to sum identifiers and rates, derives business metrics and scans a whole dataset. Root Cause uses none of it: it relies on `profiling.py`, which knows only `numeric`, `categorical` and `datetime`. Much of the requested work is **connecting existing code**, not writing it.

## 2. What works and should be kept

| Strength | Where |
|---|---|
| Whitelisted formula language, with a second independent evaluator for verification | `metric_engine.py` |
| Model never computes: closed operation set, statuses decided by code, numbers in wording checked | `analysis_ops.py`, `hypothesis_engine.py` |
| Statistics: method selection, assumption records, effect sizes, intervals, Holm and Benjamini–Hochberg, Newey–West for series, HC3 regression, refusal when inference is unsupported | `stats/` |
| Like-for-like adjustment for unequal period lengths; pre-trend check; period coverage check | `investigator.py` |
| Stratification, outlier sensitivity, recording-artefact checks, a verdict ladder that never claims causation | `root_cause.py` |
| Bounded runs, fallback when the model is unavailable, provenance and dataset version pinning | `agents/`, `fallbacks.py` |
| Existing tests (count of test functions): hypothesis engine 43, investigator and quality 36, statistics 33, root cause 17, Copilot investigate 13 | `backend/tests/` |

## 3. Defects found

Ordered by risk of a wrong or misleading answer.

| # | Problem | Evidence | Where |
|---|---|---|---|
| D1 | A named column is always **summed**: "Why did age change?" gives `sum("age")`; the same for `conversion_rate` and `customer_id`. | Reproduced | `investigator.infer_spec` |
| D2 | **Wrong periods.** "Revenue in March 2025 lower than in January 2025" compares March with **February**. "Compare March 2025 with March 2024" also compares with February 2025. "March 2025 … compared to last year" compares all of 2025 with all of 2024. "Between January and February" and "week over week" are not read, so the range is split at its midpoint. | Reproduced | `investigator.question_periods` |
| D3 | **Mix shift reported wrongly.** In a Simpson's paradox dataset (both channels' conversion rose, overall fell from 46% to 16%), the headline says the change "is spread across the whole dataset". The summary credits one channel with 91% without saying the cause is mix. Rate and mix effects are computed correctly but not used in the verdict. No Simpson check exists. | Reproduced | `root_cause._diagnosis`, `investigator` summary |
| D4 | **False "strong" findings.** On 120 datasets of pure noise, 25 (21%) showed at least one row marked "Strong evidence of location", while the overall change was significant in 7 (6%). The stricter "plausible contributor" tier appeared once (1%). From the code: only the 5 largest segments are tested and Holm-adjusted over 5, although many more were screened, and the label ignores whether the overall change is within noise. | Reproduced (rates); Code (cause) | `investigator._statistical_evidence`, `_support` |
| D5 | **Memory grows steeply.** Peak extra memory at 100,000 rows: 237 MB with the root-cause layer, 30 MB without. The bootstrap builds a 300 × rows matrix. Extrapolating, inputs near its 250,000-rows-per-period limit need about 1 GB, likely too much for a small host. | Reproduced (100k); extrapolated above | `root_cause._Boot.pct` |
| D6 | **Price/volume applied to unrelated metrics.** It was reported for `sum("support_minutes")` because a `units` column exists. | Reproduced | `investigator._price_volume` |
| D7 | `sum(a)/sum(b)*100`, margin `(sum(a)-sum(b))/sum(a)` and `median(a)` give **no contributors**. The message says segment values are still compared, but none are produced. | Reproduced | `investigator._ratio_parts`, `investigate` |
| D8 | **Approved metrics ignored** by the Root cause "Investigate" button: the spec is built without them and stored, and the job reuses it. A question using only a metric's business name is rejected. | Code | `routers/investigations.py` (`ask_investigation`), `agents/deterministic.py` |
| D9 | With several date columns the **first is used silently** (`signup_date` chosen over `order_date`). Hypothesis mode states the assumption; deterministic mode returns it only as a field. | Reproduced | `investigator.infer_spec` |
| D10 | A model-proposed formula is checked only for existence and numeric type, so hypothesis mode can also sum a rate or identifier. | Code | `metric_engine.validate_against_profile` |
| D11 | Booleans are profiled as numeric; there are no identifier, flag or target roles in the stored profile. | Reproduced | `profiling.py` |

## 4. Capability gap matrix

**Full** = implemented and reachable from Root Cause. **Partial**. **Elsewhere** = exists in another part of Silt, not wired in. **Missing**. **Fix** = exists but needs correction.

| Area | Capability | Status | Notes |
|---|---|---|---|
| Temporal | Custom periods, before/after | Full | |
| | Month comparisons | Fix | D2 |
| | Year-over-year, week-over-week | Fix | Only as "last year" / "last week" style phrases; D2 |
| | Period-length normalisation | Full | Sums and counts |
| | Trend, pre-trend, change point | Partial | Change point only in hypothesis mode |
| | Seasonality, rolling windows, reversal detection | Missing | |
| | Spikes and drops | Missing | Charts only |
| Segmentation | Single dimension, ranking, contribution | Full | Up to 6 dimensions, 8 segments |
| | Multi-dimension, hierarchy, interaction | Partial | Pairwise stratification and one drill-down level |
| | Small-segment reliability | Partial | Fixed row thresholds |
| Decomposition | Additive, rate/mix | Full | Simple ratios and averages only |
| | Price/volume | Fix | D6 |
| | Margin, percentage ratios | Missing | D7 |
| | Discount, weighted average | Missing | Formula language cannot express a weighted average |
| Distribution | Mean, median, spread, skew | Partial | Inside `stats/` |
| | Distribution comparison and shift | Elsewhere | `data_quality.py` (PSI, KS) across versions |
| | Kurtosis, tail analysis | Missing | |
| Relationships | Pearson, Spearman, chi-square, Cramér's V, ANOVA, non-parametric | Partial | In `stats/`; some reachable via hypothesis operations |
| | Adjusted (multivariate) comparison | Partial | `adjusted_change` |
| | Kendall | Missing | |
| | Simpson's paradox | Missing | D3 |
| Anomaly | IQR outliers | Elsewhere | `analyst/program.py` |
| | Outlier sensitivity of a change | Full | |
| | Robust z-score, isolation forest, time-series anomalies, group anomalies | Missing | |
| Cohort | All | Missing | |
| Funnel | Historical funnel analysis | Missing | What-if has funnel scenarios only |
| Predictive | Forecast with baseline check | Elsewhere | Copilot: linear trend, one holdout, no prediction interval seen |
| | Regression, classification | Elsewhere | `analyst/ml.py` |
| | Scenarios | Elsewhere | What-if |
| Data quality | Missing, duplicates, schema change, drift | Partial | `data_quality.py`; RCA runs a narrower check |
| | Duplicate identifiers, inconsistent categories, impossible values | Elsewhere / Missing | Copilot has some validity rules |
| Profiling | Column roles, safe aggregation | Elsewhere | `analyst/semantics.py` |
| | Grain inference | Missing | A Copilot `row_definition` is per derived metric |
| Metrics | sum, count, distinct, avg, median, min, max, ratio | Full | |
| | Percentile, weighted average | Missing | |
| | Approved metric definitions | Fix | D8 |
| Planner | Adaptive plan with reasons for each analysis | Partial | Hypothesis mode only; deterministic mode is a fixed pipeline |
| | Follow-up questions in Root Cause | Missing | Exists in Copilot |
| Evidence | Structured finding with effect, test, interval, checks, limits | Partial | Spread across three structures with differing statuses |
| Discovery | Automatic discovery | Elsewhere | `analyst/investigate.py` |
| Reporting | Summary, factors, evidence, charts, limits, follow-ups | Full | Wording affected by D3 and D4 |
| Performance | Budgets and caps | Partial | Bootstrap not budgeted; D5 |

## 5. Proposed design

Principle: extend what exists. One semantic layer, one operation registry, one finding model.

```mermaid
flowchart TD
  P[profiling.py + analyst/semantics.py<br/>roles, grain, safe aggregation] --> M[NEW metric resolution<br/>approved > catalogue > column by role > ask]
  M --> PL[NEW planner<br/>picks operations, records why and why not]
  REG[analysis_ops.py as registry<br/>each operation declares what it requires] --> PL
  LLM[Hypothesis mode: model proposes<br/>over the same registry] --> PL
  PL --> EX[Executor with shared budget and cache]
  EX --> ENG[investigator, root_cause, stats,<br/>new temporal and distribution operations]
  ENG --> F[NEW finding model<br/>one set of statuses]
  F --> REP[Report: existing fields plus additive ones]
  DISC[Automatic Discovery<br/>from analyst/investigate.py] --> PL
```

| Change | Kind | Compatibility |
|---|---|---|
| Add `role`, `additive`, `grain` to the stored profile | Extend `profiling.py` | New keys only; older profiles computed on read |
| Metric resolution module replacing the sum default | New, small | Request shapes unchanged; ambiguity returns the existing 422 with options |
| `percentile` and weighted average in the formula language | Extend `metric_engine.py` and its reference evaluator | Additive |
| `requires` metadata on operations | Extend `analysis_ops.py` | Additive |
| Finding model mapping existing verdicts to one status set | New, built on `stats/result.py` | Existing report fields kept |
| Discovery endpoint and button | New route reusing the Copilot scan | Additive |

No new dependencies: pandas, NumPy, SciPy and scikit-learn cover the planned methods.

## 6. Roadmap

| Increment | Content | Done when |
|---|---|---|
| 1. Correctness | D1–D11 | Each has a synthetic test with a known answer that fails today; noise false-positive rate near the stated 5% level; memory bounded |
| 2. Semantics and metrics | Roles, grain, resolution, percentile, weighted average | Unfamiliar-domain datasets pick a safe aggregation or ask |
| 3. Registry, planner, findings | Adaptive deterministic mode with reasons | Irrelevant analyses are skipped and say why |
| 4. Temporal, distribution, relationships | YoY, WoW, rolling, seasonality (only with at least two cycles), shifts, Simpson check | Known-answer tests |
| 5. Discovery | Ranked findings with a reporting bar | Noise data produces few or no findings |
| 6. Anomaly, cohort, funnel, predictive | Only when required columns exist | Refusals tested as well as results |

This order puts correctness before the profiler-first order in the request, because D1–D4 can give wrong answers today. D1 pulls in the first part of increment 2.

## 7. Decisions needed

1. Start with increment 1 (recommended) or with the profiler and planner.
2. When a metric is ambiguous: ask the user (recommended), or assume and state the assumption.
3. Branch: a new branch for this work, separate from pull request #41.
