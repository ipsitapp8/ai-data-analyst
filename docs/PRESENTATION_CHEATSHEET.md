# Silt: presentation cheat sheet (Root cause, What-if, and "why not just ask Claude?")

Simple language, built from the project's own docs (`HYPOTHESIS_ENGINE.md`, `VIVA_GUIDE_Agents_and_WhatIf.md`,
`RCA_ENGINE_AUDIT.md`). Read it twice, then say it in your own words.

---

## 1. The one-line answer to "why not just use Claude?"

> "Claude gives an answer you have to trust. Silt gives an answer you can **check**: the numbers are calculated by
> code on **your** data, a second model from a different family re-checks them, and every figure comes with proof,
> a re-runnable record and an audit report."

**What a chat AI cannot do, and Silt does**

| A chat AI | Silt |
|---|---|
| Reads a pasted sample or a summary of your file | Runs code on the **whole file**, in an isolated sandbox (no network, read-only, limits) |
| The AI may do the maths itself, so it can be wrong | **The language model never calculates**: Python and pandas do |
| Nobody checks it | A **Critic** from a different model family recomputes and reviews; each claim gets an evidence record (verified / caveats / not verified) |
| Different answer next time, no record | A **run record**: dataset fingerprint (SHA-256), models, code, environment. Re-run on the same data gives the same numbers |
| One chat, then it is gone | Saved datasets, teams and logins, shareable read-only links, scheduled re-runs with alerts |
| Cannot show where a number came from | **Audit trail**: click any number to see the code and data behind it |
| Hard to prove to a manager or auditor | One-click **professional audit report** (Reports page, or "Audit report" on a dashboard) |

**If the teacher says "Claude writes an audit too":** "Yes, it writes one, but it cannot prove it. Ours is generated
from stored evidence (code, data version, independent re-calculation), so a reviewer can re-run and verify every
line. That is the difference between a *write-up* and an *audit*."

Be honest about limits (it earns marks): depends on API quotas, runs on uploaded tables, verification shows figures
match the method, not that something is *caused* by a factor.

---

## 2. Root cause: "why did this number change?"

**In one line:** you ask "why did revenue fall in March?" and Silt tests several possible explanations against the data
and tells you which are **supported**, which are **weakened**, and which it **cannot tell**.

**How it works (say it as a story)**
1. **Understand the question:** which metric, which two periods, up or down. The reply is validated (the formula must
   use real columns; periods outside the data are fixed).
2. **Baseline (no AI):** did it really change? By how much? Is the change bigger than normal day-to-day ups and downs? If
   the change is tiny, it stops: "nothing to explain".
3. **Scan (no AI):** split the change by every dimension (region, product, channel...) and see where it is concentrated.
4. **Hypotheses:** the AI **proposes** explanations ("the drop is in the South", "fewer units, not lower price").
   Each must name one test it can be checked with.
5. **Test (no AI):** code runs each test on the data. There are about 18 tests (segment contribution, price vs volume,
   mix shift, change point, correlation...). No generated code, no SQL.
6. **Follow up:** the AI may pick one more test after seeing results (bounded loop).
7. **Report:** the AI writes the summary, but it is **thrown away** if it contains a number the tests did not
   produce, or claims a cause it has not proven.

**Statuses:** `supported`, `weakened`, `inconclusive` (too little data or can't tell), `not_testable`.
Not-testable or failed is *absence of evidence*; it never counts against an explanation.

**Key sentences to remember**
- "The AI proposes, the code decides."
- "Data being consistent with an explanation is not proof of cause, so we say *supported*, not *caused*."
- "There is **no fake confidence score**; each status has its reasons and effect size."
- If no AI is available it falls back to a rule-based investigator, so it still answers.

**Demo (60-90 s):** open Root cause → ask "Why did revenue drop in <month>?" → show Findings (supported / weakened) →
Evidence step (the test behind a finding) → mention History.

---

## 3. What-if: "what happens if I change X?"

**In one line:** a calculator for decisions. You give today's numbers (baseline), describe a change (scenario), and it
shows before and after, the arithmetic, a check, and a plain-English explanation.

**It is arithmetic on your stated inputs. It is not a forecast and not AI.** (Say this first, it is the honest framing.)

**Worked example (memorise it)**
- Price 100, volume 1,000, unit cost 60, fixed cost 20,000 → profit = (100−60)×1,000 − 20,000 = **20,000**
- Price +10% → price 110 → profit = **30,000**
- **Break-even** = 20,000 ÷ (100−60) = **500 units**; safety margin 50%
- **Goal seek:** "what price gives profit 30,000?" → **110**
- **Attribution:** price +10% and volume +20% → profit +20,000; price explains 11,000, volume 9,000 (sums exactly)
- **Elasticity** (a number the user types): volume = 1,000 × (1 + (−1.5)(0.10)) = **850**

**The four starting points** (each its own workflow): *Explore suggestions*, *Use my dataset*, *Build a scenario
manually*, *Brainstorm with Silt AI*.

**Why it can be trusted:** a second, separately written implementation recomputes every result (`scenario_verify`).
Impossible inputs (negative price, rate over 100%) are **rejected with a reason**, never silently fixed. The What-if page
and the Copilot use the same service, so they always give identical numbers.

**Demo (60-90 s):** What-if → pick a starting point → set price +10% → show the before/after table and chart → open break-even
→ read the explanation.

---

## 4. Dashboard and report: what to show

- The dashboard opens with the **verdict banner** (Verified / with caveats / Not verified), then **key numbers**, then
  **2-3 charts**, then the **summary**. "How these numbers were checked" and "Customize charts" are tucked below, for
  anyone who wants proof.
- Click **Audit report** (top right) → **Download report**: a full document with executive summary, metrics, figures,
  per-claim evidence, method and reproducibility, and the audit trail. Open it in a browser; **Print → Save as PDF**.
- Show one number's **Audit Trail**: the code that produced it. This is the moment that answers the teacher.

---

## 5. Likely questions, short answers

1. **What did you build yourself?** Be specific and honest about your part and your partner's.
2. **How do you know the AI is not wrong?** It never calculates; a different-family Critic re-checks; each claim has an evidence record.
3. **Is the AI-written code safe?** It runs in a Docker sandbox: no network, read-only filesystem, no capabilities, memory/CPU/process limits.
4. **What if the AI provider is down or rate limited?** Multi-provider failover; the deterministic paths still answer.
5. **Does root cause prove the cause?** No. It says *supported by the data*; causation needs more than data.
6. **Is What-if a prediction?** No. It is arithmetic on your assumptions, labelled as such.
7. **Limitations?** API quota; works on uploaded tables; verification checks method and numbers, not business truth.
8. **What next?** Auto-deploy, more domains for What-if, PDF export on the server, more data connectors.
