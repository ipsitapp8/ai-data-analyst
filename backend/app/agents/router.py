"""Router node: choose the cheapest graph path that can answer the question
properly, and say why.

Routes
    clarify       the question names something with more than one approved
                  meaning, or matches several columns equally -- ask, don't guess
    fast          a simple aggregation: deterministic engine, no model, no
                  generated code
    root_cause    "why did X change": the deterministic investigator
    comparison    "is X different between groups", "is X related to Y": a
                  validated plan carried out by the statistics engine
    inquiry       an investigation that is not a change over time (why is X low,
                  what is associated with X), run by app.inquiry;
                  "inquiry_hypothesis" also tests explanations a model proposes
    statistical   trends, outliers and comparisons the planner above could not
                  read: the full pipeline, with the Planner told what a
                  statistical answer needs
    standard      everything else: the full pipeline

The decision is rule-based on purpose. It is deterministic, costs nothing, can
be unit-tested exhaustively, and every decision is written to the run trace
with the rules that fired. Each route also carries its own budget, so a run
that was judged simple cannot quietly become an expensive one.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any, Callable

from app import column_scale, comparison, config, fastpath, investigator, revenue, runtime, semantic
from app import metric_engine as me
from app.agents.state import AgentState, update_stage
from app.database import SessionLocal
from app.inquiry import planner as inquiry_planner
from app.models import Question

ROUTES = ("clarify", "fast", "root_cause", "hypothesis", "comparison", "inquiry", "inquiry_hypothesis", "statistical",
          "standard")

_ROOT_CAUSE = re.compile(
    r"\bwhy\b|root cause|what (?:caused|drove|is driving|explains|led to)|reasons? (?:for|behind)|"
    r"drivers? of|what(?:'s| is) behind|explain the (?:drop|decline|increase|rise|change|fall|spike|dip)",
    re.IGNORECASE)
_STATISTICAL = re.compile(
    r"\btrend|over time|correlat|outlier|anomal|distribut|compar|versus|\bvs\b|significan|seasonal|"
    r"growth rate|month over month|year over year|\bmom\b|\byoy\b|variance|spread|relationship between",
    re.IGNORECASE)

# Per-route ceilings. 0 = "none allowed" for the deterministic routes; the
# model-driven routes inherit the configured run budget.
ROUTE_BUDGETS = {
    "fast": {"llm_calls": 0, "sandbox_runs": 0, "seconds": 60},
    "root_cause": {"llm_calls": 0, "sandbox_runs": 0, "seconds": 120},
    "clarify": {"llm_calls": 0, "sandbox_runs": 0, "seconds": 30},
    # A validated plan carried out by the statistics engine: no generated code. The one model call
    # allowed is the plan proposal, made before routing and only when COMPARISON_MODEL_PLANNER is on.
    "comparison": {"llm_calls": 1, "sandbox_runs": 0, "seconds": 120},
    # Model-driven, but with its own ceiling and no generated code at all.
    "hypothesis": {"llm_calls": config.HYP_MAX_LLM_CALLS, "sandbox_runs": 0, "seconds": config.HYP_MAX_SECONDS + 60},
    "inquiry": {"llm_calls": 0, "sandbox_runs": 0, "seconds": 120},
    # one request for proposals, with a retry; every test of them is deterministic
    "inquiry_hypothesis": {"llm_calls": 2, "sandbox_runs": 0, "seconds": 180},
}

STATISTICAL_HINT = """
This is a statistical question (trend / comparison / outliers). The plan must:
- report the number of observations behind every comparison;
- report an effect size (difference or ratio), not only a direction;
- say when a sample is too small to support a conclusion;
- describe associations as associations -- do not state or imply causes.
"""


def _codes_among(names: list[str], profile: dict, read_data: Callable[[], Any] | None) -> list[str]:
    """Those of the named columns that hold category codes. Only a numeric column with few different values can, so the
    rows are read for those alone."""
    possible = [c["name"] for c in profile.get("columns", []) if c["name"] in names and c.get("kind") == "numeric"
                and 2 < (c.get("unique_count") or 0) <= column_scale.MAX_CODES]
    if not possible or read_data is None:
        return []
    try:
        df = read_data()
        found = {c: column_scale.classify(df, c) for c in possible if c in df.columns}
    except (me.FormulaError, KeyError, OSError, UnicodeDecodeError, ValueError):
        return []                    # the rows are an aid here: a question is still routed when they cannot be read
    return [c for c, scale in found.items() if scale is not None and scale.kind == column_scale.CODE]


def _averaged_columns(formula: str) -> list[str]:
    """The columns a formula adds up, averages or takes the middle of."""
    try:
        parsed = me.parse_formula(formula)
    except me.FormulaError:
        return []
    return [over for fn, over in parsed.aggregations if fn in ("sum", "avg", "median") and isinstance(over, str)]


def _count_the_codes(coded: list[str], reasons: list[str], metrics: list[dict]) -> dict:
    return {"route": "inquiry", "metrics": metrics, "otherwise": "standard",
            "reasons": reasons + [f"'{', '.join(coded)}' holds category codes, so it is counted and grouped by, not averaged"]}


def decide(question_text: str, profile: dict, resolution: dict, forced: str | None = None,
           model_available: bool = False, read_data: Callable[[], Any] | None = None) -> dict:
    """Pure routing decision. Returns {"route", "reasons", ...route-specific keys}.

    `model_available` says whether a model provider can be called; with it, a
    "why did X change" question goes to the hypothesis engine instead of the
    deterministic investigator. `read_data` loads the dataset's rows, needed only
    when a metric has to be worked out from them (revenue with no revenue column)."""
    reasons: list[str] = []
    if forced in ("inquiry", "inquiry_hypothesis"):
        # Submitted through the investigations API, which validated the plan stored with the investigation.
        return {"route": forced, "reasons": [f"route requested at submission: {forced}"],
                "metrics": resolution.get("metrics") or []}
    if resolution.get("ambiguous"):
        amb = resolution["ambiguous"][0]
        return {
            "route": "clarify",
            "reasons": [f"'{amb['term']}' has {len(amb['candidates'])} approved definitions"],
            "clarification": {
                "reason": f"'{amb['term']}' is defined more than one way for this team. Which one do you mean?",
                "options": [{"label": f"{c['name']} = {c['formula']}",
                             "question": f"{question_text.rstrip('?. ')} (using the metric \"{c['name']}\")"}
                            for c in amb["candidates"]],
            },
        }
    metrics = resolution.get("metrics") or []
    if metrics:
        reasons.append("approved metric(s): " + ", ".join(m["name"] for m in metrics))

    if forced in ("root_cause", "standard", "statistical"):
        reasons.append(f"route requested at submission: {forced}")
        if forced != "root_cause":
            return {"route": forced, "reasons": reasons, "metrics": metrics}

    own = inquiry_planner.own_words(question_text, [c["name"] for c in profile.get("columns", [])])
    is_root_cause = forced in ("root_cause", "hypothesis") or bool(_ROOT_CAUSE.search(own))
    if not is_root_cause:
        parsed = fastpath.parse(question_text, profile, metrics)
        if parsed is not None and parsed["kind"] == "ambiguous":
            return {"route": "clarify", "reasons": [parsed["reason"]],
                    "clarification": {"reason": parsed["reason"] + " Which one do you mean?",
                                      "options": parsed["options"]}}
        if parsed is not None:
            if not parsed["explanation"].startswith("Approved metric"):          # a team's own definition is its decision
                coded = _codes_among(_averaged_columns(parsed["formula"]), profile, read_data)
                if coded:
                    return _count_the_codes(coded, reasons, metrics)
            return {"route": "fast", "reasons": reasons + [f"simple aggregation: {parsed['explanation']}"],
                    "spec": parsed, "metrics": metrics}
        if config.COMPARISON_ROUTE_ENABLED and forced is None:
            compared = comparison.parse(question_text, profile)
            if compared is not None and compared["kind"] == "ambiguous":
                return {"route": "clarify", "reasons": [compared["reason"]],
                        "clarification": {"reason": compared["reason"] + " Which one do you mean?",
                                          "options": compared["options"]}}
            if compared is not None:
                plan = compared["plan"]
                measured = {"groups": [plan["outcome"]], "correlation": [plan["outcome"], plan["explanatory"]]}
                coded = _codes_among(measured.get(plan["family"], []), profile, read_data)
                if coded:
                    return _count_the_codes(coded, reasons, metrics)
                return {"route": "comparison", "reasons": reasons + [f"comparison of two columns: {compared['explanation']}",
                                                                     "answered by the statistics engine from a validated plan"],
                        "spec": compared["plan"], "metrics": metrics}

    if is_root_cause:
        spec = investigator.infer_spec(profile, question_text, metrics)
        if spec is None and read_data is not None and revenue.asks_revenue(question_text):
            try:        # no column records revenue: it may be calculable record by record from the file's columns
                spec = investigator.infer_spec(profile, question_text, metrics, read_data())
            except (me.FormulaError, OSError, UnicodeDecodeError, ValueError):
                spec = None
        has_time = any(c.get("kind") == "datetime" for c in profile.get("columns", []))
        if forced != "root_cause" and has_time and model_available and (config.HYPOTHESIS_ENGINE_ENABLED or forced == "hypothesis"):
            # The engine reads the question itself, so it needs only a date column.
            return {"route": "hypothesis",
                    "reasons": reasons + ["asks for the cause of a change", "a model is available to propose and steer hypotheses"],
                    "spec": spec or {}, "metrics": metrics}
        if forced == "hypothesis":
            reasons.append("hypothesis engine requested, but " + ("no model provider is available" if has_time
                                                                  else "the dataset has no date column"))
        if forced == "root_cause":
            # Submitted through the investigations API: the explicit spec is
            # stored with the investigation and the node loads it from there.
            return {"route": "root_cause", "reasons": reasons, "spec": spec or {}, "metrics": metrics}
        if spec is not None:
            return {"route": "root_cause",
                    "reasons": reasons + ["asks for the cause of a change",
                                          f"metric {spec['formula']} over time column {spec['time_column']}"],
                    "spec": spec, "metrics": metrics}
        if not has_time and not inquiry_planner.is_temporal(own):
            return {"route": "inquiry", "metrics": metrics,
                    "reasons": reasons + ["asks what explains a level or a difference, not a change over time"],
                    "otherwise": "statistical"}
        reasons.append("asks for the cause of a change, but no time column or no single metric could be identified")
        return {"route": "statistical", "reasons": reasons, "metrics": metrics}

    if _STATISTICAL.search(question_text):
        return {"route": "statistical", "reasons": reasons + ["trend / comparison / outlier wording"], "metrics": metrics}
    return {"route": "standard", "reasons": reasons + ["no cheaper route applies"], "metrics": metrics}


def _inquiry_can_run(state: AgentState) -> bool:
    """Whether the investigation planner can turn this question into a plan for this file."""
    try:
        df = me.load_frame(state["csv_path"])
        plan = inquiry_planner.make_plan(state["question_text"], df)
    except (me.FormulaError, OSError, UnicodeDecodeError, ValueError):
        return False
    return plan.ok and plan.engine != "temporal"


def apply_budget(route: str) -> dict:
    """Tighten the current run's budget to the route's ceiling."""
    limits = ROUTE_BUDGETS.get(route)
    ctx = runtime.current()
    applied = {"llm_calls": config.RUN_MAX_LLM_CALLS, "sandbox_runs": config.RUN_MAX_SANDBOX_RUNS,
               "cost_usd": config.RUN_MAX_COST_USD}
    if limits is None:
        return applied
    applied.update({"llm_calls": limits["llm_calls"], "sandbox_runs": limits["sandbox_runs"],
                    "seconds": limits["seconds"]})
    if ctx is not None:
        # -1 sentinel: "none allowed" (0 already means unlimited in RunContext)
        ctx.max_llm_calls = limits["llm_calls"] if limits["llm_calls"] else -1
        ctx.max_sandbox_runs = limits["sandbox_runs"] if limits["sandbox_runs"] else -1
        cap = dt.datetime.utcnow() + dt.timedelta(seconds=limits["seconds"])
        ctx.deadline_at = min(ctx.deadline_at, cap) if ctx.deadline_at else cap
    return applied


def router_node(state: AgentState) -> dict:
    question_id = state["question_id"]
    update_stage(question_id, "routing", "Choosing how to answer this question")
    db = SessionLocal()
    try:
        question = db.get(Question, question_id)
        forced = question.route if question is not None else None
        try:
            resolution = semantic.resolve(db, question.team_id, question.dataset_id, state["question_text"])
        except Exception:  # noqa: BLE001 - the semantic layer is an aid; routing works without it
            resolution = {"metrics": [], "ambiguous": [], "dimensions": []}
        from app.agents import llm_client

        decision = decide(state["question_text"], state["profile"], resolution, forced,
                          read_data=lambda: me.load_frame(state["csv_path"]),
                          model_available=llm_client.provider_available("submit_understanding"))
        if (decision["route"] in ("statistical", "standard") and forced is None and config.COMPARISON_ROUTE_ENABLED
                and config.COMPARISON_MODEL_PLANNER and comparison.asks_for_comparison(state["question_text"])
                and llm_client.provider_available(comparison.PLAN_TOOL_NAME)):
            # The deterministic planner could not read the question. A model may propose a plan;
            # it is used only if it validates, and the question keeps its route otherwise.
            proposed = comparison.propose_with_model(state["question_text"], state["profile"])
            if proposed is not None:
                decision = {**decision, "route": "comparison", "spec": proposed,
                            "reasons": decision["reasons"] + ["a model proposed a comparison plan, and it passed validation"]}
        if decision["route"] == "inquiry" and forced is None and not _inquiry_can_run(state):
            decision = {**decision, "route": decision.get("otherwise", "statistical"),
                        "reasons": decision["reasons"] + ["the investigation engine could not read the question"]}
        if question is not None:
            question.route = decision["route"]
            if decision["route"] == "clarify":
                question.clarification_json = decision["clarification"]
            db.commit()
    finally:
        db.close()
    budget = apply_budget(decision["route"])
    runtime.record_event("route", decision["route"], {"reasons": decision["reasons"], "budget": budget})
    out: dict = {"route": decision["route"], "route_reasons": decision["reasons"],
                 "approved_metrics": decision.get("metrics") or []}
    if decision["route"] == "clarify":
        out["clarification"] = decision["clarification"]
    if "spec" in decision:
        out["route_spec"] = decision["spec"]
    if decision["route"] == "statistical":
        out["planner_hint"] = STATISTICAL_HINT
    return out
