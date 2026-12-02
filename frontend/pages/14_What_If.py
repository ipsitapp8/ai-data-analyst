"""What-if — scenario arithmetic on explicit inputs and assumptions. Outputs are
scenarios, never forecasts."""
from __future__ import annotations

import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api_client import (ApiError, dataset_predict, dataset_what_if, edit_scenario, evaluate_scenarios, list_custom_models,
                        list_datasets, list_scenarios, save_scenario, scenario_baseline, scenario_models)
from style.theme import esc, html, page_header, page_setup, plot, render_sidebar, require_active_team
from what_if_ask import ask_box
from what_if_data import elasticity_panel
from what_if_evidence import explanation_panel, inspector
from what_if_library import editing_banner, library_tab
from what_if_grid import grid_section
from what_if_models import builder_tab, model_choices
from what_if_segments import segments_tab
from what_if_universal import explore_tab
from what_if_time import MAPPING_FIELDS, baseline_caption, compare_tab, legend, period_picker, version_picker
from what_if_decision import (break_even_section, goal_seek_section, simulation_section, verification_panel)

page_setup("What-if")
render_sidebar("what_if")
require_active_team("What-if simulator")
# Page-scoped skin (style/whatif.css): every rule hangs off .wx-scope, so no other page is affected.
from pathlib import Path as _Path
_css = " ".join((_Path(__file__).resolve().parents[1] / "style" / f).read_text(encoding="utf-8") for f in ("whatif.css", "whatif_result.css"))
st.markdown("<style>" + " ".join(line.strip() for line in _css.splitlines() if line.strip()) + "</style>", unsafe_allow_html=True)
html('<div class="wx-scope"></div><div class="wx-eyebrow">What-if</div>'
     '<h1 class="wx-title">What would you like to explore?</h1>'
     '<p class="wx-lede">Explore possibilities, test assumptions and understand potential outcomes before making a decision.</p>')

try:
    catalog = scenario_models()
    datasets = list_datasets()
    saved = list_scenarios()["scenarios"]
    custom_models = list_custom_models()["models"]
except ApiError as e:
    st.error(f"Backend unreachable: {e}")
    st.stop()

html(f'<div class="wx-note">{esc(catalog["disclaimer"])}</div>')
from style.theme import page_intro
page_intro("Test a change before you make it. For example: what happens to profit if price goes up 5%, or to bed use if admissions double?",
           ["Step 1: choose your field (domain) and how to begin; pick a dataset if you have one", "Step 2: pick a suggestion, build your own, or brainstorm with Silt AI", "Step 3: enter the numbers, press Run, and read the result"],
           tip="Results are calculations from your numbers and assumptions. They are not predictions.")
models = model_choices(catalog["models"], custom_models)
explore_tab_, build_tab, segments_tab_, periods_tab, models_tab, saved_tab = st.tabs(["Explore any scenario", "Business scenario", "Segments", "Compare periods",
                                                                         f"Custom models ({len(custom_models)})", f"Saved scenarios ({len(saved)})"])


def data_baseline_note(seed: dict | None, baseline: dict, inputs: dict) -> None:
    """The scenario check covers arithmetic. Say what is known about a baseline taken from data while it is the one in use."""
    if not seed:
        return
    absent = [inputs[k]["label"] for k, v in seed["inputs"].items() if v is None and k in inputs and not baseline.get(k)]
    if absent:
        st.warning(f"Not in the data and still 0: {', '.join(absent)}. Results that depend on them (profit, margin, "
                   "break-even) leave them out until you enter values.")
    if any(v is not None and not math.isclose(baseline.get(k) or 0.0, v, rel_tol=1e-9, abs_tol=1e-6)
                       for k, v in seed["inputs"].items()):
        return
    ver = seed.get("verification") or {}
    if ver.get("status") != "verified":
        st.warning("These figures start from a baseline that is not confirmed by the recorded data. See the baseline check above.")
    elif ver.get("caveats"):
        st.info(f"The baseline reconciles with the recorded data, with {len(ver['caveats'])} caveat(s) listed under the baseline check.")


def render_build():
    model_key = st.selectbox("Model", list(models), format_func=lambda k: models[k]["title"], key="wi_model")
    model = models[model_key]
    editing_banner()
    ask_slot = st.container()
    with st.expander("Formulas this model uses"):
        for f in model["formulas"]:
            st.markdown(f"- `{f}`")

    seed_key = f"wi_seed_{model_key}"
    with st.expander("Take the baseline from a dataset (optional)"):
        if not datasets:
            st.caption("No dataset uploaded.")
        else:
            ds = st.selectbox("Dataset", datasets, format_func=lambda d: d["filename"], key="wi_ds")
            numeric = [None] + [c["name"] for c in ds["profile"].get("columns", []) if c.get("kind") == "numeric"]
            mapping = {}
            if model.get("custom"):
                st.caption("This model's inputs are bound to approved metrics or formulas in its definition. Inputs with no "
                           "binding stay as you enter them.")
            else:
                fields = MAPPING_FIELDS[model_key]
                cols = st.columns(len(fields))
                for c, f in zip(cols, fields):
                    mapping[f] = c.selectbox(f.replace("_", " ").title(), numeric, key=f"wi_map_{model_key}_{f}",
                                             format_func=lambda v: v or "—")
            version = version_picker("wi", ds)
            date_column, period = period_picker("wi", ds, version)
            if st.button("Compute baseline from data", key="wi_base_go"):
                try:
                    base = scenario_baseline(ds["id"], model_key, {k: v for k, v in mapping.items() if v}, date_column=date_column,
                                             period=period, dataset_version=version)
                    st.session_state[seed_key] = base
                    st.session_state["wi_dataset_id"] = ds["id"]
                    st.session_state["wi_baseline_source"] = {"dataset_version": base["provenance"]["dataset_version"], "date_column": date_column,
                                                              "period": base["period"]["spec"], "mapping": {k: v for k, v in mapping.items() if v}}
                    for name, value in base["inputs"].items():
                        if value is not None:
                            st.session_state[f"wi_in_{model_key}_{name}"] = float(value)
                    st.rerun()
                except ApiError as e:
                    st.error(str(e))
    seed = st.session_state.get(seed_key)
    if seed:
        shown = {"dataset": lambda s: f"`{s['formula']}`" + (f" ({s['note']})" if s.get("note") else ""), "formula": lambda s: f"`{s['formula']}` (your formula)",
                 "semantic_metric": lambda s: f"approved metric “{s['metric']}” v{s['metric_version']} `{s['formula']}`"}
        lines = [f"**{models[model_key]['inputs'][k]['label']}**: " + (shown[s["source"]](s) if s["source"] in shown else "not in the data — enter a value")
                 for k, s in seed["sources"].items()]
        baseline_caption(seed)
        st.caption("Where each input came from: " + " · ".join(lines))

    html('<div class="ds-section-title" style="margin-top:8px;">Baseline</div>')
    baseline, cols = {}, st.columns(len(model["inputs"]))
    for c, (name, rule) in zip(cols, model["inputs"].items()):
        baseline[name] = c.number_input(f"{rule['label']} ({rule['unit']})", min_value=float(rule.get("min", 0.0)),
                                        max_value=float(rule["max"]) if "max" in rule else None, value=0.0,
                                        key=f"wi_in_{model_key}_{name}", format="%.4f")
    assumptions = {}
    for name, rule in model["assumptions"].items():
        assumptions[name] = st.slider(rule["label"], float(rule["min"]), float(rule["max"]), float(rule["default"]), 0.01,
                                      help=rule["help"], key=f"wi_as_{model_key}_{name}")
    assumption_sources = {}
    if "price_elasticity" in model["assumptions"]:
        assumption_sources = elasticity_panel(model_key, datasets, f"wi_as_{model_key}_price_elasticity", assumptions["price_elasticity"])

    html('<div class="ds-section-title" style="margin-top:8px;">Your scenario</div>')
    adjustments, cols = {}, st.columns(len(model["inputs"]))
    for c, (name, rule) in zip(cols, model["inputs"].items()):
        pct = c.number_input(f"{rule['label']} change %", min_value=-100.0, max_value=1000.0, value=0.0, step=1.0,
                             key=f"wi_adj_{model_key}_{name}")
        if pct:
            adjustments[name] = {"type": "pct", "value": pct}
    c1, c2 = st.columns(2)
    spread = c1.number_input("Optimistic / pessimistic spread % (0 = leave out)", 0.0, 100.0, 10.0, 1.0, key="wi_spread")
    sens = c2.number_input("Sensitivity: move each input by ± %", 1.0, 100.0, 10.0, 1.0, key="wi_sens")

    payload = {"model": model_key, "baseline": baseline, "assumptions": assumptions, "assumption_sources": assumption_sources,
               "sensitivity_pct": sens,
               "scenarios": {"your scenario": adjustments} if adjustments else {},
               "spread_pct": spread if spread else None}
    try:
        out = evaluate_scenarios(payload)
    except ApiError as e:
        st.error(f"These inputs are not valid: {e}")
        return

    with ask_slot:
        ask_box(model_key, model, baseline, assumptions)
    primary = out["primary_output"]
    names = {"baseline": out["baseline"]["outputs"], **{k: v["outputs"] for k, v in out["scenarios"].items()}}
    table = pd.DataFrame({k: {model["outputs"][o]: v.get(o) for o in model["outputs"]} for k, v in names.items()})
    html(f'<div class="ds-section-title" style="margin-top:14px;">Scenario comparison — {esc(model["outputs"][primary])} is the headline</div>')
    st.dataframe(table.style.format("{:,.2f}", na_rep="—"), use_container_width=True)
    data_baseline_note(seed, baseline, model["inputs"])
    fig = go.Figure(go.Bar(x=list(names), y=[v.get(primary) or 0 for v in names.values()]))
    fig.update_layout(title=f"{model['outputs'][primary]} by scenario (hypothetical)")
    plot(fig, height=280)

    left, right = st.columns(2)
    with left:
        rows = out["sensitivity"]["rows"]
        base_value = out["baseline"]["outputs"].get(primary) or 0
        tornado = go.Figure()
        tornado.add_bar(y=[r["label"] for r in rows][::-1], x=[r["low"] - base_value for r in rows][::-1], orientation="h", name=f"−{sens:g}%")
        tornado.add_bar(y=[r["label"] for r in rows][::-1], x=[r["high"] - base_value for r in rows][::-1], orientation="h", name=f"+{sens:g}%")
        tornado.update_layout(barmode="overlay", title=f"Sensitivity of {model['outputs'][primary].lower()} to each input")
        plot(tornado, height=300, showlegend=True, restyle_traces=False)
    with right:
        mine = out["scenarios"].get("your scenario")
        if mine and mine["contributions"]["by_input"]:
            contrib = mine["contributions"]["by_input"]
            wf = go.Figure(go.Waterfall(x=[model["inputs"][k]["label"] for k in contrib] + ["Total change"],
                                        y=list(contrib.values()) + [sum(contrib.values())],
                                        measure=["relative"] * len(contrib) + ["total"]))
            wf.update_layout(title="What each changed input contributes")
            plot(wf, height=300, restyle_traces=False)
            st.caption(mine["contributions"]["method"] + "; contributions sum exactly to the change.")
        else:
            html('<div class="ds-row-meta" style="padding:30px 0;">Change an input above to see what each change contributes.</div>')

    html('<div class="ds-section-title" style="margin-top:8px;">Assumptions the data does not support</div>')
    for a in out["unsupported_assumptions"]:
        html(f'<div class="ds-row-meta" style="padding:3px 0;">• {esc(a)}</div>')

    for key, notes in (out.get("constraint_notes") or {}).items():
        for n in notes:
            st.warning(f"{'Baseline' if key == 'baseline' else key}: {n['message']}")
    if out.get("break_even"):
        break_even_section(out, model_key)
    verification_panel(out.get("verification"), "Independent check of the scenario arithmetic")
    explanation_panel(out.get("explanation"))
    inspector(model_key, model, payload, list(out["scenarios"]), st.session_state.get("wi_dataset_id") if seed else None)
    simulation_options = simulation_section(model_key, model, baseline, assumptions, adjustments)
    goal_seek_section(model_key, model, baseline, assumptions, adjustments)
    grid_section(model_key, model, baseline, assumptions, adjustments)

    editing = st.session_state.get("wi_editing")
    # What a save records about the data: a freshly taken baseline if there is one, otherwise what the opened scenario was built on.
    if seed:
        dataset_id, source = st.session_state.get("wi_dataset_id"), st.session_state.get("wi_baseline_source")
    elif editing and editing["model"] == model_key:
        dataset_id, source = editing["dataset_id"], editing["baseline_source"]
    else:
        dataset_id, source = None, None
    if seed and source:
        # Which approved metric versions the baseline was computed with, for the inputs still holding those values.
        source = {**source, "taken_with": {
            k: {"metric_id": s["metric_id"], "metric_version": s["metric_version"]} for k, s in seed["sources"].items()
            if s.get("source") == "semantic_metric" and seed["inputs"].get(k) is not None and baseline.get(k) == float(seed["inputs"][k])}}
    record = {**payload, "dataset_id": dataset_id, **({"baseline_source": source} if dataset_id and source else {}),
              **({"simulation": simulation_options} if simulation_options else {})}
    if editing and editing["model"] == model_key:
        u1, u2 = st.columns([3, 1])
        new_name = u1.text_input("Name", value=editing["name"], key="wi_edit_name", max_chars=120, label_visibility="collapsed")
        if u2.button("Update saved scenario", type="primary", key="wi_update", disabled=not new_name.strip()):
            try:
                edit_scenario(editing["id"], {**record, "name": new_name.strip(),
                                              "keep_outdated_baseline": bool(st.session_state.get("wi_keep_outdated"))})
                st.session_state.pop("wi_editing", None)
                st.success("Updated. Earlier evidence for this scenario is kept.")
                st.rerun()
            except ApiError as e:
                st.error(str(e))
    s1, s2 = st.columns([3, 1])
    name = s1.text_input("Save as", key="wi_name", max_chars=120, label_visibility="collapsed", placeholder="Name this scenario to save it as a new one")
    if s2.button("Save as new", type="primary" if not editing else "secondary", key="wi_save", disabled=not name.strip()):
        try:
            save_scenario({**record, "name": name.strip()})
            st.success("Saved.")
            st.rerun()
        except ApiError as e:
            st.error(str(e))

with explore_tab_:
    explore_tab(datasets)

with build_tab:
    render_build()

with segments_tab_:
    segments_tab(models, datasets)

with periods_tab:
    compare_tab(models, datasets)

with models_tab:
    builder_tab(custom_models)

with saved_tab:
    library_tab(models, saved)
