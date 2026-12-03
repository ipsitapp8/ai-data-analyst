"""Professional audit report: one self-contained HTML file for a finished analysis.

Everything in it comes from records the app already stores -- the verified dashboard, its evidence records,
the run record and the audit trail. Nothing is written by hand and no number is recomputed here.

The file opens in any browser without the app (the charts are embedded and interactive) and prints cleanly:
use "Print / Save as PDF" in the browser to get a PDF. No server-side PDF library is needed.
"""
from __future__ import annotations

import copy
import datetime as dt
import html as _html
import json
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

REPORT_COLORS = ["#1F4E79", "#2A9D8F", "#E9A23B", "#C8553D", "#6C5B7B", "#5B8E7D"]

_VERDICT = {
    "VERIFIED": ("Fully verified", "ok",
                 "Every figure in this report was recomputed independently and matched."),
    "VERIFIED_WITH_CAVEATS": ("Verified with caveats", "warn",
                              "The analysis was verified, but some items carry caveats. They are listed below."),
    "UNVERIFIED": ("Not verified", "bad",
                   "The independent checker could not confirm this analysis. Treat the figures as unconfirmed."),
}
_EVIDENCE = {"verified": ("Verified", "ok"), "verified_with_caveats": ("Verified with caveats", "warn"),
             "unverified": ("Not verified", "bad")}
_OUTCOME = {"pass": ("Passed", "ok"), "fail": ("Failed", "bad"), "not_run": ("Not run", "warn"),
            "warn": ("Caveat", "warn"), "not_applicable": ("Not applicable", "mute")}

_CSS = """
:root{--ink:#16202b;--mute:#5b6773;--line:#dfe4ea;--soft:#f5f7fa;--navy:#1F4E79;
--ok:#1b7f5c;--okbg:#e6f4ee;--warn:#9a6a00;--warnbg:#fdf3dc;--bad:#b42318;--badbg:#fdecea}
*{box-sizing:border-box}
body{margin:0;background:#eef1f5;color:var(--ink);font:15px/1.6 Inter,"Segoe UI",system-ui,-apple-system,Arial,sans-serif}
.page{max-width:920px;margin:28px auto;background:#fff;padding:56px 64px;box-shadow:0 2px 18px rgba(20,40,70,.10)}
.bar{display:flex;justify-content:space-between;align-items:center;font-size:12px;letter-spacing:.14em;
text-transform:uppercase;color:var(--mute);border-bottom:2px solid var(--navy);padding-bottom:10px}
.bar b{color:var(--navy)}
h1{font-size:27px;line-height:1.25;margin:26px 0 8px;color:var(--ink)}
h2{font-size:17px;margin:38px 0 12px;color:var(--navy);padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:14px;margin:18px 0 6px}
p{margin:8px 0}
.meta{color:var(--mute);font-size:13px}
.verdict{margin:20px 0 6px;padding:16px 20px;border-radius:8px;border-left:6px solid}
.verdict.ok{background:var(--okbg);border-color:var(--ok)}.verdict.warn{background:var(--warnbg);border-color:var(--warn)}
.verdict.bad{background:var(--badbg);border-color:var(--bad)}
.verdict b{font-size:16px}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;font-weight:600;white-space:nowrap}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.warn{background:var(--warnbg);color:var(--warn)}
.pill.bad{background:var(--badbg);color:var(--bad)}.pill.mute{background:var(--soft);color:var(--mute)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:6px 0}
.kpi{border:1px solid var(--line);border-top:4px solid var(--navy);border-radius:8px;padding:14px 16px;background:#fff}
.kpi .v{font-size:26px;font-weight:700;color:var(--navy);line-height:1.2;word-break:break-word}
.kpi .l{font-size:13px;color:var(--mute);margin-top:4px}
.kpi .s{margin-top:8px}
.chart{margin:16px 0 26px;page-break-inside:avoid}
.chart .t{font-weight:600;margin-bottom:2px}
.narr{font-size:15.5px;background:var(--soft);padding:16px 20px;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}
th{text-align:left;background:var(--soft);color:var(--mute);font-weight:600;font-size:12px;text-transform:uppercase;
letter-spacing:.06em}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
tr{page-break-inside:avoid}
.kv td:first-child{width:30%;color:var(--mute)}
ul{margin:6px 0 6px 20px;padding:0}
code,pre{font-family:Consolas,"SFMono-Regular",monospace;font-size:12px}
pre{background:#0f1720;color:#dbe6f1;padding:12px 14px;border-radius:6px;overflow:auto;white-space:pre-wrap}
details{margin:6px 0}summary{cursor:pointer;color:var(--navy);font-weight:600;font-size:13px}
.foot{margin-top:44px;padding-top:12px;border-top:1px solid var(--line);font-size:12px;color:var(--mute)}
.noprint{position:fixed;right:18px;top:14px}
.noprint button{background:var(--navy);color:#fff;border:0;border-radius:6px;padding:9px 16px;font-weight:600;cursor:pointer}
@media print{body{background:#fff}.page{box-shadow:none;margin:0;padding:0;max-width:none}.noprint{display:none}
h2{page-break-after:avoid}details[open] summary{display:none}}
"""


def esc(value: Any) -> str:
    return _html.escape("" if value is None else str(value), quote=True)


def _pill(label: str, kind: str) -> str:
    return f'<span class="pill {kind}">{esc(label)}</span>'


def _nice(text: Any) -> str:
    return esc(str(text or "").replace("_", " "))


def _figure(payload: dict, title: str) -> go.Figure:
    """Rebuild a stored chart in a clean, print-friendly look. Only the look changes, never the data."""
    data = copy.deepcopy(payload)
    layout = data.get("layout")
    if isinstance(layout, dict):
        layout.pop("template", None)  # the sandbox pins another plotly version; its template can be invalid here
    fig = pio.from_json(json.dumps(data))
    fig.update_layout(
        template="plotly_white", title=None, height=360, margin=dict(l=56, r=24, t=16, b=52),
        colorway=REPORT_COLORS, font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#16202b"),
        paper_bgcolor="#fff", plot_bgcolor="#fff", legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(showline=True, linecolor="#c9d1da", gridcolor="#eef1f5", title_font=dict(size=12))
    fig.update_yaxes(showline=True, linecolor="#c9d1da", gridcolor="#eef1f5", title_font=dict(size=12))
    for trace in fig.data:
        if trace.type == "bar" and not getattr(trace.marker, "color", None):
            trace.marker.color = REPORT_COLORS[0]
        elif trace.type in ("scatter", "scattergl") and not getattr(trace.line, "color", None):
            trace.line.color = REPORT_COLORS[0]
    return fig


def _charts_html(charts: list[dict]) -> str:
    out, first = [], True
    for i, chart in enumerate(charts, start=1):
        title = chart.get("title") or f"Chart {i}"
        try:
            fig = _figure(chart["plotly_json"], title)
            # plotly.js is embedded once (first chart) so the file works offline
            div = fig.to_html(full_html=False, include_plotlyjs=True if first else False,
                              config={"displaylogo": False, "responsive": True})
            first = False
        except Exception as e:  # noqa: BLE001 - one unreadable chart must not stop the report
            div = f'<p class="meta">This chart could not be drawn here ({esc(e)}).</p>'
        flag = f" {_pill('Flagged by the checker', 'warn')}" if chart.get("flagged") else ""
        out.append(f'<div class="chart"><div class="t">Figure {i}. {esc(title)}{flag}</div>{div}</div>')
    return "".join(out) or '<p class="meta">This analysis produced no charts.</p>'


def _evidence_rows(records: list[dict]) -> str:
    rows = []
    for rec in records:
        label, kind = _EVIDENCE.get(rec.get("status"), ("No record", "mute"))
        checks = rec.get("checks") or []
        passed = sum(1 for c in checks if c.get("outcome") == "pass")
        detail = "".join(
            f'<li>{_pill(*_OUTCOME.get(c.get("outcome"), (c.get("outcome") or "", "mute")))} '
            f'<b>{_nice(c.get("check"))}</b>{" (required)" if c.get("required") else ""}'
            f'<br><span class="meta">{esc(c.get("detail"))}</span></li>' for c in checks)
        recomputed = f'<div class="meta">Recomputed value: {esc(rec["recomputed_value"])}</div>' \
            if rec.get("recomputed_value") else ""
        rows.append(
            f'<tr><td>{esc(str(rec.get("claim_text") or "")[:200])}{recomputed}'
            f'<details><summary>{passed} of {len(checks)} checks passed</summary><ul>{detail}</ul></details></td>'
            f'<td>{_pill(label, kind)}</td></tr>')
    if not rows:
        return '<p class="meta">No evidence records exist for this analysis (it predates verification).</p>'
    return f'<table><tr><th>Claim</th><th style="width:150px">Status</th></tr>{"".join(rows)}</table>'


def _method_html(manifest: dict | None, dash: dict) -> str:
    if not manifest:
        return '<p class="meta">The run record is not available for this analysis.</p>'
    ds, ver, env = manifest.get("dataset") or {}, manifest.get("versions") or {}, manifest.get("environment") or {}
    sha = ds.get("content_sha256") or dash.get("dataset_fingerprint") or "not recorded"
    models = ", ".join((manifest.get("models") or {}).keys()) or "none (deterministic calculation)"
    rows = [
        ("Dataset", f'{esc(ds.get("filename"))}, version {esc(ds.get("version_number"))}'),
        ("Dataset fingerprint (SHA-256)", f"<code>{esc(sha)}</code>"),
        ("Analysis route", esc((manifest.get("question") or {}).get("route") or dash.get("route"))),
        ("Models used", esc(models)),
        ("Application version", f'{esc(ver.get("app"))} ({esc(ver.get("git_sha") or "no git sha")})'),
        ("Environment", f'Python {esc(env.get("python"))}, pandas {esc(env.get("pandas"))}, '
                        f'sandbox: {esc(env.get("sandbox_backend"))}'),
        ("Scripts executed", str(len(manifest.get("executions") or []))),
        ("Recorded", esc(manifest.get("recorded_at") or "reconstructed from history")),
    ]
    note = manifest.get("reproducibility_note")
    return ('<table class="kv">' + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>"
            + (f'<p class="meta">{esc(note)}</p>' if note else ""))


def _trail_html(trail: dict | None) -> str:
    if not trail:
        return '<p class="meta">The audit trail is not available for this analysis.</p>'
    plan = trail.get("plan") or []
    entries = trail.get("entries") or []
    parts = []
    if plan:
        parts.append("<h3>Analysis plan</h3><ol>" + "".join(
            f'<li>{esc(s.get("description"))}'
            + (f'<br><span class="meta">{esc(s.get("goal"))}</span>' if s.get("goal") else "") + "</li>"
            for s in plan) + "</ol>")
    if entries:
        rows = []
        for e in entries:
            code = e.get("code")
            code_html = (f'<details><summary>Code that produced it</summary><pre>{esc(code)}</pre></details>'
                         if code else "")
            rows.append(f'<tr><td>{esc(e.get("element_label"))}<div class="meta">{esc(e.get("element_type"))}</div></td>'
                        f'<td>{esc(e.get("reasoning"))}{code_html}</td></tr>')
        parts.append('<h3>Where each element came from</h3><table><tr><th style="width:32%">Element</th>'
                     f'<th>Reasoning and source</th></tr>{"".join(rows)}</table>')
    return "".join(parts) or '<p class="meta">No audit entries were recorded.</p>'


def build_report_html(question: dict, dash: dict, evidence: dict | None = None, manifest: dict | None = None,
                      trail: dict | None = None, generated_at: dt.datetime | None = None) -> str:
    """The whole report as one HTML document. ``question`` is a list_questions() row."""
    when = (generated_at or dt.datetime.now()).strftime("%d %b %Y, %H:%M")
    state = dash.get("verdict_state") or ("VERIFIED" if dash.get("verified") else "UNVERIFIED")
    v_title, v_kind, v_text = _VERDICT.get(state, (state, "warn", ""))
    flagged = dash.get("flagged_count", 0)
    ev_sum = dash.get("evidence_summary") or {}

    verdict = (f'<div class="verdict {v_kind}"><b>{esc(v_title)}</b>'
               + (f" &middot; {flagged} item(s) flagged" if flagged else "")
               + f"<div>{esc(v_text)}</div>"
               + (f'<div class="meta" style="margin-top:4px">{ev_sum.get("verified", 0)} of {ev_sum.get("claims", 0)} '
                  "claims passed every required check.</div>" if ev_sum.get("claims") else "")
               + "</div>")

    rejections = ""
    for r in dash.get("rejections") or []:
        issues = "".join(f"<li>{esc(i)}</li>" for i in r.get("issues") or [])
        rejections += (f'<p><b>Checker&#39;s reasoning:</b> {esc(r.get("summary") or "No summary given.")}</p>'
                       + (f"<ul>{issues}</ul>" if issues else ""))

    kpis = "".join(
        f'<div class="kpi"><div class="v">{esc(k.get("value"))}</div><div class="l">{esc(k.get("label"))}</div>'
        + (f'<div class="s">{_pill(*_EVIDENCE[k["evidence_status"]])}</div>' if k.get("evidence_status") in _EVIDENCE
           else "") + "</div>" for k in dash.get("kpis") or [])

    paragraphs = "".join(f"<p>{esc(p)}</p>" for p in (dash.get("narrative") or "").split("\n") if p.strip())
    verification = esc(dash.get("verification_summary") or "")

    body = f"""
<div class="noprint"><button onclick="window.print()">Print / Save as PDF</button></div>
<div class="page">
 <div class="bar"><span><b>Silt</b> &middot; Analysis audit report</span><span>Analysis #{esc(question.get("id"))}</span></div>
 <h1>{esc(question.get("text") or "Analysis")}</h1>
 <div class="meta">Generated {esc(when)} &middot; Data version {esc(dash.get("dataset_version") or "n/a")}</div>
 {verdict}

 <h2>1. Executive summary</h2>
 <div class="narr">{paragraphs or "<p>No narrative was produced.</p>"}</div>

 <h2>2. Key metrics</h2>
 <div class="kpis">{kpis or '<p class="meta">No headline metrics.</p>'}</div>

 <h2>3. Charts</h2>
 {_charts_html(dash.get("charts") or [])}

 <h2>4. How the result was verified</h2>
 <p>{verification or "No verification summary was recorded."}</p>
 {rejections}
 <p class="meta">Each figure is recomputed from the raw data in an isolated environment and compared with the
 reported value. A second model from a different family reviews the method.</p>
 {_evidence_rows((evidence or {}).get("records") or [])}

 <h2>5. Method and reproducibility</h2>
 {_method_html(manifest, dash)}

 <h2>6. Audit trail</h2>
 {_trail_html(trail)}

 <div class="foot">Generated by Silt. This report is produced from stored records: the figures above were not
 edited by hand. Verification shows the figures match the data and method; it does not by itself establish
 that a pattern is caused by any one factor.</div>
</div>"""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Audit report - {esc(str(question.get("text") or "Analysis")[:80])}</title>'
            f"<style>{_CSS}</style></head><body>{body}</body></html>")


def collect_and_build(question: dict, *, get_dashboard, get_evidence, get_manifest, get_audit_trail) -> str:
    """Fetch what the report needs (each part optional) and build it. The fetchers are passed in so this module
    stays free of the API client."""
    dash = get_dashboard(question["id"])
    extras: dict[str, Any] = {}
    for name, fetch in (("evidence", get_evidence), ("manifest", get_manifest), ("trail", get_audit_trail)):
        try:
            extras[name] = fetch(question["id"])
        except Exception:  # noqa: BLE001 - a report without one section is better than no report
            extras[name] = None
    return build_report_html(question, dash, **extras)
