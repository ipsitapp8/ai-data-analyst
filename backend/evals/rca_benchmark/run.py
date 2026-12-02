"""Run the RCA benchmark through the API: upload each dataset, ask each question the way the Investigations page does,
run the job, and grade how the question was read and whether an answer came back.

    python backend/evals/rca_benchmark/run.py [dataset ...] [--json out.json] [--quiet]

No AI model is used (provider keys are blanked), so this measures the deterministic planner and engines. The
numbers in the answers are checked separately by verify.py against pandas/SciPy.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
sys.path[:0] = [str(BACKEND), str(HERE)]
SCRATCH = Path(tempfile.mkdtemp(prefix="silt_bench_"))
os.environ.update(DB_PATH=str(SCRATCH / "bench.db"), DATA_DIR=str(SCRATCH / "data"),
                  UPLOADS_DIR=str(SCRATCH / "data" / "uploads"), WORKSPACES_DIR=str(SCRATCH / "data" / "workspaces"),
                  JWT_SECRET_KEY="benchmark-only-secret-key-not-for-production", SANDBOX_BACKEND="subprocess",
                  JOB_WORKERS="0", GEMINI_API_KEY="", LLAMA_API_KEY="", SCHEDULER_ENABLED="false",
                  INTERNAL_AUTH_SECRET="", SMTP_USER="", SMTP_PASSWORD="", DATABASE_URL=os.getenv("TEST_DATABASE_URL", ""),
                  RATE_LIMIT_ENABLED="false")

import logging  # noqa: E402
import warnings  # noqa: E402

logging.disable(logging.INFO)

warnings.filterwarnings("ignore")
import builders  # noqa: E402
import cases  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import jobs  # noqa: E402
from app.main import app  # noqa: E402


def parse(expect: str) -> dict:
    outcome, *rest = expect.split("|")
    return {"outcome": outcome.split("/"), **dict(r.split("=", 1) for r in rest)}


def grade(want: dict, plan: dict, status: str, detail: str) -> list[str]:
    """What is wrong with how the question was handled; empty when nothing is."""
    got = plan.get("intent") or ""
    asked = plan.get("clarification")
    refused = plan.get("unanswerable")
    problems = []
    allowed = want["outcome"]
    if status in ("clarify", "no"):
        if status not in allowed:
            problems.append(f"{status}: {detail[:160]}")
        return problems
    if not set(allowed) - {"clarify", "no"}:
        return [f"answered as {got} but expected {'/'.join(allowed)}"]
    if got not in allowed:
        problems.append(f"intent {got}, expected {'/'.join(allowed)}")
    if status != "done":
        problems.append(f"{status}: {detail[:200]}")
    target = plan.get("target") or {}
    columns = target.get("columns") or []
    if "t" in want and want["t"] not in columns:
        problems.append(f"outcome {columns or target.get('label')}, expected {want['t']}")
    if "calc" in want:
        calculated = plan.get("calculated") or {}
        if want["calc"].lower() not in str(calculated.get("label", "")).lower() + " " + str(calculated.get("column", "")).lower() \
                + " " + str(target.get("label", "")).lower():
            problems.append(f"no calculated {want['calc']} (outcome {target.get('label')})")
    if "g" in want:
        groups = [plan.get("factor"), *(plan.get("dimensions") or []), *(plan.get("separate") or [])]
        if want["g"] not in groups:
            problems.append(f"grouping {plan.get('factor')}, expected {want['g']}")
    if "f" in want and want["f"] not in [f["column"] for f in plan.get("filters") or []]:
        problems.append(f"no filter on {want['f']}")
    if "other" in want and want["other"] not in columns + ((plan.get("other") or {}).get("columns") or []):
        problems.append(f"second variable missing {want['other']}")
    if refused or asked:
        problems.append("plan holds a clarification")
    return problems


class Session:
    def __init__(self, client: TestClient):
        self.client = client
        email = f"{uuid.uuid4().hex[:10]}@bench.example"
        r = client.post("/api/auth/signup", json={"email": email, "password": uuid.uuid4().hex, "display_name": "Benchmark"})
        r.raise_for_status()
        body = r.json()
        auth = {"Authorization": f"Bearer {body['access_token']}"}
        community = client.post("/api/communities", json={"name": "bench"}, headers=auth).json()["id"]
        team = client.post(f"/api/communities/{community}/teams", json={"name": "bench"}, headers=auth).json()["id"]
        self.headers = {**auth, "X-Team-Id": str(team)}

    def upload(self, path: Path, name: str) -> int:
        with open(path, "rb") as handle:
            r = self.client.post("/api/datasets/upload", files={"file": (name, handle, "text/csv")}, headers=self.headers)
        if r.status_code >= 300:
            raise RuntimeError(f"upload of {name} failed: {r.status_code} {r.text[:300]}")
        body = r.json()
        return body.get("id") or body.get("dataset_id") or body["dataset"]["id"]

    def ask(self, dataset_id: int, question: str, parent: int | None) -> dict:
        payload = {"dataset_id": dataset_id, "question": question, "parent_id": parent}
        started = time.monotonic()
        planned = self.client.post("/api/investigations/plan", json=payload, headers=self.headers)
        if planned.status_code != 200:
            return {"status": "http", "detail": f"plan {planned.status_code} {planned.text[:300]}", "plan": {}}
        body = planned.json()
        plan = body["plan"]
        r = self.client.post("/api/investigations/ask", json=payload, headers=self.headers)
        if r.status_code == 422:
            status = "clarify" if body.get("clarification") and (body["clarification"].get("options")) else "no"
            return {"status": status, "detail": str(r.json().get("detail")), "plan": plan,
                    "clarification": body.get("clarification")}
        if r.status_code >= 300:
            return {"status": "http", "detail": f"ask {r.status_code} {r.text[:300]}", "plan": plan}
        made = r.json()
        try:
            jobs.run_inline(made["job_id"])
        except Exception as e:  # noqa: BLE001 - a crash is a result
            return {"status": "crash", "detail": f"{type(e).__name__}: {e}", "plan": plan}
        got = self.client.get(f"/api/investigations/{made['investigation_id']}", headers=self.headers).json()
        report = got.get("report") or {}
        ok = got.get("status") in ("complete", "inconclusive", "partial") and bool(report)
        return {"status": "done" if ok else "failed",
                "detail": str(got.get("error") or report.get("headline") or report.get("summary") or got.get("status"))[:600],
                "plan": {**plan, "engine_used": made.get("engine")}, "report": report, "id": made["investigation_id"],
                "seconds": round(time.monotonic() - started, 2), "read_as": made.get("read_as")}


def main(argv: list[str]) -> int:
    out_path = argv[argv.index("--json") + 1] if "--json" in argv else None
    quiet = "--quiet" in argv
    wanted = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--json")]
    results, skipped = [], []
    with TestClient(app) as client:
        session = Session(client)
        for key, questions in cases.CASES.items():
            if wanted and key not in wanted:
                continue
            domain, provenance, source = cases.DATASETS[key]
            path = builders.path_for(key, source, SCRATCH)
            if path is None:
                skipped.append(key)
                print(f"== {key}: SKIPPED, {source} is not on this machine")
                continue
            dataset = session.upload(path, f"{key}.csv")
            profile = client.get(f"/api/investigations/datasets/{dataset}/profile", headers=session.headers).json()
            domain_read = profile.get("domain") or {}
            print(f"== {key} [{domain}, {provenance}] rows={profile.get('rows')} detected={domain_read.get('label')} "
                  f"({domain_read.get('confidence')})")
            previous = None
            for question, expect in questions:
                parent = previous if question.startswith("> ") else None
                answer = session.ask(dataset, question.removeprefix("> "), parent)
                previous = answer.get("id")
                problems = grade(parse(expect), answer["plan"], answer["status"], answer["detail"])
                results.append({"dataset": key, "domain": domain, "provenance": provenance, "question": question,
                                "expect": expect, "problems": problems, **answer, "path": str(path)})
                if problems:
                    print(f"  FAIL {question!r} -> " + "; ".join(problems))
                elif not quiet:
                    plan = answer["plan"]
                    print(f"  ok   {question!r} [{answer['status']} {plan.get('intent')}] {answer['detail'][:110]}")
    passed = sum(not r["problems"] for r in results)
    print(f"\n{passed}/{len(results)} handled as expected; skipped datasets: {skipped or 'none'}")
    by_domain: dict[str, list[int]] = {}
    for r in results:
        entry = by_domain.setdefault(r["domain"], [0, 0])
        entry[0] += not r["problems"]
        entry[1] += 1
    print("  ".join(f"{d} {a}/{b}" for d, (a, b) in by_domain.items()))
    if out_path:
        Path(out_path).write_text(json.dumps(results, default=str))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
