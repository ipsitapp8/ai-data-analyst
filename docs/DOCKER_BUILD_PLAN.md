# Docker build and verification plan

Status: **executed on 2026-12-02 with explicit permission.** `silt-app:rc` was built from `./Dockerfile` (Python 3.11.17) and
run against `pgvector/pgvector:pg16` with isolated names (`silt-rc-app`, `silt-rc-pg`, network `silt-rc-net`, volumes `silt-rc-data`,
`silt-rc-workspaces`, `silt-rc-pgdata`); the Alembic chain ran to head on it. The existing kind containers and the project's own
volumes were not touched. Cleanup of the `silt-rc-*` names is below. The text that follows is the plan that was used.

## Permission needed first

1. **Starting Docker Desktop.** It is stopped. When it starts, containers with a restart policy start with it; on this
   machine that includes the existing kind containers (`ks-case1-tmp-control-plane`, `openyurt-worker`,
   `openyurt-control-plane`). They are not changed by this plan, but they will be running. Decide whether that is acceptable.
2. **Downloading packages** (sizes below).

## Images

| Image | Source | Needed for | State when last checked | Download |
|---|---|---|---|---|
| `python:3.11-slim` (linux/arm64) | Docker Hub `library/python` | base of both builds | present locally | none, or about 45 MB if it has been removed (not measured) |
| `pgvector/pgvector:pg16` | Docker Hub `pgvector/pgvector` | database (`docker-compose.yml`) | present locally | none, or about 150 MB if removed (not measured) |
| `ai-data-analyst-sandbox:latest` | `backend/app/sandbox/build.sh` | sandbox tests | present locally | none; about 60 MB of wheels if rebuilt |
| `silt-app:rc` | built from `./Dockerfile` | the application | never built | about 204 MB of wheels |

Image presence was observed earlier while the daemon was running and must be re-checked with `docker image ls`.
Neither base image is pinned by digest, so a later pull can differ.

## Package sources and size

* Python packages from PyPI (`pypi.org`, files from `files.pythonhosted.org`). No apt packages, no other registry.
* App image: 105 packages, **about 204 MB** of downloads. Largest: pyarrow 47 MB, scipy 31 MB, numpy 16 MB,
  pandas 12 MB, pydeck 11 MB, matplotlib 11 MB, streamlit 11 MB, plotly 10 MB.
* Method: wheel sizes read from PyPI's JSON metadata for linux/aarch64 and Python 3.11. Pinned versions are exact;
  unpinned dependencies were sized at the versions installed locally, and three (`watchdog`, `greenlet`, `httpcore`)
  could not be sized. pip resolves at build time, so the real figure will differ somewhat.
* Installed size of the same dependency set on this Mac is about 740 MB; expect an image of roughly 1 GB.

## What differs from the tested environment

| | Tests so far | Image |
|---|---|---|
| Python | 3.13.15 | 3.11 |
| scipy | 1.18.1 | 1.17.1 (pinned) |
| Authlib | not installed | 1.8.0 (pinned; Google sign-in) |
| Sandbox | subprocess | subprocess |

So the test suite should be run inside the built image before it is trusted.

## Dockerfile and Compose

* `Dockerfile` (repo root): one container running the API on 127.0.0.1:8000 and Streamlit on 7860 (`start.sh`);
  creates an unprivileged `sandbox` user; `DATA_DIR=/app/data` (mode 700), `WORKSPACES_DIR=/sandbox/workspaces`.
  No change is required to build it.
* `.dockerignore` keeps `.env*` (including backups), keys and `backend/data/` out of the context. It does not list
  `data/` (11 GB), `.venv313/` or nested `__pycache__/`. BuildKit sends only what `COPY` names, so keep BuildKit on.
* `docker-compose.yml` defines PostgreSQL only: host port 5433, user, password and database `silt`, volume
  `postgres_data`. The port is published on all interfaces with a known password: for local verification only.
* Generated-code questions are refused in this image unless `SANDBOX_ALLOW_UNSAFE_SUBPROCESS=true` is set. The
  subprocess runner is not a security boundary; the plan leaves it unset.

## Environment variables

Do **not** pass the development `.env` to the container: it sets `BACKEND_*`, `SANDBOX_*` and `ANALYST_*` values that
override the image's or point at services on the host. Make a separate file outside the repository, readable only by
you, containing:

| Variable | Required | Note |
|---|---|---|
| `DATABASE_URL` | for PostgreSQL | `postgresql+psycopg2://silt:<password>@postgres:5432/silt`; without it SQLite in `DATA_DIR` |
| `JWT_SECRET_KEY` | yes in practice | otherwise random per start and every restart signs users out |
| `APP_PASSWORD` | if anyone else can reach the port | |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | for AI hypotheses | see the release report for which model currently answers |
| `LLAMA_API_KEY`, `LLAMA_BASE_URL`, `LLAMA_MODEL` | backup provider | |
| `LLM_REQUEST_TIMEOUT_SECONDS` | no | default 45; keep it under half of `INVESTIGATION_MODEL_WAIT_SECONDS` (120) |
| `SCHEDULER_ENABLED` | no | `false` for verification |

Values passed this way are visible to anyone who can run `docker inspect`.

## Database migrations and storage

* On start with PostgreSQL the API runs `alembic upgrade head` (11 revisions). One of them runs
  `CREATE EXTENSION IF NOT EXISTS vector`, which the pgvector image allows for the `silt` user.
* With SQLite it creates the tables and applies the additive migrations in `app/database.py`.
* Persistent data: the database volume, `/app/data` (uploads, and `app.db` for SQLite) and `/sandbox/workspaces`.
  Without the two app volumes, uploads are lost when the container is removed.
* Back up before upgrading an existing database: `pg_dump` for PostgreSQL, a copy of `DATA_DIR` for SQLite.

## Commands (only after permission)

The project name `silt-rc` keeps every container, network and volume separate from anything already on the machine.

```bash
docker image ls                                   # confirm the three existing images
docker ps -a                                      # record the state of existing containers
docker compose -p silt-rc up -d postgres
docker build -t silt-app:rc .                     # downloads about 204 MB from PyPI
docker run -d --name silt-rc-app --network silt-rc_default \
  -p 127.0.0.1:7860:7860 \
  -v silt-rc_data:/app/data -v silt-rc_workspaces:/sandbox/workspaces \
  --env-file /path/outside/the/repo/silt-rc.env silt-app:rc
```

## Checks

1. `docker logs silt-rc-app` shows "backend healthy" and no traceback.
2. `docker exec silt-rc-app python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/api/health').read())"`
3. `docker compose -p silt-rc exec postgres psql -U silt -d silt -c "select version_num from alembic_version"`
4. In the browser at `http://127.0.0.1:7860`: sign up, upload, ask a question, run a What-if baseline.
5. Restart the container and confirm the upload and the answer are still there.
6. Sandbox tests from the host: `pytest backend/tests/test_sandbox_security.py` (13 skip while the daemon is stopped).
7. `docker ps -a` again: every container recorded at the start is unchanged.

## Cleanup (only these names)

```bash
docker rm -f silt-rc-app
docker compose -p silt-rc down            # add -v only if the verification data may be deleted
docker volume rm silt-rc_data silt-rc_workspaces
```

Never `docker system prune`, `docker volume prune`, or any command naming a kind container.
