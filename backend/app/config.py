"""Central configuration, loaded from environment variables / .env."""
from __future__ import annotations

import os
import re
import secrets
import warnings
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file: backend/app/config.py -> root)
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = Path(os.getenv("DATA_DIR") or BACKEND_DIR / "data")
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR") or DATA_DIR / "uploads")
# Overridable so a deployment can put agent workspaces on a separate tree from
# the database and uploads -- the subprocess sandbox drops to an unprivileged
# user, which only buys anything if that user can't reach app.db in the first place.
WORKSPACES_DIR = Path(os.getenv("WORKSPACES_DIR") or DATA_DIR / "workspaces")
DB_PATH = Path(os.getenv("DB_PATH") or DATA_DIR / "app.db")

for d in (DATA_DIR, UPLOADS_DIR, WORKSPACES_DIR):
    d.mkdir(parents=True, exist_ok=True)

def _secret(name: str) -> str:
    """An API key from the environment, without the whitespace or quotes that
    pasting it into a dashboard field can leave around it (either makes a
    valid key fail as invalid)."""
    value = os.getenv(name, "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value


# --- Gemini (Planner / Executor / Dashboard) ---
GEMINI_API_KEY = _secret("GEMINI_API_KEY")
# Flash, not Pro: the Pro models are not available on the free tier (they return
# 429 with "limit: 0"). Flash handles the structured tool-calling this app needs.
# A default that the provider retires answers every request with 404, whatever
# the key: gemini-2.5-flash did. Blank counts as unset, so an empty dashboard
# field cannot select "no model".
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.6-flash"
# Bounded retry-with-backoff for the free tier's per-minute rate limit (429),
# tried before failing over to Llama -- most 429s clear within a retry or two.
GEMINI_RATE_LIMIT_RETRIES = int(os.getenv("GEMINI_RATE_LIMIT_RETRIES", "2"))
# Gemini sometimes answers without the required structured output (an empty reply, prose, a malformed
# function call), most often while it is overloaded. One more try on Gemini costs seconds and often succeeds,
# where failing straight over to the backup model ends the run whenever the backup is not healthy.
# Truncated, filtered, blocked and wrong-function replies are never retried: asking again does not change them.
GEMINI_MALFORMED_RETRIES = int(os.getenv("GEMINI_MALFORMED_RETRIES", "1"))
# One Gemini request may not take longer than this. Without a limit an overloaded Gemini holds a request for
# minutes before answering 503, and the whole run hits its time limit before it can fail over to the backup.
GEMINI_REQUEST_TIMEOUT_SECONDS = int(os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "75"))
GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS = int(os.getenv("GEMINI_RATE_LIMIT_MAX_WAIT_SECONDS", "30"))
# How long one request to a hosted model may take before it is given up on. Without a limit a connection that never
# answers holds the run for ever (Gemini) or for ten minutes (the OpenAI-compatible client's default). Never below the
# ten seconds Gemini requires. The default is well under INVESTIGATION_MODEL_WAIT_SECONDS, so that a request that hangs
# is given up on while there is still time to ask the backup provider.
LLM_REQUEST_TIMEOUT_SECONDS = max(10, int(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "45")))
# After a provider reports its usage limit (or fails twice in a row) it is left alone for this long, so later steps
# and later runs do not spend quota and minutes asking again. 0 turns this off.
LLM_COOLDOWN_SECONDS = int(os.getenv("LLM_COOLDOWN_SECONDS", "60"))
# The longer pause when the exhausted limit is a daily one (or zero): asking again within minutes cannot succeed.
LLM_QUOTA_COOLDOWN_SECONDS = int(os.getenv("LLM_QUOTA_COOLDOWN_SECONDS", "900"))

# --- Llama (Critic only) ---
# A second, different model family for the Critic's independent verification --
# genuinely independent means a different model, not just a different prompt on
# the same one. Defaults to Groq's OpenAI-compatible API with openai/gpt-oss-20b, the
# setup this project runs on: a key that Groq issued is rejected with a 401 by any other
# endpoint, so a model name set without LLAMA_BASE_URL must not silently point somewhere else.
# Point LLAMA_BASE_URL (and LLAMA_MODEL) at Meta's Llama API, Together, OpenRouter, etc. if your key is for one of those.
LLAMA_API_KEY = _secret("LLAMA_API_KEY")
LLAMA_MODEL = os.getenv("LLAMA_MODEL", "").strip() or "openai/gpt-oss-20b"
LLAMA_BASE_URL = os.getenv("LLAMA_BASE_URL", "").strip() or "https://api.groq.com/openai/v1"

# --- Hybrid-routing providers (app/llm/) ---
# Used only when LLM_HYBRID_ROUTING_ENABLED is on, and each only once it has a key AND a model: a key alone never
# changes routing. No model ID has a default (a default the provider retires fails every request); the base URLs
# default to each provider's documented OpenAI-compatible endpoint and can be overridden. These are separate from
# the legacy LLAMA_* settings above, which keep working exactly as before and are never read as Groq settings.
def _model(name: str) -> str:
    return os.getenv(name, "").strip()


GROQ_API_KEY = _secret("GROQ_API_KEY")
GROQ_MODEL = _model("GROQ_MODEL")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "").strip() or "https://api.groq.com/openai/v1"
NVIDIA_API_KEY = _secret("NVIDIA_API_KEY")
NVIDIA_MODEL = _model("NVIDIA_MODEL")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "").strip() or "https://integrate.api.nvidia.com/v1"
MISTRAL_API_KEY = _secret("MISTRAL_API_KEY")
MISTRAL_MODEL = _model("MISTRAL_MODEL")
MISTRAL_BASE_URL = os.getenv("MISTRAL_BASE_URL", "").strip() or "https://api.mistral.ai/v1"
OPENROUTER_API_KEY = _secret("OPENROUTER_API_KEY")
OPENROUTER_MODEL = _model("OPENROUTER_MODEL")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "").strip() or "https://openrouter.ai/api/v1"
# Optional OpenRouter attribution headers (HTTP-Referer, X-Title). Sent only when set.
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "").strip()


def _is_template_value(value: str) -> bool:
    """A value copied from .env.example ("your-llama-api-key-here") is not a key."""
    return bool(re.search(r"^(?:your[-_ ]|change[-_ ]?me|replace|todo|xxx|<)|[-_]here$", value.strip(), re.IGNORECASE))


if _is_template_value(LLAMA_API_KEY):
    LLAMA_API_KEY = ""

# The backup provider speaks the OpenAI protocol, and Groq does. With no usable LLAMA_API_KEY but a GROQ_API_KEY, the backup is
# Groq: nothing is asked of the Llama key, and the model and endpoint are Groq's (the saved LLAMA_MODEL names a Meta model that Groq
# does not serve). LLAMA_API_KEY, when it is a real key, always wins.
BACKUP_PROVIDER = "llama"
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
if not LLAMA_API_KEY and _secret("GROQ_API_KEY") and not _is_template_value(_secret("GROQ_API_KEY")):
    LLAMA_API_KEY, LLAMA_MODEL, LLAMA_BASE_URL, BACKUP_PROVIDER = _secret("GROQ_API_KEY"), GROQ_MODEL, GROQ_BASE_URL, "groq"

# --- Further provider keys (loaded only) ---
# Read from the environment so they are available to the backend; nothing routes to these
# providers yet, and no model name or endpoint is assumed for them.
GROQ_API_KEY = _secret("GROQ_API_KEY")
MISTRAL_API_KEY = _secret("MISTRAL_API_KEY")
OPENROUTER_API_KEY = _secret("OPENROUTER_API_KEY")
NVIDIA_API_KEY = _secret("NVIDIA_API_KEY")

# --- Sandbox ---
# "docker" (recommended, isolated) or "subprocess" (dev-only fallback, NOT isolated)
SANDBOX_BACKEND = os.getenv("SANDBOX_BACKEND", "docker")
SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "ai-data-analyst-sandbox:latest")
SANDBOX_TIMEOUT_SECONDS = int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "60"))
SANDBOX_MEMORY_LIMIT = os.getenv("SANDBOX_MEMORY_LIMIT", "512m")
SANDBOX_CPU_LIMIT = os.getenv("SANDBOX_CPU_LIMIT", "1")

# Applied only by the subprocess fallback, which has no container to lean on.
# SANDBOX_RUN_AS_USER: an unprivileged account to drop to (POSIX, requires root).
# SANDBOX_ADDRESS_SPACE_LIMIT: opt-in RLIMIT_AS -- leave empty unless you have
# tested it, since numpy/OpenBLAS reserve enough virtual memory that a tight cap
# breaks `import pandas` outright.
SANDBOX_RUN_AS_USER = os.getenv("SANDBOX_RUN_AS_USER", "")
SANDBOX_MAX_OUTPUT_BYTES = os.getenv("SANDBOX_MAX_OUTPUT_BYTES", "256m")
SANDBOX_ADDRESS_SPACE_LIMIT = os.getenv("SANDBOX_ADDRESS_SPACE_LIMIT", "")

# --- Agent loop ---
MAX_EXECUTOR_RETRIES = int(os.getenv("MAX_EXECUTOR_RETRIES", "3"))
MAX_CRITIC_REVISIONS = int(os.getenv("MAX_CRITIC_REVISIONS", "1"))

# --- Auth (per-user login, JWT sessions) ---
# Shared between the Streamlit frontend and this API only. Lets the frontend, after Google has
# verified an email, ask for a session for that email. Empty disables Google sign-in entirely.
INTERNAL_AUTH_SECRET = os.getenv("INTERNAL_AUTH_SECRET", "")

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
if not JWT_SECRET_KEY:
    # Ephemeral per-process secret: fine for local dev (tokens just don't
    # survive a restart), but every deployment should set a real one --
    # otherwise a restart invalidates every session, and multiple workers
    # wouldn't agree on tokens at all.
    JWT_SECRET_KEY = secrets.token_hex(32)
    warnings.warn(
        "JWT_SECRET_KEY is not set -- using a random one for this process only. "
        "Set JWT_SECRET_KEY in the environment for any real deployment.",
        stacklevel=2,
    )
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24 * 7)))  # 7 days

# --- API ---
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))
BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", f"http://{BACKEND_HOST}:{BACKEND_PORT}")
# Comma-separated allowlist for browser-originated requests. Empty means "*"
# (today's default) -- the shipped deployment binds the API to loopback and
# the Streamlit frontend calls it server-side, so no browser ever makes a
# cross-origin request to it; this only matters if the API is exposed
# directly and called from a browser-based client.
CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "")

# Max upload size for a single CSV, enforced in main.py before the file is
# read into memory/disk -- otherwise an arbitrarily large upload can exhaust
# either.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(200 * 1024 * 1024)))  # 200 MB
# Uploaded files up to this size are also kept in the database, so a host with a
# throw-away disk (Render's free tier) can put them back after a restart. 0 turns it off.
STORE_UPLOAD_BYTES = int(os.getenv("STORE_UPLOAD_BYTES", str(25 * 1024 * 1024)))  # 25 MB

# --- Outbound email (team invites) ---
# Gmail SMTP by default: SMTP_USER is the full Gmail address, SMTP_PASSWORD is
# a 16-character App Password (Google Account -> Security -> 2-Step
# Verification -> App Passwords) -- NOT the account's login password, and
# only issuable once 2FA is on. Leave SMTP_USER/SMTP_PASSWORD unset to
# disable sending entirely: invites still create the pending membership row,
# they just don't email anyone about it (logged, not raised, so a missing
# mail config never breaks the invite API call itself).
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER)
# Public URL of the Streamlit frontend, used only to build the link inside
# invite emails -- BACKEND_BASE_URL points at the API, not the UI, so this
# needs its own setting.
APP_URL = os.getenv("APP_URL", "http://localhost:8501")

# An explicit DATABASE_URL (e.g. postgresql://...) always wins -- production
# points this at Postgres. Unset falls back to the SQLite file at DB_PATH, so
# local dev and the existing test suite behave exactly as before.
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DB_PATH.as_posix()}"

# --- Scheduled re-runs ---
# How often the in-process scheduler checks for due scheduled_analyses. The
# daily/weekly intervals themselves are fixed; this is only the polling tick.
SCHEDULER_ENABLED = os.getenv("SCHEDULER_ENABLED", "true").lower() in ("1", "true", "yes")
SCHEDULER_TICK_SECONDS = int(os.getenv("SCHEDULER_TICK_SECONDS", "60"))

# --- RAG over past analyses ---
# Completed dashboards are embedded (Gemini) and the Planner retrieves the most
# similar earlier analyses (same team + dataset) as context. Disable with false.
RAG_ENABLED = os.getenv("RAG_ENABLED", "true").lower() in ("1", "true", "yes")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
# Fixed vector width of the pgvector column (HNSW indexes cap at 2000 dims, so
# the 3072-d default is truncated via Gemini output_dimensionality). Changing
# it needs a new migration.
EMBEDDING_DIM = 768
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.6"))

# --- Dataset knowledge + lessons (see app/knowledge.py) ---
# Knowledge notes are always given to the Planner (newest first, capped);
# lessons are retrieved by similarity like past analyses.
KNOWLEDGE_MAX_IN_PROMPT = int(os.getenv("KNOWLEDGE_MAX_IN_PROMPT", "25"))
LESSON_TOP_K = int(os.getenv("LESSON_TOP_K", "3"))
NOTE_MAX_CHARS = 1000
NOTES_MAX_PER_DATASET = 200


# ====================================================================== #
# Platform hardening (see docs/PLATFORM.md for the full reference)
# ====================================================================== #

def _bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


APP_VERSION = os.getenv("APP_VERSION", "2.0.0")

# --- Sandbox hardening ---
# The subprocess runner is NOT a security boundary. It is refused unless this
# is set, so a deployment can never fall back to it by accident.
SANDBOX_ALLOW_UNSAFE_SUBPROCESS = _bool("SANDBOX_ALLOW_UNSAFE_SUBPROCESS", "false")
# Optional OCI runtime for the Docker runner, e.g. "runsc" (gVisor).
SANDBOX_DOCKER_RUNTIME = os.getenv("SANDBOX_DOCKER_RUNTIME", "")
SANDBOX_PIDS_LIMIT = int(os.getenv("SANDBOX_PIDS_LIMIT", "128"))
SANDBOX_TMPFS_SIZE = os.getenv("SANDBOX_TMPFS_SIZE", "64m")
SANDBOX_MAX_STDOUT_BYTES = int(os.getenv("SANDBOX_MAX_STDOUT_BYTES", str(1024 * 1024)))
SANDBOX_MAX_ARTIFACT_BYTES = int(os.getenv("SANDBOX_MAX_ARTIFACT_BYTES", str(5 * 1024 * 1024)))
SANDBOX_MAX_ARTIFACTS = int(os.getenv("SANDBOX_MAX_ARTIFACTS", "20"))
SANDBOX_MAX_CODE_BYTES = int(os.getenv("SANDBOX_MAX_CODE_BYTES", str(200 * 1024)))

# --- Durable jobs ---
JOB_WORKERS = int(os.getenv("JOB_WORKERS", "2"))
JOB_MAX_ATTEMPTS = int(os.getenv("JOB_MAX_ATTEMPTS", "2"))
JOB_DEADLINE_SECONDS = int(os.getenv("JOB_DEADLINE_SECONDS", "900"))
JOB_LEASE_SECONDS = int(os.getenv("JOB_LEASE_SECONDS", "60"))
JOB_POLL_SECONDS = float(os.getenv("JOB_POLL_SECONDS", "1.0"))
JOB_TEAM_MAX_ACTIVE = int(os.getenv("JOB_TEAM_MAX_ACTIVE", "5"))

# --- Per-run budgets (0 = unlimited) ---
RUN_MAX_LLM_CALLS = int(os.getenv("RUN_MAX_LLM_CALLS", "40"))
RUN_MAX_SANDBOX_RUNS = int(os.getenv("RUN_MAX_SANDBOX_RUNS", "30"))
RUN_MAX_COST_USD = float(os.getenv("RUN_MAX_COST_USD", "0"))

# --- Providers ---
# When false, a Gemini failure fails the run instead of continuing on Llama.
# Which provider answers first: "gemini" or "llama" (the LLAMA_* endpoint, Groq by default). The other is the
# backup. Gemini is the default: the small Groq model writes unreliable analysis code (unclosed brackets, wrong columns).
LLM_PRIMARY = (os.getenv("LLM_PRIMARY", "gemini").strip().lower() or "gemini")
LLM_FAILOVER_ENABLED = _bool("LLM_FAILOVER_ENABLED", "true")
# USD per 1M tokens, "input,output". Estimates only; override per deployment.
LLM_PRICE_GEMINI = os.getenv("LLM_PRICE_GEMINI", "0.30,2.50")
LLM_PRICE_LLAMA = os.getenv("LLM_PRICE_LLAMA", "0.20,0.60")
# The hybrid providers: blank = the Llama estimate above, as every non-Gemini provider was priced before.
LLM_PRICE_GROQ = os.getenv("LLM_PRICE_GROQ", "").strip()
LLM_PRICE_NVIDIA = os.getenv("LLM_PRICE_NVIDIA", "").strip()
LLM_PRICE_MISTRAL = os.getenv("LLM_PRICE_MISTRAL", "").strip()
LLM_PRICE_OPENROUTER = os.getenv("LLM_PRICE_OPENROUTER", "").strip()

# --- LLM gateway (app/llm_gateway.py) ---
# One model step (all retries and the fallback together) never takes longer than this, nor past the run's deadline.
LLM_REQUEST_DEADLINE_SECONDS = float(os.getenv("LLM_REQUEST_DEADLINE_SECONDS", "120"))
# An attempt is not started with less time than this left; a retry also keeps this much back for the fallback.
LLM_MIN_ATTEMPT_SECONDS = float(os.getenv("LLM_MIN_ATTEMPT_SECONDS", "5"))
LLM_FALLBACK_RESERVE_SECONDS = float(os.getenv("LLM_FALLBACK_RESERVE_SECONDS", "15"))
# Circuit breaker, per provider: this many timeouts / rate limits / outages within the window open it for the cooldown;
# then a single probe call decides whether it closes again.
LLM_BREAKER_FAILURES = int(os.getenv("LLM_BREAKER_FAILURES", "5"))
LLM_BREAKER_WINDOW_SECONDS = float(os.getenv("LLM_BREAKER_WINDOW_SECONDS", "30"))
LLM_BREAKER_COOLDOWN_SECONDS = float(os.getenv("LLM_BREAKER_COOLDOWN_SECONDS", "30"))
# (LLM_QUOTA_COOLDOWN_SECONDS, defined once above, is also how long an exhausted quota opens this circuit when the
# provider gives no Retry-After.)
# A 429 asking to wait longer than this is treated as an exhausted quota rather than a short burst limit.
LLM_QUOTA_RETRY_AFTER_SECONDS = float(os.getenv("LLM_QUOTA_RETRY_AFTER_SECONDS", "120"))
# A provider that refused its API key is skipped for this long (not a circuit failure: a key does not fix itself).
LLM_AUTH_HOLD_SECONDS = float(os.getenv("LLM_AUTH_HOLD_SECONDS", "300"))
# The Llama-compatible endpoint: per-request timeout, and retries of a transient failure (the gateway's, not the SDK's).
LLAMA_REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLAMA_REQUEST_TIMEOUT_SECONDS", "60"))
LLAMA_TRANSIENT_RETRIES = int(os.getenv("LLAMA_TRANSIENT_RETRIES", "1"))

# --- Hybrid multi-provider routing (app/llm/routing.py) ---
# Off by default: with it off, every call takes the existing Gemini -> Llama path unchanged.
LLM_HYBRID_ROUTING_ENABLED = _bool("LLM_HYBRID_ROUTING_ENABLED", "false")
# Global provider order for every agent without its own LLM_<AGENT>_PROVIDERS (blank: gemini,groq,nvidia,openrouter).
# The Critic has its own default (groq,nvidia,openrouter). Entries may pin a model: "groq=openai/gpt-oss-120b".
LLM_PROVIDER_PRIORITY = os.getenv("LLM_PROVIDER_PRIORITY", "").strip()
# At most this many providers are tried for one step (the step's deadline still applies on top).
LLM_MAX_PROVIDER_ATTEMPTS = int(os.getenv("LLM_MAX_PROVIDER_ATTEMPTS", "4"))
LLM_PROVIDER_TIMEOUT_SECONDS = float(os.getenv("LLM_PROVIDER_TIMEOUT_SECONDS", "60"))
# Retries of a timeout-free transient failure (429 burst, 5xx, network) on the same provider before the next one.
LLM_PROVIDER_TRANSIENT_RETRIES = int(os.getenv("LLM_PROVIDER_TRANSIENT_RETRIES", "1"))
# Mistral is implemented but stays out of every route until its billing is active and this is turned on.
MISTRAL_ENABLED = _bool("MISTRAL_ENABLED", "false")
# true: the Critic fails rather than verify on the Executor's own model family. false (the existing behaviour): it
# falls back to a same-family model and records the verification as NOT independent.
LLM_CRITIC_REQUIRE_INDEPENDENT = _bool("LLM_CRITIC_REQUIRE_INDEPENDENT", "false")
# A provider that answered 402 (no billing) is not called again for this long.
LLM_BILLING_HOLD_SECONDS = float(os.getenv("LLM_BILLING_HOLD_SECONDS", "3600"))

# --- Retention ---
# Sandbox workspaces of finished analyses older than this are deleted. Database
# records (plans, logs, evidence, manifests) are never deleted by this.
RETENTION_WORKSPACE_DAYS = int(os.getenv("RETENTION_WORKSPACE_DAYS", "7"))

# --- Alerts ---
ALERT_DELIVERY_MAX_ATTEMPTS = int(os.getenv("ALERT_DELIVERY_MAX_ATTEMPTS", "3"))
ALERT_DELIVERY_RETRY_SECONDS = int(os.getenv("ALERT_DELIVERY_RETRY_SECONDS", "300"))

# --- Data quality / drift defaults (overridable per dataset) ---
DQ_MIN_SAMPLE = int(os.getenv("DQ_MIN_SAMPLE", "100"))
DQ_PSI_WARN = float(os.getenv("DQ_PSI_WARN", "0.1"))
DQ_PSI_HIGH = float(os.getenv("DQ_PSI_HIGH", "0.25"))

# --- Verification ---
# Extra relative tolerance when matching a displayed figure to a computed one.
# 0 = display precision only (see verification.number_matches).
VERIFY_REL_TOLERANCE = float(os.getenv("VERIFY_REL_TOLERANCE", "0"))

# --- Deterministic engine guard rails ---
ENGINE_MAX_ROWS = int(os.getenv("ENGINE_MAX_ROWS", "2000000"))

# --- Hypothesis-driven investigation (app/hypothesis_engine.py) ---
# When true, "why did X change" questions are investigated by the model-driven
# hypothesis engine if a model provider is available; otherwise (and when
# false) by the deterministic decomposition in app/investigator.py.
HYPOTHESIS_ENGINE_ENABLED = _bool("HYPOTHESIS_ENGINE_ENABLED", "true")
# Hard limits for one investigation. Reaching any of them ends the loop and the
# report says which one.
HYP_MAX_LLM_CALLS = int(os.getenv("HYP_MAX_LLM_CALLS", "8"))
HYP_MAX_ANALYSES = int(os.getenv("HYP_MAX_ANALYSES", "24"))
HYP_MAX_SECONDS = int(os.getenv("HYP_MAX_SECONDS", "240"))
HYP_MAX_TOKENS = int(os.getenv("HYP_MAX_TOKENS", "80000"))
HYP_MAX_HYPOTHESES = int(os.getenv("HYP_MAX_HYPOTHESES", "6"))
HYP_MAX_ROUNDS = int(os.getenv("HYP_MAX_ROUNDS", "4"))
# The longest an investigation waits for one model reply, retries and failover included. It is shortened further when
# the run's own time limit is nearer, so that the computed results are still saved and shown.
INVESTIGATION_MODEL_WAIT_SECONDS = int(os.getenv("INVESTIGATION_MODEL_WAIT_SECONDS", "120"))
# Dimensions the engine decomposes on its own before any hypothesis is proposed.
HYP_SCAN_DIMENSIONS = int(os.getenv("HYP_SCAN_DIMENSIONS", "4"))
# Evidence rules (see docs/HYPOTHESIS_ENGINE.md). A change smaller than
# HYP_MATERIAL_PCT is treated as "did not move"; a share of the total change
# at or above HYP_STRONG_SHARE supports a hypothesis, at or below
# HYP_WEAK_SHARE weakens it.
HYP_MATERIAL_PCT = float(os.getenv("HYP_MATERIAL_PCT", "2.0"))
HYP_STRONG_SHARE = float(os.getenv("HYP_STRONG_SHARE", "0.4"))
HYP_WEAK_SHARE = float(os.getenv("HYP_WEAK_SHARE", "0.1"))
HYP_MIN_ROWS = int(os.getenv("HYP_MIN_ROWS", "10"))
HYP_SIGNIFICANCE_ALPHA = float(os.getenv("HYP_SIGNIFICANCE_ALPHA", "0.05"))


# --- Statistical reasoning (docs/STATISTICAL_REASONING.md) ---
# The significance criterion is HYP_SIGNIFICANCE_ALPHA, fixed before any test runs.
STAT_CONFIDENCE_LEVEL = float(os.getenv("STAT_CONFIDENCE_LEVEL", "0.95"))
# Seed for permutation and bootstrap methods, so a result can be reproduced exactly.
STAT_SEED = int(os.getenv("STAT_SEED", "20240501"))
# Fewest time buckets per period for a series analysis: below this the series'
# own variation and autocorrelation cannot be estimated.
STAT_MIN_SERIES_POINTS = int(os.getenv("STAT_MIN_SERIES_POINTS", "6"))
# Pairwise comparisons are run only up to this many groups.
STAT_MAX_PAIRWISE_GROUPS = int(os.getenv("STAT_MAX_PAIRWISE_GROUPS", "6"))
# Regression guards: a categorical control with more levels is dropped, and
# the model needs this many complete rows per coefficient.
STAT_MAX_CONTROL_LEVELS = int(os.getenv("STAT_MAX_CONTROL_LEVELS", "20"))
STAT_ROWS_PER_COEFFICIENT = int(os.getenv("STAT_ROWS_PER_COEFFICIENT", "10"))
# Correction applied across one investigation's confirmatory tests: holm | bh.
STAT_MULTIPLICITY_METHOD = os.getenv("STAT_MULTIPLICITY_METHOD", "holm").lower()
# Comparison and association questions ("is X different between groups?", "is X related to Y?")
# are answered by the statistics engine from a validated plan, with no generated code.
COMPARISON_ROUTE_ENABLED = _bool("COMPARISON_ROUTE_ENABLED", "true")
# Whether a model may propose the plan when the deterministic planner cannot read the question.
# The plan is validated either way. Off by default: it adds one model call to such questions.
COMPARISON_MODEL_PLANNER = _bool("COMPARISON_MODEL_PLANNER", "false")
# An adjusted difference that has lost at least this share of the unadjusted
# one is read as "largely accounted for by the controls".
STAT_ATTENUATION_SHARE = float(os.getenv("STAT_ATTENUATION_SHARE", "0.5"))
