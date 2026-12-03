from __future__ import annotations

import os
import sys
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND_DIR))

# Blank, so a page test never reaches a real (paid) model and never depends on the keys in a developer's .env; the pages'
# "no provider" states are tested as they are. (A set variable, even an empty one, is not overridden by dotenv.)
for _key in ("GEMINI_API_KEY", "LLAMA_API_KEY", "GROQ_API_KEY"):
    os.environ[_key] = ""
