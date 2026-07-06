from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# -----------------------------
# Project Directories
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache"
PROMPTS_DIR = BASE_DIR / "prompts"
TESTS_DIR = BASE_DIR / "tests"

# -----------------------------
# Environment / API Keys
# -----------------------------

# Always load .env from the project root, regardless of the current terminal
# directory. This lets users run `python -m app.main` from the project folder
# and keeps secrets out of source code.
ENV_FILE = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=False)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
GEMINI_API_KEY_LOCATION = os.getenv("GEMINI_API_KEY_LOCATION", "query")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")


def _default_model_for_provider(provider: str) -> str:
    provider = (provider or "").strip().lower()
    if provider in {"gemini", "google", "google-gemini", "vertex", "vertex-ai", "vertex-gemini"}:
        return GEMINI_MODEL or "gemini-2.5-pro"
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    if provider == "heuristic":
        return "offline-heuristic"
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _default_api_key_env_for_provider(provider: str) -> str:
    provider = (provider or "").strip().lower()
    if provider in {"gemini", "google", "google-gemini", "vertex", "vertex-ai", "vertex-gemini"}:
        return "GEMINI_API_KEY"
    if provider in {"openai", "openai-compatible", "openai_compatible"}:
        return "OPENAI_API_KEY"
    return ""


def _default_base_url_for_provider(provider: str) -> str:
    provider = (provider or "").strip().lower()
    if provider in {"gemini", "google", "google-gemini", "vertex", "vertex-ai", "vertex-gemini"}:
        return GEMINI_BASE_URL or "https://generativelanguage.googleapis.com/v1beta"
    if provider == "ollama":
        return OLLAMA_BASE_URL or "http://localhost:11434"
    if provider in {"openai", "openai-compatible", "openai_compatible"}:
        return OPENAI_BASE_URL or "https://api.openai.com/v1"
    return ""


# Optional defaults used by the CLI/UI when present. This build is configured
# for the final faculty-review workflow by default:
# PDF-only candidate generation -> high precision filtering -> Gemini review.
DEFAULT_EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
DEFAULT_PRECISION_MODE = os.getenv("PRECISION_MODE", "high")
DEFAULT_LLM_ENABLED = os.getenv("LLM_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", _default_model_for_provider(DEFAULT_LLM_PROVIDER))
DEFAULT_LLM_BASE_URL = os.getenv("LLM_BASE_URL", _default_base_url_for_provider(DEFAULT_LLM_PROVIDER))
DEFAULT_LLM_API_KEY_ENV = os.getenv("LLM_API_KEY_ENV", _default_api_key_env_for_provider(DEFAULT_LLM_PROVIDER))
DEFAULT_LLM_REVIEW_LIMIT = int(os.getenv("LLM_REVIEW_LIMIT", "999"))
DEFAULT_LLM_CONFIDENCE_THRESHOLD = float(os.getenv("LLM_CONFIDENCE_THRESHOLD", "0.80"))
DEFAULT_LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
DEFAULT_LLM_FALLBACK_TO_HEURISTIC = os.getenv("LLM_FALLBACK_TO_HEURISTIC", "false").strip().lower() not in {"0", "false", "no", "off"}
DEFAULT_LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048"))
DEFAULT_INTRA_CANDIDATE_THRESHOLD = float(os.getenv("INTRA_CANDIDATE_THRESHOLD", "0.10"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "999"))

# -----------------------------
# Create Required Directories
# -----------------------------

for directory in [
    INPUT_DIR,
    OUTPUT_DIR,
    CACHE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
