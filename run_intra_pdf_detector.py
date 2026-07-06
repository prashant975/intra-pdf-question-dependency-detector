"""One-command runner for same-PDF question-hint detection.

Default workflow in this build:
    PDF -> sentence-transformer candidates -> high precision filter
        -> Gemini verification -> brief Excel/JSON/PDF reports.

Usage:
    python run_intra_pdf_detector.py
    python run_intra_pdf_detector.py data/input/neet.pdf
    python run_intra_pdf_detector.py --no-llm  # offline deterministic mode
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from app.config import (
    DEFAULT_EMBEDDING_BACKEND,
    DEFAULT_INTRA_CANDIDATE_THRESHOLD,
    DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    DEFAULT_LLM_ENABLED,
    DEFAULT_LLM_FALLBACK_TO_HEURISTIC,
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_REVIEW_LIMIT,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_PRECISION_MODE,
    DEFAULT_TOP_K,
    INPUT_DIR,
    OUTPUT_DIR,
)
from app.main import _print_intra_pdf_results, _print_reports
from app.pipeline import QuestionLeakPipeline


def _clean_secret(value: str | None) -> str:
    return (value or "").strip().strip("'").strip('"').strip()


def _looks_placeholder_secret(value: str | None) -> bool:
    value = _clean_secret(value).lower()
    return (
        not value
        or "paste_your" in value
        or "your_new" in value
        or "your_real" in value
        or value in {"changeme", "change_me", "your_api_key", "api_key_here", "your_api_key_here"}
    )


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run same-PDF question hint/dependency detection")
    parser.add_argument("pdf", nargs="?", type=Path, default=None, help="PDF to analyze")
    parser.add_argument("--pdf", dest="pdf_option", type=Path, default=None, help="PDF to analyze; same as the positional PDF")
    parser.add_argument("--embedding-backend", choices=["auto", "sentence-transformers", "hashing"], default=DEFAULT_EMBEDDING_BACKEND)
    parser.add_argument("--candidate-threshold", "--threshold", dest="candidate_threshold", type=float, default=DEFAULT_INTRA_CANDIDATE_THRESHOLD)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--llm-review-limit", type=int, default=DEFAULT_LLM_REVIEW_LIMIT)
    parser.add_argument("--llm-confidence-threshold", type=float, default=DEFAULT_LLM_CONFIDENCE_THRESHOLD)
    parser.add_argument("--llm-timeout", type=int, default=DEFAULT_LLM_TIMEOUT)
    parser.add_argument("--llm-max-output-tokens", type=int, default=DEFAULT_LLM_MAX_OUTPUT_TOKENS)
    parser.add_argument("--provider", "--llm-provider", dest="provider", choices=["gemini", "openai-compatible", "ollama", "heuristic"], default=DEFAULT_LLM_PROVIDER)
    parser.add_argument("--model", "--llm-model", dest="model", default=DEFAULT_LLM_MODEL)
    parser.add_argument(
        "--llm",
        dest="llm_enabled",
        action="store_true",
        default=DEFAULT_LLM_ENABLED,
        help="Enable Gemini/LLM review. Enabled by default in this build.",
    )
    parser.add_argument("--no-llm", dest="llm_enabled", action="store_false", help="Disable Gemini/LLM review")
    parser.add_argument(
        "--precision-mode",
        choices=["high", "strict", "most_relatable", "balanced", "broad"],
        default=DEFAULT_PRECISION_MODE,
        help="high keeps faculty-style high-probability clues; broad keeps loose candidates",
    )
    parser.add_argument("--max-high-precision-matches", type=int, default=None, help="Optional cap after high-precision filtering; leave unset to limit by probability/rules")
    parser.add_argument("--allow-llm-fallback", dest="llm_fallback", action="store_true", default=DEFAULT_LLM_FALLBACK_TO_HEURISTIC, help="Allow offline heuristic fallback if Gemini/API review fails")
    parser.add_argument("--no-llm-fallback", dest="llm_fallback", action="store_false", help="Fail Gemini/API review instead of using heuristic fallback")
    parser.add_argument("--no-reports", action="store_true", help="Do not generate Excel/JSON/PDF reports")
    return parser


def _validate_llm_config(provider: str, model: str) -> None:
    if provider == "heuristic":
        return
    if provider == "gemini":
        key_env = os.getenv("LLM_API_KEY_ENV") or "GEMINI_API_KEY"
        api_key = os.getenv(key_env, "")
        base_url = os.getenv("GEMINI_BASE_URL", "")
        if _looks_placeholder_secret(api_key) and "key=" not in base_url:
            raise SystemExit(
                "Gemini review is enabled by default, but GEMINI_API_KEY is missing or still a placeholder.\n"
                "Fix: open .env and set GEMINI_API_KEY=your_real_key, or run with --no-llm for offline mode."
            )
    if not model:
        raise SystemExit("LLM model is empty. Set LLM_MODEL in .env or pass --model.")


def main() -> None:
    args = build_parser().parse_args()

    provider = args.provider
    model = args.model
    if provider == "heuristic":
        model = "offline-heuristic"
    pdf_path = args.pdf_option or args.pdf or (INPUT_DIR / "neet.pdf")

    llm_enabled = bool(args.llm_enabled)
    if llm_enabled:
        _validate_llm_config(provider, model)

    pipeline = QuestionLeakPipeline(
        embedding_backend=args.embedding_backend,
        threshold=args.candidate_threshold,
        candidate_threshold=args.candidate_threshold,
        top_k=args.top_k,
        llm_review=llm_enabled,
        llm_provider=provider,
        llm_model=model,
        llm_review_limit=args.llm_review_limit,
        llm_confidence_threshold=args.llm_confidence_threshold,
        llm_timeout=args.llm_timeout,
        precision_mode=args.precision_mode,
        max_high_precision_matches=args.max_high_precision_matches,
        llm_fallback_to_heuristic=args.llm_fallback,
        llm_max_output_tokens=args.llm_max_output_tokens,
    )

    document, matches, summary = pipeline.compare_questions_within_pdf(pdf_path)
    _print_intra_pdf_results(document, matches, summary)

    if not args.no_reports:
        report_paths = pipeline.generate_reports(
            matches,
            OUTPUT_DIR,
            summary=summary,
            prefix="intra_pdf_question_dependency_report",
        )
        _print_reports(report_paths)


if __name__ == "__main__":
    main()
