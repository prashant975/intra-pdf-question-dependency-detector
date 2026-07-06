from __future__ import annotations

import argparse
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
from app.pipeline import QuestionLeakPipeline
from app.reports.brief import brief_match_row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Question Leak / Question Dependency Detector CLI")
    parser.add_argument(
        "--mode",
        choices=["intra-pdf", "cross-pdf"],
        default="intra-pdf",
        help="intra-pdf compares different questions in one PDF; cross-pdf compares a new paper with previous papers",
    )
    parser.add_argument("--pdf", type=Path, default=INPUT_DIR / "neet.pdf", help="PDF for intra-pdf question dependency detection")
    parser.add_argument("--previous", type=Path, default=INPUT_DIR / "neet.pdf", help="Previous/reference paper PDF for cross-pdf mode")
    parser.add_argument("--new", type=Path, default=INPUT_DIR / "neet.pdf", help="New paper PDF to check for cross-pdf mode")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_INTRA_CANDIDATE_THRESHOLD,
        help="Risk threshold for intra-PDF candidate generation; try 0.30-0.45. Cross-PDF duplicate mode usually needs 0.85+.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Maximum reported candidate relations per question")
    parser.add_argument(
        "--candidate-threshold",
        type=float,
        default=DEFAULT_INTRA_CANDIDATE_THRESHOLD,
        help="Broad intra-PDF candidate threshold used before LLM review. Lower value means Gemini reviews more pairs; try 0.25-0.35.",
    )
    parser.add_argument("--embedding-backend", choices=["auto", "sentence-transformers", "hashing"], default=DEFAULT_EMBEDDING_BACKEND)
    parser.add_argument("--no-faiss", action="store_true", help="Disable FAISS and use numpy exact search")
    parser.add_argument("--reports", action="store_true", help="Generate Excel, JSON, and PDF reports")
    parser.add_argument("--precision-mode", choices=["high", "strict", "most_relatable", "balanced", "broad"], default=DEFAULT_PRECISION_MODE, help="high keeps faculty-style high-probability clues; broad keeps loose candidates")
    parser.add_argument("--max-high-precision-matches", type=int, default=None, help="Optional cap after high-precision filtering")

    llm = parser.add_argument_group("Optional LLM review for intra-pdf mode")
    llm.add_argument("--llm-review", dest="llm_review", action="store_true", default=DEFAULT_LLM_ENABLED, help="Use an LLM as a second-stage reviewer for intra-PDF candidate pairs")
    llm.add_argument("--no-llm-review", dest="llm_review", action="store_false", help="Disable LLM second-stage review")
    llm.add_argument("--llm-provider", choices=["gemini", "openai-compatible", "ollama", "heuristic"], default=DEFAULT_LLM_PROVIDER)
    llm.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="Model name for the selected LLM provider")
    llm.add_argument(
        "--llm-base-url",
        default=None,
        help=(
            "Optional base URL. For Gemini use https://aiplatform.googleapis.com/v1/publishers/google/models "
            "or https://generativelanguage.googleapis.com/v1beta/models."
        ),
    )
    llm.add_argument(
        "--llm-api-key-env",
        default=None,
        help="Environment variable containing API key. Defaults: GEMINI_API_KEY for Gemini, OPENAI_API_KEY for OpenAI-compatible.",
    )
    llm.add_argument("--llm-review-limit", type=int, default=DEFAULT_LLM_REVIEW_LIMIT, help="Review only the top N deterministic candidate pairs with the LLM")
    llm.add_argument("--llm-confidence-threshold", type=float, default=DEFAULT_LLM_CONFIDENCE_THRESHOLD, help="Minimum LLM confidence required to keep a pair")
    llm.add_argument("--llm-timeout", type=int, default=DEFAULT_LLM_TIMEOUT, help="LLM request timeout in seconds")
    llm.add_argument("--llm-max-output-tokens", type=int, default=DEFAULT_LLM_MAX_OUTPUT_TOKENS, help="Maximum Gemini output tokens for JSON review")
    llm.add_argument("--allow-llm-fallback", dest="llm_fallback", action="store_true", default=DEFAULT_LLM_FALLBACK_TO_HEURISTIC, help="Allow heuristic fallback if the LLM fails")
    llm.add_argument("--no-llm-fallback", dest="llm_fallback", action="store_false", help="Disable heuristic fallback if the LLM fails")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    llm_model = args.llm_model
    if args.llm_provider == "heuristic" and llm_model == DEFAULT_LLM_MODEL:
        llm_model = "offline-heuristic"

    pipeline = QuestionLeakPipeline(
        embedding_backend=args.embedding_backend,
        threshold=args.threshold,
        top_k=args.top_k,
        use_faiss=not args.no_faiss,
        llm_review=args.llm_review and args.mode == "intra-pdf",
        candidate_threshold=args.candidate_threshold if args.mode == "intra-pdf" else None,
        llm_provider=args.llm_provider,
        llm_model=llm_model,
        llm_base_url=args.llm_base_url,
        llm_api_key_env=args.llm_api_key_env,
        llm_review_limit=args.llm_review_limit,
        llm_confidence_threshold=args.llm_confidence_threshold,
        llm_timeout=args.llm_timeout,
        precision_mode=args.precision_mode,
        max_high_precision_matches=args.max_high_precision_matches,
        llm_fallback_to_heuristic=args.llm_fallback,
        llm_max_output_tokens=args.llm_max_output_tokens,
    )

    if args.mode == "intra-pdf":
        document, matches, summary = pipeline.compare_questions_within_pdf(args.pdf)
        _print_intra_pdf_results(document, matches, summary)
        if args.reports:
            report_paths = pipeline.generate_reports(matches, OUTPUT_DIR, summary=summary, prefix="intra_pdf_question_dependency_report")
            _print_reports(report_paths)
        return

    previous_document, new_document, matches, summary = pipeline.compare_pdfs(args.previous, args.new)
    _print_cross_pdf_results(previous_document, new_document, matches, summary)
    if args.reports:
        report_paths = pipeline.generate_reports(matches, OUTPUT_DIR, summary=summary, prefix="cross_pdf_leak_report")
        _print_reports(report_paths)


def _print_intra_pdf_results(document, matches, summary) -> None:
    print("=" * 80)
    print("INTRA-PDF QUESTION DEPENDENCY DETECTOR")
    print("=" * 80)
    print(f"PDF: {summary['pdf']} | Questions: {len(document.questions)}")
    print(f"Embedding backend: {summary['embedding_backend']}")
    if summary.get("llm_review_enabled"):
        print(
            f"Candidate threshold: {summary.get('candidate_threshold', summary['threshold'])} "
            f"| Requested threshold: {summary.get('requested_threshold', summary['threshold'])} "
            f"| Top K: {summary['top_k']}"
        )
    else:
        print(f"Threshold: {summary['threshold']} | Top K: {summary['top_k']}")
    print(f"Candidate pairs before precision filter: {summary.get('candidate_internal_matches_before_llm', summary['total_internal_matches'])}")
    print(f"Precision mode: {summary.get('precision_mode', 'balanced')} | high filter: {summary.get('high_precision_filter_applied', False)}")
    print(f"LLM review: {'enabled' if summary.get('llm_review_enabled') else 'disabled'}")
    if summary.get("llm_review_enabled"):
        print(
            f"LLM: {summary.get('llm_provider')} / {summary.get('llm_model')} "
            f"| confidence threshold={summary.get('llm_confidence_threshold')} "
            f"| reviewed={summary.get('llm_reviewed_pairs')} "
            f"| confirmed={summary.get('llm_confirmed_pairs')} "
            f"| rejected={summary.get('llm_rejected_pairs')} "
            f"| failed={summary.get('llm_failed_pairs')} "
            f"| fallback={summary.get('llm_fallback_pairs', 0)}"
        )
        if summary.get("llm_last_error"):
            print(f"LLM last error: {summary.get('llm_last_error')}")
        if summary.get("llm_fallback_note"):
            print(f"LLM fallback note: {summary.get('llm_fallback_note')}")
    print(f"Questions with possible dependency: {summary['questions_with_possible_dependency']}")
    print(f"Total internal matches: {summary['total_internal_matches']}")

    print("\nTop internal matches:")
    if not matches:
        print("No internal question dependencies found at this threshold.")
        return

    for match in matches[:10]:
        llm_suffix = ""
        if getattr(match, "llm_verdict", None):
            llm_suffix = (
                f" | llm={match.llm_verdict}"
                f" confidence={float(match.llm_confidence or 0.0):.2f}"
                f" direction={match.llm_direction}"
            )
        direction_line = _format_intra_direction(match)
        print(
            f"{direction_line} "
            f"| similarity={match.similarity:.4f} | risk={match.risk_score:.4f} | {match.status}{llm_suffix}"
        )
        row = brief_match_row(match)
        print(f"  Matched location: {row.get('matched_location', '')}")
        print(f"  Matched part: {row.get('matched_part', '')}")


def _format_intra_direction(match) -> str:
    direction = (getattr(match, "llm_direction", None) or getattr(match, "deterministic_direction", "") or "").lower()
    source = getattr(match, "source_question_number", "")
    target = getattr(match, "target_question_number", "")
    if direction == "source_to_target":
        return f"Q{source} gives hint for Q{target}"
    if direction == "target_to_source":
        return f"Q{target} gives hint for Q{source}"
    if direction == "bidirectional":
        return f"Q{source} and Q{target} give hints to each other"
    return f"Q{source} <-> Q{target}"


def _print_cross_pdf_results(previous_document, new_document, matches, summary) -> None:
    print("=" * 80)
    print("CROSS-PDF QUESTION LEAK DETECTOR")
    print("=" * 80)
    print(f"Previous PDF: {summary['previous_pdf']} | Questions: {len(previous_document.questions)}")
    print(f"New PDF:      {summary['new_pdf']} | Questions: {len(new_document.questions)}")
    print(f"Embedding backend: {summary['embedding_backend']}")
    if summary.get("llm_review_enabled"):
        print(
            f"Candidate threshold: {summary.get('candidate_threshold', summary['threshold'])} "
            f"| Requested threshold: {summary.get('requested_threshold', summary['threshold'])} "
            f"| Top K: {summary['top_k']}"
        )
    else:
        print(f"Threshold: {summary['threshold']} | Top K: {summary['top_k']}")
    print(f"Potential leak questions: {summary['potential_leak_questions']}")
    print(f"Total matches: {summary['total_matches']}")

    print("\nTop matches:")
    if not matches:
        print("No potential cross-PDF leaks found at this threshold.")
        return

    for match in matches[:10]:
        print(
            f"New Q{match.new_question_number} -> Previous Q{match.matched_question_number} "
            f"| similarity={match.similarity:.4f} | {match.status}"
        )


def _print_reports(report_paths: dict) -> None:
    print("\nReports generated:")
    for report_type, path in report_paths.items():
        print(f"- {report_type}: {path}")


if __name__ == "__main__":
    main()
