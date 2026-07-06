from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pandas as pd

from app.config import (
    DEFAULT_INTRA_CANDIDATE_THRESHOLD,
    DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_REVIEW_LIMIT,
    DEFAULT_LLM_TIMEOUT,
)
from app.pipeline import QuestionLeakPipeline


def _save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".pdf"
    temp = NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.flush()
    temp.close()
    return Path(temp.name)


def main() -> None:
    try:
        import streamlit as st
    except Exception as exc:
        raise RuntimeError("Streamlit is not installed. Install streamlit to run the UI.") from exc

    st.set_page_config(page_title="Question Leak Detector", layout="wide")
    st.title("Question Leak Detector")
    st.caption("Deterministic PDF parsing + embeddings, with optional LLM review for internal question dependencies")

    with st.sidebar:
        st.header("Settings")
        mode = st.radio(
            "Detection mode",
            ["Intra-PDF question dependency", "Cross-PDF leak detection"],
            index=0,
        )
        default_threshold = 0.35 if mode.startswith("Intra") else 0.85
        threshold = st.slider("Threshold", min_value=0.20, max_value=1.00, value=default_threshold, step=0.01)
        candidate_threshold = DEFAULT_INTRA_CANDIDATE_THRESHOLD
        if mode.startswith("Intra"):
            candidate_threshold = st.slider(
                "Candidate threshold before LLM",
                min_value=0.15,
                max_value=0.70,
                value=float(DEFAULT_INTRA_CANDIDATE_THRESHOLD),
                step=0.01,
                help="Lower value sends more pairs to Gemini/LLM. Start with 0.25-0.35.",
            )
        top_k = st.number_input("Top K candidates", min_value=1, max_value=30, value=8)
        embedding_backend = st.selectbox("Embedding backend", ["auto", "sentence-transformers", "hashing"], index=0)
        use_faiss = st.checkbox("Use FAISS when available", value=True)

        st.divider()
        st.subheader("Optional LLM review")
        use_llm_review = False
        llm_provider = DEFAULT_LLM_PROVIDER
        llm_model = DEFAULT_LLM_MODEL
        llm_base_url = DEFAULT_LLM_BASE_URL or ""
        llm_api_key_env = ""
        llm_review_limit = DEFAULT_LLM_REVIEW_LIMIT
        llm_confidence_threshold = DEFAULT_LLM_CONFIDENCE_THRESHOLD
        llm_timeout = DEFAULT_LLM_TIMEOUT

        if mode.startswith("Intra"):
            use_llm_review = st.checkbox("Use LLM second-stage reviewer", value=True)
            if use_llm_review:
                provider_options = ["gemini", "openai-compatible", "ollama", "heuristic"]
                provider_index = provider_options.index(llm_provider) if llm_provider in provider_options else 0
                llm_provider = st.selectbox("LLM provider", provider_options, index=provider_index)
                if llm_provider == "gemini":
                    default_model = llm_model if llm_model else "gemini-2.5-pro"
                    default_key_env = "GEMINI_API_KEY"
                    default_base_url = llm_base_url or "https://aiplatform.googleapis.com/v1"
                elif llm_provider == "openai-compatible":
                    default_model = llm_model if llm_model else "gpt-4o-mini"
                    default_key_env = "OPENAI_API_KEY"
                    default_base_url = llm_base_url
                elif llm_provider == "ollama":
                    default_model = llm_model if llm_model else "llama3.1:8b"
                    default_key_env = ""
                    default_base_url = llm_base_url or "http://localhost:11434"
                else:
                    default_model = "heuristic"
                    default_key_env = ""
                    default_base_url = ""

                llm_model = st.text_input("LLM model", value=default_model)
                llm_base_url = st.text_input("LLM base URL", value=default_base_url)
                llm_api_key_env = st.text_input("API key environment variable", value=default_key_env)
                llm_review_limit = st.number_input("LLM review limit", min_value=1, max_value=100, value=int(llm_review_limit))
                llm_confidence_threshold = st.slider("LLM confidence threshold", min_value=0.0, max_value=1.0, value=float(llm_confidence_threshold), step=0.05)
                llm_timeout = st.number_input("LLM timeout seconds", min_value=5, max_value=300, value=int(llm_timeout))
                st.caption("Tip: with Gemini/LLM review, use a lower threshold like 0.35–0.50 to collect candidates, then let the LLM filter them.")
        else:
            st.caption("LLM review is currently used for intra-PDF dependency checking only.")

    if mode.startswith("Intra"):
        uploaded_pdf = st.file_uploader("Upload one exam paper PDF", type=["pdf"])
        if not uploaded_pdf:
            st.info("Upload one PDF to compare different questions inside the same paper.")
            return

        if st.button("Run intra-PDF dependency detection", type="primary"):
            pdf_path = _save_uploaded_file(uploaded_pdf)
            with st.spinner("Processing PDF and comparing questions with each other..."):
                pipeline = QuestionLeakPipeline(
                    embedding_backend=embedding_backend,
                    threshold=float(threshold),
                    top_k=int(top_k),
                    use_faiss=use_faiss,
                    llm_review=use_llm_review,
                    candidate_threshold=float(candidate_threshold),
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_base_url=llm_base_url or None,
                    llm_api_key_env=llm_api_key_env,
                    llm_review_limit=int(llm_review_limit),
                    llm_confidence_threshold=float(llm_confidence_threshold),
                    llm_timeout=int(llm_timeout),
                )
                document, matches, summary = pipeline.compare_questions_within_pdf(pdf_path)

            st.success("Processing complete")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Questions", len(document.questions))
            c2.metric("Candidate pairs", summary.get("candidate_internal_matches_before_llm", summary["total_internal_matches"]))
            c3.metric("Confirmed dependencies", summary["total_internal_matches"])
            c4.metric("Affected questions", summary["questions_with_possible_dependency"])
            st.write(f"Embedding backend used: `{summary['embedding_backend']}`")
            if summary.get("llm_review_enabled"):
                st.write(
                    f"LLM reviewer: `{summary.get('llm_provider')}` / `{summary.get('llm_model')}`; "
                    f"reviewed `{summary.get('candidate_pairs_reviewed_by_llm')}`, "
                    f"accepted `{summary.get('candidate_pairs_accepted_by_llm')}`, "
                    f"rejected `{summary.get('candidate_pairs_rejected_by_llm')}`, "
                    f"failed `{summary.get('candidate_pairs_failed_by_llm')}`, "
                    f"fallback `{summary.get('candidate_pairs_reviewed_by_heuristic_fallback', 0)}`."
                )
                if summary.get("llm_fallback_note"):
                    st.warning(summary.get("llm_fallback_note"))

            _show_matches_and_reports(st, pipeline, matches, summary, prefix="intra_pdf_question_dependency_report")
        return

    previous_upload = st.file_uploader("Upload previous/reference paper PDF", type=["pdf"])
    new_upload = st.file_uploader("Upload new paper PDF", type=["pdf"])

    if not previous_upload or not new_upload:
        st.info("Upload both PDFs to start cross-PDF leak detection.")
        return

    if st.button("Run cross-PDF leak detection", type="primary"):
        previous_path = _save_uploaded_file(previous_upload)
        new_path = _save_uploaded_file(new_upload)

        with st.spinner("Processing PDFs and comparing questions..."):
            pipeline = QuestionLeakPipeline(
                embedding_backend=embedding_backend,
                threshold=float(threshold),
                top_k=int(top_k),
                use_faiss=use_faiss,
            )
            previous_document, new_document, matches, summary = pipeline.compare_pdfs(previous_path, new_path)

        st.success("Processing complete")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Previous questions", len(previous_document.questions))
        c2.metric("New questions", len(new_document.questions))
        c3.metric("Potential leak questions", summary["potential_leak_questions"])
        c4.metric("Matches", summary["total_matches"])
        st.write(f"Embedding backend used: `{summary['embedding_backend']}`")

        _show_matches_and_reports(st, pipeline, matches, summary, prefix="cross_pdf_leak_report")


def _show_matches_and_reports(st, pipeline: QuestionLeakPipeline, matches, summary: dict, prefix: str) -> None:
    rows = [match.to_dict() for match in matches]
    df = pd.DataFrame(rows)
    if df.empty:
        st.warning("No matches found at the selected threshold.")
    else:
        st.subheader("Detected Matches")
        preferred = [
            "hint_question_number",
            "helped_question_number",
            "dependency_direction_label",
            "source_question_number",
            "target_question_number",
            "risk_score",
            "final_score",
            "status",
            "clue_type",
            "deterministic_direction",
            "evidence_summary",
            "llm_verdict",
            "llm_confidence",
            "llm_direction",
            "llm_reason",
            "reason",
            "source_text",
            "target_text",
            "new_question_number",
            "matched_question_number",
            "similarity",
            "new_text",
            "matched_text",
        ]
        columns = [column for column in preferred if column in df.columns] + [column for column in df.columns if column not in preferred]
        st.dataframe(df[columns], use_container_width=True)

    with TemporaryDirectory() as tmp_dir:
        report_paths = pipeline.generate_reports(matches, tmp_dir, summary=summary, prefix=prefix)
        st.subheader("Download reports")
        for report_type, path in report_paths.items():
            mime = {
                "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "json": "application/json",
                "pdf": "application/pdf",
            }.get(report_type, "application/octet-stream")
            with open(path, "rb") as file:
                st.download_button(
                    label=f"Download {report_type.upper()} report",
                    data=file.read(),
                    file_name=Path(path).name,
                    mime=mime,
                )


if __name__ == "__main__":
    main()
