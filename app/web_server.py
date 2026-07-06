from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    BASE_DIR,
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
    OUTPUT_DIR,
)
from app.pipeline import QuestionLeakPipeline
from app.reports.brief import brief_match_row


FRONTEND_DIR = BASE_DIR / "app" / "frontend"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
WEB_RUNS_DIR = OUTPUT_DIR / "web_runs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)

api = FastAPI(
    title="Intra-PDF Question Dependency Detector",
    description="Upload one question-paper PDF and find high-probability internal question dependencies.",
    version="2.0.0",
)

if FRONTEND_DIR.exists():
    api.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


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


def _safe_filename(name: str) -> str:
    stem = Path(name or "uploaded.pdf").name
    stem = re.sub(r"[^A-Za-z0-9_. -]+", "_", stem).strip(" .")
    return stem or "uploaded.pdf"


def _validate_llm_config(provider: str, model: str) -> None:
    if provider == "heuristic":
        return
    if provider == "gemini":
        key_env = os.getenv("LLM_API_KEY_ENV") or "GEMINI_API_KEY"
        api_key = os.getenv(key_env, "")
        base_url = os.getenv("GEMINI_BASE_URL", "")
        if _looks_placeholder_secret(api_key) and "key=" not in base_url:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Gemini review is enabled, but GEMINI_API_KEY is missing or still a placeholder. "
                    "Open .env and set GEMINI_API_KEY, or set LLM_ENABLED=false in .env for offline mode."
                ),
            )
    if not model:
        raise HTTPException(status_code=400, detail="LLM model is empty.")


def _match_to_dict(match: Any) -> dict[str, Any]:
    # Frontend output is intentionally brief: question pair + matched part.
    return brief_match_row(match)


def _report_links(job_id: str, report_paths: dict[str, Any]) -> dict[str, str]:
    links: dict[str, str] = {}
    for report_type, path in report_paths.items():
        file_name = Path(path).name
        links[report_type] = f"/api/download/{job_id}/{file_name}"
    return links


@api.get("/", response_class=HTMLResponse)
def index():
    html_path = FRONTEND_DIR / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)


@api.get("/api/defaults")
def defaults() -> dict[str, Any]:
    return {
        "embedding_backend": DEFAULT_EMBEDDING_BACKEND,
        "precision_mode": DEFAULT_PRECISION_MODE,
        "llm_enabled": DEFAULT_LLM_ENABLED,
        "llm_provider": DEFAULT_LLM_PROVIDER,
        "llm_model": DEFAULT_LLM_MODEL,
        "llm_review_limit": DEFAULT_LLM_REVIEW_LIMIT,
        "llm_confidence_threshold": DEFAULT_LLM_CONFIDENCE_THRESHOLD,
        "llm_timeout": DEFAULT_LLM_TIMEOUT,
        "llm_fallback_to_heuristic": DEFAULT_LLM_FALLBACK_TO_HEURISTIC,
        "llm_max_output_tokens": DEFAULT_LLM_MAX_OUTPUT_TOKENS,
        "candidate_threshold": DEFAULT_INTRA_CANDIDATE_THRESHOLD,
        "top_k": DEFAULT_TOP_K,
    }


@api.post("/api/analyze")
async def analyze_pdf(
    pdf: UploadFile = File(...),
    embedding_backend: str = Form(DEFAULT_EMBEDDING_BACKEND),
    precision_mode: str = Form(DEFAULT_PRECISION_MODE),
    llm_enabled: bool = Form(DEFAULT_LLM_ENABLED),
    provider: str = Form(DEFAULT_LLM_PROVIDER),
    model: str = Form(DEFAULT_LLM_MODEL),
    llm_confidence_threshold: float = Form(DEFAULT_LLM_CONFIDENCE_THRESHOLD),
    llm_review_limit: int = Form(DEFAULT_LLM_REVIEW_LIMIT),
    llm_timeout: int = Form(DEFAULT_LLM_TIMEOUT),
    llm_fallback_to_heuristic: bool = Form(DEFAULT_LLM_FALLBACK_TO_HEURISTIC),
    llm_max_output_tokens: int = Form(DEFAULT_LLM_MAX_OUTPUT_TOKENS),
    candidate_threshold: float = Form(DEFAULT_INTRA_CANDIDATE_THRESHOLD),
) -> dict[str, Any]:
    if not pdf.filename or not pdf.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    allowed_backends = {"auto", "sentence-transformers", "hashing"}
    if embedding_backend not in allowed_backends:
        raise HTTPException(status_code=400, detail=f"Invalid embedding backend: {embedding_backend}")

    allowed_modes = {"high", "strict", "most_relatable", "balanced", "broad"}
    if precision_mode not in allowed_modes:
        raise HTTPException(status_code=400, detail=f"Invalid precision mode: {precision_mode}")

    allowed_providers = {"gemini", "openai-compatible", "ollama", "heuristic"}
    if provider not in allowed_providers:
        raise HTTPException(status_code=400, detail=f"Invalid LLM provider: {provider}")

    if llm_enabled:
        _validate_llm_config(provider, model)

    job_id = uuid.uuid4().hex[:12]
    upload_name = _safe_filename(pdf.filename)
    upload_path = UPLOAD_DIR / f"{job_id}_{upload_name}"
    output_dir = WEB_RUNS_DIR / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    with upload_path.open("wb") as f:
        while True:
            chunk = await pdf.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    try:
        pipeline = QuestionLeakPipeline(
            embedding_backend=embedding_backend,
            threshold=candidate_threshold,
            candidate_threshold=candidate_threshold,
            top_k=DEFAULT_TOP_K,
            llm_review=llm_enabled,
            llm_provider=provider,
            llm_model=("offline-heuristic" if provider == "heuristic" else model),
            llm_review_limit=llm_review_limit,
            llm_confidence_threshold=llm_confidence_threshold,
            llm_timeout=llm_timeout,
            precision_mode=precision_mode,
            max_high_precision_matches=None,
            llm_fallback_to_heuristic=llm_fallback_to_heuristic,
            llm_max_output_tokens=llm_max_output_tokens,
        )
        document, matches, summary = pipeline.compare_questions_within_pdf(upload_path)
        report_paths = pipeline.generate_reports(
            matches,
            output_dir,
            summary=summary,
            prefix="intra_pdf_question_dependency_report",
        )
    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(exc)[:2000]) from exc

    return {
        "job_id": job_id,
        "filename": upload_name,
        "summary": summary,
        "matches": [_match_to_dict(match) for match in matches],
        "reports": _report_links(job_id, report_paths),
    }


@api.get("/api/download/{job_id}/{filename}")
def download_report(job_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        raise HTTPException(status_code=404, detail="Report not found")
    safe_name = _safe_filename(filename)
    file_path = WEB_RUNS_DIR / job_id / safe_name
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(str(file_path), filename=safe_name)
