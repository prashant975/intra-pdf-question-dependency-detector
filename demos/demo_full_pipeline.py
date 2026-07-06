from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import INPUT_DIR, OUTPUT_DIR
from app.pipeline import QuestionLeakPipeline


if __name__ == "__main__":
    pdf_path = INPUT_DIR / "neet.pdf"

    pipeline = QuestionLeakPipeline(
        embedding_backend="hashing",  # local demo; use "sentence-transformers" in production
        threshold=0.85,
        top_k=3,
        use_faiss=True,
    )

    previous_document, new_document, matches, summary = pipeline.compare_pdfs(pdf_path, pdf_path)
    report_paths = pipeline.generate_reports(matches, OUTPUT_DIR, summary=summary, prefix="demo_leak_report")

    print("Previous questions:", len(previous_document.questions))
    print("New questions:", len(new_document.questions))
    print("Potential matches:", len(matches))
    print("Summary:", summary)
    print("Reports:")
    for kind, path in report_paths.items():
        print(f"  {kind}: {path}")
