from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import INPUT_DIR
from app.pipeline import QuestionLeakPipeline


if __name__ == "__main__":
    pipeline = QuestionLeakPipeline(embedding_backend="hashing")
    document = pipeline.process_pdf(INPUT_DIR / "neet.pdf")

    print("Total questions:", len(document.questions))
    for question in document.questions[:5]:
        print("=" * 80)
        print(f"Q{question.question_number} | page {question.page_number}")
        print("Stem:", question.stem)
        print("Options:", question.options)
