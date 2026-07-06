from app.config import INPUT_DIR
from app.pipeline import QuestionLeakPipeline


pipeline = QuestionLeakPipeline(
    embedding_backend="auto",
    threshold=0.50,
    top_k=5,
)

document, matches, summary = pipeline.compare_questions_within_pdf(INPUT_DIR / "neet.pdf")

print(summary)
for match in matches[:10]:
    print(
        f"Q{match.source_question_number} <-> Q{match.target_question_number} "
        f"similarity={match.similarity:.4f} risk={match.risk_score:.4f} {match.status}"
    )
    print("Reason:", match.reason)
