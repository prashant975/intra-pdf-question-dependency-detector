"""Demo command for optional LLM review.

Before running with the openai-compatible provider, set OPENAI_API_KEY.
For a local model, use --llm-provider ollama and ensure Ollama is running.
"""

from app.config import INPUT_DIR
from app.pipeline import QuestionLeakPipeline


pipeline = QuestionLeakPipeline(
    embedding_backend="sentence-transformers",
    threshold=0.40,  # candidate-generation threshold before LLM filtering
    top_k=5,
    llm_review=True,
    llm_provider="openai-compatible",
    llm_model="gpt-4o-mini",
    llm_review_limit=20,
    llm_confidence_threshold=0.60,
)

document, matches, summary = pipeline.compare_questions_within_pdf(INPUT_DIR / "neet.pdf")

print(summary)
for match in matches[:10]:
    print(
        f"Q{match.source_question_number} <-> Q{match.target_question_number} "
        f"risk={match.risk_score:.4f} {match.status} "
        f"llm={match.llm_verdict} confidence={match.llm_confidence} direction={match.llm_direction}"
    )
    print("Reason:", match.reason)
    if match.llm_shared_clues:
        print("Shared clues:", ", ".join(match.llm_shared_clues))
