import numpy as np

from app.llm.client import LLMConfig
from app.llm.dependency_judge import LLMQuestionDependencyJudge
from app.models.question import Question
from app.retrieval.intra_paper_detector import IntraPaperDetector


class FakeConfirmingClient:
    def complete_json(self, system_prompt: str, user_prompt: str):
        assert "Question A" in user_prompt or "QUESTION A" in user_prompt
        return {
            "verdict": "strong_dependency",
            "direction": "source_to_target",
            "confidence": 0.91,
            "revised_risk_score": 0.88,
            "rationale": "The source explicitly states mitochondria are the powerhouse, which answers the target.",
            "shared_clues": ["mitochondria", "powerhouse of cell"],
        }


class FakeRejectingClient:
    def complete_json(self, system_prompt: str, user_prompt: str):
        return {
            "verdict": "same_topic_only",
            "direction": "none",
            "confidence": 0.82,
            "revised_risk_score": 0.25,
            "rationale": "Both are biology questions, but neither gives a solving clue for the other.",
            "shared_clues": [],
        }


def _candidate_match():
    q1 = Question(
        question_number=1,
        page_number=1,
        stem="Mitochondria are known as the powerhouse of the cell.",
        metadata={"clean_text": "Mitochondria are known as the powerhouse of the cell."},
        embedding=np.array([1.0, 0.0], dtype="float32"),
    )
    q2 = Question(
        question_number=2,
        page_number=1,
        stem="Which organelle is called the powerhouse of the cell?",
        options={"1": "Mitochondria", "2": "Ribosome"},
        metadata={"clean_text": "Which organelle is called the powerhouse of the cell? (1) Mitochondria (2) Ribosome"},
        embedding=np.array([0.98, 0.02], dtype="float32"),
    )
    detector = IntraPaperDetector(threshold=0.50, top_k=2)
    return detector.detect([q1, q2], document_filename="paper.pdf")[0]


def test_llm_dependency_judge_confirms_dependency_and_adds_fields():
    judge = LLMQuestionDependencyJudge(
        config=LLMConfig(provider="openai-compatible", model="fake-model"),
        client=FakeConfirmingClient(),
        confidence_threshold=0.60,
    )
    match = _candidate_match()

    reviewed, summary = judge.review_matches([match], max_pairs=1)

    assert len(reviewed) == 1
    assert reviewed[0].llm_verdict == "strong_dependency"
    assert reviewed[0].llm_direction == "source_to_target"
    assert reviewed[0].llm_confidence == 0.91
    assert reviewed[0].status.startswith("LLM Confirmed")
    assert reviewed[0].llm_shared_clues == ["mitochondria", "powerhouse of cell"]
    assert summary["llm_reviewed_pairs"] == 1
    assert summary["llm_confirmed_pairs"] == 1


def test_llm_dependency_judge_rejects_same_topic_only_pair():
    judge = LLMQuestionDependencyJudge(
        config=LLMConfig(provider="openai-compatible", model="fake-model"),
        client=FakeRejectingClient(),
        confidence_threshold=0.60,
    )
    match = _candidate_match()

    reviewed, summary = judge.review_matches([match], max_pairs=1)

    assert reviewed == []
    assert match.llm_verdict == "same_topic_only"
    assert match.status.startswith("LLM Rejected")
    assert summary["llm_reviewed_pairs"] == 1
    assert summary["llm_rejected_pairs"] == 1
