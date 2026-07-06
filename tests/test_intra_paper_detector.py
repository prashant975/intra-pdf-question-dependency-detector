import numpy as np

from app.models.question import Question
from app.retrieval.intra_paper_detector import IntraPaperDetector


def test_intra_paper_detector_excludes_self_matches_and_finds_related_questions():
    q1 = Question(
        question_number=1,
        page_number=1,
        stem="Which organelle is called the powerhouse of the cell?",
        options={"1": "Mitochondria", "2": "Ribosome"},
        metadata={"clean_text": "Which organelle is called the powerhouse of the cell? (1) Mitochondria (2) Ribosome"},
        embedding=np.array([1.0, 0.0], dtype="float32"),
    )
    q2 = Question(
        question_number=2,
        page_number=1,
        stem="Mitochondria are known as the powerhouse of the cell.",
        options={},
        metadata={"clean_text": "Mitochondria are known as the powerhouse of the cell."},
        embedding=np.array([0.98, 0.02], dtype="float32"),
    )
    q3 = Question(
        question_number=3,
        page_number=1,
        stem="What is the SI unit of force?",
        options={"1": "Newton", "2": "Joule"},
        metadata={"clean_text": "What is the SI unit of force? (1) Newton (2) Joule"},
        embedding=np.array([0.0, 1.0], dtype="float32"),
    )

    detector = IntraPaperDetector(threshold=0.70, top_k=3)
    matches = detector.detect([q1, q2, q3], document_filename="paper.pdf")

    assert matches
    assert all(match.source_question_number != match.target_question_number for match in matches)
    assert any({match.source_question_number, match.target_question_number} == {1, 2} for match in matches)


def test_intra_paper_detector_ignores_generic_match_list_answer_patterns():
    q1 = Question(
        question_number=1,
        page_number=1,
        stem="Match List-I with List-II.",
        body="A Chromoplasts I pigments B Chromatin II network",
        options={"1": "A-I, B-II", "2": "A-II, B-I"},
        metadata={"clean_text": "Match List-I with List-II. A Chromoplasts I pigments B Chromatin II network (1) A-I, B-II (2) A-II, B-I"},
        embedding=np.array([1.0, 0.0], dtype="float32"),
    )
    q2 = Question(
        question_number=2,
        page_number=1,
        stem="Match List-I with List-II.",
        body="A DNA I resistance B Nucleus II organelle",
        options={"1": "A-I, B-II", "2": "A-II, B-I"},
        metadata={"clean_text": "Match List-I with List-II. A DNA I resistance B Nucleus II organelle (1) A-I, B-II (2) A-II, B-I"},
        embedding=np.array([0.92, 0.08], dtype="float32"),
    )

    detector = IntraPaperDetector(threshold=0.72, top_k=2)
    matches = detector.detect([q1, q2], document_filename="paper.pdf")

    assert matches == []
