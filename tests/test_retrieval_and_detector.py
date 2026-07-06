import numpy as np
import pytest

from app.embeddings.embedding_service import EmbeddingService
from app.models.question import Question
from app.retrieval.leak_detector import LeakDetector
from app.retrieval.vector_store import VectorStore


def test_vector_store_numpy_search_returns_top_match():
    store = VectorStore(dimension=2, use_faiss=False)
    store.add(
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        ids=["a", "b"],
        metadata=[{"question_number": 1}, {"question_number": 2}],
    )

    result = store.search(np.array([1.0, 0.0], dtype="float32"), top_k=1)

    assert result[0][0]["id"] == "a"
    assert result[0][0]["score"] == 1.0


def test_leak_detector_flags_identical_clean_text_with_hashing_backend():
    previous = [Question(question_number=1, page_number=1, stem="What is cell?", metadata={"clean_text": "What is cell?"})]
    new = [Question(question_number=9, page_number=2, stem="What is cell?", metadata={"clean_text": "What is cell?"})]

    detector = LeakDetector(threshold=0.99, top_k=1)
    matches = detector.detect(
        new_questions=new,
        previous_questions=previous,
        embedding_service=EmbeddingService(backend="hashing"),
        use_faiss=False,
    )

    assert len(matches) == 1
    assert matches[0].similarity == pytest.approx(1.0)
    assert matches[0].status == "Potential Leak"
