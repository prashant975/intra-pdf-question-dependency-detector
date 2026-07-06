from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from app.models.question import Question
from app.retrieval.vector_store import VectorStore


class CandidateSelector:
    """
    Retrieves Top-K similar previous questions for new questions.
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k

    @classmethod
    def from_questions(
        cls,
        questions: Sequence[Question],
        embeddings: np.ndarray | None = None,
        top_k: int = 5,
        use_faiss: bool = True,
    ) -> "CandidateSelector":
        if embeddings is None:
            embeddings = np.asarray([question.embedding for question in questions], dtype="float32")

        store = VectorStore(dimension=embeddings.shape[1], use_faiss=use_faiss)
        store.add(
            embeddings=embeddings,
            ids=[cls._question_id(question) for question in questions],
            metadata=[cls._question_metadata(question) for question in questions],
        )
        return cls(store, top_k=top_k)

    def select(self, question: Question, top_k: int | None = None) -> List[Dict]:
        if question.embedding is None:
            raise ValueError("Question has no embedding. Run EmbeddingService first.")

        matches = self.vector_store.search(
            np.asarray(question.embedding, dtype="float32"),
            top_k=top_k or self.top_k,
        )[0]
        question.candidates = matches
        return matches

    def select_many(self, questions: Sequence[Question], top_k: int | None = None) -> Dict[str, List[Dict]]:
        query_embeddings = np.asarray([question.embedding for question in questions], dtype="float32")
        results = self.vector_store.search(query_embeddings, top_k=top_k or self.top_k)

        output: Dict[str, List[Dict]] = {}
        for question, matches in zip(questions, results):
            question.candidates = matches
            output[self._question_id(question)] = matches
        return output

    @staticmethod
    def _question_id(question: Question) -> str:
        source = question.metadata.get("document_filename") or question.metadata.get("source_file") or "document"
        return f"{source}:Q{question.question_number}"

    @staticmethod
    def _question_metadata(question: Question) -> Dict:
        clean_text = question.metadata.get("clean_text") or question.full_text() or question.raw_text
        return {
            "question_number": question.question_number,
            "page_number": question.page_number,
            "text": clean_text,
            "stem": question.stem,
            "body": question.body,
            "options": question.options,
            "document_filename": question.metadata.get("document_filename"),
            "source_blocks": question.metadata.get("source_blocks", []),
        }
