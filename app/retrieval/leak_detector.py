from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence

import numpy as np

from app.embeddings.embedding_service import EmbeddingService
from app.models.document import Document
from app.models.question import Question
from app.retrieval.candidate_selector import CandidateSelector


@dataclass
class LeakMatch:
    new_question_id: str
    new_question_number: int
    new_page_number: int
    matched_question_id: str
    matched_question_number: int | None
    matched_page_number: int | None
    similarity: float
    status: str
    new_text: str
    matched_text: str

    def to_dict(self) -> Dict:
        return asdict(self)


class LeakDetector:
    """
    Flags potential leaked questions using embedding similarity.

    No LLM is used here. It consumes embeddings and similarity scores only.
    """

    def __init__(self, threshold: float = 0.85, top_k: int = 5):
        self.threshold = threshold
        self.top_k = top_k

    def detect(
        self,
        new_questions: Sequence[Question],
        previous_questions: Sequence[Question],
        embedding_service: EmbeddingService | None = None,
        use_faiss: bool = True,
    ) -> List[LeakMatch]:
        """
        End-to-end detection when Question objects may or may not already have embeddings.
        """

        embedding_service = embedding_service or EmbeddingService()

        if previous_questions and previous_questions[0].embedding is None:
            embedding_service.embed_questions(previous_questions)
        if new_questions and new_questions[0].embedding is None:
            embedding_service.embed_questions(new_questions)

        selector = CandidateSelector.from_questions(
            previous_questions,
            top_k=self.top_k,
            use_faiss=use_faiss,
        )
        return self.detect_with_selector(new_questions, selector)

    def detect_documents(
        self,
        new_document: Document,
        previous_document: Document,
        embedding_service: EmbeddingService | None = None,
        use_faiss: bool = True,
    ) -> List[LeakMatch]:
        return self.detect(
            new_questions=new_document.questions,
            previous_questions=previous_document.questions,
            embedding_service=embedding_service,
            use_faiss=use_faiss,
        )

    def detect_with_selector(
        self,
        new_questions: Sequence[Question],
        selector: CandidateSelector,
    ) -> List[LeakMatch]:
        matches: List[LeakMatch] = []

        for question in new_questions:
            candidates = selector.select(question, top_k=self.top_k)
            leak_matches = [self._to_leak_match(question, candidate) for candidate in candidates if candidate["score"] >= self.threshold]
            question.leak_matches = [match.to_dict() for match in leak_matches]
            question.confidence = max((match.similarity for match in leak_matches), default=0.0)
            matches.extend(leak_matches)

        return matches

    def summarize(self, matches: Sequence[LeakMatch], total_questions: int) -> Dict:
        leaked_questions = {match.new_question_id for match in matches}
        return {
            "total_questions_checked": total_questions,
            "potential_leak_questions": len(leaked_questions),
            "total_matches": len(matches),
            "threshold": self.threshold,
            "top_k": self.top_k,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _to_leak_match(self, question: Question, candidate: Dict) -> LeakMatch:
        metadata = candidate.get("metadata", {})
        similarity = float(candidate["score"])
        return LeakMatch(
            new_question_id=self._question_id(question),
            new_question_number=question.question_number,
            new_page_number=question.page_number,
            matched_question_id=str(candidate.get("id")),
            matched_question_number=metadata.get("question_number"),
            matched_page_number=metadata.get("page_number"),
            similarity=similarity,
            status="Potential Leak" if similarity >= self.threshold else "Similar",
            new_text=self._preview(question.metadata.get("clean_text") or question.full_text() or question.raw_text),
            matched_text=self._preview(metadata.get("text") or ""),
        )

    @staticmethod
    def _question_id(question: Question) -> str:
        source = question.metadata.get("document_filename") or question.metadata.get("source_file") or "new_document"
        return f"{source}:Q{question.question_number}"

    @staticmethod
    def _preview(text: str, limit: int = 800) -> str:
        text = " ".join((text or "").split())
        return text[:limit]
