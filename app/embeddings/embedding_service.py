from __future__ import annotations

import hashlib
from typing import Iterable, List, Sequence

import numpy as np

from app.models.document import Document
from app.models.question import Question


class EmbeddingService:
    """
    Generates embeddings for cleaned questions.

    Default production backend: Sentence Transformers with all-MiniLM-L6-v2.
    Development fallback: deterministic hashing embeddings when the optional
    ML dependency/model is not available. The fallback keeps demos/tests usable
    without changing the deterministic PDF parsing pipeline.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        backend: str = "auto",
        normalize: bool = True,
        fallback_dimension: int = 384,
    ):
        self.model_name = model_name
        self.backend = backend
        self.normalize = normalize
        self.fallback_dimension = fallback_dimension
        self._model = None
        self._active_backend = None

    @property
    def active_backend(self) -> str:
        if self._active_backend is None:
            self._ensure_backend()
        return self._active_backend or "unknown"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float32 numpy array of embeddings."""

        self._ensure_backend()
        cleaned_texts = [text or "" for text in texts]

        if self._active_backend == "sentence-transformers":
            embeddings = self._model.encode(
                cleaned_texts,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype="float32")

        embeddings = np.vstack([self._hash_embedding(text) for text in cleaned_texts]).astype("float32")
        if self.normalize:
            embeddings = self._l2_normalize(embeddings)
        return embeddings

    def embed_questions(self, questions: Sequence[Question]) -> np.ndarray:
        """Generate and attach embeddings to Question objects."""

        texts = [self._question_text(question) for question in questions]
        embeddings = self.embed_texts(texts)

        for question, embedding in zip(questions, embeddings):
            question.embedding = embedding
            question.metadata["embedding_backend"] = self.active_backend
            question.metadata["embedding_model"] = self.model_name if self.active_backend == "sentence-transformers" else "hashing-fallback"

        return embeddings

    def embed_document(self, document: Document) -> Document:
        self.embed_questions(document.questions)
        return document

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ensure_backend(self) -> None:
        if self._active_backend is not None:
            return

        requested = self.backend.lower().strip()
        if requested not in {"auto", "sentence-transformers", "hashing"}:
            raise ValueError("backend must be 'auto', 'sentence-transformers', or 'hashing'")

        if requested in {"auto", "sentence-transformers"}:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._model = SentenceTransformer(self.model_name)
                self._active_backend = "sentence-transformers"
                return
            except Exception as exc:
                if requested == "sentence-transformers":
                    raise RuntimeError(
                        "Sentence Transformers backend requested, but it could not be loaded. "
                        "Install sentence-transformers and ensure the model is available."
                    ) from exc

        self._active_backend = "hashing"

    def _hash_embedding(self, text: str) -> np.ndarray:
        vector = np.zeros(self.fallback_dimension, dtype="float32")
        tokens = self._tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, byteorder="little", signed=False)
            index = value % self.fallback_dimension
            sign = 1.0 if ((value >> 8) & 1) else -1.0
            vector[index] += sign

        return vector

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import re

        return re.findall(r"[A-Za-z0-9]+", text.lower())

    @staticmethod
    def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return embeddings / norms

    @staticmethod
    def _question_text(question: Question) -> str:
        return question.metadata.get("clean_text") or question.full_text() or question.raw_text or ""
