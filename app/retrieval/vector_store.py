from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


class VectorStore:
    """
    Small FAISS-backed vector store with a numpy exact-search fallback.

    Similarity assumes embeddings are L2-normalised. With normalised vectors,
    inner product equals cosine similarity.
    """

    def __init__(self, dimension: int | None = None, use_faiss: bool = True):
        self.dimension = dimension
        self.use_faiss = use_faiss
        self.ids: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self.index = None
        self.backend = "numpy"

        if use_faiss:
            try:
                import faiss  # type: ignore

                self._faiss = faiss
                self.backend = "faiss"
            except Exception:
                self._faiss = None
                self.backend = "numpy"
        else:
            self._faiss = None

    def add(
        self,
        embeddings: np.ndarray,
        ids: Sequence[str] | None = None,
        metadata: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        embeddings = self._as_2d_float32(embeddings)
        if embeddings.size == 0:
            return

        if self.dimension is None:
            self.dimension = int(embeddings.shape[1])
        elif embeddings.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings with dimension {self.dimension}, got {embeddings.shape[1]}")

        start = len(self.ids)
        new_ids = list(ids) if ids is not None else [str(index) for index in range(start, start + len(embeddings))]
        if len(new_ids) != len(embeddings):
            raise ValueError("ids length must match embeddings length")

        new_metadata = list(metadata) if metadata is not None else [{} for _ in range(len(embeddings))]
        if len(new_metadata) != len(embeddings):
            raise ValueError("metadata length must match embeddings length")

        self.ids.extend(new_ids)
        self.metadata.extend(new_metadata)
        self.embeddings = embeddings if self.embeddings is None else np.vstack([self.embeddings, embeddings])

        self._rebuild_index()

    def search(self, query_embeddings: np.ndarray, top_k: int = 5) -> List[List[Dict[str, Any]]]:
        query_embeddings = self._as_2d_float32(query_embeddings)
        if self.embeddings is None or len(self.ids) == 0:
            return [[] for _ in range(len(query_embeddings))]

        top_k = max(1, min(top_k, len(self.ids)))

        if self.backend == "faiss" and self.index is not None:
            scores, indices = self.index.search(query_embeddings, top_k)
        else:
            scores_matrix = query_embeddings @ self.embeddings.T
            indices = np.argsort(-scores_matrix, axis=1)[:, :top_k]
            scores = np.take_along_axis(scores_matrix, indices, axis=1)

        results: List[List[Dict[str, Any]]] = []
        for query_scores, query_indices in zip(scores, indices):
            row = []
            for score, index in zip(query_scores, query_indices):
                if index < 0:
                    continue
                row.append(
                    {
                        "id": self.ids[int(index)],
                        "score": float(score),
                        "metadata": self.metadata[int(index)],
                    }
                )
            results.append(row)
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "embeddings.npy", self.embeddings if self.embeddings is not None else np.empty((0, self.dimension or 0), dtype="float32"))
        with open(path / "metadata.json", "w", encoding="utf-8") as file:
            json.dump(
                {
                    "dimension": self.dimension,
                    "ids": self.ids,
                    "metadata": self.metadata,
                    "backend": self.backend,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path, use_faiss: bool = True) -> "VectorStore":
        path = Path(path)
        with open(path / "metadata.json", "r", encoding="utf-8") as file:
            data = json.load(file)

        store = cls(dimension=data.get("dimension"), use_faiss=use_faiss)
        store.ids = list(data.get("ids", []))
        store.metadata = list(data.get("metadata", []))
        embeddings = np.load(path / "embeddings.npy")
        store.embeddings = embeddings.astype("float32") if embeddings.size else None
        store._rebuild_index()
        return store

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _rebuild_index(self) -> None:
        if self.embeddings is None or self.backend != "faiss" or self._faiss is None:
            self.index = None
            return
        self.index = self._faiss.IndexFlatIP(self.dimension)
        self.index.add(self.embeddings)

    @staticmethod
    def _as_2d_float32(embeddings: np.ndarray) -> np.ndarray:
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 1D or 2D array")
        return embeddings
