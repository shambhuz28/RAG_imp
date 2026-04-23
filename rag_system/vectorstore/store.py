"""FAISS-backed local vector store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from rag_system import config


class FAISSVectorStore:
    """Persist embeddings and chunk metadata using FAISS and JSON."""

    def __init__(
        self,
        index_path: Path = config.INDEX_FILE,
        metadata_path: Path = config.METADATA_FILE,
    ) -> None:
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index: faiss.Index | None = None
        self.metadata: list[dict[str, Any]] = []

    def build_index(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]],
    ) -> None:
        """Create and save a FAISS index from embeddings and metadata."""
        if embeddings.size == 0 or not metadata:
            raise ValueError("Cannot build index without embeddings and metadata")
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata must have the same length")

        vector_dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(vector_dim)
        index.add(np.asarray(embeddings, dtype="float32"))

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self.index = index
        self.metadata = metadata

    def load_index(self) -> None:
        """Load a persisted index and metadata into memory."""
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                "Vector index not found. Run ingestion before querying."
            )

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        """Return the top-k matches for a query embedding."""
        if self.index is None or not self.metadata:
            self.load_index()

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        scores, indices = self.index.search(
            np.asarray(query_embedding, dtype="float32"),
            top_k,
        )

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue

            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)

        return results
