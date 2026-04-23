"""Retriever that converts questions into relevant chunk context."""

from __future__ import annotations

from typing import Any

from rag_system import config
from rag_system.embeddings.embedder import SentenceTransformerEmbedder
from rag_system.vectorstore.store import FAISSVectorStore


class Retriever:
    """Embed a query, search the vector store, and format retrieved context."""

    def __init__(
        self,
        embedder: SentenceTransformerEmbedder,
        vectorstore: FAISSVectorStore,
        top_k: int = config.TOP_K_RESULTS,
    ) -> None:
        self.embedder = embedder
        self.vectorstore = vectorstore
        self.top_k = top_k

    def retrieve(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        """Return concatenated context text and the underlying matches."""
        query_embedding = self.embedder.embed_query(query)
        matches = self.vectorstore.search(query_embedding, self.top_k)

        if not matches:
            return "", []

        context_parts = []
        for match in matches:
            source = match.get("source", "unknown")
            chunk = match.get("chunk_text", "")
            context_parts.append(f"Source: {source}\nContent: {chunk}")

        context = "\n\n".join(context_parts)
        return context, matches

