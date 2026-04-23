"""End-to-end RAG pipeline."""

from __future__ import annotations

from typing import Any

from rag_system import config
from rag_system.embeddings.embedder import SentenceTransformerEmbedder
from rag_system.ingestion.chunker import chunk_text
from rag_system.ingestion.pdf_loader import scan_pdf_folder
from rag_system.llm.groq_client import GroqClient, build_user_prompt
from rag_system.retrieval.retriever import Retriever
from rag_system.vectorstore.store import FAISSVectorStore


class RAGPipeline:
    """Coordinate ingestion, retrieval, and grounded generation."""

    def __init__(
        self,
        pdf_folder_path: str = config.PDF_FOLDER_PATH,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
        top_k: int = config.TOP_K_RESULTS,
        embedding_model: str = config.EMBEDDING_MODEL,
        groq_model: str = config.GROQ_MODEL,
        groq_api_key: str | None = config.GROQ_API_KEY,
    ) -> None:
        self.pdf_folder_path = pdf_folder_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.embedder = SentenceTransformerEmbedder(embedding_model)
        self.vectorstore = FAISSVectorStore()
        self.retriever = Retriever(self.embedder, self.vectorstore, top_k)
        self.groq_client = GroqClient(groq_api_key, groq_model) if groq_api_key else None

    def ingest(self) -> dict[str, Any]:
        """Load PDFs, chunk them, embed them, and persist the vector index."""
        documents = scan_pdf_folder(self.pdf_folder_path)
        if not documents:
            raise ValueError(
                f"No readable PDF documents found in folder: {self.pdf_folder_path}"
            )

        all_chunks: list[str] = []
        metadata: list[dict[str, Any]] = []

        for filename, raw_text in documents:
            chunks = chunk_text(raw_text, self.chunk_size, self.chunk_overlap)
            for chunk_number, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                metadata.append(
                    {
                        "source": filename,
                        "chunk_id": f"{filename}::chunk-{chunk_number}",
                        "chunk_index": chunk_number,
                        "chunk_text": chunk,
                    }
                )

        embeddings = self.embedder.embed_chunks(all_chunks)
        self.vectorstore.build_index(embeddings, metadata)

        return {
            "documents_indexed": len(documents),
            "chunks_indexed": len(all_chunks),
            "sources": sorted({item["source"] for item in metadata}),
        }

    def query(self, question: str) -> dict[str, Any]:
        """Retrieve context for a question and generate a grounded answer."""
        if not question.strip():
            raise ValueError("Question cannot be empty")

        context, matches = self.retriever.retrieve(question)
        sources = sorted({match["source"] for match in matches})

        if not context:
            return {
                "answer": "I don't know based on the provided documents.",
                "sources": [],
                "matches": [],
                "context": "",
            }

        if self.groq_client is None:
            raise ValueError("GROQ_API_KEY is required to generate answers")

        prompt = build_user_prompt(context, question)
        answer = self.groq_client.generate(prompt)

        return {
            "answer": answer,
            "sources": sources,
            "matches": matches,
            "context": context,
        }

