"""Central configuration for the RAG system."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PDF_FOLDER_PATH: str = os.getenv("PDF_FOLDER_PATH", "./documents")
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "./vectorstore_data"))
INDEX_FILE = VECTORSTORE_DIR / "faiss.index"
METADATA_FILE = VECTORSTORE_DIR / "metadata.json"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer strictly based on the provided context. "
    "If the answer is not found in the context, say "
    "'I don't know based on the provided documents.' "
    "Always include the source document names you used in the response."
)
