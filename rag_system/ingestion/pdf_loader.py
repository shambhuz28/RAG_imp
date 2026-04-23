"""Utilities for reading PDF files from disk."""

from __future__ import annotations

from pathlib import Path

import pdfplumber


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from a single PDF file."""
    pages: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())

    return "\n\n".join(pages).strip()


def scan_pdf_folder(folder_path: str) -> list[tuple[str, str]]:
    """Return (filename, raw_text) tuples for every PDF under folder_path."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"PDF folder not found: {folder.resolve()}")

    pdf_files = sorted(path for path in folder.rglob("*.pdf") if path.is_file())
    documents: list[tuple[str, str]] = []

    for pdf_file in pdf_files:
        text = extract_pdf_text(pdf_file)
        if text:
            documents.append((pdf_file.name, text))

    return documents

