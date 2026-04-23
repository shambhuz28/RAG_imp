"""Text chunking utilities."""

from __future__ import annotations

import re


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    normalized = _normalize_text(text)
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(normalized)

    while start < text_length:
        target_end = min(start + chunk_size, text_length)
        end = target_end

        if target_end < text_length:
            window_start = max(start, target_end - 120)
            breakpoint_candidates = [
                normalized.rfind("\n\n", window_start, target_end),
                normalized.rfind("\n", window_start, target_end),
                normalized.rfind(". ", window_start, target_end),
                normalized.rfind(" ", window_start, target_end),
            ]
            best_break = max(breakpoint_candidates)
            if best_break > start:
                end = best_break + (2 if normalized[best_break : best_break + 2] == ". " else 1)

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks

