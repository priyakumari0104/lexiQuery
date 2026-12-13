"""Sentence splitting, heading detection and chunk creation."""

from __future__ import annotations

import re
from typing import Any

_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')
_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+\S")
_TERMINALS = (".", "!", "?", '."', "!'", "?'")
_DANGLING = {
    "is",
    "was",
    "are",
    "were",
    "the",
    "a",
    "an",
    "of",
    "to",
    "and",
    "by",
    "for",
    "with",
    "as",
    "that",
    "in",
    "from",
    "named",
    "called",
}


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def is_heading(line: str) -> bool:
    """Heuristic: short line without terminal punctuation that looks like a title."""
    if not line or len(line) > 80 or line[-1] in ".!?:;,":
        return False
    if len(line.split()) > 10:
        return False
    return line.isupper() or bool(_NUMBERED_HEADING.match(line)) or line.istitle()


def flush_paragraph(para_lines: list[str]) -> list[str]:
    """Join wrapped lines, split into sentences, and heal broken fragments."""
    para_text = " ".join(para_lines).strip()
    if not para_text:
        return []

    healed: list[str] = []
    for s in split_sentences(para_text):
        if healed and (
            not healed[-1].endswith(_TERMINALS)
            or healed[-1].split()[-1].lower() in _DANGLING
        ):
            healed[-1] = f"{healed[-1]} {s}"
        else:
            healed.append(s)
    return healed


def process_document_sentences(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split pages into sentences annotated with heading and page number."""
    annotated: list[dict[str, Any]] = []
    heading = "General"

    for page_info in pages:
        page_num = page_info.get("page", 1)
        raw_text = page_info.get("text", "") or ""
        para_lines: list[str] = []

        for raw_line in raw_text.split("\n"):
            line = raw_line.strip()

            if not line:
                for s in flush_paragraph(para_lines):
                    annotated.append({"text": s, "heading": heading, "page": page_num})
                para_lines = []
            elif is_heading(line):
                for s in flush_paragraph(para_lines):
                    annotated.append({"text": s, "heading": heading, "page": page_num})
                para_lines = []
                heading = line
            else:
                para_lines.append(line)

        # flush the last paragraph of the page
        for s in flush_paragraph(para_lines):
            annotated.append({"text": s, "heading": heading, "page": page_num})

    return annotated


def create_chunks(
    document_id: str,
    sentences: list[dict[str, Any]],
    chunk_size: int = 4,
    overlap: int = 1,
) -> list[dict[str, Any]]:
    """Group sentences into overlapping chunks."""
    chunks: list[dict[str, Any]] = []
    if not sentences:
        return chunks

    step = max(1, chunk_size - overlap)
    for start in range(0, len(sentences), step):
        group = sentences[start : start + chunk_size]
        if not group:
            break

        sentence_list = [g["text"] for g in group]
        chunks.append(
            {
                "chunk_id": f"{document_id}-c{len(chunks)}",
                "document_id": document_id,
                "page": group[0]["page"],
                "heading": group[0]["heading"],
                "text": " ".join(sentence_list),
                "sentence_list": sentence_list,
            }
        )
        if start + chunk_size >= len(sentences):
            break

    return chunks
