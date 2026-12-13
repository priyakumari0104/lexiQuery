"""Text extraction module for PDFs, TXT, MD, and CSV files with classical text cleaning.

Extracts text page-by-page, strips recurring headers/footers, fixes hyphenated line wraps,
and normalizes unicode dashes and quotes.
"""

from __future__ import annotations

import io
import re
from typing import Any

import pypdf
import traceback


def normalize_characters(text: str) -> str:
    """Normalize quotes, dashes, and special spaces to standard ASCII/common forms."""
    # Normalize curly single and double quotes
    text = text.replace("â€œ", '"').replace("â€", '"')
    text = text.replace("â€˜", "'").replace("â€™", "'")
    text = text.replace("`", "'").replace("Â´", "'")

    # Normalize dashes: em dash, en dash, minus sign to standard hyphen
    text = text.replace("â€”", "-").replace("â€“", "-").replace("âˆ’", "-")

    # Normalize non-breaking and unusual spaces
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    return text


def clean_text(raw_text: str) -> str:
    """Clean and normalize raw text: fix hyphenated line breaks and normalize whitespace."""
    if not raw_text:
        return ""

    text = normalize_characters(raw_text)

    # Join words broken by hyphens at line ends: e.g. "agree-\nment" -> "agreement"
    text = re.sub(r"([A-Za-z0-9]+)-\s*\n\s*([A-Za-z0-9]+)", r"\1\2", text)

    # Clean multiple spaces and tabs per line
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(cleaned)

    # Reassemble with controlled blank lines (max 2 consecutive newlines)
    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def remove_repeated_headers_footers(
    pages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect and remove identical running headers and footers across pages."""
    if len(pages) < 2:
        return pages

    first_lines: list[str] = []
    last_lines: list[str] = []

    for p in pages:
        lines = [ln.strip() for ln in p["text"].split("\n") if ln.strip()]
        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])

    threshold = max(2, len(pages) // 2)

    common_headers = {
        line
        for line in set(first_lines)
        if first_lines.count(line) >= threshold and len(line) > 3
    }
    common_footers = {
        line
        for line in set(last_lines)
        if last_lines.count(line) >= threshold and len(line) > 3
    }

    cleaned_pages: list[dict[str, Any]] = []
    for p in pages:
        lines = [ln.strip() for ln in p["text"].split("\n") if ln.strip()]
        if lines and lines[0] in common_headers:
            lines = lines[1:]
        if lines and lines[-1] in common_footers:
            lines = lines[:-1]

        cleaned_pages.append(
            {
                "page": p["page"],
                "text": clean_text("\n".join(lines)),
            }
        )

    return cleaned_pages


def extract_from_pdf(content: bytes) -> list[dict[str, Any]]:
    """Extract text from a PDF file page by page using pypdf.

    Raises:
        ValueError: If PDF is scanned / has no extractable text.
    """
    try:
        reader = pypdf.PdfReader(io.BytesIO(content))

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=400, detail=f"Failed to extract document text: {exc}"
        ) from exc
    raw_pages: list[dict[str, Any]] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        page_text = page.extract_text() or ""
        total_chars += len(page_text.strip())
        raw_pages.append(
            {
                "page": page_num,
                "text": clean_text(page_text),
            }
        )

    if total_chars == 0:
        raise ValueError(
            "This PDF has no extractable text (likely a scanned image). "
            "Optical Character Recognition (OCR) is not supported."
        )

    return remove_repeated_headers_footers(raw_pages)


def extract_from_text(content: bytes) -> list[dict[str, Any]]:
    """Decode text bytes using UTF-8 with fallback to latin-1 / windows-1252."""
    decoded_text = ""
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            decoded_text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if not decoded_text and content:
        decoded_text = content.decode("utf-8", errors="replace")

    cleaned = clean_text(decoded_text)
    if not cleaned:
        raise ValueError("File content is empty or contains only whitespace.")

    return [{"page": 1, "text": cleaned}]


def extract_document(
    content: bytes, filename: str = "", is_text_payload: bool = False
) -> list[dict[str, Any]]:
    """Extract and clean text from uploaded document content."""
    lower_name = filename.lower()
    if not is_text_payload and lower_name.endswith(".pdf"):
        return extract_from_pdf(content)
    return extract_from_text(content)
