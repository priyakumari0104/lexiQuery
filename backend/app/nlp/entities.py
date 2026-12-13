"""Regex-based Named Entity Extraction for dates, money amounts, emails, phone numbers, and percentages.
"""

from __future__ import annotations

import re
from typing import Any

DATE_REGEX = re.compile(
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{4}\b|"
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b|"
    r"\b\d+\s+(?:days|calendar days|business days|months|years|weeks)\b",
    re.IGNORECASE,
)

MONEY_REGEX = re.compile(
    r"(?:INR|Rs\.?|â‚¹|\$|â‚¬|Â£)\s*[\d,]+(?:\.\d+)?|"
    r"\b[\d,]+(?:\.\d+)?\s*(?:rupees|inr|dollars|cents|usd|eur|pounds)\b",
    re.IGNORECASE,
)

EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Phone regex supporting optional international prefix (+ or 00) and standard area codes / digits
PHONE_REGEX = re.compile(
    r"(?:(?:\+|00)\d{1,3}[-.\s]*)?(?:\(?\d{2,5}\)?[-.\s]*)?\d{3,5}[-.\s]?\d{3,5}\b"
)

PERCENTAGE_REGEX = re.compile(
    r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*percent\b",
    re.IGNORECASE,
)


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract structured entities (dates, money, emails, phones, percentages) from text."""
    if not text:
        return {
            "dates": [],
            "money": [],
            "emails": [],
            "phones": [],
            "percentages": [],
        }

    def dedupe(items: list[str]) -> list[str]:
        seen = set()
        out = []
        for it in items:
            clean = it.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                out.append(clean)
        return out

    dates = dedupe(DATE_REGEX.findall(text))
    money = dedupe(MONEY_REGEX.findall(text))
    emails = dedupe(EMAIL_REGEX.findall(text))

    raw_phones = PHONE_REGEX.findall(text)
    valid_phones = []
    for p in raw_phones:
        digits_only = re.sub(r"\D", "", p)
        # Phone numbers should have at least 7 digits and not just be a year or plain short number
        if len(digits_only) >= 7 and not p.strip().startswith("%"):
            # Avoid matching standard currency numbers that got extracted
            if not any(digits_only in re.sub(r"\D", "", m) for m in money):
                valid_phones.append(p.strip())
    phones = dedupe(valid_phones)

    percentages = dedupe(PERCENTAGE_REGEX.findall(text))

    return {
        "dates": dates,
        "money": money,
        "emails": emails,
        "phones": phones,
        "percentages": percentages,
    }
