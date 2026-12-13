"""Question analysis module for rule-based question classification and expected answer patterns.

Classifies questions into WHO, WHEN, WHERE, HOW_MUCH, HOW_MANY, WHY, HOW, DEFINITION,
YES_NO, or OTHER, and extracts answer highlights (dates, monetary amounts, names).
"""

from __future__ import annotations

import re
from typing import Any

# Pattern definitions for entity and answer extraction
CURRENCY_PATTERN = re.compile(
    r"(?:INR|Rs\.?|â‚¹|\$|â‚¬|Â£)\s*[\d,]+(?:\.\d+)?|"
    r"[\d,]+(?:\.\d+)?\s*(?:rupees|inr|dollars|cents|usd|eur|pounds)|"
    r"\b[\d,]+\s*(?:per\s+(?:month|week|year|day))",
    re.IGNORECASE,
)

DATE_TIME_PATTERN = re.compile(
    r"(?:on or before\s+)?(?:the\s+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,2}(?:st|nd|rd|th)?)\s+day\s+of\s+(?:each|the)?\s*(?:calendar\s+)?month|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{4}\b|"
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"(?:at least\s+|within\s+|prior to\s+)?\d+\s+(?:days|calendar days|business days|weeks|months|years)|"
    r"\b(?:duration of\s+)?\d+\s+months\b",
    re.IGNORECASE,
)

NAME_PATTERN = re.compile(
    r"(?:(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)|"
    r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"
)

WHY_INDICATORS = [
    "because",
    "due to",
    "in order to",
    "for the purpose of",
    "as a result of",
    "on account of",
    "owing to",
    "since",
]


def classify_question(question: str) -> str:
    """Classify a question string into one of the rule-based question categories."""
    q = question.strip().lower()

    # 1. HOW_MUCH: questions about money, cost, rent, price, deposit, fees
    if re.search(r"\bhow much\b", q):
        return "HOW_MUCH"
    if re.search(
        r"\b(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:monthly\s+)?(?:rent|deposit|security deposit|fee|cost|price|charge|rate|amount|fine|compensation))\b",
        q,
    ):
        return "HOW_MUCH"

    # 2. WHEN / DURATION / DEADLINES (check before generic 'what is' to catch 'what is the notice period' / 'what is the duration')
    if re.search(
        r"\b(?:when|what date|which date|what day|which day|due date|deadline|notice period|grace period|term of lease|duration of lease)\b",
        q,
    ):
        return "WHEN"
    if re.search(r"\b(?:when is (?:the\s+)?(?:rent|payment|notice|term))\b", q):
        return "WHEN"

    # 3. HOW_MANY: count, quantities, duration
    if re.search(r"\b(?:how many|how often|how long|number of)\b", q):
        return "HOW_MANY"

    # 4. WHO: people, parties, roles
    if re.search(r"\b(?:who|whom|whose)\b", q):
        return "WHO"
    if re.search(
        r"\b(?:name of (?:the\s+)?(?:landlord|tenant|owner|lessor|lessee|party|witness))\b",
        q,
    ):
        return "WHO"

    # 5. WHERE: locations, addresses, jurisdictions
    if re.search(
        r"\b(?:where|which location|what address|which court|which city)\b", q
    ):
        return "WHERE"

    # 6. WHY: reasons, causes
    if re.search(r"\b(?:why|reason for|what causes?)\b", q):
        return "WHY"

    # 7. DEFINITION: what is X, define X, meaning of X
    if re.search(
        r"^(?:what (?:is|are|does)|define|what's|meaning of|definition of)\b", q
    ):
        return "DEFINITION"

    # 8. HOW: process, manner
    if re.search(r"\bhow\b", q):
        return "HOW"

    # 9. YES_NO: questions starting with auxiliary verbs
    if re.match(
        r"^(?:is|are|can|could|may|might|shall|should|will|would|does|do|did|has|have|was|were)\b",
        q,
    ):
        return "YES_NO"

    return "OTHER"


def extract_highlight(sentence: str, question_type: str) -> str:
    """Extract key highlight value (amount, date, or name) matching the question type."""
    if not sentence:
        return ""

    if question_type == "HOW_MUCH":
        match = CURRENCY_PATTERN.search(sentence)
        if match:
            return match.group(0).strip()
        # Fallback to pure numbers with commas
        num_match = re.search(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", sentence)
        if num_match:
            return num_match.group(0).strip()

        elif question_type in ("WHEN", "HOW_MANY"):
            match = DATE_TIME_PATTERN.search(sentence)
            if match:
                return match.group(0).strip()

            elif question_type == "WHO":
                honorific = re.search(
                    r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*",
                    sentence,
                )
                if honorific:
                    return honorific.group(0).strip()
                # Look for explicit name attribution following role/verb, e.g. "leader is Anaya Singh"
                rel_match = re.search(
                    r"(?:leader|manager|director|coordinator|officer|landlord|tenant|owner|head|author|by|is|named)\s+(?:is\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
                    sentence,
                )
                if rel_match:
                    return rel_match.group(1).strip()
                for m in re.finditer(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", sentence):
                    cand = m.group(0).strip()
                    if cand.lower() not in (
                        "this residential",
                        "rental agreement",
                        "monthly rent",
                        "security deposit",
                        "notice period",
                        "dispute resolution",
                        "project details",
                        "project leader",
                        "the project",
                        "its goal",
                    ):
                        return cand

                    return ""


def check_answer_type_pattern(sentence: str, question_type: str) -> float:
    """Calculate an alignment score bonus if the sentence satisfies the expected answer type."""
    if question_type == "HOW_MUCH":
        if CURRENCY_PATTERN.search(sentence) or re.search(
            r"\b\d{1,3}(?:,\d{3})+\b", sentence
        ):
            return 1.2

        elif question_type == "WHEN":
            if DATE_TIME_PATTERN.search(sentence) or re.search(
                r"\b(?:day|date|month|year|before|after|within|notice of)\b",
                sentence,
                re.I,
            ):
                return 1.2

            elif question_type == "WHO":
                if (
                    NAME_PATTERN.search(sentence)
                    or re.search(
                        r"\b(?:Mr\.|Ms\.|Mrs\.|Landlord|Tenant|Doe|Smith|leader is|managed by|director|coordinator)\b",
                        sentence,
                        re.I,
                    )
                    or re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", sentence)
                ):
                    return 1.2

                elif question_type == "WHY":
                    if any(ind in sentence.lower() for ind in WHY_INDICATORS):
                        return 1.0

                    elif question_type == "HOW_MANY":
                        if re.search(
                            r"\b\d+\s+(?:days|months|years|weeks|hours)\b",
                            sentence,
                            re.I,
                        ):
                            return 1.0

                        elif question_type == "DEFINITION":
                            if re.search(
                                r"\b(?:means|defined as|refers to|is understood as|shall mean)\b",
                                sentence,
                                re.I,
                            ):
                                return 0.8

                            return 0.0
