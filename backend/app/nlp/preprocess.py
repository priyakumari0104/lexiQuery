"""Text preprocessing module for tokenization, rule-based stemming, and query expansion.

Implements a custom tokenizer, an English stopword list, a custom rule-based suffix stemmer,
and synonym lookup for query expansion.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

# English stopwords set without external libraries
STOPWORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "arent", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "cant", "cannot", "could", "couldnt", "did", "didnt", "do", "does", "doesnt",
    "doing", "dont", "down", "during", "each", "few", "for", "from", "further", "had", "hadnt",
    "has", "hasnt", "have", "havent", "having", "he", "hed", "hell", "hes", "her", "here",
    "heres", "hers", "herself", "him", "himself", "his", "how", "hows", "i", "id", "ill",
    "im", "ive", "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets", "me", "more",
    "most", "mustnt", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shant",
    "she", "shed", "shell", "shes", "should", "shouldnt", "so", "some", "such", "than", "that",
    "thats", "the", "their", "theirs", "them", "themselves", "then", "there", "theres", "these",
    "they", "theyd", "theyll", "theyre", "theyve", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve",
    "werent", "what", "whats", "when", "whens", "where", "wheres", "which", "while", "who",
    "whos", "whom", "why", "whys", "with", "wont", "would", "wouldnt", "you", "youd", "youll",
    "youre", "youve", "your", "yours", "yourself", "yourselves"
}

# Regex to match words, numbers with commas (e.g. 25,000), decimals (3.5), or currency amounts
TOKEN_PATTERN = re.compile(
    r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|"  # Comma formatted numbers like 25,000 or 1,000,000.50
    r"\b\d+\.\d+\b|"                      # Decimals like 3.5 or 0.05
    r"\b\d+\b|"                           # Pure integers like 12 or 500
    r"[A-Za-z]+(?:'[A-Za-z]+)?"            # Alphabetic words with optional contraction
)

# Load synonym map
DEFAULT_SYNONYMS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "synonyms.json"
_SYNONYMS: dict[str, list[str]] = {}


def load_synonyms(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load synonym map from JSON file."""
    global _SYNONYMS
    target_path = Path(path) if path else DEFAULT_SYNONYMS_PATH
    if target_path.exists():
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                _SYNONYMS = json.load(f)
        except Exception:
            _SYNONYMS = {}
    return _SYNONYMS


def get_synonyms(term: str) -> list[str]:
    """Retrieve synonyms for a term from the loaded synonym dictionary."""
    global _SYNONYMS
    if not _SYNONYMS:
        load_synonyms()
    return _SYNONYMS.get(term.lower(), [])


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Tokenize text while keeping numbers, currency figures, and decimals as single tokens."""
    if not text:
        return []
    
    tokens = TOKEN_PATTERN.findall(text)
    if lowercase:
        tokens = [t.lower() for t in tokens]
    return tokens


def stem(word: str) -> str:
    """Rule-based stemmer for suffix stripping (-ies, -ing, -ed, -es, -s, -ly, -ment, -ation).

    Guarantees that 'rent', 'rents', 'rented', and 'renting' map to the identical stem 'rent'.
    """
    w = word.lower().strip()
    if len(w) <= 3:
        return w

    # Do not stem numbers or figures
    if re.match(r"^[\d,.]+$", w):
        return w

    # -ation -> strip ation (len >= 7, e.g. termination -> termin)
    if w.endswith("ation") and len(w) >= 7:
        return w[:-5]

    # -ment -> strip ment (len >= 6, e.g. agreement -> agree, payment -> pay)
    if w.endswith("ment") and len(w) >= 6:
        return w[:-4]

    # -ies -> y (len >= 5, e.g. parties -> party)
    if w.endswith("ies") and len(w) >= 5:
        return w[:-3] + "y"

    # -ing -> strip ing (len >= 5, e.g. renting -> rent)
    if w.endswith("ing") and len(w) >= 5:
        root = w[:-3]
        # Handle doubling: e.g. running -> run
        if len(root) >= 3 and root[-1] == root[-2] and root[-1] not in "ls":
            return root[:-1]
        return root

    # -ed -> strip ed (len >= 5, e.g. rented -> rent, executed -> execut)
    if w.endswith("ed") and len(w) >= 5:
        root = w[:-2]
        if len(root) >= 3 and root[-1] == root[-2] and root[-1] not in "ls":
            return root[:-1]
        return root

    # -ly -> strip ly (len >= 5, e.g. monthly -> month, weekly -> week)
    if w.endswith("ly") and len(w) >= 5:
        return w[:-2]

    # -es -> strip es (len >= 5, e.g. charges -> charg, boxes -> box)
    if w.endswith("es") and len(w) >= 5:
        # Check if root ends in s, x, z, ch, sh
        if w.endswith(("sses", "shes", "ches", "xes", "zes")):
            return w[:-2]
        return w[:-1]  # e.g. charges -> charge or strip e? charges -> charge

    # -s -> strip s (len >= 4, e.g. rents -> rent, days -> day, unless ss, us, is)
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) >= 4:
        return w[:-1]

    return w


def preprocess_text(
    text: str, remove_stopwords: bool = True, do_stem: bool = True
) -> list[str]:
    """Tokenize, remove stopwords, and apply rule-based stemming."""
    raw_tokens = tokenize(text)
    processed = []
    for token in raw_tokens:
        if remove_stopwords and token in STOPWORDS:
            continue
        stemmed = stem(token) if do_stem else token
        if stemmed:
            processed.append(stemmed)
    return processed


def expand_query_terms(tokens: list[str]) -> list[tuple[str, float]]:
    """Expand query tokens with synonyms, assigning synonyms a lower weight (e.g., 0.5).

    Returns:
        List of tuples: (term, weight)
    """
    weighted_terms: list[tuple[str, float]] = []
    seen: set[str] = set()

    for t in tokens:
        if t not in seen:
            weighted_terms.append((t, 1.0))
            seen.add(t)

        for syn in get_synonyms(t):
            syn_stemmed = stem(syn.lower())
            if syn_stemmed not in seen and syn_stemmed not in STOPWORDS:
                weighted_terms.append((syn_stemmed, 0.5))
                seen.add(syn_stemmed)

    return weighted_terms
