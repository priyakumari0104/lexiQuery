"""Answer extraction module for finding the best sentence in retrieved passages.

Scores candidate sentences based on question term IDF coverage, synonym alignment,
bigrams, answer-type pattern bonuses, heading context, and length penalties.
Computes confidence and extracts target highlights for WHO, WHEN, and HOW_MUCH questions.
"""

from __future__ import annotations
import re
import math
import os
from typing import Any

from app.nlp.index import DocumentIndex, extract_bigrams
from app.nlp.preprocess import (
    STOPWORDS,
    expand_query_terms,
    get_synonyms,
    preprocess_text,
    stem,
    tokenize,
)
from app.nlp.question import (
    check_answer_type_pattern,
    classify_question,
    extract_highlight,
)

CONFIDENCE_THRESHOLD = 0.32

_NO_ANSWER = "I couldn't find this in the document."
_TERMINALS = (".", "!", "?", '."', "!'", "?'")
_DANGLING_WORDS = (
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
    "named",
    "called",
)
_MONEY_RE = re.compile(
    r"(?:(?:INR|Rs\.?|USD|EUR|GBP)\s?|[â‚¹$â‚¬Â£])\d[\d,]*(?:\.\d+)?(?:\s?(?:lakh|crore|million|billion)\b)?"
    r"|\d[\d,]*(?:\.\d+)?\s?(?:INR|rupees|dollars|USD|EUR)\b",
    re.IGNORECASE,
)
_MONEY_WORDS = {
    "budget",
    "cost",
    "price",
    "fee",
    "fees",
    "rent",
    "deposit",
    "amount",
    "salary",
    "total",
    "pay",
    "paid",
    "spent",
    "spend",
    "charge",
    "charges",
    "expense",
    "expenses",
}


def _fallback_value(question: str, sentence: str) -> str:
    """Pull a money amount out of the answer sentence when no highlight was found."""
    q_lower = question.lower()
    q_words = {w for w in re.findall(r"[a-z]+", q_lower) if w not in STOPWORDS}

    if q_words & _MONEY_WORDS or "how much" in q_lower:
        matches = list(_MONEY_RE.finditer(sentence))
        if matches:
            # If a sentence has several amounts, pick the one nearest the question words
            best_match, best_hits = matches[0], -1
            for m in matches:
                context = sentence[max(0, m.start() - 40) : m.start()].lower()
                hits = sum(1 for w in q_words if w in context)
                if hits > best_hits:
                    best_match, best_hits = m, hits
                    return best_match.group(0).strip()
                return ""


def score_sentence(
    sentence: str,
    heading: str,
    chunk_score: float,
    question_terms: list[str],
    question_bigrams: list[str],
    question_type: str,
    doc_index: DocumentIndex,
) -> tuple[float, float]:
    """Score an individual sentence against the question requirements.

    Returns:
        (total_score, normalized_term_coverage)
    """
    raw_s_tokens = tokenize(sentence)
    word_count = len(raw_s_tokens)
    if word_count == 0:
        return 0.0, 0.0

    s_stemmed = [stem(t) for t in raw_s_tokens if t.lower() not in STOPWORDS]
    s_set = set(s_stemmed)
    s_bigrams = set(extract_bigrams(s_stemmed))

    # 1. Question term coverage (stemmed, IDF weighted)
    q_term_set = set(question_terms)
    total_q_idf = sum(doc_index.bm25_idfs.get(t, 1.0) for t in q_term_set) or 1.0
    matched_idf = sum(doc_index.bm25_idfs.get(t, 1.0) for t in q_term_set if t in s_set)
    norm_coverage = matched_idf / total_q_idf

    coverage_component = 3.0 * norm_coverage

    # 2. Synonym matches (lower weight)
    synonym_matches = 0
    for qt in q_term_set:
        if qt not in s_set:
            syns = [stem(s) for s in get_synonyms(qt)]
            if any(syn in s_set for syn in syns):
                synonym_matches += 1
    synonym_component = 0.6 * synonym_matches

    # 3. Bigram / phrase match bonus
    matched_bigrams = sum(1 for bg in question_bigrams if bg in s_bigrams)
    bigram_component = 0.8 * matched_bigrams

    # 4. Answer-type pattern bonus from question analysis
    pattern_component = check_answer_type_pattern(sentence, question_type) or 0.0

    # 5. Heading match bonus (terms appearing in section heading)
    heading_tokens = {stem(t) for t in tokenize(heading) if t.lower() not in STOPWORDS}
    heading_matches = len(q_term_set.intersection(heading_tokens))
    heading_component = 0.6 * heading_matches

    # 6. Chunk retrieval score bonus
    chunk_component = 0.3 * min(chunk_score, 2.0)

    # 7. Sentence length penalty
    length_penalty = 0.0
    if word_count < 4:
        length_penalty = 0.5
    elif word_count > 60:
        length_penalty = 0.3

    total_score = (
        coverage_component
        + synonym_component
        + bigram_component
        + pattern_component
        + heading_component
        + chunk_component
        - length_penalty
    )

    return max(0.0, total_score), norm_coverage


def extract_answer(
    document_id: str,
    document_name: str,
    doc_index: DocumentIndex,
    retrieved_chunks: list[dict[str, Any]],
    question: str,
) -> dict[str, Any]:
    """Extract the best answer passage and highlight from retrieved chunks."""
    fallback_response: dict[str, Any] = {
        "answer": _NO_ANSWER,
        "highlight": "",
        "confidence": 0.0,
        "question_type": "OTHER",
        "sources": [],
    }

    if not retrieved_chunks:
        q_type = classify_question(question) if question else "OTHER"
        fallback_response["question_type"] = q_type
        return fallback_response

    question_type = classify_question(question)
    fallback_response["question_type"] = question_type

    q_stemmed = preprocess_text(question, remove_stopwords=True, do_stem=True)
    if not q_stemmed:
        q_stemmed = [t.lower() for t in tokenize(question)]

    q_bigrams = extract_bigrams(q_stemmed)

    candidate_sentences: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()

    for chunk in retrieved_chunks:
        c_score = chunk.get("score", 0.0)
        c_heading = chunk.get("heading", "")
        c_page = chunk.get("page", 1)
        cid = chunk.get("chunk_id", "")
        c_text = chunk.get("text", "")
        chunk_sentences = chunk.get("sentence_list", [])

        for s_idx, s in enumerate(chunk_sentences):
            s_clean = s.strip()
            if not s_clean or s_clean in seen_sentences:
                continue
            seen_sentences.add(s_clean)

            score, coverage = score_sentence(
                sentence=s_clean,
                heading=c_heading,
                chunk_score=c_score,
                question_terms=q_stemmed,
                question_bigrams=q_bigrams,
                question_type=question_type,
                doc_index=doc_index,
            )

            candidate_sentences.append(
                {
                    "sentence": s_clean,
                    "score": score,
                    "coverage": coverage,
                    "heading": c_heading,
                    "chunk_id": cid,
                    "page": c_page,
                    "chunk_score": c_score,
                    "chunk_text": c_text,
                    "sentence_idx": s_idx,
                    "chunk_sentences": chunk_sentences,
                }
            )

    candidate_sentences.sort(key=lambda x: x["score"], reverse=True)

    if os.getenv("DEBUG") == "1":
        print(f"[DEBUG] Question: {question} (Type: {question_type})")
        print("[DEBUG] Top Candidate Sentences:")
        for cs in candidate_sentences[:4]:
            print(
                f"  Score: {cs['score']:.3f} | Cov: {cs['coverage']:.2f} | {cs['sentence']}"
            )

    # No candidate sentences at all
    if not candidate_sentences:
        return fallback_response

    best = candidate_sentences[0]

    # Confidence calculation normalized in [0, 1]
    raw_confidence = best["score"] / 4.8
    # If term coverage is zero and no heading matches, confidence stays near zero
    if best["coverage"] == 0.0 and best["score"] < 1.5:
        raw_confidence = min(raw_confidence, 0.15)

    confidence = round(min(1.0, max(0.0, raw_confidence)), 2)

    # Strict confidence threshold check
    if confidence < CONFIDENCE_THRESHOLD or (
        best["coverage"] < 0.20 and best["score"] < 1.6
    ):
        fallback_response["confidence"] = confidence
        return fallback_response

    chosen_sentences = [best["sentence"]]
    primary_chunk_id = best["chunk_id"]
    primary_page = best["page"]
    primary_passage = best["chunk_text"]
    primary_score = best["chunk_score"]

    # Check if the winning sentence is a dangling/incomplete clause
    best_words = best["sentence"].split()
    last_word = best_words[-1].lower().rstrip(".,:;!?") if best_words else ""
    is_dangling = (
        not best["sentence"].endswith(_TERMINALS) or last_word in _DANGLING_WORDS
    )

    c_s_list = best.get("chunk_sentences", [])
    c_s_idx = best.get("sentence_idx", -1)

    if is_dangling and c_s_idx >= 0 and c_s_idx + 1 < len(c_s_list):
        # Append the next sentence from the chunk to complete the thought
        chosen_sentences.append(c_s_list[c_s_idx + 1])
    else:
        # Add a second sentence only if it adds >= 3 new meaningful terms and scores well
        best_tokens = set(tokenize(best["sentence"].lower())) - STOPWORDS
        for cand in candidate_sentences[1:3]:
            if cand["score"] >= 0.75 * best["score"] and cand["score"] >= 2.0:
                cand_tokens = set(tokenize(cand["sentence"].lower())) - STOPWORDS
                new_tokens = cand_tokens - best_tokens
                if len(new_tokens) >= 3:
                    chosen_sentences.append(cand["sentence"])
                    break

    answer_text = " ".join(chosen_sentences)
    highlight_val = extract_highlight(best["sentence"], question_type) or " "
    if not highlight_val and len(chosen_sentences) > 1:
        highlight_val = extract_highlight(answer_text, question_type) or " "

    sources = [
        {
            "document": document_name,
            "document_id": document_id,
            "chunk_id": primary_chunk_id,
            "page": primary_page,
            "text": primary_passage,
            "score": round(primary_score, 4),
        }
    ]

    return {
        "answer": answer_text,
        "highlight": highlight_val,
        "confidence": confidence,
        "question_type": question_type,
        "sources": sources,
    }
