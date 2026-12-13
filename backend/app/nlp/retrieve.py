"""Retrieval module combining BM25, TF-IDF cosine similarity, and bigram phrase matching.

Performs query expansion with lower weight on synonyms and computes hybrid chunk scores.
"""

from __future__ import annotations

import os
from typing import Any

from app.nlp.index import DocumentIndex, extract_bigrams
from app.nlp.preprocess import expand_query_terms, preprocess_text, tokenize


def retrieve_chunks(
    document_index: DocumentIndex,
    question: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve top chunks for a question using a hybrid BM25 + TF-IDF + Bigram ranker."""
    if not document_index.chunks:
        return []

    # 1. Process question tokens using identical pipeline (tokenize, stopwords, stem)
    query_stemmed = preprocess_text(question, remove_stopwords=True, do_stem=True)
    if not query_stemmed:
        # Fallback if question was made only of stopwords (e.g., "what is that")
        query_stemmed = [t.lower() for t in tokenize(question)]

    # 2. Expand question with synonyms (weight = 0.5 for synonyms)
    weighted_terms = expand_query_terms(query_stemmed)

    # 3. Extract question bigrams for phrase matching
    question_bigrams = extract_bigrams(query_stemmed)

    # 4. Compute retrieval scores
    bm25_scores = document_index.score_bm25(weighted_terms)
    tfidf_scores = document_index.score_tfidf_cosine(weighted_terms)
    bigram_scores = document_index.score_bigrams(question_bigrams)

    # Normalize BM25 to [0, 1] relative to the maximum scored chunk
    max_bm25 = max(bm25_scores.values()) if bm25_scores else 0.0

    combined_scores: list[tuple[dict[str, Any], float]] = []

    for chunk in document_index.chunks:
        cid = chunk["chunk_id"]
        bm25_raw = bm25_scores.get(cid, 0.0)
        norm_bm25 = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
        tfidf_val = tfidf_scores.get(cid, 0.0)
        bigram_val = bigram_scores.get(cid, 0.0)

        # Hybrid formula: 0.6 * normalized BM25 + 0.4 * TF-IDF cosine + bigram bonus
        hybrid_score = 0.6 * norm_bm25 + 0.4 * tfidf_val + 0.2 * bigram_val

        combined_scores.append((chunk, hybrid_score))

    # Rank by hybrid score
    combined_scores.sort(key=lambda item: item[1], reverse=True)

    top_results: list[dict[str, Any]] = []
    for chunk, score in combined_scores[:top_k]:
        cid = chunk["chunk_id"]
        top_results.append({
            "chunk_id": cid,
            "document_id": document_index.document_id,
            "page": chunk.get("page", 1),
            "text": chunk["text"],
            "sentence_list": chunk["sentence_list"],
            "heading": chunk.get("heading", ""),
            "score": round(score, 4),
            "bm25_score": round(bm25_scores.get(cid, 0.0), 4),
            "tfidf_score": round(tfidf_scores.get(cid, 0.0), 4),
        })

    if os.getenv("DEBUG") == "1":
        print(f"[DEBUG] Question: {question}")
        print(f"[DEBUG] Query terms: {weighted_terms}")
        for r in top_results:
            print(f"[DEBUG] Chunk {r['chunk_id']} | Score: {r['score']} | Heading: {r['heading']}")

    return top_results
