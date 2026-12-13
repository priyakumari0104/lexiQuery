"""Extractive text summarization using TextRank with custom power iteration and TF-IDF cosine graph.

Finds the 5 most central sentences in the document without external libraries.
"""

from __future__ import annotations

import collections
import math
from typing import Any

from app.nlp.chunking import split_sentences
from app.nlp.preprocess import STOPWORDS, preprocess_text, stem, tokenize


def compute_sentence_tfidf_vectors(
    sentences: list[str],
) -> list[dict[str, float]]:
    """Compute normalized TF-IDF vectors for each sentence."""
    n = len(sentences)
    if n == 0:
        return []

    tokenized_sentences = []
    doc_freq: dict[str, int] = collections.defaultdict(int)

    for s in sentences:
        tokens = [stem(t) for t in tokenize(s) if t.lower() not in STOPWORDS]
        tokenized_sentences.append(tokens)
        unique_tokens = set(tokens)
        for t in unique_tokens:
            doc_freq[t] += 1

    vectors: list[dict[str, float]] = []
    for tokens in tokenized_sentences:
        counts = collections.Counter(tokens)
        vec: dict[str, float] = {}
        sum_sq = 0.0

        for term, tf in counts.items():
            sublinear_tf = 1.0 + math.log(tf) if tf > 0 else 0.0
            idf = math.log((n + 1.0) / (doc_freq.get(term, 0) + 1.0)) + 1.0
            w = sublinear_tf * idf
            vec[term] = w
            sum_sq += w * w

        norm = math.sqrt(sum_sq)
        if norm > 0.0:
            for term in vec:
                vec[term] /= norm

        vectors.append(vec)

    return vectors


def cosine_similarity(v1: dict[str, float], v2: dict[str, float]) -> float:
    """Compute cosine similarity between two normalized sparse vectors."""
    if not v1 or not v2:
        return 0.0
    dot = 0.0
    # Iterate over smaller dict
    small, big = (v1, v2) if len(v1) < len(v2) else (v2, v1)
    for term, val in small.items():
        if term in big:
            dot += val * big[term]
    return dot


def summarize_text(raw_text: str, top_k: int = 5, max_iterations: int = 30) -> list[str]:
    """Generate extractive summary using TextRank graph and power iteration."""
    sentences = split_sentences(raw_text)
    # Filter out extremely short headings or fragments
    valid_sentences = [s for s in sentences if len(tokenize(s)) >= 5]
    n = len(valid_sentences)
    if n <= top_k:
        return valid_sentences

    vectors = compute_sentence_tfidf_vectors(valid_sentences)

    # Build similarity matrix
    sim_matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
    row_sums: list[float] = [0.0] * n

    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(vectors[i], vectors[j])
            if sim > 0.05:  # Similarity threshold
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim
                row_sums[i] += sim
                row_sums[j] += sim

    # Power iteration with damping factor d = 0.85
    d = 0.85
    scores = [1.0 / n] * n

    for _ in range(max_iterations):
        next_scores = [(1.0 - d) / n] * n
        max_diff = 0.0

        for i in range(n):
            incoming = 0.0
            for j in range(n):
                if i != j and row_sums[j] > 0.0:
                    incoming += (sim_matrix[j][i] / row_sums[j]) * scores[j]
            next_val = ((1.0 - d) / n) + d * incoming
            diff = abs(next_val - scores[i])
            if diff > max_diff:
                max_diff = diff
            next_scores[i] = next_val

        scores = next_scores
        if max_diff < 1e-4:
            break

    # Pick top_k indices by score
    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)
    top_indices = sorted([idx for idx, _ in indexed_scores[:top_k]])

    return [valid_sentences[i] for i in top_indices]
