"""Document indexing module with Inverted Index, TF-IDF (sublinear L2), BM25, and Bigrams.

Implemented entirely using Python standard library (dict, math, collections).
"""

from __future__ import annotations

import collections
import math
from typing import Any

from app.nlp.preprocess import preprocess_text


def extract_bigrams(tokens: list[str]) -> list[str]:
    """Generate adjacent bigram string tokens: 'word1 word2'."""
    if len(tokens) < 2:
        return []
    return [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]


class DocumentIndex:
    """Inverted index, BM25, and TF-IDF index for a single document's chunks."""

    def __init__(self, document_id: str, k1: float = 1.5, b: float = 0.75):
        self.document_id = document_id
        self.k1 = k1
        self.b = b

        self.chunks: list[dict[str, Any]] = []
        self.chunk_by_id: dict[str, dict[str, Any]] = {}

        # Inverted index: term -> {chunk_id: frequency}
        self.inverted_index: dict[str, dict[str, int]] = collections.defaultdict(dict)
        # Document frequency: term -> count of chunks containing term
        self.doc_frequency: dict[str, int] = collections.defaultdict(int)

        # Bigram index: 'term1 term2' -> {chunk_id: frequency}
        self.bigram_index: dict[str, dict[str, int]] = collections.defaultdict(dict)

        # Lengths of chunks (in token count)
        self.chunk_lengths: dict[str, int] = {}
        self.avg_chunk_length: float = 0.0

        # Precomputed TF-IDF normalized vectors: chunk_id -> {term: normalized_weight}
        self.tfidf_vectors: dict[str, dict[str, float]] = {}

        # Precomputed BM25 IDFs
        self.bm25_idfs: dict[str, float] = {}

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def build_from_chunks(self, chunks: list[dict[str, Any]]) -> DocumentIndex:
        """Build all indexes (Inverted, Bigrams, TF-IDF, BM25) from the list of chunks."""
        self.chunks = chunks
        self.chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self.inverted_index.clear()
        self.doc_frequency.clear()
        self.bigram_index.clear()
        self.chunk_lengths.clear()
        self.tfidf_vectors.clear()
        self.bm25_idfs.clear()

        n = len(chunks)
        if n == 0:
            return self

        total_tokens = 0

        # Step 1: Tokenize and populate inverted index & bigrams
        for chunk in chunks:
            cid = chunk["chunk_id"]
            # We index both the chunk text and its section heading for context
            indexing_text = f"{chunk.get('heading', '')} {chunk['text']}"
            tokens = preprocess_text(indexing_text)
            self.chunk_lengths[cid] = len(tokens)
            total_tokens += len(tokens)

            # Count unigram frequencies
            counts = collections.Counter(tokens)
            for term, count in counts.items():
                self.inverted_index[term][cid] = count
                self.doc_frequency[term] += 1

            # Count bigram frequencies
            bigrams = extract_bigrams(tokens)
            bigram_counts = collections.Counter(bigrams)
            for bg, bg_cnt in bigram_counts.items():
                self.bigram_index[bg][cid] = bg_cnt

        self.avg_chunk_length = total_tokens / n if n > 0 else 0.0

        # Step 2: Compute BM25 IDFs
        for term, df in self.doc_frequency.items():
            # BM25 standard Robertson-SpÃ¤rck Jones IDF with floor protection
            val = (n - df + 0.5) / (df + 0.5)
            self.bm25_idfs[term] = math.log(val + 1.0) if val + 1.0 > 0 else 0.0

        # Step 3: Compute TF-IDF vectors with sublinear term frequency (1 + log tf) and L2 normalization
        for chunk in chunks:
            cid = chunk["chunk_id"]
            vec: dict[str, float] = {}
            sum_sq = 0.0

            for term, posting in self.inverted_index.items():
                if cid in posting:
                    tf = posting[cid]
                    sublinear_tf = 1.0 + math.log(tf) if tf > 0 else 0.0
                    # Smoothed IDF
                    idf = math.log((n + 1.0) / (self.doc_frequency[term] + 1.0)) + 1.0
                    weight = sublinear_tf * idf
                    vec[term] = weight
                    sum_sq += weight * weight

            # L2 normalize vector
            norm = math.sqrt(sum_sq)
            if norm > 0.0:
                for term in vec:
                    vec[term] /= norm

            self.tfidf_vectors[cid] = vec

        return self

    def score_bm25(self, query_terms: list[tuple[str, float]]) -> dict[str, float]:
        """Compute BM25 scores for all chunks given query terms and weights."""
        scores: dict[str, float] = collections.defaultdict(float)
        if not self.chunks or self.avg_chunk_length == 0:
            return scores

        for term, term_weight in query_terms:
            idf = self.bm25_idfs.get(term, 0.0)
            if idf <= 0.0 or term not in self.inverted_index:
                continue

            postings = self.inverted_index[term]
            for cid, f in postings.items():
                d_len = self.chunk_lengths.get(cid, 0)
                numerator = f * (self.k1 + 1.0)
                denominator = f + self.k1 * (1.0 - self.b + self.b * (d_len / self.avg_chunk_length))
                term_score = idf * (numerator / denominator)
                scores[cid] += term_score * term_weight

        return scores

    def score_tfidf_cosine(self, query_terms: list[tuple[str, float]]) -> dict[str, float]:
        """Compute cosine similarity between query TF-IDF vector and document chunk vectors."""
        scores: dict[str, float] = collections.defaultdict(float)
        n = self.total_chunks
        if n == 0:
            return scores

        # Build query vector
        query_counts = collections.Counter()
        weights_map: dict[str, float] = {}
        for term, w in query_terms:
            query_counts[term] += 1
            weights_map[term] = max(weights_map.get(term, 0.0), w)

        query_vec: dict[str, float] = {}
        sum_sq = 0.0
        for term, cnt in query_counts.items():
            sublinear_tf = 1.0 + math.log(cnt) if cnt > 0 else 0.0
            df = self.doc_frequency.get(term, 0)
            idf = math.log((n + 1.0) / (df + 1.0)) + 1.0
            val = sublinear_tf * idf * weights_map.get(term, 1.0)
            query_vec[term] = val
            sum_sq += val * val

        q_norm = math.sqrt(sum_sq)
        if q_norm == 0.0:
            return scores

        # Normalize query vector
        for t in query_vec:
            query_vec[t] /= q_norm

        # Dot product with pre-normalized chunk vectors
        for cid, chunk_vec in self.tfidf_vectors.items():
            dot = 0.0
            for term, q_val in query_vec.items():
                if term in chunk_vec:
                    dot += q_val * chunk_vec[term]
            if dot > 0.0:
                scores[cid] = dot

        return scores

    def score_bigrams(self, query_bigrams: list[str]) -> dict[str, float]:
        """Score chunks based on question bigram phrase matches."""
        scores: dict[str, float] = collections.defaultdict(float)
        if not query_bigrams:
            return scores

        for bg in query_bigrams:
            if bg in self.bigram_index:
                for cid, count in self.bigram_index[bg].items():
                    # Each bigram match gives an exact phrase bonus
                    scores[cid] += min(1.0, 0.3 * count)

        return scores

    def get_top_terms(self, top_n: int = 10) -> list[dict[str, Any]]:
        """Return top TF-IDF terms across the entire document."""
        aggregated_scores: dict[str, float] = collections.defaultdict(float)
        for cid, vec in self.tfidf_vectors.items():
            for term, score in vec.items():
                # Avoid single letters or pure numbers in keywords
                if len(term) >= 3 and not term.isdigit():
                    aggregated_scores[term] += score

        sorted_terms = sorted(aggregated_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"term": term, "score": round(score, 4)} for term, score in sorted_terms[:top_n]]

    def get_chunk_graph(self, min_similarity: float = 0.08) -> dict[str, Any]:
        """Build chunk similarity graph nodes and edges using TF-IDF cosine similarity."""
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # 1. Build node representations
        for idx, chunk in enumerate(self.chunks):
            cid = chunk["chunk_id"]
            vec = self.tfidf_vectors.get(cid, {})
            # Top 4 terms for this chunk
            sorted_vec = sorted(
                [(t, s) for t, s in vec.items() if len(t) >= 3 and not t.isdigit()],
                key=lambda x: x[1],
                reverse=True,
            )
            top_terms = [t for t, _ in sorted_vec[:4]]

            nodes.append({
                "id": cid,
                "index": idx,
                "label": f"Chunk {idx + 1}",
                "heading": chunk.get("heading", ""),
                "page": chunk.get("page", 1),
                "sentence_count": len(chunk.get("sentence_list", [])),
                "token_count": self.chunk_lengths.get(cid, 0),
                "top_terms": top_terms,
                "preview": chunk["text"][:120] + "..." if len(chunk["text"]) > 120 else chunk["text"],
            })

        # 2. Build similarity edges
        n = len(self.chunks)
        for i in range(n):
            c1 = self.chunks[i]["chunk_id"]
            vec1 = self.tfidf_vectors.get(c1, {})
            for j in range(i + 1, n):
                c2 = self.chunks[j]["chunk_id"]
                vec2 = self.tfidf_vectors.get(c2, {})

                # Cosine similarity between normalized vectors is dot product
                sim = 0.0
                shared = []
                for term, val1 in vec1.items():
                    if term in vec2:
                        val2 = vec2[term]
                        sim += val1 * val2
                        shared.append((term, val1 * val2))

                # Also add sequential edge if consecutive chunks
                is_consecutive = (j == i + 1)

                if sim >= min_similarity or is_consecutive:
                    shared.sort(key=lambda x: x[1], reverse=True)
                    common_terms = [t for t, _ in shared[:3]]
                    edges.append({
                        "source": c1,
                        "target": c2,
                        "similarity": round(sim, 3),
                        "is_sequential": is_consecutive,
                        "common_terms": common_terms,
                    })

        return {"nodes": nodes, "edges": edges}
