"""Comprehensive pytest test suite for the Classical NLP pipeline.

Tests:
1. Tokenizer (decimals, formatted currency, words)
2. Custom Rule-Based Stemmer (rent, rents, rented, renting, etc.)
3. Sentence Splitter (abbreviations Mr., Dr., e.g., and headings like 3. Monthly Rent)
4. BM25 and TF-IDF scoring on a tiny hand-computed example
5. Question Type Classifier & Highlight Extraction
6. Extractive Summarization & Entity Extraction
7. End-to-end questions against the Sample Residential Rental Agreement:
   - "what is monthly rent" -> contains INR 25,000
   - "how much is the security deposit" -> contains INR 50,000
   - "what is the notice period" -> contains 30 days
   - "when is rent due" -> contains fifth day of the month
   - "who is the landlord" -> contains John Doe / Landlord
   - "what is the capital of France" -> not found
"""

import math
from pathlib import Path
import pytest

from app.nlp.preprocess import tokenize, stem, preprocess_text, expand_query_terms
from app.nlp.chunking import split_sentences, is_heading, process_document_sentences, create_chunks
from app.nlp.index import DocumentIndex
from app.nlp.retrieve import retrieve_chunks
from app.nlp.question import classify_question, extract_highlight
from app.nlp.answer import extract_answer
from app.nlp.entities import extract_entities
from app.nlp.summarize import summarize_text
from app.nlp.extract import extract_document


def test_stemmer_rent_forms():
    """Unit-test that 'rent', 'rents', 'rented' and 'renting' map to the identical stem."""
    assert stem("rent") == "rent"
    assert stem("rents") == "rent"
    assert stem("rented") == "rent"
    assert stem("renting") == "rent"

    # Additional suffix tests
    assert stem("parties") == "party"
    assert stem("payment") == "pay"
    assert stem("agreement") == "agree"
    assert stem("monthly") == "month"
    assert stem("termination") == "termin"
    # Ensure short words are preserved safely
    assert stem("yes") == "yes"
    assert stem("bed") == "bed"
    assert stem("red") == "red"


def test_tokenizer_numbers_and_currency():
    """Unit-test that numbers with commas, decimals, and words are kept intact."""
    text = "The rent of INR 25,000 is due every 3.5 weeks for 12 months."
    tokens = tokenize(text, lowercase=False)
    assert "25,000" in tokens
    assert "3.5" in tokens
    assert "12" in tokens
    assert "INR" in tokens
    assert "rent" in tokens


def test_sentence_splitter_abbreviations_and_headings():
    """Unit-test sentence splitter handling of abbreviations, decimals, and numbered headings."""
    text = (
        "Mr. John Doe met with Dr. Smith at 10 A.M. to discuss e.g. lease terms. "
        "The deposit is INR 50,000.50. "
        "3. Monthly Rent\n"
        "The rent is payable monthly."
    )
    # Check is_heading
    assert is_heading("3. Monthly Rent") is True
    assert is_heading("1. Parties") is True
    assert is_heading("RESIDENTIAL AGREEMENT") is True
    assert is_heading("This is a regular sentence that goes on.") is False

    sentences = split_sentences(text)
    # Mr. and Dr. and e.g. shouldn't break sentences
    assert any("Mr. John Doe met with Dr. Smith" in s for s in sentences)
    assert any("50,000.50" in s for s in sentences)


def test_hand_computed_tfidf_and_bm25():
    """Unit-test BM25 and TF-IDF scoring on a tiny hand-computed example."""
    # Chunk 1: "rental agreement terms"
    # Chunk 2: "monthly rental payment"
    # Total chunks N = 2
    chunks = [
        {
            "chunk_id": "c1",
            "page": 1,
            "heading": "General",
            "text": "rental agreement terms",
            "sentence_list": ["rental agreement terms"],
        },
        {
            "chunk_id": "c2",
            "page": 1,
            "heading": "General",
            "text": "monthly rental payment",
            "sentence_list": ["monthly rental payment"],
        },
    ]

    doc_index = DocumentIndex("doc_test", k1=1.5, b=0.75)
    doc_index.build_from_chunks(chunks)

    # Inverted index check
    assert "rental" in doc_index.inverted_index or "rent" in doc_index.inverted_index
    # "rent" appears in both chunks (df = 2)
    rent_term = stem("rental")  # "rental" or "rent"
    assert doc_index.doc_frequency[rent_term] == 2

    # Query with "monthly" (only in chunk c2)
    q_monthly = [(stem("monthly"), 1.0)]
    bm25_scores = doc_index.score_bm25(q_monthly)
    assert bm25_scores["c2"] > 0.0
    assert bm25_scores["c1"] == 0.0

    tfidf_scores = doc_index.score_tfidf_cosine(q_monthly)
    assert tfidf_scores["c2"] > 0.0
    assert tfidf_scores["c1"] == 0.0


def test_question_classifier():
    """Unit-test question type classification."""
    assert classify_question("what is monthly rent") == "HOW_MUCH"
    assert classify_question("how much is the security deposit") == "HOW_MUCH"
    assert classify_question("who is the landlord") == "WHO"
    assert classify_question("when is rent due") == "WHEN"
    assert classify_question("how many days of notice are required") == "HOW_MANY"
    assert classify_question("where is the property located") == "WHERE"
    assert classify_question("why was the lease terminated") == "WHY"
    assert classify_question("what is arbitration") == "DEFINITION"
    assert classify_question("can the tenant sublet") == "YES_NO"


def test_entities_extraction():
    """Unit-test regex-based entity extraction."""
    sample = "Pay INR 25,000 on 1st November 2026. Contact john.doe@example.com at +91 98765 43210. 15% interest."
    ent = extract_entities(sample)
    assert any("25,000" in m for m in ent["money"])
    assert any("November 2026" in d for d in ent["dates"])
    assert "john.doe@example.com" in ent["emails"]
    assert any("98765" in p for p in ent["phones"])
    assert any("15%" in pct for pct in ent["percentages"])


def test_textrank_summarization():
    """Unit-test TextRank extractive summarization on multi-sentence text."""
    sample = (
        "The landlord agrees to lease the premises to the tenant. "
        "The monthly rent is fixed at twenty-five thousand rupees. "
        "The security deposit must be submitted before moving in. "
        "Utilities including water and electricity are paid by the tenant. "
        "Notice of thirty days is mandatory for early termination. "
        "All disputes will be settled through arbitration."
    )
    summary = summarize_text(sample, top_k=3)
    assert len(summary) <= 3
    assert len(summary) > 0


# Fixture to prepare the sample residential rental agreement index
@pytest.fixture(scope="module")
def rental_agreement_index():
    sample_file = Path(__file__).resolve().parent.parent / "data" / "sample_rental_agreement.txt"
    content = sample_file.read_bytes()
    pages = extract_document(content, filename="sample.txt", is_text_payload=True)
    sentences = process_document_sentences(pages)
    chunks = create_chunks("doc_sample", sentences, chunk_size=4, overlap=1)
    index = DocumentIndex("doc_sample")
    index.build_from_chunks(chunks)
    return index


def test_sample_doc_what_is_monthly_rent(rental_agreement_index):
    """'what is monthly rent' -> the sentence containing INR 25,000."""
    retrieved = retrieve_chunks(rental_agreement_index, "what is monthly rent", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="what is monthly rent",
    )
    assert "INR 25,000" in res["answer"]
    assert res["confidence"] > 0.4
    assert len(res["sources"]) > 0


def test_sample_doc_how_much_is_security_deposit(rental_agreement_index):
    """'how much is the security deposit' -> the sentence containing INR 50,000."""
    retrieved = retrieve_chunks(rental_agreement_index, "how much is the security deposit", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="how much is the security deposit",
    )
    assert "INR 50,000" in res["answer"]
    assert res["confidence"] > 0.4
    assert len(res["sources"]) > 0


def test_sample_doc_what_is_notice_period(rental_agreement_index):
    """'what is the notice period' -> the sentence about 30 days' written notice."""
    retrieved = retrieve_chunks(rental_agreement_index, "what is the notice period", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="what is the notice period",
    )
    assert "30 days" in res["answer"]
    assert res["confidence"] > 0.4
    assert len(res["sources"]) > 0


def test_sample_doc_when_is_rent_due(rental_agreement_index):
    """'when is rent due' -> the sentence about the fifth day of the month."""
    retrieved = retrieve_chunks(rental_agreement_index, "when is rent due", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="when is rent due",
    )
    assert "fifth day" in res["answer"].lower()
    assert res["confidence"] > 0.4
    assert len(res["sources"]) > 0


def test_sample_doc_who_is_the_landlord(rental_agreement_index):
    """'who is the landlord' -> the sentence naming the landlord (John Doe)."""
    retrieved = retrieve_chunks(rental_agreement_index, "who is the landlord", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="who is the landlord",
    )
    assert "John Doe" in res["answer"]
    assert res["confidence"] > 0.4
    assert len(res["sources"]) > 0


def test_sample_doc_irrelevant_question(rental_agreement_index):
    """'what is the capital of France' -> 'not found' (low confidence)."""
    retrieved = retrieve_chunks(rental_agreement_index, "what is the capital of France", top_k=5)
    res = extract_answer(
        document_id="doc_sample",
        document_name="Sample Rental Agreement",
        doc_index=rental_agreement_index,
        retrieved_chunks=retrieved,
        question="what is the capital of France",
    )
    assert "couldn't find" in res["answer"].lower()
    assert len(res["sources"]) == 0


def test_chunk_similarity_graph(rental_agreement_index):
    """Unit-test chunk similarity graph generation."""
    graph = rental_agreement_index.get_chunk_graph(min_similarity=0.05)
    assert "nodes" in graph
    assert "edges" in graph
    assert len(graph["nodes"]) == len(rental_agreement_index.chunks)
    assert len(graph["edges"]) > 0
    # Check node structure
    first_node = graph["nodes"][0]
    assert "id" in first_node
    assert "heading" in first_node
    assert "top_terms" in first_node

