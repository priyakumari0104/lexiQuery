"""FastAPI application providing the NLP Document Question Answering REST API."""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.nlp.answer import extract_answer
from app.nlp.chunking import create_chunks, process_document_sentences
from app.nlp.entities import extract_entities
from app.nlp.extract import extract_document
from app.nlp.index import DocumentIndex
from app.nlp.preprocess import load_synonyms
from app.nlp.retrieve import retrieve_chunks
from app.nlp.summarize import summarize_text
from app.storage import (
    delete_document as db_delete_document,
    get_document as db_get_document,
    get_document_chunks as db_get_document_chunks,
    init_db,
    list_documents as db_list_documents,
    save_document as db_save_document,
)

_INDEX_CACHE: dict[str, DocumentIndex] = {}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def get_or_build_index(document_id: str) -> DocumentIndex:
    """Retrieve DocumentIndex from memory or rebuild it from persisted chunks."""
    if document_id in _INDEX_CACHE:
        return _INDEX_CACHE[document_id]

    chunks = db_get_document_chunks(document_id)
    if not chunks and not db_get_document(document_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found.",
        )

    idx = DocumentIndex(document_id=document_id)
    idx.build_from_chunks(chunks)
    _INDEX_CACHE[document_id] = idx
    return idx


def seed_sample_document_if_empty() -> None:
    """Seed the default rental agreement if the database is empty."""
    existing = db_list_documents()
    if existing:
        return

    sample_path = (
        Path(__file__).resolve().parent.parent / "data" / "sample_rental_agreement.txt"
    )
    if not sample_path.exists():
        return

    try:
        content = sample_path.read_bytes()
        doc_id = "sample-rental-agreement"
        name = "Sample Residential Rental Agreement.txt"

        pages = extract_document(content, filename=name, is_text_payload=True)
        raw_text = "\n\n".join(p["text"] for p in pages)
        sentences = process_document_sentences(pages)
        chunks = create_chunks(doc_id, sentences, chunk_size=4, overlap=1)

        db_save_document(
            document_id=doc_id,
            name=name,
            raw_text=raw_text,
            pages_count=len(pages),
            chunks=chunks,
        )

        idx = DocumentIndex(document_id=doc_id)
        idx.build_from_chunks(chunks)
        _INDEX_CACHE[doc_id] = idx
    except Exception as exc:
        if os.getenv("DEBUG") == "1":
            print(f"[DEBUG] Failed to seed sample document: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    load_synonyms()
    seed_sample_document_if_empty()
    yield
    _INDEX_CACHE.clear()


app = FastAPI(
    title="Document Question Answering System",
    description="Classical NLP question answering pipeline with TF-IDF, BM25, and rule-based extraction in pure Python.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Pydantic models ----------


class AskRequest(BaseModel):
    document_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)


class SourcePassage(BaseModel):
    document: str = ""
    document_id: str = ""
    chunk_id: str = ""
    page: int = 1
    text: str = ""
    score: float = 0.0


class AskResponse(BaseModel):
    answer: str = "I couldn't find this in the document."
    highlight: str = ""
    confidence: float = 0.0
    question_type: str = "OTHER"
    sources: list[SourcePassage] = []


class DocumentMeta(BaseModel):
    document_id: str
    name: str
    chunks: int
    created_at: str


class UploadResponse(BaseModel):
    document_id: str
    name: str
    chunks: int
    pages: int

    # ---------- Routes ----------


@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    name: str = Form(None),
    text: str = Form(None),
    file: UploadFile = File(None),
) -> dict[str, Any]:
    raw_content: bytes = b""
    is_text = False
    filename = ""

    if file is not None and file.filename:
        filename = file.filename
        raw_content = await file.read()
        if len(raw_content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE // (1024 * 1024)} MB.",
            )
    elif text is not None and text.strip():
        is_text = True
        raw_content = text.encode("utf-8")
        filename = (name or "Pasted Document").strip()
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty input: Please provide either a file upload or text content.",
        )

    if not raw_content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The provided document or text content is empty.",
        )

    doc_name = (name or filename or "Document").strip()
    doc_id = str(uuid.uuid4())

    try:
        pages = extract_document(
            raw_content, filename=filename, is_text_payload=is_text
        )
        print("DEBUG page keys:", list(pages[0].keys()), flush=True)
        result = process_document_sentences(pages)
        print("DEBUG sentences:", len(result), result[:3], flush=True)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to extract document text: {exc}"
        ) from exc

    raw_text = "\n\n".join(p["text"] for p in pages)
    annotated_sentences = process_document_sentences(pages)
    if not annotated_sentences:
        raise HTTPException(
            status_code=400,
            detail="No valid sentences could be extracted from this document.",
        )

    chunks = create_chunks(doc_id, annotated_sentences, chunk_size=4, overlap=1)

    db_save_document(
        document_id=doc_id,
        name=doc_name,
        raw_text=raw_text,
        pages_count=len(pages),
        chunks=chunks,
    )

    doc_index = DocumentIndex(document_id=doc_id)
    doc_index.build_from_chunks(chunks)
    _INDEX_CACHE[doc_id] = doc_index

    return {
        "document_id": doc_id,
        "name": doc_name,
        "chunks": len(chunks),
        "pages": len(pages),
    }


@app.get("/documents", response_model=list[DocumentMeta])
async def get_all_documents() -> list[dict[str, Any]]:
    return db_list_documents()


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest) -> dict[str, Any]:
    q_str = request.question.strip()
    if not q_str:
        raise HTTPException(status_code=400, detail="Question string cannot be empty.")

    doc = db_get_document(request.document_id)
    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"Document with ID '{request.document_id}' not found.",
        )

    doc_index = get_or_build_index(request.document_id)
    retrieved = retrieve_chunks(doc_index, q_str, top_k=5)

    answer_result = extract_answer(
        document_id=request.document_id,
        document_name=doc["name"],
        doc_index=doc_index,
        retrieved_chunks=retrieved,
        question=q_str,
    )

    if not answer_result or not isinstance(answer_result, dict):
        answer_result = {
            "answer": "I couldn't find this in the document.",
            "highlight": "",
            "confidence": 0.0,
            "question_type": "OTHER",
            "sources": [],
        }
    else:
        answer_result.setdefault("answer", "I couldn't find this in the document.")
        answer_result.setdefault("highlight", "")
        answer_result.setdefault("confidence", 0.0)
        answer_result.setdefault("question_type", "OTHER")
        answer_result.setdefault("sources", [])

    return answer_result


@app.get("/documents/{document_id}/keywords")
async def get_document_keywords(document_id: str) -> dict[str, Any]:
    doc = db_get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=404, detail=f"Document with ID '{document_id}' not found."
        )

    doc_index = get_or_build_index(document_id)
    return {
        "document_id": document_id,
        "keywords": doc_index.get_top_terms(top_n=10),
    }


@app.get("/documents/{document_id}/summary")
async def get_document_summary(document_id: str) -> dict[str, Any]:
    doc = db_get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=404, detail=f"Document with ID '{document_id}' not found."
        )

    return {
        "document_id": document_id,
        "summary": summarize_text(doc["raw_text"], top_k=5),
    }


@app.get("/documents/{document_id}/entities")
async def get_document_entities(document_id: str) -> dict[str, Any]:
    doc = db_get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=404, detail=f"Document with ID '{document_id}' not found."
        )

    return {
        "document_id": document_id,
        "entities": extract_entities(doc["raw_text"]),
    }


@app.get("/documents/{document_id}/chunks")
async def get_document_chunks_endpoint(document_id: str) -> dict[str, Any]:
    doc = db_get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=404, detail=f"Document with ID '{document_id}' not found."
        )

    doc_index = get_or_build_index(document_id)
    graph_data = doc_index.get_chunk_graph(min_similarity=0.08)

    return {
        "document_id": document_id,
        "name": doc["name"],
        "total_chunks": len(doc_index.chunks),
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "index": idx,
                "page": c.get("page", 1),
                "heading": c.get("heading", ""),
                "text": c["text"],
                "sentence_list": c.get("sentence_list", []),
                "token_count": doc_index.chunk_lengths.get(c["chunk_id"], 0),
                "top_terms": [
                    t
                    for t, _ in sorted(
                        [
                            (t, s)
                            for t, s in doc_index.tfidf_vectors.get(
                                c["chunk_id"], {}
                            ).items()
                            if len(t) >= 3 and not t.isdigit()
                        ],
                        key=lambda x: x[1],
                        reverse=True,
                    )[:4]
                ],
            }
            for idx, c in enumerate(doc_index.chunks)
        ],
        "graph": graph_data,
    }


@app.delete("/documents/{document_id}")
async def delete_document_endpoint(document_id: str) -> dict[str, str]:
    doc = db_get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=404, detail=f"Document with ID '{document_id}' not found."
        )

    db_delete_document(document_id)
    _INDEX_CACHE.pop(document_id, None)

    return {"detail": "Document deleted successfully."}
