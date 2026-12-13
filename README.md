# Document Question Answering

Upload a PDF or text document, ask a question in plain English, and get the answer sentence from the document with its source passage and a confidence score.

This is a **classical NLP project**. The language processing (tokenization, stemming, TF-IDF, BM25, question classification, answer scoring, TextRank) is written in plain Python. There are no ML models, no NLP libraries and no AI APIs.

## Features

- Upload a PDF, TXT, MD or CSV file, or paste text
- Ask questions about the selected document
- Extractive answers: the best sentence from the document, never generated text
- Confidence score, detected question type (WHO, WHEN, HOW_MUCH, WHY, ...) and a highlighted value (amount, date or name)
- Source passage with page number
- Says "I couldn't find this in the document" instead of guessing
- Extras: extractive summary (TextRank), keywords, entity extraction (dates, amounts, emails, phones, percentages)
- Documents and chunks are saved in SQLite, so they survive a restart

## How it works

**Upload**

1. `extract.py` reads the text page by page (`pypdf`) and cleans it
2. `chunking.py` splits it into sentences with their section heading and page, then groups them into chunks of 4 sentences with 1 sentence of overlap
3. `index.py` builds an inverted index, TF-IDF vectors, BM25 statistics and a bigram index
4. `storage.py` saves the document and chunks in SQLite

**Ask**

1. `question.py` decides the question type with regex rules
2. `preprocess.py` tokenizes the question, removes stopwords, stems the words and adds synonyms (half weight)
3. `retrieve.py` ranks the chunks: `0.6 x BM25 + 0.4 x TF-IDF cosine + 0.2 x bigram score`
4. `answer.py` scores every sentence in the top chunks and returns the best one, or "not found" below the confidence threshold (0.32)

## Algorithms

| Algorithm | Where | Purpose |
|---|---|---|
| Regex tokenization | `preprocess.py` | Split text into words and numbers, keeping `25,000` whole |
| Stopword removal | `preprocess.py` | Drop words that carry no meaning |
| Suffix-stripping stemmer | `preprocess.py` | Match `rent`, `rents`, `renting` |
| Synonym expansion | `preprocess.py`, `data/synonyms.json` | Match `fee` with `charge` |
| Sentence splitting and sliding-window chunking | `chunking.py` | Passages that are small enough to rank |
| Inverted index | `index.py` | Fast lookup of chunks by word |
| TF-IDF with cosine similarity | `index.py` | Weight words by importance |
| BM25 (k1 = 1.5, b = 0.75) | `index.py` | Rank chunks like a search engine |
| Rule-based question classification | `question.py` | Decide what kind of answer to look for |
| Weighted sentence scoring | `answer.py` | Pick the answer sentence |
| TextRank | `summarize.py` | Summarize the document |

## Tech stack

| Part | Libraries |
|---|---|
| Backend | Python, FastAPI, uvicorn, python-multipart, pypdf, sqlite3 (standard library) |
| NLP | `re`, `math`, `collections` (standard library only) |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Tests | pytest |

## Project structure

```
backend/
  app/
    main.py            FastAPI routes
    storage.py         SQLite persistence
    nlp/
      extract.py       PDF and text extraction, cleaning
      preprocess.py    tokenizer, stopwords, stemmer, synonyms
      chunking.py      sentences, headings, chunks
      index.py         inverted index, TF-IDF, BM25, bigrams
      retrieve.py      hybrid chunk ranking
      question.py      question types, answer patterns
      answer.py        sentence scoring, confidence
      summarize.py     TextRank summary
      entities.py      regex entity extraction
  data/                synonyms.json, sample document, SQLite database
  tests/
src/                   React frontend
```

## Run it

**Backend** (Python 3.11 or newer)

```
cd backend
python -m venv venv
venv\Scripts\activate            # Windows (on macOS/Linux: source venv/bin/activate)
pip install fastapi uvicorn python-multipart pypdf pytest
uvicorn app.main:app --reload --port 8001
```

**Frontend**, in a second terminal from the project root

```
npm install
npm run dev
```

Open http://localhost:3000. The dev server forwards `/upload`, `/documents` and `/ask` to the backend on port 8001.

**Tests**

```
cd backend
python -m pytest
```

Set `DEBUG=1` before starting the backend to print the query terms and the top-ranked sentences.

## API

| Method | Route | Purpose |
|---|---|---|
| POST | `/upload` | Upload a file or pasted text, returns `document_id` |
| GET | `/documents` | List documents |
| POST | `/ask` | Body: `{ "document_id", "question" }`, returns answer, highlight, confidence, question type, sources |
| GET | `/documents/{id}/summary` | Extractive summary |
| GET | `/documents/{id}/keywords` | Top TF-IDF terms |
| GET | `/documents/{id}/entities` | Dates, amounts, emails, phones, percentages |
| GET | `/documents/{id}/chunks` | Chunks and chunk similarity graph |
| DELETE | `/documents/{id}` | Delete a document |

Example response from `/ask`:

```json
{
  "answer": "The project leader is Anaya Singh.",
  "highlight": "Anaya Singh",
  "confidence": 0.96,
  "question_type": "WHO",
  "sources": [{ "document": "...", "chunk_id": "...", "page": 1, "text": "...", "score": 0.75 }]
}
```

## Limitations

- It matches words, not meaning. A question that shares no words (or listed synonyms) with the document may fail. Growing `data/synonyms.json` helps.
- No negation handling: "rent is not refundable" and "rent is refundable" look alike to the matcher.
- Scanned PDFs are not supported (no OCR).
- Answers are sentences taken from the document. It cannot combine facts or resolve pronouns.

## Ideas for next steps

- A labelled question set with accuracy numbers (top-1, top-3, MRR)
- An ablation study: BM25 only, TF-IDF only, hybrid, with and without stemming and synonyms
- Tuning the scoring weights on a held-out set
- Optional semantic matching with embeddings

## Author

Priya Kumari
