<<<<<<< HEAD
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
=======
# Document Question Answering System (Classical NLP in Pure Python)

A fast, lightweight, and transparent Document Question Answering system built from scratch using classical Natural Language Processing algorithms in pure Python (no PyTorch, no TensorFlow, no HuggingFace, no spaCy, no NLTK, no external LLM/AI APIs, and no external vector databases).

---

## Architecture & Classical NLP Pipeline

The core NLP pipeline is implemented entirely with Python standard libraries (`math`, `re`, `collections`, `heapq`, `sqlite3`, `json`) and `pypdf` for parsing PDF page content.

### 1. Text Extraction & Cleaning (`backend/app/nlp/extract.py`)
- **PDF Extraction**: Page-by-page extraction via `pypdf`, preserving accurate page coordinates for source attribution.
- **Scanned PDF Rejection**: Detects un-extractable pages and alerts users with clear non-OCR error messages.
- **Text Normalization**: Strips repetitive running headers and footers across pages, unifies unicode smart quotes (`“”‘’`) and dashes (`—–`), and heals words hyphenated at line wraps (`agree-\nment` $\to$ `agreement`).

### 2. Preprocessing & Stemming (`backend/app/nlp/preprocess.py`)
- **Custom Tokenizer**: Regex-based tokenization designed to preserve comma-formatted numbers (`25,000`), decimals (`3.5`), and currency notations.
- **Rule-Based Suffix Stemmer**: Custom algorithm handling `-ies`, `-ing`, `-ed`, `-es`, `-s`, `-ly`, `-ment`, and `-ation` with stem length protections to avoid overstemming.
  - *Guaranteed equivalence*: `rent`, `rents`, `rented`, and `renting` map to `rent`.
- **Query Expansion**: Uses `backend/data/synonyms.json` to expand query terms with lower weighting ($0.5$).

### 3. Sentence Splitting & Chunking (`backend/app/nlp/chunking.py`)
- **Abbreviation-Aware Splitter**: Protects honorifics (`Mr.`, `Dr.`), legal/business markers (`No.`, `Rs.`, `e.g.`, `i.e.`), and numbered headings from splitting.
- **Heading Context Tracking**: Captures section headings (e.g. `3. Monthly Rent`) and anchors them to subordinate sentences.
- **Overlapping Chunks**: Groups sentences into $3$ to $5$ sentence chunks with $1$ sentence of overlap for context continuity.

### 4. Indexing (`backend/app/nlp/index.py`)
- **Inverted Index**: Term-to-postings mapping with term frequencies.
- **BM25 Ranker**: Implemented from scratch ($k_1=1.5, b=0.75$) with standard Robertson-Spärck Jones IDF.
- **TF-IDF with Sublinear Scaling**: Sublinear term frequency ($1 + \ln(\text{tf})$) and $L_2$ normalized vector representations.
- **Bigram Index**: Adjacent token pairs for exact phrase and collocation matching.

### 5. Hybrid Retrieval (`backend/app/nlp/retrieve.py`)
- Combines normalized BM25 ($0.6$), TF-IDF cosine similarity ($0.4$), and bigram phrase match bonuses.
- Returns top chunks restricted to the target `document_id`.

### 6. Question Analysis (`backend/app/nlp/question.py`)
- Classifies questions into `WHO`, `WHEN`, `WHERE`, `HOW_MUCH`, `HOW_MANY`, `WHY`, `HOW`, `DEFINITION`, `YES_NO`, or `OTHER`.
- Maps questions to expected answer patterns and extracts target values for highlights.

### 7. Answer Extraction (`backend/app/nlp/answer.py`)
- Ranks candidate sentences based on stemmed IDF term coverage, synonym alignment, bigram phrase bonuses, pattern matches, heading matches, and sentence length penalties.
- Computes confidence scores in $[0.0, 1.0]$. When confidence falls below the strict threshold or query is out of scope (e.g., *"What is the capital of France?"*), returns `"I couldn't find this in the document."` with an empty source list.

### 8. Auxiliary NLP Endpoints
- **Top Keywords (`/keywords`)**: Top $10$ TF-IDF keywords for the document.
- **Extractive Summary (`/summary`)**: TextRank graph algorithm with custom power iteration (up to $30$ iterations) and TF-IDF cosine sentence similarities.
- **Entity Extraction (`/entities`)**: Regex extractors for dates, money figures, emails, phone numbers, and percentages.

---

## API Contract

| Endpoint | Method | Description |
|---|---|---|
| `/upload` | `POST` | Multipart form (`name`, and either `file` or `text`) |
| `/documents` | `GET` | List all uploaded documents with chunk counts |
| `/ask` | `POST` | JSON `{ document_id, question }` returning answer, highlight, confidence, and source passages |
| `/documents/{id}/keywords` | `GET` | Top 10 TF-IDF terms for the document |
| `/documents/{id}/summary` | `GET` | Extractive TextRank summary (5 sentences) |
| `/documents/{id}/entities` | `GET` | Extracted dates, currency, emails, phones, and percentages |
| `/documents/{id}` | `DELETE` | Deletes document and its chunks |

---

## Running Tests

Run the full pytest suite:

```bash
npm run test:nlp
# or directly:
python3 -m pytest backend/tests/test_nlp.py -v
```
>>>>>>> e518a67 (first commit)
