# RAG Chatbot — End-to-End Setup

A local chatbot over your own PDFs and websites (with deep hyperlink crawling),
backed by OpenAI embeddings + FAISS, served via FastAPI.

---

## Architecture

```
PDFs + Seed URLs
      │
      ▼
 ingest.py  ← crawls all linked pages (BFS, configurable depth)
      │
      ▼
FAISS vector store  (text-embedding-3-small)
      │
      ▼
 server.py  ← FastAPI  /chat  /sources  /health
      │
      ▼
 index.html ← Chat UI in browser
```

---

## Quick Start

### 1. Prerequisites

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your OpenAI key

```bash
cp .env.example .env
# edit .env → OPENAI_API_KEY=sk-...
```

Or export it directly:
```bash
export OPENAI_API_KEY="sk-..."
```

### 3. Configure your sources

Edit the top of `ingest.py`:

```python
PDF_PATHS = [
    "docs/your_file.pdf",
]

SEED_URLS = [
    "https://docs.yoursite.com",
    "https://blog.yoursite.com",
]

MAX_CRAWL_DEPTH = 2     # 0 = seed page only, 1 = seed + direct links, 2 = two hops
MAX_PAGES_PER_SEED = 50 # Safety cap per seed URL
STAY_ON_SAME_DOMAIN = True  # Set False to follow external links too
```

### 4. Run ingestion

```bash
cd backend
python ingest.py
```

This will:
- Load all PDF pages
- BFS-crawl each seed URL, following hyperlinks up to MAX_CRAWL_DEPTH
- Split everything into 800-token chunks
- Embed with text-embedding-3-small
- Save a FAISS index to `./vectorstore/`

### 5. Start the API server

```bash
uvicorn server:app --reload --port 8000
```

### 6. Open the chatbot

Open `frontend/index.html` in your browser (or serve it):

```bash
cd frontend
python -m http.server 3000
# → http://localhost:3000
```

Click **⚙ Config** if your API runs on a different port.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Ask a question, get answer + sources |
| GET | `/sources` | List all indexed sources |
| DELETE | `/session/{id}` | Clear conversation memory |
| GET | `/health` | Health check + chunk count |

### POST /chat

```json
{
  "question": "What is the refund policy?",
  "session_id": "user-123"
}
```

Response:
```json
{
  "answer": "According to the docs...",
  "sources": [
    {
      "source": "https://docs.example.com/policies",
      "doc_type": "web",
      "snippet": "Refunds are processed within 5 business days..."
    }
  ]
}
```

---

## Customization

**Change the model**: Edit `model="gpt-4o"` in `server.py` to `gpt-4o-mini` for cheaper/faster responses.

**Adjust retrieval**: In `server.py`, change `k=6` to retrieve more/fewer chunks.

**Re-ingest new docs**: Just re-run `python ingest.py` — it overwrites the vector store.

**Add more loaders**: In `ingest.py`, import from `langchain_community.document_loaders`:
- `Docx2txtLoader` for Word docs
- `CSVLoader` for spreadsheets
- `NotionDirectoryLoader` for Notion exports
