"""
ingest.py — Load PDFs and websites (with deep link crawling) into a FAISS vector store.
Run this ONCE before starting the chatbot server.

Usage:
    python ingest.py
"""

import os
import time
import hashlib
from urllib.parse import urljoin, urlparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# ─────────────────────────────────────────────
# CONFIG — edit these before running
# ─────────────────────────────────────────────

PDF_PATHS = [
    "Updated HR Support Center Questions and Responses.pdf",
]

SEED_URLS = [
    "https://www.montclair.edu/human-resources/benefits/",
    "https://www.montclair.edu/human-resources/benefits/frequently-asked-questions/",
]

# How many hops deep to follow links from each seed URL
MAX_CRAWL_DEPTH = 2

# Only follow links that share the same domain as the seed URL
STAY_ON_SAME_DOMAIN = True

# Max pages to crawl per seed URL (safety cap)
MAX_PAGES_PER_SEED = 50

VECTOR_STORE_PATH = "vectorstore"

# ─────────────────────────────────────────────


def get_domain(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def scrape_page(url: str, session: requests.Session) -> tuple[str, list[str]]:
    """
    Fetch a URL, return (page_text, list_of_links_found).
    Returns ("", []) on failure.
    """
    try:
        resp = session.get(url, timeout=10, headers={"User-Agent": "RAG-Bot/1.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove boilerplate
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        # Collect all href links
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            absolute = urljoin(url, href)
            # Drop anchors, mailto, javascript
            parsed = urlparse(absolute)
            if parsed.scheme in ("http", "https") and not parsed.fragment:
                links.append(absolute)

        return text, links

    except Exception as exc:
        print(f"  [WARN] Could not fetch {url}: {exc}")
        return "", []


def crawl_website(seed_url: str) -> list[Document]:
    """
    BFS crawl from seed_url up to MAX_CRAWL_DEPTH, returning LangChain Documents.
    """
    domain = get_domain(seed_url)
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(seed_url, 0)]  # (url, depth)
    documents: list[Document] = []

    session = requests.Session()

    print(f"\n  Crawling: {seed_url}  (domain={domain}, max_depth={MAX_CRAWL_DEPTH})")

    while queue and len(visited) < MAX_PAGES_PER_SEED:
        url, depth = queue.pop(0)

        if url in visited:
            continue
        visited.add(url)

        if STAY_ON_SAME_DOMAIN and not url.startswith(domain):
            continue

        print(f"    [{depth}] {url}")
        text, links = scrape_page(url, session)

        if text:
            doc_id = hashlib.md5(url.encode()).hexdigest()[:8]
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": url, "type": "web", "doc_id": doc_id, "depth": depth},
                )
            )

        if depth < MAX_CRAWL_DEPTH:
            for link in links:
                if link not in visited:
                    queue.append((link, depth + 1))

        time.sleep(0.3)  # Polite crawl delay

    print(f"  Done: {len(documents)} pages from {seed_url}")
    return documents


def load_pdfs(pdf_paths: list[str]) -> list[Document]:
    docs: list[Document] = []
    for path in pdf_paths:
        if not Path(path).exists():
            print(f"  [SKIP] PDF not found: {path}")
            continue
        print(f"  Loading PDF: {path}")
        loader = PyPDFLoader(path)
        pages = loader.load()
        for page in pages:
            page.metadata["type"] = "pdf"
        docs.extend(pages)
        print(f"    → {len(pages)} pages")
    return docs


def main():
    print("=" * 60)
    print("  RAG Ingestion Pipeline")
    print("=" * 60)

    all_docs: list[Document] = []

    # 1. Load PDFs
    print("\n[1/4] Loading PDFs...")
    pdf_docs = load_pdfs(PDF_PATHS)
    all_docs.extend(pdf_docs)
    print(f"  Total PDF pages: {len(pdf_docs)}")

    # 2. Crawl websites
    print("\n[2/4] Crawling websites (including hyperlinks)...")
    for url in SEED_URLS:
        web_docs = crawl_website(url)
        all_docs.extend(web_docs)
    print(f"  Total web pages: {len(all_docs) - len(pdf_docs)}")

    # 3. Split into chunks
    print(f"\n[3/4] Splitting {len(all_docs)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"  Total chunks: {len(chunks)}")

    # 4. Embed and save
    print("\n[4/4] Embedding and saving to FAISS vector store...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_STORE_PATH)

    print(f"\n✓ Done! Vector store saved to ./{VECTOR_STORE_PATH}/")
    print(f"  {len(chunks)} chunks ready for retrieval.")


if __name__ == "__main__":
    main()
