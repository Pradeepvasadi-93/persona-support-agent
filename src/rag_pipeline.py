"""
rag_pipeline.py — Document ingestion, embedding, and semantic retrieval.

Workflow:
  1. Parse .txt / .md / .pdf files from the data/ directory.
  2. Chunk text with RecursiveCharacterTextSplitter.
  3. Embed chunks with Gemini text-embedding-004.
  4. Persist embeddings in ChromaDB (./chroma_db).
  5. Expose retrieve_context() for similarity-based lookup at query time.
"""

import os
import glob

import google.genai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import chromadb

from src.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RESULTS,
    DATA_DIR,
    SUPPORTED_EXTENSIONS,
)


# ─── Helpers ───────────────────────────────────────────────────────────────────

def _read_txt_md(filepath: str) -> str:
    """Read plain-text or markdown files."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _read_pdf(filepath: str) -> str:
    """Extract text from a PDF, page by page."""
    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def _load_documents(data_dir: str) -> list[dict]:
    """
    Scan *data_dir* for supported file types and return a list of
    {"name": str, "content": str} dicts.
    """
    documents = []
    for ext in SUPPORTED_EXTENSIONS:
        pattern = os.path.join(data_dir, f"**/*{ext}")
        for filepath in glob.glob(pattern, recursive=True):
            name = os.path.relpath(filepath, data_dir)
            if ext == ".pdf":
                content = _read_pdf(filepath)
            else:
                content = _read_txt_md(filepath)

            if content.strip():
                documents.append({"name": name, "content": content})

    return documents


# ─── Main Pipeline Class ───────────────────────────────────────────────────────

class LocalRAGPipeline:
    """
    Manages the full RAG lifecycle:
      • Embedding generation via Gemini
      • Persistent storage / retrieval via ChromaDB
    """

    def __init__(self, db_dir: str = CHROMA_DB_DIR):
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set.")

        self.genai_client = genai.Client(api_key=GEMINI_API_KEY)
        self.chroma_client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # use cosine distance
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    # ── Embedding ──────────────────────────────────────────────────────────────

    def get_embedding(self, text: str) -> list[float]:
        """Return a dense embedding vector for *text*."""
        response = self.genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[text],
        )
        return response.embeddings[0].values

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest_document(self, doc_name: str, content: str) -> int:
        """
        Chunk *content*, embed each chunk, and upsert into ChromaDB.
        Returns the number of chunks added.
        """
        chunks = self.splitter.split_text(content)
        added = 0

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_name}_chunk_{idx}"

            # Skip if already indexed (idempotent ingestion)
            existing = self.collection.get(ids=[chunk_id])
            if existing["ids"]:
                continue

            embedding = self.get_embedding(chunk)
            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                metadatas=[{"source": doc_name, "chunk_index": idx}],
                documents=[chunk],
            )
            added += 1

        return added

    def ingest_all_documents(self, data_dir: str = DATA_DIR) -> dict:
        """
        Load every supported file in *data_dir* and ingest them.
        Returns a summary dict {doc_name: chunks_added}.
        """
        docs = _load_documents(data_dir)
        summary = {}
        for doc in docs:
            n = self.ingest_document(doc["name"], doc["content"])
            summary[doc["name"]] = n
        return summary

    def is_empty(self) -> bool:
        """Return True if the collection has no documents yet."""
        return self.collection.count() == 0

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve_context(self, query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Embed *query* and return the top-*top_k* most similar chunks.

        Each item in the returned list is:
            {
                "text":   str,   # chunk content
                "source": str,   # originating filename
                "score":  float  # similarity score  0‒1 (higher = better)
            }
        """
        if self.collection.count() == 0:
            return []

        query_vector = self.get_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []
        if results and results["documents"]:
            for i in range(len(results["documents"][0])):
                distance = results["distances"][0][i] if results.get("distances") else 0.0
                # ChromaDB with cosine space returns distance (0=identical, 2=opposite)
                # Convert: similarity = 1 - distance/2  →  range [0, 1]
                score = max(0.0, 1.0 - distance / 2.0)
                retrieved.append({
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "score": score,
                })

        return retrieved


# ─── CLI smoke-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = LocalRAGPipeline()
    summary = pipeline.ingest_all_documents()
    print("Ingestion summary:", summary)

    hits = pipeline.retrieve_context("How do I reset my password?")
    for h in hits:
        print(f"\n[{h['source']}] score={h['score']:.3f}\n{h['text'][:200]}")
