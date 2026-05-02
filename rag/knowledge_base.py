"""
rag/knowledge_base.py — ChromaDB-backed knowledge base with Cohere embeddings.

Manages two collections:
  • knowledge_base  — internal FAQs and documentation
  • external_docs   — content extracted from external PDFs / S3 mocks

Provides unified retrieval across both sources with metadata filtering.
"""
from __future__ import annotations

import re
import textwrap
import uuid
from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.config import Settings
from langchain_cohere import CohereEmbeddings
from langchain_chroma import Chroma

import config
from data.sample_data import KB_DOCUMENTS, PDF_DOCUMENTS


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """A single retrieved text chunk with provenance metadata."""
    chunk_id: str
    content: str
    source: str
    title: str
    doc_id: str
    score: float = 0.0
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "source": self.source,
            "title": self.title,
            "doc_id": self.doc_id,
            "score": self.score,
            "tags": self.tags,
        }

    def short_repr(self) -> str:
        snippet = textwrap.shorten(self.content, width=120, placeholder="…")
        return f"[{self.source}] {self.title} (score={self.score:.3f}): {snippet}"


# ── Text Processing ────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks on paragraph boundaries where possible,
    falling back to character-level splitting.
    """
    text = _clean_text(text)
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # Para itself may be too long — hard split
            if len(para) > chunk_size:
                for i in range(0, len(para), chunk_size - overlap):
                    chunks.append(para[i : i + chunk_size])
            else:
                current = para

    if current:
        chunks.append(current)

    return [c for c in chunks if len(c.strip()) > 20]


# ── Knowledge Base ────────────────────────────────────────────────────────────

class KnowledgeBase:
    """
    Dual-collection ChromaDB knowledge base backed by Cohere embeddings.

    Collections:
      - KB_COLLECTION  (internal docs: FAQs, policies, engineering guides)
      - EXT_COLLECTION (external docs: PDFs, S3 mocks)
    """

    def __init__(self) -> None:
        self._embeddings = CohereEmbeddings(
            cohere_api_key=config.COHERE_API_KEY,
            model=config.COHERE_EMBED_MODEL,
        )
        self._client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self._kb_store: Chroma | None = None
        self._ext_store: Chroma | None = None

    # ── Initialisation ────────────────────────────────────────────────────────

    def initialise(self, force_rebuild: bool = False) -> None:
        """
        Build or load both ChromaDB collections.
        Pass force_rebuild=True to drop and recreate from sample data.
        """
        if force_rebuild:
            self._drop_collections()

        self._kb_store = self._load_or_build(
            collection_name=config.KB_COLLECTION,
            documents=KB_DOCUMENTS,
            label="Internal KB",
        )
        self._ext_store = self._load_or_build(
            collection_name=config.EXT_COLLECTION,
            documents=PDF_DOCUMENTS,
            label="External Docs (PDFs)",
        )

    def _drop_collections(self) -> None:
        for name in [config.KB_COLLECTION, config.EXT_COLLECTION]:
            try:
                self._client.delete_collection(name)
            except Exception:
                pass

    def _load_or_build(
        self,
        collection_name: str,
        documents: list[dict],
        label: str,
    ) -> Chroma:
        """Return existing collection or build from documents."""
        existing = self._client.get_or_create_collection(collection_name)

        if existing.count() > 0:
            # Already populated — just wrap with LangChain Chroma
            store = Chroma(
                client=self._client,
                collection_name=collection_name,
                embedding_function=self._embeddings,
            )
            return store

        # Build from scratch
        texts, metadatas, ids = [], [], []
        for doc in documents:
            chunks = _chunk_text(doc["content"])
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['id']}_chunk_{i}"
                texts.append(chunk)
                metadatas.append({
                    "doc_id": doc["id"],
                    "source": doc["source"],
                    "title": doc["title"],
                    "tags": ",".join(doc.get("tags", [])),
                    "chunk_index": i,
                })
                ids.append(chunk_id)

        store = Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=self._embeddings,
        )
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return store

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_kb(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
    ) -> list[RetrievedChunk]:
        """Retrieve from the internal knowledge base."""
        return self._retrieve(self._kb_store, query, top_k)

    def retrieve_external(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
    ) -> list[RetrievedChunk]:
        """Retrieve from external PDF / S3 mock documents."""
        return self._retrieve(self._ext_store, query, top_k)

    def retrieve_all(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
    ) -> list[RetrievedChunk]:
        """Retrieve from both sources, deduplicated."""
        kb_chunks = self.retrieve_kb(query, top_k)
        ext_chunks = self.retrieve_external(query, top_k)
        seen: set[str] = set()
        combined: list[RetrievedChunk] = []
        for chunk in kb_chunks + ext_chunks:
            key = chunk.content[:80]
            if key not in seen:
                seen.add(key)
                combined.append(chunk)
        combined.sort(key=lambda c: c.score, reverse=True)
        return combined[:top_k]

    def _retrieve(
        self,
        store: Chroma | None,
        query: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if store is None:
            return []
        results = store.similarity_search_with_relevance_scores(query, k=top_k)
        chunks: list[RetrievedChunk] = []
        for doc, score in results:
            meta = doc.metadata
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(uuid.uuid4()),
                    content=doc.page_content,
                    source=meta.get("source", "unknown"),
                    title=meta.get("title", "Untitled"),
                    doc_id=meta.get("doc_id", ""),
                    score=float(score),
                    tags=meta.get("tags", "").split(",") if meta.get("tags") else [],
                )
            )
        return chunks

    # ── Stats ─────────────────────────────────────────────────────────────────

    def collection_stats(self) -> dict[str, Any]:
        stats = {}
        for name, store in [
            (config.KB_COLLECTION, self._kb_store),
            (config.EXT_COLLECTION, self._ext_store),
        ]:
            if store:
                col = self._client.get_collection(name)
                stats[name] = {"count": col.count()}
            else:
                stats[name] = {"count": 0}
        return stats
