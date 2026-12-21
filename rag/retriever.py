"""Vector search over the policy chunks, stored in Chroma."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from common.settings import CHROMA_DIR, env
from rag.chunking import Chunk, ChunkStrategy, load_policy_docs, make_chunks
from rag.embeddings import EMBEDDING_MODELS, Embedder, SentenceTransformerEmbedder

# The winning combination from experiments/chunking_embeddings.py (see README results).
DEFAULT_CHUNKING: ChunkStrategy = "fixed"
DEFAULT_EMBEDDING = "bge-small"


@dataclass(frozen=True)
class RetrievedChunk:
    clause_id: str
    clause_ids: tuple[str, ...]
    source: str
    text: str
    score: float  # cosine similarity, higher is better

    def as_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "clause_ids": list(self.clause_ids),
            "source": self.source,
            "text": self.text,
            "score": round(self.score, 4),
        }


def collection_name(strategy: str, embedding: str) -> str:
    return f"policies-{strategy}-{embedding}".replace("/", "-")


def build_collection(client: Any, name: str, chunks: list[Chunk], embedder: Embedder) -> Any:
    """(Re)create a Chroma collection holding ``chunks``. Embeddings are computed here, so
    Chroma never downloads its own default model."""
    existing = {c.name if hasattr(c, "name") else str(c) for c in client.list_collections()}
    if name in existing:
        client.delete_collection(name)
    collection = client.create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embedder.embed_documents([c.text for c in chunks]),
        metadatas=[
            {"clause_id": c.clause_id, "clause_ids": ",".join(c.clause_ids), "source": c.source}
            for c in chunks
        ],
    )
    return collection


class Retriever:
    def __init__(self, collection: Any, embedder: Embedder) -> None:
        self.collection = collection
        self.embedder = embedder

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        n = min(k, self.collection.count())
        if n == 0:
            return []
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[RetrievedChunk] = []
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            hits.append(
                RetrievedChunk(
                    clause_id=str(meta["clause_id"]),
                    clause_ids=tuple(str(meta["clause_ids"]).split(",")),
                    source=str(meta["source"]),
                    text=str(doc),
                    score=1.0 - float(dist),
                )
            )
        return hits


def open_retriever(
    strategy: ChunkStrategy | None = None,
    embedding: str | None = None,
    persist_dir: Path = CHROMA_DIR,
    rebuild: bool = False,
) -> Retriever:
    """Open the persistent index, building it from ``data/policies`` if it is missing."""
    strategy = strategy or env("RAG_CHUNKING", DEFAULT_CHUNKING)  # type: ignore[assignment]
    embedding = embedding or env("RAG_EMBEDDING", DEFAULT_EMBEDDING)
    if embedding not in EMBEDDING_MODELS:
        raise ValueError(f"unknown embedding {embedding!r}; choose from {list(EMBEDDING_MODELS)}")
    assert strategy is not None
    embedder = SentenceTransformerEmbedder(embedding)
    client = chromadb.PersistentClient(path=str(persist_dir))
    name = collection_name(strategy, embedding)
    names = {c.name if hasattr(c, "name") else str(c) for c in client.list_collections()}
    if rebuild or name not in names:
        chunks = make_chunks(load_policy_docs(), strategy)
        collection = build_collection(client, name, chunks, embedder)
    else:
        collection = client.get_collection(name, embedding_function=None)
    return Retriever(collection, embedder)
