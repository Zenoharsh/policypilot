"""Retrieval quality smoke test with the real embedding model (downloads it on first run).

Skip locally with ``pytest -m "not embeddings"``.
"""

from __future__ import annotations

import chromadb
import pytest

from rag.chunking import load_policy_docs, make_chunks
from rag.embeddings import SentenceTransformerEmbedder
from rag.retriever import (
    DEFAULT_CHUNKING,
    DEFAULT_EMBEDDING,
    Retriever,
    build_collection,
    collection_name,
)

pytestmark = pytest.mark.embeddings


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    embedder = SentenceTransformerEmbedder(DEFAULT_EMBEDDING)
    chunks = make_chunks(load_policy_docs(), DEFAULT_CHUNKING)
    client = chromadb.EphemeralClient()
    name = collection_name(DEFAULT_CHUNKING, DEFAULT_EMBEDDING) + "-test"
    return Retriever(build_collection(client, name, chunks, embedder), embedder)


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("How many earned leave days can I carry over?", "LEAVE-3.2"),
        ("Can I take earned leave while on probation?", "LEAVE-2.2"),
        ("What is the notice period for a G4 employee?", "EXIT-1.1"),
        ("How much is the hotel limit per night?", "TRAVEL-2.2"),
        ("How long is paternity leave?", "PARENTAL-1.2"),
    ],
)
def test_known_question_returns_clause_in_top_3(
    retriever: Retriever, question: str, clause: str
) -> None:
    hits = retriever.search(question, k=3)
    assert clause in {cid for h in hits for cid in h.clause_ids}, [h.clause_id for h in hits]


def test_scores_are_sorted_and_bounded(retriever: Retriever) -> None:
    hits = retriever.search("work from home days", k=4)
    scores = [h.score for h in hits]
    assert len(hits) == 4 and scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)
