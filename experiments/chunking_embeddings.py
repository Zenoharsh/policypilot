"""Chunking x embedding experiment: recall@3 on a 20-question retrieval set.

For each question we know the clause that answers it. A hit means that clause is in one of
the top-3 retrieved chunks (for fixed-size chunks, any clause the chunk overlaps counts).

    python -m experiments.chunking_embeddings

Writes ``experiments/results.json`` and prints a Markdown table.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb

from rag.chunking import ChunkStrategy, all_clause_ids, load_policy_docs, make_chunks
from rag.embeddings import EMBEDDING_MODELS, SentenceTransformerEmbedder
from rag.retriever import Retriever, build_collection, collection_name

HERE = Path(__file__).resolve().parent
RETRIEVAL_SET = HERE / "retrieval_set.jsonl"
RESULTS_FILE = HERE / "results.json"
K = 3
STRATEGIES: tuple[ChunkStrategy, ...] = ("fixed", "section")


@dataclass(frozen=True)
class Result:
    chunking: str
    embedding: str
    n_chunks: int
    recall_at_3: float
    mrr_at_3: float
    misses: list[str]
    index_seconds: float


def load_questions() -> list[dict[str, str]]:
    with RETRIEVAL_SET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run() -> list[Result]:
    docs = load_policy_docs()
    questions = load_questions()
    known = all_clause_ids(docs)
    unknown = {q["clause_id"] for q in questions} - known
    if unknown:
        raise SystemExit(f"retrieval set refers to unknown clauses: {sorted(unknown)}")

    client = chromadb.EphemeralClient()
    results: list[Result] = []
    for embedding in EMBEDDING_MODELS:
        embedder = SentenceTransformerEmbedder(embedding)
        for strategy in STRATEGIES:
            chunks = make_chunks(docs, strategy)
            t0 = time.perf_counter()
            collection = build_collection(
                client, collection_name(strategy, embedding), chunks, embedder
            )
            index_seconds = time.perf_counter() - t0
            retriever = Retriever(collection, embedder)
            hits, reciprocal_ranks, misses = 0, 0.0, []
            for q in questions:
                ranked = retriever.search(q["question"], k=K)
                rank = next(
                    (i + 1 for i, h in enumerate(ranked) if q["clause_id"] in h.clause_ids), None
                )
                if rank is None:
                    misses.append(f"{q['clause_id']}: {q['question']}")
                else:
                    hits += 1
                    reciprocal_ranks += 1.0 / rank
            results.append(
                Result(
                    chunking="fixed-500" if strategy == "fixed" else "by-section",
                    embedding=embedding,
                    n_chunks=len(chunks),
                    recall_at_3=hits / len(questions),
                    mrr_at_3=reciprocal_ranks / len(questions),
                    misses=misses,
                    index_seconds=round(index_seconds, 2),
                )
            )
    return results


def to_markdown(results: list[Result]) -> str:
    lines = [
        "| Chunking | Embedding | Chunks | Recall@3 | MRR@3 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.chunking} | {r.embedding} | {r.n_chunks} | "
            f"{r.recall_at_3:.2f} | {r.mrr_at_3:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    results = run()
    RESULTS_FILE.write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8"
    )
    print(to_markdown(results))
    for r in results:
        for miss in r.misses:
            print(f"  miss [{r.chunking} / {r.embedding}] {miss}")


if __name__ == "__main__":
    main()
