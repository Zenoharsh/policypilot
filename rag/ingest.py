"""Build the persistent Chroma index: load -> chunk -> embed -> store.

python -m rag.ingest                       # default (winning) configuration
python -m rag.ingest --chunking fixed --embedding minilm
"""

from __future__ import annotations

import argparse

from rag.chunking import load_policy_docs, make_chunks
from rag.embeddings import EMBEDDING_MODELS
from rag.retriever import DEFAULT_CHUNKING, DEFAULT_EMBEDDING, open_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunking", choices=["fixed", "section"], default=DEFAULT_CHUNKING)
    parser.add_argument("--embedding", choices=sorted(EMBEDDING_MODELS), default=DEFAULT_EMBEDDING)
    args = parser.parse_args()

    docs = load_policy_docs()
    chunks = make_chunks(docs, args.chunking)
    retriever = open_retriever(args.chunking, args.embedding, rebuild=True)
    print(
        f"Indexed {len(docs)} documents as {len(chunks)} '{args.chunking}' chunks "
        f"with {retriever.embedder.name} ({retriever.collection.count()} vectors)."
    )


if __name__ == "__main__":
    main()
