"""Embedding models behind one small interface, so they can be swapped and compared."""

from __future__ import annotations

from typing import Any, Protocol

EMBEDDING_MODELS: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}

# BGE v1.5 retrieves better when short queries carry this instruction (passages do not).
QUERY_INSTRUCTIONS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model. Vectors are L2-normalised (cosine == dot)."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, keep it lazy

        self.name = EMBEDDING_MODELS.get(model, model)
        self._model: Any = SentenceTransformer(self.name, device="cpu")
        self._query_prefix = QUERY_INSTRUCTIONS.get(self.name, "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([self._query_prefix + text], normalize_embeddings=True)[0]
        return list(map(float, vector))
