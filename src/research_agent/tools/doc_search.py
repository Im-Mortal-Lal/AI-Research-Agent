"""FAISS document retriever with deterministic local embeddings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.tools import tool
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from research_agent.config import get_settings

CHUNK_SIZE = 480
CHUNK_OVERLAP = 80


@dataclass
class Chunk:
    source: str
    chunk_id: int
    text: str


def _split_text(text: str, source: str) -> list[Chunk]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    chunks: list[Chunk] = []
    start = 0
    chunk_id = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + CHUNK_SIZE)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(Chunk(source=source, chunk_id=chunk_id, text=piece))
            chunk_id += 1
        if end >= len(cleaned):
            break
        start = max(0, end - CHUNK_OVERLAP)
    return chunks


def load_corpus(docs_dir: Path | None = None) -> list[Chunk]:
    docs_dir = docs_dir or get_settings().docs_dir
    chunks: list[Chunk] = []
    if not docs_dir.exists():
        return chunks
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(_split_text(path.read_text(encoding="utf-8"), path.name))
    return chunks


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
        self.svd: TruncatedSVD | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        n_features = matrix.shape[1]
        n_samples = matrix.shape[0]
        n_components = min(64, n_features - 1, n_samples - 1)
        if n_components >= 2:
            self.svd = TruncatedSVD(n_components=n_components, random_state=0)
            dense = self.svd.fit_transform(matrix)
        else:
            dense = matrix.toarray()
        return normalize(np.asarray(dense, dtype=np.float32), norm="l2")

    def transform(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        if self.svd is not None:
            dense = self.svd.transform(matrix)
        else:
            dense = matrix.toarray()
        return normalize(np.asarray(dense, dtype=np.float32), norm="l2")


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.fit_transform(texts)


class DocumentIndex:
    def __init__(self, docs_dir: Path | None = None, embeddings: str | None = None) -> None:
        settings = get_settings()
        self.docs_dir = docs_dir or settings.docs_dir
        self.embeddings_name = embeddings or settings.doc_embeddings
        self.chunks = load_corpus(self.docs_dir)
        self.embedder: Any
        self.index: faiss.IndexFlatIP | None = None
        self._build()

    def _make_embedder(self) -> Any:
        if self.embeddings_name == "sentence-transformers":
            try:
                return SentenceTransformerEmbedder()
            except Exception:
                return TfidfEmbedder()
        return TfidfEmbedder()

    def _build(self) -> None:
        self.embedder = self._make_embedder()
        if not self.chunks:
            self.index = None
            return
        vectors = self.embedder.fit_transform([chunk.text for chunk in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        if not query.strip() or self.index is None or not self.chunks:
            return []
        k = max(1, min(k, len(self.chunks)))
        vector = self.embedder.transform([query])
        scores, ids = self.index.search(vector, k)
        hits = []
        for score, idx in zip(scores[0], ids[0], strict=False):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            hits.append(
                {
                    "source": chunk.source,
                    "chunk_id": chunk.chunk_id,
                    "score": float(score),
                    "text": chunk.text,
                    "citation": f"{chunk.source}#chunk-{chunk.chunk_id}",
                }
            )
        return hits


@lru_cache(maxsize=1)
def get_index() -> DocumentIndex:
    return DocumentIndex()


def reset_index_cache() -> None:
    get_index.cache_clear()


def run_doc_search(query: str, k: int = 4) -> dict:
    query = (query or "").strip()
    if not query:
        return {
            "ok": False,
            "empty": True,
            "error": "empty retrieval query",
            "results": [],
        }
    try:
        hits = get_index().search(query, k=k)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "empty": True, "error": str(exc), "results": []}
    return {
        "ok": True,
        "empty": len(hits) == 0,
        "error": None if hits else "no documents matched the query",
        "results": hits,
    }


@tool("doc_search")
def doc_search(query: str, k: int = 4) -> str:
    """Search the bundled technical/research notes with FAISS.

    Uses deterministic local TF-IDF embeddings by default so retrieval works
    offline. Each hit includes a source citation such as filename#chunk-N.
    """
    return json.dumps(run_doc_search(query, k=k), ensure_ascii=False)
