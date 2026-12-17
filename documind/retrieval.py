from dataclasses import dataclass
from typing import Iterable

from documind.documents import Page


@dataclass(frozen=True)
class Chunk:
    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def chunk_pages(
    source: str,
    pages: Iterable[Page],
    chunk_size: int = 180,
    overlap: int = 30,
) -> list[Chunk]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for page in pages:
        words = page.text.split()
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size])
            if text:
                chunks.append(
                    Chunk(source=source, page_number=page.page_number, text=text)
                )
            if start + chunk_size >= len(words):
                break
    return chunks


class VectorStore:
    """Exact cosine-similarity search using local embeddings and FAISS."""

    def __init__(self, chunks: list[Chunk], model_name: str = "all-MiniLM-L6-v2"):
        if not chunks:
            raise ValueError("At least one non-empty document chunk is required.")

        try:
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Vector search dependencies are missing. Install requirements.txt."
            ) from exc

        self.chunks = chunks
        self._np = np
        try:
            self._model = SentenceTransformer(model_name, device="cpu")
            vectors = self._model.encode(
                [chunk.text for chunk in chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(vectors, dtype="float32")
            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(vectors)
        except Exception as exc:
            raise RuntimeError(
                "Could not load the local embedding model or build the FAISS index. "
                "Check the model download, available memory, and installed dependencies."
            ) from exc

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        try:
            query_vector = self._model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_vector = self._np.asarray(query_vector, dtype="float32")
            scores, indices = self._index.search(
                query_vector, min(top_k, len(self.chunks))
            )
        except Exception as exc:
            raise RuntimeError(
                "Local embedding search failed. Try rebuilding the index."
            ) from exc
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(score))
            for score, index in zip(scores[0], indices[0])
            if 0 <= int(index) < len(self.chunks)
        ]
