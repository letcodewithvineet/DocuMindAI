from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, TYPE_CHECKING

from documind.documents import Page

if TYPE_CHECKING:
    from documind.storage import MongoStore

LIST_QUERY_TERMS = {
    "all",
    "each",
    "every",
    "list",
    "member",
    "members",
    "names",
    "team",
    "teams",
}


@dataclass(frozen=True)
class Chunk:
    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def cited_sources(answer: str, results: Iterable[SearchResult]) -> list[tuple[str, int]]:
    """Return unique citations used in the answer that are backed by retrieval."""
    retrieved = {
        (result.chunk.source, result.chunk.page_number)
        for result in results
    }
    citations: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for source, page in re.findall(r"\[([^\[\]]+?), p\. (\d+)\]", answer):
        citation = (source.strip(), int(page))
        if citation in retrieved and citation not in seen:
            citations.append(citation)
            seen.add(citation)
    return citations


def cited_source_footer(answer: str, results: Iterable[SearchResult]) -> str:
    citations = cited_sources(answer, results)
    if not citations:
        return ""
    return "Sources: " + "; ".join(
        f"[{source}, p. {page}]" for source, page in citations
    )


def retrieval_count_for_question(question: str) -> int:
    words = set(re.findall(r"\b[a-z]+\b", question.casefold()))
    return 10 if words & LIST_QUERY_TERMS else 5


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


class AtlasVectorStore:
    """Generate embeddings in the app and persist/search them in Atlas."""

    def __init__(
        self,
        mongo_store: MongoStore,
        model_name: str = "all-MiniLM-L6-v2",
        model=None,
    ):
        self._mongo_store = mongo_store
        self._model_name = model_name
        self._model = model
        self._index_ensured = False

    def index(self, chunks: list[Chunk]) -> int:
        if not chunks:
            raise ValueError("At least one non-empty document chunk is required.")

        model = self._get_model()
        try:
            vectors = model.encode(
                [chunk.text for chunk in chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = vectors.tolist() if hasattr(vectors, "tolist") else vectors
            self._mongo_store.replace_chunks(chunks, vectors)
        except Exception as exc:
            if isinstance(exc, (RuntimeError, ValueError)):
                raise
            raise RuntimeError(
                "Could not embed and save document chunks to Atlas. Check the "
                "embedding model and MongoDB connection, then retry."
            ) from exc
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        try:
            model = self._get_model()
            vector = model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vector = vector.tolist() if hasattr(vector, "tolist") else vector
            records = self._mongo_store.search_chunks(vector[0], top_k)
        except Exception as exc:
            if isinstance(exc, (RuntimeError, ValueError)):
                raise
            raise RuntimeError(
                "Atlas Vector Search failed. Confirm the Atlas vector index is "
                "ACTIVE and the MongoDB connection is available, then retry."
            ) from exc

        return [
            SearchResult(
                chunk=Chunk(
                    source=record["source"],
                    page_number=int(record["page_number"]),
                    text=record["text"],
                ),
                score=float(record["score"]),
            )
            for record in records
        ]

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name, device="cpu")
            except ImportError as exc:
                raise RuntimeError(
                    "Sentence Transformers is missing. Install the project requirements."
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    "Could not load the local embedding model. Check the model "
                    "download and available memory."
                ) from exc

        if not self._index_ensured:
            dimensions = self._model.get_sentence_embedding_dimension()
            if not isinstance(dimensions, int) or dimensions < 1:
                raise RuntimeError("The embedding model returned an invalid dimension.")
            self._mongo_store.ensure_vector_index(dimensions)
            self._index_ensured = True
        return self._model
