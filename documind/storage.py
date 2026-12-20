from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from documind.documents import Page

if TYPE_CHECKING:
    from documind.retrieval import Chunk

VECTOR_INDEX_NAME = "documind_vector_index"


class MongoStoreError(RuntimeError):
    """Raised when MongoDB cannot be configured or accessed."""


class MongoStore:
    def __init__(
        self,
        uri: str,
        database_name: str = "documind",
        workspace_id: str = "default",
        client: Any = None,
    ):
        if not uri and client is None:
            raise MongoStoreError("MONGODB_URI is not configured.")
        if not database_name.strip() or not workspace_id.strip():
            raise MongoStoreError(
                "MONGODB_DATABASE and DOCUMIND_WORKSPACE_ID must not be empty."
            )

        try:
            from pymongo import ASCENDING, MongoClient

            if client is None:
                client = MongoClient(
                    uri,
                    appname="DocuMindAI",
                    serverSelectionTimeoutMS=5000,
                )

            client.admin.command("ping")
            database = client[database_name]
            self._documents = database["documents"]
            self._messages = database["chat_messages"]
            self._chunks = database["document_chunks"]
            self._searches = database["searches"]
            self._documents.create_index(
                [("workspace_id", ASCENDING), ("filename", ASCENDING)],
                unique=True,
            )
            self._messages.create_index(
                [("workspace_id", ASCENDING), ("created_at", ASCENDING)]
            )
            self._chunks.create_index(
                [("workspace_id", ASCENDING), ("chunk_number", ASCENDING)],
                unique=True,
            )
            self._searches.create_index(
                [("workspace_id", ASCENDING), ("created_at", ASCENDING)]
            )
        except ImportError as exc:
            raise MongoStoreError(
                "The MongoDB driver is missing. Install the project requirements."
            ) from exc
        except Exception as exc:
            raise MongoStoreError(
                "Could not connect to MongoDB. Check MONGODB_URI, Atlas Network "
                "Access, and database-user permissions."
            ) from exc

        self._client = client
        self.workspace_id = workspace_id

    def load_documents(self) -> dict[str, list[Page]]:
        try:
            records = self._documents.find(
                {"workspace_id": self.workspace_id},
                {"_id": 0, "filename": 1, "pages": 1},
            )
            return {
                record["filename"]: [
                    Page(
                        page_number=int(page["page_number"]),
                        text=str(page["text"]),
                    )
                    for page in record["pages"]
                ]
                for record in records
            }
        except Exception as exc:
            raise MongoStoreError(
                "Could not load saved documents from MongoDB."
            ) from exc

    def save_document(self, filename: str, pages: list[Page]) -> None:
        record = {
            "workspace_id": self.workspace_id,
            "filename": filename,
            "pages": [
                {"page_number": page.page_number, "text": page.text} for page in pages
            ],
            "updated_at": datetime.now(timezone.utc),
        }
        try:
            self._chunks.delete_many({"workspace_id": self.workspace_id})
            self._documents.replace_one(
                {"workspace_id": self.workspace_id, "filename": filename},
                record,
                upsert=True,
            )
        except Exception as exc:
            raise MongoStoreError(
                "Could not save this document to MongoDB; it was not added to "
                "the workspace."
            ) from exc

    def ensure_vector_index(self, dimensions: int) -> None:
        if dimensions < 1:
            raise ValueError("Vector dimensions must be greater than zero.")
        try:
            from pymongo.operations import SearchIndexModel

            existing = list(self._chunks.list_search_indexes(VECTOR_INDEX_NAME))
            if existing:
                return
            self._chunks.create_search_index(
                SearchIndexModel(
                    {
                        "fields": [
                            {
                                "type": "vector",
                                "path": "embedding",
                                "numDimensions": dimensions,
                                "similarity": "cosine",
                            },
                            {"type": "filter", "path": "workspace_id"},
                        ]
                    },
                    name=VECTOR_INDEX_NAME,
                    type="vectorSearch",
                )
            )
        except Exception as exc:
            raise MongoStoreError(
                "Could not create the Atlas Vector Search index. Confirm this is a "
                "MongoDB Atlas cluster with Search enabled and that the database "
                "user can manage search indexes."
            ) from exc

    def replace_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each document chunk must have one embedding vector.")

        records = [
            {
                "workspace_id": self.workspace_id,
                "chunk_number": number,
                "source": chunk.source,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "embedding": [float(value) for value in embedding],
                "created_at": datetime.now(timezone.utc),
            }
            for number, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        try:
            self._chunks.delete_many({"workspace_id": self.workspace_id})
            if records:
                self._chunks.insert_many(records)
        except Exception as exc:
            raise MongoStoreError(
                "Could not replace the Atlas document vectors. Rebuild the vector "
                "index after checking the MongoDB connection."
            ) from exc

    def has_search_chunks(self) -> bool:
        try:
            return (
                self._chunks.count_documents(
                    {"workspace_id": self.workspace_id},
                    limit=1,
                )
                > 0
            )
        except Exception as exc:
            raise MongoStoreError(
                "Could not check the Atlas vector collection."
            ) from exc

    def vector_index_ready(self) -> bool:
        try:
            indexes = list(self._chunks.list_search_indexes(VECTOR_INDEX_NAME))
            return bool(
                indexes
                and indexes[0].get("status") == "READY"
                and indexes[0].get("queryable", True)
            )
        except Exception as exc:
            raise MongoStoreError(
                "Could not check Atlas Vector Search index status."
            ) from exc

    def search_chunks(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": [float(value) for value in query_vector],
                    "numCandidates": max(top_k * 10, 100),
                    "limit": top_k,
                    "filter": {"workspace_id": self.workspace_id},
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "source": 1,
                    "page_number": 1,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        try:
            return list(self._chunks.aggregate(pipeline))
        except Exception as exc:
            raise MongoStoreError(
                "Atlas Vector Search failed. Confirm the documind_vector_index is "
                "ACTIVE and the MongoDB connection is available."
            ) from exc

    def load_chat_history(self) -> list[dict[str, Any]]:
        try:
            records = self._messages.find(
                {"workspace_id": self.workspace_id},
                {
                    "_id": 0,
                    "role": 1,
                    "content": 1,
                    "error": 1,
                    "fallback": 1,
                    "sources": 1,
                },
            ).sort([("created_at", 1), ("_id", 1)])
            return [
                {
                    "role": record["role"],
                    "content": record["content"],
                    **({"error": True} if record.get("error") else {}),
                    **(
                        {
                            "sources": [
                                [item["source"], int(item["page"])]
                                for item in record["sources"]
                            ]
                        }
                        if record.get("sources")
                        else {}
                    ),
                    **(
                        {"fallback": record["fallback"]}
                        if record.get("fallback")
                        else {}
                    ),
                }
                for record in records
            ]
        except Exception as exc:
            raise MongoStoreError(
                "Could not load saved chat history from MongoDB."
            ) from exc

    def append_chat_message(self, message: dict[str, Any]) -> None:
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("A chat message must have a valid role and text content.")

        record = {
            "workspace_id": self.workspace_id,
            "role": role,
            "content": content,
            "created_at": datetime.now(timezone.utc),
        }
        if message.get("error"):
            record["error"] = True
        if message.get("fallback"):
            record["fallback"] = message["fallback"]
        if message.get("sources"):
            record["sources"] = [
                {"source": source, "page": int(page)}
                for source, page in message["sources"]
            ]
        try:
            self._messages.insert_one(record)
        except Exception as exc:
            raise MongoStoreError(
                "Could not save chat history to MongoDB; the message was not saved."
            ) from exc

    def save_search(
        self,
        question: str,
        results: list[dict[str, Any]],
        answer: str = "",
    ) -> None:
        record = {
            "workspace_id": self.workspace_id,
            "question": question,
            "results": results,
            "answer": answer,
            "created_at": datetime.now(timezone.utc),
        }
        try:
            self._searches.insert_one(record)
        except Exception as exc:
            raise MongoStoreError(
                "Could not save search activity to MongoDB."
            ) from exc

    def clear_workspace(self) -> None:
        try:
            self._documents.delete_many({"workspace_id": self.workspace_id})
            self._chunks.delete_many({"workspace_id": self.workspace_id})
            self._searches.delete_many({"workspace_id": self.workspace_id})
            self.clear_chat_history()
        except Exception as exc:
            raise MongoStoreError(
                "Could not clear the saved workspace from MongoDB."
            ) from exc

    def clear_chat_history(self) -> None:
        try:
            self._messages.delete_many({"workspace_id": self.workspace_id})
        except Exception as exc:
            raise MongoStoreError(
                "Could not clear saved chat history from MongoDB."
            ) from exc

    def close(self) -> None:
        self._client.close()
