import unittest

from documind.documents import Page
from documind.retrieval import AtlasVectorStore, Chunk
from documind.storage import MongoStore


class FakeCursor(list):
    def sort(self, keys):
        records = list(self)
        for field, direction in reversed(keys):
            records.sort(
                key=lambda record: record.get(field, ""),
                reverse=direction < 0,
            )
        return FakeCursor(records)


class FakeCollection:
    def __init__(self):
        self.records = []
        self.search_indexes = []
        self.aggregate_pipeline = None
        self.aggregate_result = []

    def create_index(self, *_args, **_kwargs):
        return None

    def create_search_index(self, specification):
        definition = specification.document["definition"]
        self.search_indexes.append(
            {
                "name": specification.document["name"],
                "status": "READY",
                "queryable": True,
                "definition": definition,
            }
        )
        return specification.document["name"]

    def list_search_indexes(self, name=None):
        if name is None:
            return FakeCursor(self.search_indexes)
        return FakeCursor(
            index for index in self.search_indexes if index["name"] == name
        )

    def find(self, query, projection=None):
        matches = [
            record.copy()
            for record in self.records
            if all(record.get(key) == value for key, value in query.items())
        ]
        if projection:
            included = {key for key, value in projection.items() if value == 1}
            if included:
                matches = [
                    {key: value for key, value in record.items() if key in included}
                    for record in matches
                ]
        return FakeCursor(matches)

    def replace_one(self, query, replacement, upsert=False):
        for index, record in enumerate(self.records):
            if all(record.get(key) == value for key, value in query.items()):
                self.records[index] = replacement.copy()
                return
        if upsert:
            self.records.append(replacement.copy())

    def insert_one(self, record):
        new_record = record.copy()
        new_record["_id"] = str(len(self.records) + 1)
        self.records.append(new_record)

    def insert_many(self, records):
        self.records.extend(record.copy() for record in records)

    def count_documents(self, query, limit=0):
        count = sum(
            all(record.get(key) == value for key, value in query.items())
            for record in self.records
        )
        return min(count, limit) if limit else count

    def aggregate(self, pipeline):
        self.aggregate_pipeline = pipeline
        return FakeCursor(record.copy() for record in self.aggregate_result)

    def delete_many(self, query):
        self.records = [
            record
            for record in self.records
            if not all(record.get(key) == value for key, value in query.items())
        ]


class FakeDatabase:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        return self.collections.setdefault(name, FakeCollection())


class FakeAdmin:
    def command(self, _command):
        return {"ok": 1}


class FakeMongoClient:
    def __init__(self):
        self.admin = FakeAdmin()
        self.database = FakeDatabase()

    def __getitem__(self, _name):
        return self.database


class FakeEmbeddingModel:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **_kwargs):
        return [[1.0, 0.0, 0.0] for _ in texts]


class MongoStoreTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeMongoClient()
        self.store = MongoStore(
            "mongodb://test", "documind", "test-workspace", client=self.client
        )

    def test_documents_are_saved_and_loaded_with_page_metadata(self):
        expected = [Page(1, "First page"), Page(2, "Second page")]

        self.store.save_document("report.pdf", expected)

        self.assertEqual(self.store.load_documents(), {"report.pdf": expected})

    def test_saving_same_filename_replaces_existing_document(self):
        self.store.save_document("notes.txt", [Page(1, "Old text")])
        self.store.save_document("notes.txt", [Page(1, "New text")])

        self.assertEqual(
            self.store.load_documents(), {"notes.txt": [Page(1, "New text")]}
        )

    def test_builds_vector_index_and_persists_embeddings_in_atlas(self):
        vector_store = AtlasVectorStore(self.store, model=FakeEmbeddingModel())
        chunks = [Chunk("report.pdf", 2, "Evidence on page two.")]

        self.assertEqual(vector_store.index(chunks), 1)
        collection = self.client.database["document_chunks"]
        self.assertEqual(len(collection.search_indexes), 1)
        self.assertEqual(
            collection.search_indexes[0]["definition"]["fields"][0]["numDimensions"],
            3,
        )
        self.assertTrue(self.store.has_search_chunks())
        self.assertEqual(collection.records[0]["embedding"], [1.0, 0.0, 0.0])

    def test_atlas_search_filters_by_workspace_and_returns_page_citations(self):
        vector_store = AtlasVectorStore(self.store, model=FakeEmbeddingModel())
        chunk = Chunk("report.pdf", 3, "The answer is on page three.")
        vector_store.index([chunk])
        collection = self.client.database["document_chunks"]
        collection.aggregate_result = [
            {
                "source": chunk.source,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "score": 0.91,
            }
        ]

        results = vector_store.search("Where is the answer?")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk, chunk)
        self.assertAlmostEqual(results[0].score, 0.91)
        vector_stage = collection.aggregate_pipeline[0]["$vectorSearch"]
        self.assertEqual(vector_stage["filter"], {"workspace_id": "test-workspace"})
        self.assertEqual(vector_stage["index"], "documind_vector_index")

    def test_saving_document_invalidates_workspace_vectors(self):
        self.store.replace_chunks(
            [Chunk("notes.txt", 1, "Old content")],
            [[0.1, 0.2, 0.3]],
        )
        self.assertTrue(self.store.has_search_chunks())

        self.store.save_document("notes.txt", [Page(1, "Updated content")])

        self.assertFalse(self.store.has_search_chunks())

    def test_chat_history_is_persisted_and_cleared_with_workspace(self):
        messages = [
            {"role": "user", "content": "Summarize this."},
            {
                "role": "assistant",
                "content": "Summary unavailable.",
                "error": True,
                "fallback": "Extractive fallback.",
            },
        ]
        for message in messages:
            self.store.append_chat_message(message)

        self.assertEqual(self.store.load_chat_history(), messages)
        self.store.clear_chat_history()
        self.assertEqual(self.store.load_chat_history(), [])
        for message in messages:
            self.store.append_chat_message(message)
        self.store.clear_workspace()
        self.assertEqual(self.store.load_chat_history(), [])
        self.assertEqual(self.store.load_documents(), {})

    def test_invalid_chat_message_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid role"):
            self.store.append_chat_message({"role": "system", "content": "invalid"})


if __name__ == "__main__":
    unittest.main()
