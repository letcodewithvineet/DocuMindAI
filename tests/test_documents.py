import unittest
from unittest.mock import patch

from documind.documents import DocumentLoadError, Page, load_document
from documind.gemini import GeminiConfigurationError, GeminiService
from documind.retrieval import chunk_pages


class DocumentLoadingTests(unittest.TestCase):
    def test_txt_is_loaded_with_page_one_metadata(self):
        pages = load_document("notes.TXT", b"alpha\nbeta")

        self.assertEqual(pages, [Page(page_number=1, text="alpha\nbeta")])

    def test_unsupported_format_is_rejected(self):
        with self.assertRaisesRegex(DocumentLoadError, "Unsupported file type"):
            load_document("notes.md", b"text")

    def test_non_utf8_text_is_reported(self):
        with self.assertRaisesRegex(DocumentLoadError, "Save the text file as UTF-8"):
            load_document("notes.txt", b"\xff")


class ChunkingTests(unittest.TestCase):
    def test_chunks_keep_source_page_and_overlap_words(self):
        pages = [Page(page_number=4, text="one two three four five six")]

        chunks = chunk_pages("report.pdf", pages, chunk_size=4, overlap=2)

        self.assertEqual(
            [(chunk.source, chunk.page_number, chunk.text) for chunk in chunks],
            [
                ("report.pdf", 4, "one two three four"),
                ("report.pdf", 4, "three four five six"),
            ],
        )

    def test_empty_pages_produce_no_chunks(self):
        self.assertEqual(chunk_pages("empty.pdf", [Page(1, " \n ")]), [])

    def test_invalid_chunk_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
            chunk_pages("report.pdf", [Page(1, "text")], chunk_size=2, overlap=2)


class GeminiConfigurationTests(unittest.TestCase):
    def test_missing_google_api_key_is_reported(self):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": ""}):
            with self.assertRaisesRegex(
                GeminiConfigurationError, "GOOGLE_API_KEY is not set"
            ):
                GeminiService()


if __name__ == "__main__":
    unittest.main()
