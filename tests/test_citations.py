import unittest

from documind.retrieval import Chunk, SearchResult, cited_sources


class CitedSourcesTests(unittest.TestCase):
    def test_only_answer_citations_backed_by_retrieval_are_returned(self):
        results = [
            SearchResult(Chunk("Discharge Summary.pdf", 2, "Lab result"), 0.9),
            SearchResult(Chunk("Proposal.pdf", 3, "Unrelated"), 0.7),
        ]
        answer = (
            "The laboratory findings are documented "
            "[Discharge Summary.pdf, p. 2]."
        )

        self.assertEqual(
            cited_sources(answer, results),
            [("Discharge Summary.pdf", 2)],
        )

    def test_citations_are_deduplicated_in_answer_order(self):
        results = [
            SearchResult(Chunk("Summary.pdf", 2, "First"), 0.9),
            SearchResult(Chunk("Summary.pdf", 3, "Second"), 0.8),
        ]
        answer = (
            "[Summary.pdf, p. 3], [Summary.pdf, p. 2], "
            "[Summary.pdf, p. 3]"
        )

        self.assertEqual(
            cited_sources(answer, results),
            [("Summary.pdf", 3), ("Summary.pdf", 2)],
        )


if __name__ == "__main__":
    unittest.main()
