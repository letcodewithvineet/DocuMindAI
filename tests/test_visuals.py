import unittest

from documind.retrieval import Chunk, SearchResult
from documind.visuals import (
    VisualValidationError,
    build_visual_figure,
    parse_visual_analysis,
)


class VisualAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha beta beta and gamma."),
                score=0.9,
            ),
            SearchResult(
                Chunk("report.pdf", 2, "Alpha gamma."),
                score=0.8,
            ),
        ]

    def test_evidence_can_span_chunks_for_the_same_page(self):
        contexts = [
            SearchResult(
                Chunk("schedule.pdf", 1, "14 8:31 � 8:38 PM T59 Neural Nexus"),
                score=0.9,
            ),
            SearchResult(
                Chunk("schedule.pdf", 1, "Other unrelated page text."),
                score=0.8,
            ),
        ]
        payload = {
            "answer": "Neural Nexus is team T59.",
            "visualization": {
                "type": "comparison_table",
                "title": "Neural Nexus",
                "items": [
                    {
                        "label": "Team",
                        "value": "Neural Nexus",
                        "evidence": "14 8:31 – 8:38 PM T59 Neural Nexus",
                        "citations": [{"source": "schedule.pdf", "page": 1}],
                    }
                ],
            },
        }

        analysis = parse_visual_analysis(payload, contexts)

        self.assertEqual(analysis.visualization.items[0].value, "Neural Nexus")

    def test_numeric_visual_requires_retrieved_page_citations(self):
        payload = {
            "answer": "The two categories have document-supported values.",
            "visualization": {
                "type": "bar",
                "title": "Values by category",
                "items": [
                    {
                        "label": "Alpha",
                        "value": 4,
                        "evidence": "Alpha value 4.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "label": "Beta",
                        "value": 2,
                        "evidence": "Beta value 2.",
                        "citations": [{"source": "other.pdf", "page": 2}],
                    },
                ],
            },
        }

        chart_contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha value 4. Beta value 2."),
                score=0.9,
            )
        ]
        with self.assertRaisesRegex(VisualValidationError, "not retrieved"):
            parse_visual_analysis(payload, chart_contexts)

    def test_valid_bar_produces_interactive_plotly_figure(self):
        payload = {
            "answer": "The report lists two values.",
            "visualization": {
                "type": "bar",
                "title": "Values by category",
                "items": [
                    {
                        "label": "Alpha",
                        "value": 4,
                        "evidence": "Alpha count 4.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "label": "Beta",
                        "value": 2,
                        "evidence": "Beta count 2.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                ],
            },
        }

        chart_contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha count 4. Beta count 2."),
                score=0.9,
            )
        ]
        analysis = parse_visual_analysis(payload, chart_contexts)
        figure = build_visual_figure(analysis.visualization)

        self.assertEqual(list(figure.data[0].x), ["Alpha", "Beta"])
        self.assertEqual(list(figure.data[0].y), [4.0, 2.0])

    def test_bar_and_pie_accept_formatted_source_numbers(self):
        contexts = [
            SearchResult(
                Chunk(
                    "financials.pdf",
                    1,
                    "Revenue was ₹12,50,000, while operating costs were ₹8 lakh.",
                ),
                score=0.9,
            )
        ]
        items = [
            {
                "label": "Revenue",
                "value": 1_250_000,
                "evidence": "Revenue was ₹12,50,000",
                "citations": [{"source": "financials.pdf", "page": 1}],
            },
            {
                "label": "Operating costs",
                "value": 800_000,
                "evidence": "operating costs were ₹8 lakh.",
                "citations": [{"source": "financials.pdf", "page": 1}],
            },
        ]

        for kind in ("bar", "pie"):
            with self.subTest(kind=kind):
                analysis = parse_visual_analysis(
                    {
                        "answer": "The document provides both amounts.",
                        "visualization": {
                            "type": kind,
                            "title": "Revenue and operating costs",
                            "items": items,
                        },
                    },
                    contexts,
                )
                figure = build_visual_figure(analysis.visualization)

                if kind == "bar":
                    self.assertEqual(
                        list(figure.data[0].y), [1_250_000.0, 800_000.0]
                    )
                else:
                    self.assertEqual(
                        list(figure.data[0].values), [1_250_000.0, 800_000.0]
                    )

    def test_numeric_value_does_not_match_a_different_decimal(self):
        contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha count 4.5. Beta count 5."),
                score=0.9,
            )
        ]
        payload = {
            "answer": "The report lists two values.",
            "visualization": {
                "type": "bar",
                "title": "Values by category",
                "items": [
                    {
                        "label": "Alpha",
                        "value": 4,
                        "evidence": "Alpha count 4.5.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "label": "Beta",
                        "value": 5,
                        "evidence": "Beta count 5.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                ],
            },
        }

        with self.assertRaisesRegex(VisualValidationError, "must appear explicitly"):
            parse_visual_analysis(payload, contexts)

    def test_line_chart_requires_time_values(self):
        payload = {
            "answer": "The report contains two values.",
            "visualization": {
                "type": "line",
                "title": "Trend",
                "items": [
                    {
                        "label": "January",
                        "value": 4,
                        "evidence": "January sales were 4.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "label": "February",
                        "value": 5,
                        "evidence": "February sales were 5.",
                        "citations": [{"source": "report.pdf", "page": 2}],
                    },
                ],
            },
        }

        with self.assertRaisesRegex(VisualValidationError, "date or time"):
            parse_visual_analysis(payload, self.contexts)

    def test_timeline_renders_document_dates_and_events(self):
        contexts = [
            SearchResult(
                Chunk("schedule.pdf", 1, "18 December: Inauguration and development."),
                score=0.9,
            ),
            SearchResult(
                Chunk("schedule.pdf", 2, "19 December: Evaluation round two."),
                score=0.8,
            ),
        ]
        payload = {
            "answer": "The schedule lists two dated events.",
            "visualization": {
                "type": "timeline",
                "title": "Hackathon schedule",
                "items": [
                    {
                        "label": "Inauguration",
                        "value": "Inauguration and development",
                        "when": "18 December",
                        "evidence": "18 December: Inauguration and development.",
                        "citations": [{"source": "schedule.pdf", "page": 1}],
                    },
                    {
                        "label": "Evaluation round two",
                        "value": "Evaluation round two",
                        "when": "19 December",
                        "evidence": "19 December: Evaluation round two.",
                        "citations": [{"source": "schedule.pdf", "page": 2}],
                    },
                ],
            },
        }

        analysis = parse_visual_analysis(payload, contexts)
        figure = build_visual_figure(analysis.visualization)

        self.assertEqual(list(figure.data[0].x), ["18 December", "19 December"])

    def test_word_cloud_counts_terms_from_passages_not_model_values(self):
        payload = {
            "answer": "The retrieved passages contain recurring terms.",
            "visualization": {
                "type": "word_cloud",
                "title": "Terms in retrieved passages",
                "items": [],
            },
        }

        analysis = parse_visual_analysis(payload, self.contexts)

        self.assertEqual(
            {item.label: item.value for item in analysis.visualization.items},
            {"alpha": 2.0, "beta": 2.0, "gamma": 2.0},
        )
        self.assertEqual(
            {citation.page for citation in analysis.visualization.items[0].citations},
            {1, 2},
        )

    def test_graph_edges_must_reference_existing_nodes(self):
        payload = {
            "answer": "Two concepts are connected.",
            "visualization": {
                "type": "knowledge_graph",
                "title": "Concept relationships",
                "nodes": [
                    {
                        "id": "a",
                        "label": "Alpha",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "id": "b",
                        "label": "Beta",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                ],
                "edges": [
                    {
                        "from": "a",
                        "to": "missing",
                        "label": "related",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    }
                ],
            },
        }

        graph_contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha is related to Beta."),
                score=0.9,
            )
        ]
        with self.assertRaisesRegex(VisualValidationError, "invalid nodes"):
            parse_visual_analysis(payload, graph_contexts)

    def test_valid_knowledge_graph_renders_relationships(self):
        contexts = [
            SearchResult(
                Chunk("report.pdf", 1, "Alpha is related to Beta."),
                score=0.9,
            )
        ]
        payload = {
            "answer": "The report links two concepts.",
            "visualization": {
                "type": "knowledge_graph",
                "title": "Concept relationships",
                "nodes": [
                    {
                        "id": "a",
                        "label": "Alpha",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                    {
                        "id": "b",
                        "label": "Beta",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    },
                ],
                "edges": [
                    {
                        "from": "a",
                        "to": "b",
                        "label": "related",
                        "evidence": "Alpha is related to Beta.",
                        "citations": [{"source": "report.pdf", "page": 1}],
                    }
                ],
            },
        }

        analysis = parse_visual_analysis(payload, contexts)
        figure = build_visual_figure(analysis.visualization)

        self.assertEqual(len(figure.data), 2)
        self.assertEqual(list(figure.data[-1].text), ["Alpha", "Beta"])


if __name__ == "__main__":
    unittest.main()
