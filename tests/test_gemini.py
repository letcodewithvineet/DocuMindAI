import json
import unittest
from unittest.mock import Mock, patch

from documind.gemini import GeminiService, _friendly_error
from documind.retrieval import Chunk, SearchResult, retrieval_count_for_question


class GeminiErrorMappingTests(unittest.TestCase):
    def test_api_error_code_identifies_model_access_problem(self):
        class ApiError(Exception):
            code = 404
            status = "NOT_FOUND"

        message = str(_friendly_error(ApiError("private response details")))

        self.assertIn("configured model", message)
        self.assertNotIn("private response details", message)

    def test_quota_status_is_actionable(self):
        class ApiError(Exception):
            code = 429
            status = "RESOURCE_EXHAUSTED"

        self.assertIn("quota or rate limit", str(_friendly_error(ApiError())))

    def test_invalid_request_status_is_not_reported_as_network_error(self):
        class ApiError(Exception):
            code = 400
            status = "INVALID_ARGUMENT"

        self.assertIn("rejected the request", str(_friendly_error(ApiError())))

    def test_unknown_error_includes_safe_diagnostic_type(self):
        class UnexpectedResponse(Exception):
            pass

        message = str(_friendly_error(UnexpectedResponse("do not expose this")))

        self.assertIn("UnexpectedResponse", message)
        self.assertNotIn("do not expose this", message)


class GroundedAnswerPromptTests(unittest.TestCase):
    def test_partial_roster_answers_use_listed_team_leaders(self):
        service = object.__new__(GeminiService)
        context = SearchResult(
            Chunk(
                source="panel_schedule.pdf",
                page_number=1,
                text="TEAM NAME TEAM LEADER Parul Rangers Gadhiya Bhakti RanchhodBhai",
            ),
            score=0.8,
        )

        with patch.object(
            service, "_generate", return_value="Supported answer."
        ) as generate:
            answer = service.answer("Team members", [context])

        self.assertEqual(answer, "Supported answer.")
        prompt = generate.call_args.args[0]
        self.assertIn("provide that supported information", prompt)
        self.assertIn("does not provide the full member rosters", prompt)
        self.assertIn("[panel_schedule.pdf, p. 1]", prompt)


class RetrievalCountTests(unittest.TestCase):
    def test_list_questions_retrieve_more_context(self):
        self.assertEqual(retrieval_count_for_question("Team members"), 10)
        self.assertEqual(retrieval_count_for_question("Who are all the team names?"), 10)

    def test_specific_questions_keep_default_context_size(self):
        self.assertEqual(retrieval_count_for_question("When does the event start?"), 5)


class VisualGenerationTests(unittest.TestCase):
    def test_visual_request_validates_structured_citations_and_type(self):
        service = object.__new__(GeminiService)
        contexts = [
            SearchResult(
                Chunk("sales.pdf", 1, "Sales were 12 in January."),
                score=0.9,
            ),
            SearchResult(
                Chunk("sales.pdf", 2, "Sales were 15 in February."),
                score=0.8,
            ),
        ]
        response = {
            "answer": "Sales increased from January to February.",
            "visualization": {
                "type": "line",
                "title": "Monthly sales",
                "items": [
                    {
                        "label": "January",
                        "value": 12,
                        "when": "January",
                        "evidence": "Sales were 12 in January.",
                        "citations": [{"source": "sales.pdf", "page": 1}],
                    },
                    {
                        "label": "February",
                        "value": 15,
                        "when": "February",
                        "evidence": "Sales were 15 in February.",
                        "citations": [{"source": "sales.pdf", "page": 2}],
                    },
                ],
            },
        }

        with patch.object(
            service, "_generate_json", return_value=json.dumps(response)
        ) as generate:
            analysis = service.visualize(
                "Show monthly sales", contexts, preferred_type="line"
            )

        self.assertEqual(analysis.visualization.kind, "line")
        self.assertEqual(len(analysis.visualization.items), 2)
        self.assertIn("Use the requested visualization type 'line'", generate.call_args.args[0])

    def test_json_generation_strips_markdown_fences(self):
        service = object.__new__(GeminiService)
        service.model = "test-model"
        service._client = Mock()
        service._client.models.generate_content.return_value = Mock(
            text='```json\n{"ok": true}\n```'
        )

        result = service._generate_json("prompt")

        self.assertEqual(json.loads(result), {"ok": True})


if __name__ == "__main__":
    unittest.main()
