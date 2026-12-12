import json
import tempfile
import unittest
from pathlib import Path

from rank_llm.analysis.response_analysis import ResponseAnalyzer
from rank_llm.cli.adapters import serialize_data
from rank_llm.data import DataWriter, InferenceInvocation, Query, Result


class TestResponseAnalyzer(unittest.TestCase):
    # create a list of mock Result objects
    def setUp(self):
        self.mock_results = [
            Result(
                query="Query 1",
                candidates=[],
                invocations_history=[
                    InferenceInvocation(
                        prompt="I will provide you with 3 passages: [1]Test, [2]Test, [3]Test",
                        response="[1] > [2] > [3]",
                        input_token_count=100,
                        output_token_count=50,
                        output_validation_regex='r"^\[\d+\]( > \[\d+\])*$"',
                        output_extraction_regex='r"\[(\d+)\]"',
                    ),
                    InferenceInvocation(
                        prompt="I will provide you with 2 passages: [1]Test, [2]Test",
                        response="[2] > [1]",
                        input_token_count=80,
                        output_token_count=40,
                        output_validation_regex='r"^\[\d+\]( > \[\d+\])*$"',
                        output_extraction_regex='r"\[(\d+)\]"',
                    ),
                ],
            ),
            Result(
                query="Query 2",
                candidates=[],
                invocations_history=[
                    InferenceInvocation(
                        prompt="I will provide you with 4 passages: [1]Test, [2]Test, [3]Test, [4]Test",
                        response="[4] > [3] > [2] > [1]",
                        input_token_count=120,
                        output_token_count=60,
                        output_validation_regex='r"^\[\d+\]( > \[\d+\])*$"',
                        output_extraction_regex='r"\[(\d+)\]"',
                    )
                ],
            ),
        ]

    def test_read_results_responses(self):
        analyzer = ResponseAnalyzer.from_inline_results(self.mock_results)
        (
            responses,
            num_passages,
            output_validation_regex,
            output_extraction_regex,
        ) = analyzer.read_results_responses()

        self.assertEqual(len(responses), 3, "Should have 3 responses")
        self.assertEqual(len(num_passages), 3, "Should have 3 num_passages")
        self.assertEqual(num_passages, [3, 2, 4], "Num passages should match expected values")
        self.assertEqual(
            output_validation_regex,
            self.mock_results[0].invocations_history[0].output_validation_regex,
        )
        self.assertEqual(
            output_extraction_regex,
            self.mock_results[0].invocations_history[0].output_extraction_regex,
        )

    def test_results_without_invocations(self):
        # A query without candidates is never sent to the model.
        empty = Result(query=Query(text="empty", qid="0"))
        expected = {"ok": 3, "wrong_format": 0, "repetition": 0, "missing_documents": 0}
        with tempfile.TemporaryDirectory() as directory:
            for name, results in {
                "last": [*self.mock_results, empty],
                "first": [empty, *self.mock_results],
            }.items():
                with self.subTest(empty=name):
                    counts = ResponseAnalyzer.from_inline_results(results).count_errors()
                    self.assertEqual(counts, expected)

                    path = Path(directory) / f"{name}.json"
                    with open(path, "w") as f:
                        json.dump(
                            [
                                {"invocations_history": [vars(i) for i in r.invocations_history]}
                                for r in results
                            ],
                            f,
                        )
                    counts = ResponseAnalyzer.from_stored_files([str(path)]).count_errors()
                    self.assertEqual(counts, expected)

    def test_only_results_without_invocations(self):
        empty = Result(query=Query(text="empty", qid="0"))
        for normalize in (False, True):
            counts = ResponseAnalyzer.from_inline_results([empty]).count_errors(normalize=normalize)
            self.assertEqual(
                counts, {"ok": 0, "wrong_format": 0, "repetition": 0, "missing_documents": 0}
            )


# RubricRanker-style selector calls: five documents, the model names a subset.
SELECTOR_PROMPT = "I will provide you with 5 documents: [1] a [2] b [3] c [4] d [5] e"
SELECTOR_VALIDATION = 'r"^\\[\\d+\\]( \\[\\d+\\])*$"'
SELECTOR_EXTRACTION = 'r"\\[(\\d+)\\]"'


def selector_results(responses, subset_selection=True, prompt=SELECTOR_PROMPT, num_candidates=None):
    return [
        Result(
            query=Query(text="q", qid=str(i)),
            invocations_history=[
                InferenceInvocation(
                    prompt=[{"role": "user", "content": prompt}],
                    response=response,
                    input_token_count=10,
                    output_token_count=2,
                    output_validation_regex=SELECTOR_VALIDATION,
                    output_extraction_regex=SELECTOR_EXTRACTION,
                    subset_selection=subset_selection,
                    num_candidates=num_candidates,
                )
            ],
        )
        for i, response in enumerate(responses)
    ]


class TestSubsetSelectionResponses(unittest.TestCase):
    """A selector's partial answer is complete, not missing documents (#498)."""

    RESPONSES = ["[3] [1]", "[5] [4] [3] [2] [1]", "[3] [3]", "[3] [9]", "3 and 1"]
    EXPECTED = {"ok": 2, "wrong_format": 2, "repetition": 1, "missing_documents": 0}

    def test_selector_calls(self):
        counts = ResponseAnalyzer.from_inline_results(
            selector_results(self.RESPONSES)
        ).count_errors()
        self.assertEqual(counts, self.EXPECTED)

    def test_same_answers_from_a_full_ranking_template(self):
        counts = ResponseAnalyzer.from_inline_results(
            selector_results(self.RESPONSES, subset_selection=False)
        ).count_errors()
        self.assertEqual(
            counts, {"ok": 1, "wrong_format": 1, "repetition": 0, "missing_documents": 3}
        )

    def test_recorded_window_size_ignores_example_ids_in_the_prompt(self):
        # A one-candidate window: the suffix's example ids would make the
        # prompt look like three candidates.
        prompt = "I will provide you with 1 documents: [1] a\n\nSelect, e.g. [2] [1] [4]."
        results = selector_results(["[1]", "[2]", "[4]"], prompt=prompt, num_candidates=1)
        counts = ResponseAnalyzer.from_inline_results(results).count_errors()
        self.assertEqual(
            counts, {"ok": 1, "wrong_format": 2, "repetition": 0, "missing_documents": 0}
        )

    def test_saved_files_carry_the_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            selector = Path(directory) / "selector.json"
            ranking = Path(directory) / "ranking.json"
            DataWriter(
                selector_results(self.RESPONSES, num_candidates=5)
            ).write_inference_invocations_history(str(selector))
            DataWriter(
                selector_results(self.RESPONSES, subset_selection=False)
            ).write_inference_invocations_history(str(ranking))
            calls = json.loads(selector.read_text())[0]["invocations_history"]
            self.assertIs(calls[0]["subset_selection"], True)
            self.assertEqual(calls[0]["num_candidates"], 5)
            # Files from full-ranking templates keep their old shape.
            calls = json.loads(ranking.read_text())[0]["invocations_history"]
            self.assertNotIn("subset_selection", calls[0])
            self.assertNotIn("num_candidates", calls[0])
            counts = ResponseAnalyzer.from_stored_files([str(selector)]).count_errors()
            self.assertEqual(counts, self.EXPECTED)
            counts = ResponseAnalyzer.from_stored_files([str(ranking)]).count_errors()
            self.assertEqual(counts["missing_documents"], 3)

    def test_cli_and_http_envelopes_carry_the_flag_only_when_set(self):
        (selector,) = serialize_data(selector_results(["[1]"]))
        (ranking,) = serialize_data(selector_results(["[1]"], subset_selection=False))
        self.assertIs(selector["invocations_history"][0]["subset_selection"], True)
        self.assertNotIn("subset_selection", ranking["invocations_history"][0])
        self.assertNotIn("num_candidates", ranking["invocations_history"][0])


if __name__ == "__main__":
    unittest.main()
