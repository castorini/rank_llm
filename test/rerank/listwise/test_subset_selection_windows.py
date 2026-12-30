"""Sliding windows for selector templates (`subset_selection: true`).

A selector names the candidates it keeps; the rest of the window is dropped.
The next window carries only the selection and takes in as many new candidates
as the window dropped, and the result holds only the last window's selection.
"""

import copy
import unittest
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from rank_llm.data import Candidate, Query, Request
from rank_llm.rerank.listwise.listwise_rankllm import ListwiseRankLLM
from rank_llm.rerank.listwise.singleturn_listwise_inference_handler import (
    SingleTurnListwiseInferenceHandler,
)
from rank_llm.scheduling import SlidingWindowScheduler

TEMPLATES = files("rank_llm.rerank.prompt_templates")


def rubric_template():
    with (TEMPLATES / "rubricranker_template.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_request(n):
    return Request(
        query=Query(text="q", qid="q1"),
        candidates=[
            Candidate(docid=f"d{i}", score=float(n - i), doc={"contents": f"doc {i}"})
            for i in range(n)
        ],
    )


def make_ranker(template, outputs, window_size=20, stride=10):
    """A ListwiseRankLLM whose model replies with `outputs`, one per window.

    Returns the ranker and a list that records each window as
    (start, end, docids in the window).
    """
    with patch.object(ListwiseRankLLM, "__abstractmethods__", frozenset()):
        ranker = object.__new__(ListwiseRankLLM)
    ranker._window_size, ranker._stride = window_size, stride
    ranker._scheduler = SlidingWindowScheduler(window_size, stride)
    ranker._use_alpha = False
    ranker._batch_size = 1
    ranker._inference_handler = SimpleNamespace(template=template)
    windows = []
    replies = iter(outputs)

    def create_prompt(result, start, end):
        windows.append((start, end, [c.docid for c in result.candidates[start:end]]))
        return "prompt", 1

    ranker.create_prompt = create_prompt
    ranker.run_llm = lambda prompt, current_window_size=None: (next(replies), 1)
    return ranker, windows


def docids(result):
    return [c.docid for c in result.candidates]


def ids(*numbers):
    return [f"d{i}" for i in numbers]


class SelectionWindowsTest(unittest.TestCase):
    """Each scenario runs through the sync and the batched (async) paths."""

    def run_both(self, outputs, n, rank_start=0, rank_end=None, **window):
        rank_end = n if rank_end is None else rank_end
        runs = {}
        for path in ("sync", "batched"):
            ranker, windows = make_ranker(rubric_template(), outputs, **window)
            request = make_request(n)
            if path == "sync":
                result = ranker.sliding_windows(request, rank_start, rank_end, rank_end)
            else:
                (result,) = ranker.sliding_windows_batched(
                    [request],
                    rank_start,
                    rank_end,
                    rank_end,
                    populate_invocations_history=True,
                )
            runs[path] = (result, windows)
        return runs

    def test_next_window_takes_in_as_many_new_candidates_as_were_dropped(self):
        # Window 20: six selected, so the next window holds 14 new candidates
        # and the six, in the model's order.
        outputs = ["[3] [1] [20] [5] [7] [9]"] + ["[1] [2]"] * 4 + ["[14] [3]"]
        for path, (result, windows) in self.run_both(outputs, 100).items():
            with self.subTest(path=path):
                self.assertEqual(
                    [(s, e) for s, e, _ in windows],
                    [(80, 100), (66, 86), (48, 68), (30, 50), (12, 32), (0, 14)],
                )
                self.assertEqual(windows[1][2], ids(*range(66, 80)) + ids(82, 80, 99, 84, 86, 88))
                for _, _, window in windows[:-1]:
                    self.assertEqual(len(window), 20)
                self.assertEqual(windows[-1][2], ids(*range(14)))
                # Only the last window's selection; nothing fills the slots.
                self.assertEqual(docids(result), ids(13, 2))
                self.assertEqual(len(result.invocations_history), 6)

    def test_each_call_is_recorded_as_a_selection(self):
        outputs = ["[3] [1] [20] [5] [7] [9]"] + ["[1] [2]"] * 4 + ["[14] [3]"]
        for path, (result, _) in self.run_both(outputs, 100).items():
            with self.subTest(path=path):
                self.assertTrue(all(call.subset_selection for call in result.invocations_history))
                self.assertEqual(
                    [call.num_candidates for call in result.invocations_history],
                    [20] * 5 + [14],
                )

    def test_stride_is_not_used(self):
        outputs = ["[3] [1] [20] [5] [7] [9]"] + ["[1] [2]"] * 4 + ["[14] [3]"]
        seen = {}
        for stride in (1, 5, 10, 20):
            runs = self.run_both(outputs, 100, stride=stride)
            for path, (result, windows) in runs.items():
                seen[(stride, path)] = ([(s, e) for s, e, _ in windows], docids(result))
        self.assertEqual(len(set(map(repr, seen.values()))), 1)

    def test_selection_larger_than_stride_is_carried_whole(self):
        # Fifteen selected, more than stride 10: all fifteen move up and the
        # next window takes in five new candidates.
        fifteen = " ".join(f"[{i}]" for i in range(15, 0, -1))
        outputs = [fifteen, "[1]", "[16] [1]"]
        for path, (result, windows) in self.run_both(outputs, 40).items():
            with self.subTest(path=path):
                self.assertEqual([(s, e) for s, e, _ in windows], [(20, 40), (15, 35), (0, 16)])
                self.assertEqual(windows[1][2], ids(*range(15, 20), *range(34, 19, -1)))
                self.assertEqual(docids(result), ids(15, 0))

    def test_full_window_selection_drops_its_last_ranked_with_a_warning(self):
        # All 20 selected would leave no slot for a new candidate: the last
        # ranked (d10) is dropped and the other 19 move up.
        everything = " ".join(f"[{i}]" for i in range(20, 0, -1))
        outputs = [everything, "[1] [2]", "[10] [11]"]
        with self.assertLogs("rank_llm.rerank.listwise.listwise_rankllm", level="WARNING") as logs:
            runs = self.run_both(outputs, 30)
        self.assertEqual(len(logs.records), 2)  # once per path
        self.assertIn("kept all 20 candidates", logs.output[0])
        for path, (result, windows) in runs.items():
            with self.subTest(path=path):
                self.assertEqual([(s, e) for s, e, _ in windows], [(10, 30), (9, 29), (0, 11)])
                self.assertEqual(windows[1][2], ids(9, *range(29, 10, -1)))
                self.assertEqual(docids(result), ids(9, 29))

    def test_single_window_returns_only_the_selection(self):
        for path, (result, windows) in self.run_both(["[3] [1]"], 5).items():
            with self.subTest(path=path):
                self.assertEqual(len(windows), 1)
                self.assertEqual(docids(result), ids(2, 0))

    def test_output_without_ids_selects_nothing(self):
        outputs = ["I could not select any documents."]
        for path, (result, _) in self.run_both(outputs, 5).items():
            with self.subTest(path=path):
                self.assertEqual(docids(result), [])

    def test_candidates_outside_the_range(self):
        # Above rank_start: kept, in place. Past rank_end: never judged, dropped.
        runs = self.run_both(["[2]"], 15, rank_start=2, rank_end=12)
        for path, (result, windows) in runs.items():
            with self.subTest(path=path):
                self.assertEqual([(s, e) for s, e, _ in windows], [(2, 12)])
                self.assertEqual(docids(result), ids(0, 1, 3))

    def test_input_request_is_not_modified(self):
        request = make_request(5)
        before = copy.deepcopy(request)
        ranker, _ = make_ranker(rubric_template(), ["[3] [1]"])
        ranker.sliding_windows(request, 0, 5, 5)
        self.assertEqual(request, before)


class PermutationWindowsUnchangedTest(unittest.TestCase):
    """Without the key, a partial answer still keeps every candidate."""

    def test_unselected_candidates_stay_behind_the_selection(self):
        template = rubric_template()
        del template["subset_selection"]
        ranker, windows = make_ranker(template, ["[3] [1]"] * 9)
        result = ranker.sliding_windows(make_request(100), 0, 100, 100)
        self.assertEqual(len(windows), 9)
        self.assertEqual(len(result.candidates), 100)
        self.assertEqual(sorted(docids(result)), sorted(ids(*range(100))))
        self.assertFalse(any(call.subset_selection for call in result.invocations_history))
        self.assertTrue(all(call.num_candidates is None for call in result.invocations_history))


class SelectorCostEstimateTest(unittest.TestCase):
    """A selector window can take in as few as one new candidate, so the cost
    estimates count windows with a step of 1 instead of the stride."""

    CONTEXT, OUTPUT, PROMPT = 4096, 10, 100

    def make(self, template, outputs=(), **window):
        ranker, windows = make_ranker(template, list(outputs), **window)
        ranker._context_size = self.CONTEXT
        ranker.num_output_tokens = lambda: self.OUTPUT
        ranker.cost_per_1k_token = lambda input_token: 1.0
        ranker.get_num_tokens = lambda prompt: self.PROMPT
        return ranker, windows

    def test_estimates_count_the_most_windows_a_selector_can_need(self):
        ranker, windows = self.make(rubric_template())
        # 100 candidates, window 20, step 1: 81 windows.
        _, tokens = ranker.get_ranking_cost_upperbound(num_q=2, rank_start=0, rank_end=100)
        self.assertEqual(tokens, 2 * 81 * self.CONTEXT)
        _, tokens = ranker.get_ranking_cost([make_request(100)], 0, 100)
        self.assertEqual(tokens, 81 * (self.PROMPT + self.OUTPUT))
        self.assertEqual(len(windows), 81)
        self.assertEqual([(s, e) for s, e, _ in windows[:2]], [(80, 100), (79, 99)])
        self.assertEqual(windows[-1][:2], (0, 20))

    def test_bound_is_reached_when_every_window_keeps_everything(self):
        everything = " ".join(f"[{i}]" for i in range(1, 21))
        ranker, windows = self.make(rubric_template(), [everything] * 81)
        with self.assertLogs("rank_llm.rerank.listwise.listwise_rankllm", level="WARNING"):
            ranker.sliding_windows(make_request(100), 0, 100, 100)
        self.assertEqual(len(windows), 81)

    def test_estimates_for_other_templates_use_the_stride(self):
        template = rubric_template()
        del template["subset_selection"]
        ranker, windows = self.make(template)
        _, tokens = ranker.get_ranking_cost_upperbound(num_q=1, rank_start=0, rank_end=100)
        self.assertEqual(tokens, 9 * self.CONTEXT)
        ranker.get_ranking_cost([make_request(100)], 0, 100)
        self.assertEqual(len(windows), 9)


class SubsetSelectionKeyValidationTest(unittest.TestCase):
    def test_must_be_a_boolean(self):
        for value in ("yes", 1, None):
            template = rubric_template()
            template["subset_selection"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                SingleTurnListwiseInferenceHandler(template)

    def test_false_is_accepted(self):
        template = rubric_template()
        template["subset_selection"] = False
        SingleTurnListwiseInferenceHandler(template)


if __name__ == "__main__":
    unittest.main()
