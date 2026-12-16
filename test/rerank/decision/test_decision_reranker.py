"""DecisionReranker: windows from the scheduler, pointwise scoring, records and errors."""

import asyncio
import unittest
from importlib.resources import files

from rank_llm.data import Candidate, Query, Request
from rank_llm.rerank.decision import (
    BlockedRequest,
    DecisionBackend,
    DecisionReranker,
    DecisionResponseError,
    ReplayDecisionBackend,
    UnrecordedRequestError,
)
from rank_llm.rerank.reranker import Reranker
from rank_llm.scheduling import SlidingWindowScheduler

TEMPLATES = files("rank_llm.rerank.prompt_templates")
LISTWISE = TEMPLATES / "decision_listwise_score_template.yaml"
PAIRWISE = TEMPLATES / "decision_pairwise_template.yaml"
POINTWISE = TEMPLATES / "decision_pointwise_noul_template.yaml"


def make_request(relevance, qid="q1"):
    """Candidates whose text carries their true relevance, in the given order."""
    return Request(
        query=Query(text="query", qid=qid),
        candidates=[
            Candidate(docid=f"d{rel}", score=float(len(relevance) - i), doc={"text": f"rel {rel}"})
            for i, rel in enumerate(relevance)
        ],
    )


def relevance_of(text):
    return int(text.split()[1])


class OracleBackend(DecisionBackend):
    """Answers from the relevance in each passage's text; records every body."""

    def __init__(self, block=(), malformed=False):
        self.bodies = []
        self.block = set(block)
        self.malformed = malformed

    def decide(self, body):
        self.bodies.append(body)
        state, questions = body["state"], body["questions"]
        passages = state.get("passages") or {"P1": state.get("passage")}
        if any(relevance_of(t) in self.block for t in passages.values()):
            raise BlockedRequest("blocked")
        answers = {}
        for key, question in questions.items():
            if self.malformed:
                answers[key] = {"type": "score", "probabilities": {"0": 1.0}}
            elif question["type"] == "score":
                grade = min(3, relevance_of(passages[key]))
                answers[key] = {
                    "type": "score",
                    "probabilities": {str(g): float(g == grade) for g in range(4)},
                }
            elif question["type"] == "noul":
                rel = relevance_of(state["passage"])
                answers[key] = {"type": "noul", "noul": rel / 10}
            else:
                a, b = question["criteria"].values()
                ra, rb = relevance_of(passages[a]), relevance_of(passages[b])
                answers[key] = {
                    "type": "choice",
                    "probabilities": {
                        "O1": float(ra > rb) or 0.5 * (ra == rb),
                        "O2": float(rb > ra) or 0.5 * (ra == rb),
                    },
                }
        return {
            "model": body["model"] + "-v1",
            "answers": answers,
            "usage": {"input_tokens": 7, "output_tokens": 2},
        }


def window_texts(body):
    return list(body["state"]["passages"].values())


class TestSlidingWindows(unittest.TestCase):
    def test_windows_follow_the_sliding_plan(self):
        backend = OracleBackend()
        reranker = DecisionReranker("m", backend, LISTWISE, window_size=4, stride=2)
        relevance = [0, 1, 0, 1, 2, 0, 3, 0]
        reranker.rerank(make_request(relevance), rank_end=8)
        plan = SlidingWindowScheduler(4, 2).plan(8, 0, 8)
        expected_windows = []
        while not plan.done:
            for w in plan.ready():
                expected_windows.append((w.start, w.end))
                plan.complete(w)
        self.assertEqual(
            [len(window_texts(b)) for b in backend.bodies], [e - s for s, e in expected_windows]
        )
        self.assertEqual(len(backend.bodies), len(expected_windows))
        self.assertEqual(window_texts(backend.bodies[0]), [f"rel {r}" for r in relevance[4:8]])

    def test_ties_keep_window_order_and_scores_stay_with_positions(self):
        reranker = DecisionReranker("m", OracleBackend(), LISTWISE, window_size=5, stride=5)
        request = make_request([1, 3, 1, 3, 0])
        for position, candidate in enumerate(request.candidates):
            candidate.doc["position"] = position
        result = reranker.rerank(request, rank_end=5)
        self.assertEqual([c.doc["position"] for c in result.candidates], [1, 3, 0, 2, 4])
        self.assertEqual([c.score for c in result.candidates], [5.0, 4.0, 3.0, 2.0, 1.0])

    def test_rank_range_and_top_k_retrieve(self):
        backend = OracleBackend()
        reranker = DecisionReranker("m", backend, LISTWISE, window_size=20, stride=10)
        result = reranker.rerank(
            make_request([0, 1, 2, 3, 2, 1]), rank_start=1, rank_end=100, top_k_retrieve=4
        )
        self.assertEqual(len(backend.bodies), 1)
        self.assertEqual(window_texts(backend.bodies[0]), ["rel 1", "rel 2", "rel 3"])
        self.assertEqual([c.docid for c in result.candidates], ["d0", "d3", "d2", "d1", "d2", "d1"])

    def test_custom_scheduler(self):
        backend = OracleBackend()
        reranker = DecisionReranker(
            "m", backend, LISTWISE, scheduler=SlidingWindowScheduler(window_size=3, stride=3)
        )
        reranker.rerank(make_request([0, 1, 2, 3, 4, 5]), rank_end=6)
        self.assertEqual([len(window_texts(b)) for b in backend.bodies], [3, 3])

    def test_pairwise_flips_are_seeded(self):
        def first_names(seed, namespace, qid="q1"):
            backend = OracleBackend()
            DecisionReranker(
                "m", backend, PAIRWISE, window_size=6, stride=6, seed=seed, seed_namespace=namespace
            ).rerank(make_request([0, 1, 2, 3, 4, 5], qid=qid), rank_end=6)
            return [q["criteria"]["O1"] for q in backend.bodies[0]["questions"].values()]

        self.assertEqual(first_names(0, "dl19"), first_names(0, "dl19"))
        self.assertNotEqual(first_names(0, "dl19"), first_names(0, "dl20"))
        self.assertNotEqual(first_names(0, "dl19"), first_names(1, "dl19"))
        self.assertNotEqual(first_names(0, "dl19"), first_names(0, "dl19", qid="q2"))

    def test_pairwise_ranks_by_mean_win_probability(self):
        reranker = DecisionReranker("m", OracleBackend(), PAIRWISE, window_size=5, stride=5)
        result = reranker.rerank(make_request([2, 0, 4, 1, 3]), rank_end=5)
        self.assertEqual([c.docid for c in result.candidates], ["d4", "d3", "d2", "d1", "d0"])


class TestPointwise(unittest.TestCase):
    def test_one_request_per_candidate_sorted_by_value(self):
        backend = OracleBackend()
        reranker = DecisionReranker("m", backend, POINTWISE)
        result = reranker.rerank(make_request([2, 5, 2, 9, 0]), rank_start=1, rank_end=4)
        self.assertEqual(len(backend.bodies), 3)
        self.assertEqual([c.docid for c in result.candidates], ["d2", "d9", "d5", "d2", "d0"])
        self.assertEqual([c.score for c in result.candidates[1:4]], [0.9, 0.5, 0.2])

    def test_pointwise_templates_take_no_scheduler(self):
        with self.assertRaisesRegex(ValueError, "take no scheduler"):
            DecisionReranker(
                "m", OracleBackend(), POINTWISE, scheduler=SlidingWindowScheduler(20, 10)
            )


class TestNoInformationAndErrors(unittest.TestCase):
    def test_blocked_window_keeps_its_order(self):
        reranker = DecisionReranker(
            "m", OracleBackend(block={7}), LISTWISE, window_size=3, stride=3
        )
        result = reranker.rerank(make_request([0, 7, 3]), rank_end=3)
        self.assertEqual([c.docid for c in result.candidates], ["d0", "d7", "d3"])

    def test_blocked_pointwise_candidate_counts_as_one_half(self):
        reranker = DecisionReranker("m", OracleBackend(block={7}), POINTWISE)
        result = reranker.rerank(make_request([3, 7, 9]), rank_end=3)
        self.assertEqual([c.docid for c in result.candidates], ["d9", "d7", "d3"])
        self.assertEqual([c.score for c in result.candidates], [0.9, 0.5, 0.3])

    def test_malformed_answer_raises(self):
        reranker = DecisionReranker(
            "m", OracleBackend(malformed=True), LISTWISE, window_size=2, stride=2
        )
        with self.assertRaises(DecisionResponseError):
            reranker.rerank(make_request([0, 1]), rank_end=2)

    def test_replay_rejects_a_request_it_never_saw(self):
        reranker = DecisionReranker(
            "m", ReplayDecisionBackend({}), LISTWISE, window_size=2, stride=2
        )
        with self.assertRaises(UnrecordedRequestError):
            reranker.rerank(make_request([0, 1]), rank_end=2)


class TestRecordsAndApi(unittest.TestCase):
    def test_invocations_history(self):
        reranker = DecisionReranker(
            "m", OracleBackend(block={7}), LISTWISE, window_size=2, stride=1
        )
        result = reranker.rerank(
            make_request([0, 1, 7]), rank_end=3, populate_invocations_history=True
        )
        history = result.invocations_history
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].prompt["model"], "m")
        self.assertEqual(history[0].response, "")  # the window with "rel 7" was blocked
        self.assertEqual(history[1].input_token_count, 7)
        self.assertIn('"answers"', history[1].response)

    def test_reranker_wrapper_and_async(self):
        reranker = DecisionReranker("m", OracleBackend(), LISTWISE, window_size=3, stride=3)
        wrapped = Reranker(reranker)
        requests = [make_request([0, 2, 1]), make_request([1, 0, 3], qid="q2")]
        sync = wrapped.rerank_batch(requests, rank_end=3)
        asynced = asyncio.run(wrapped.rerank_batch_async(requests, rank_end=3))
        for results in (sync, asynced):
            self.assertEqual([c.docid for c in results[0].candidates], ["d2", "d1", "d0"])
            self.assertEqual([c.docid for c in results[1].candidates], ["d3", "d1", "d0"])
        self.assertEqual(
            [c.docid for c in requests[0].candidates], ["d0", "d2", "d1"]
        )  # not mutated

    def test_output_filename(self):
        reranker = DecisionReranker("org/model-x", OracleBackend(), LISTWISE)
        name = reranker.get_output_filename(100, "dl19", False)
        self.assertTrue(name.startswith("model-x_decision_listwise_score_template_100_dl19_"))


if __name__ == "__main__":
    unittest.main()
