"""Readouts, the no-information rule and answer checks for decision requests."""

import random
import unittest
from importlib.resources import files

import yaml

from rank_llm.rerank.decision import READOUTS, DecisionInferenceHandler, no_information
from rank_llm.rerank.decision.readouts import _pairwise_sum, local_order

TEMPLATES = files("rank_llm.rerank.prompt_templates")


def handler(name):
    with (TEMPLATES / f"{name}.yaml").open(encoding="utf-8") as f:
        return DecisionInferenceHandler(yaml.safe_load(f))


def score(*p):
    return {"type": "score", "probabilities": {str(g): v for g, v in enumerate(p)}}


def choice(**p):
    return {"type": "choice", "probabilities": p}


REFUSAL = {"type": "refusal"}


class TestReadouts(unittest.TestCase):
    def read(self, h, request, answers, refused=()):
        return READOUTS[h.readout](request, no_information(request, answers, list(refused)))

    def test_expected_grade(self):
        h = handler("decision_listwise_score_template")
        r = h.build_request("q", ["a", "b"])
        values = self.read(h, r, {"P1": score(0, 0.5, 0.5, 0), "P2": score(0, 0, 0, 1)})
        self.assertEqual(values, [1.5, 3.0])

    def test_p_yes(self):
        h = handler("decision_listwise_noul_template")
        r = h.build_request("q", ["a", "b"])
        self.assertEqual(self.read(h, r, {"P1": {"noul": 0.2}, "P2": {"noul": 1}}), [0.2, 1.0])

    def test_option_probability(self):
        h = handler("decision_setwise_template")
        r = h.build_request("q", ["a", "b", "c"])
        self.assertEqual(self.read(h, r, {"q1": choice(O1=0.1, O2=0.7, O3=0.2)}), [0.1, 0.7, 0.2])

    def test_mean_win_probability_maps_flipped_names_back(self):
        h = handler("decision_pairwise_template")
        # Same preferences (P1 > P2 at 0.8; P1 > P3 at 0.6; P3 > P2 at 0.9), named in either order.
        plain = h.build_request("q", ["a", "b", "c"], [False, False, False])
        flipped = h.build_request("q", ["a", "b", "c"], [True, True, True])
        a = self.read(
            h,
            plain,
            {
                "q1": choice(O1=0.8, O2=0.2),
                "q2": choice(O1=0.6, O2=0.4),
                "q3": choice(O1=0.1, O2=0.9),
            },
        )
        b = self.read(
            h,
            flipped,
            {
                "q1": choice(O1=0.2, O2=0.8),
                "q2": choice(O1=0.4, O2=0.6),
                "q3": choice(O1=0.9, O2=0.1),
            },
        )
        self.assertEqual(a, b)
        self.assertEqual(local_order(a), [0, 2, 1])

    def test_mean_win_probability_normalizes_each_pair(self):
        h = handler("decision_pairwise_template")
        r = h.build_request("q", ["a", "b"], [False])
        self.assertEqual(self.read(h, r, {"q1": choice(O1=0.375, O2=0.125)}), [0.75, 0.25])
        self.assertEqual(self.read(h, r, {"q1": choice(O1=0, O2=0)}), [0.5, 0.5])


class TestNoInformation(unittest.TestCase):
    def test_refused_grade_is_uniform(self):
        h = handler("decision_listwise_score_template")
        r = h.build_request("q", ["a", "b"])
        answers = {"P1": REFUSAL, "P2": score(0, 0, 0, 1)}
        values = READOUTS[h.readout](r, no_information(r, answers, ["P1"]))
        self.assertEqual(values, [1.5, 3.0])

    def test_refused_yes_no_is_one_half(self):
        h = handler("decision_listwise_noul_template")
        r = h.build_request("q", ["a"])
        self.assertEqual(READOUTS[h.readout](r, no_information(r, {}, ["P1"])), [0.5])

    def test_refused_choice_keeps_window_order(self):
        h = handler("decision_setwise_template")
        r = h.build_request("q", ["a", "b", "c"])
        values = READOUTS[h.readout](r, no_information(r, {"q1": REFUSAL}, ["q1"]))
        self.assertEqual(values, [1 / 3] * 3)
        self.assertEqual(local_order(values), [0, 1, 2])

    def test_refused_pair_is_unobserved(self):
        h = handler("decision_pairwise_template")
        r = h.build_request("q", ["a", "b", "c"], [False, False, False])
        answers = {"q1": REFUSAL, "q2": choice(O1=1, O2=0), "q3": choice(O1=1, O2=0)}
        values = READOUTS[h.readout](r, no_information(r, answers, ["q1"]))
        # P1 only met P3 (won), P2 only met P3 (won), P3 lost both.
        self.assertEqual(values, [1.0, 1.0, 0.0])


class TestAnswerChecks(unittest.TestCase):
    def setUp(self):
        self.h = handler("decision_listwise_score_template")
        self.r = self.h.build_request("q", ["a", "b"])

    def valid(self, answers, skip=()):
        return self.h.answers_valid(self.r, {"answers": answers}, skip=set(skip))

    def test_shapes(self):
        good = score(0, 0.5, 0.5, 0)
        self.assertTrue(self.valid({"P1": good, "P2": good}))
        self.assertFalse(self.valid({"P1": good}))
        self.assertFalse(self.valid({"P1": good, "P2": score(0.5, 0.5, 0)}))
        self.assertFalse(self.valid({"P1": good, "P2": score(0, 0.5, 0.4, 0)}))
        self.assertTrue(self.valid({"P1": good, "P2": score(0, 0.5, 0.49, 0)}))  # within 0.02
        self.assertFalse(self.valid({"P1": good, "P2": REFUSAL}))
        self.assertTrue(self.valid({"P1": good, "P2": REFUSAL}, skip=["P2"]))
        self.assertFalse(self.h.answers_valid(self.r, None))

    def test_refused_keys(self):
        self.assertEqual(
            self.h.refused_keys(self.r, {"answers": {"P1": REFUSAL, "P2": score(1, 0, 0, 0)}}),
            ["P1"],
        )

    def test_yes_no_answers(self):
        h = handler("decision_listwise_noul_template")
        r = h.build_request("q", ["a"])
        for answer, ok in [(0.3, True), (1, True), (True, False), (1.2, False), ("0.3", False)]:
            with self.subTest(answer):
                self.assertEqual(h.answers_valid(r, {"answers": {"P1": {"noul": answer}}}), ok)


class TestPairwiseSum(unittest.TestCase):
    def test_matches_numpy(self):
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - numpy ships with the rerank extras
            self.skipTest("numpy not installed")
        rng = random.Random(0)
        for n in list(range(0, 40)) + [127, 128, 129, 200, 257, 300]:
            for _ in range(20):
                values = [rng.random() for _ in range(n)]
                with self.subTest(n=n):
                    self.assertEqual(_pairwise_sum(values), float(np.array([values]).sum(1)[0]))


if __name__ == "__main__":
    unittest.main()
