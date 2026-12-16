"""``method: decision`` templates: validation and the requests they build."""

import copy
import unittest
from importlib.resources import files

import yaml

from rank_llm.data import Candidate, Query, Result
from rank_llm.rerank.decision import DecisionInferenceHandler

TEMPLATES = files("rank_llm.rerank.prompt_templates")
DECISION_TEMPLATES = [
    "decision_listwise_score_template",
    "decision_listwise_noul_template",
    "decision_setwise_template",
    "decision_pairwise_template",
    "decision_pointwise_score_template",
    "decision_pointwise_noul_template",
]


def load(name):
    with (TEMPLATES / f"{name}.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def with_changes(name, change):
    template = copy.deepcopy(load(name))
    change(template)
    return template


class TestShippedTemplates(unittest.TestCase):
    def test_every_decision_template_validates(self):
        for name in DECISION_TEMPLATES:
            with self.subTest(name):
                DecisionInferenceHandler(load(name))

    def test_listwise_score_request(self):
        h = DecisionInferenceHandler(load("decision_listwise_score_template"))
        r = h.build_request("q", ["a", "b", "c"])
        self.assertEqual(list(r.state), ["query", "passages", "relevance_levels"])
        self.assertEqual(r.state["passages"], {"P1": "a", "P2": "b", "P3": "c"})
        self.assertEqual(list(r.questions), ["P1", "P2", "P3"])
        self.assertEqual(
            r.questions["P2"],
            {
                "type": "score",
                "instructions": "How relevant is passage P2 to the query?",
                "criteria": ["Irrelevant", "Related", "Highly relevant", "Perfectly relevant"],
            },
        )
        self.assertEqual(r.question_passage, {"P1": 0, "P2": 1, "P3": 2})

    def test_setwise_request_names_every_passage(self):
        h = DecisionInferenceHandler(load("decision_setwise_template"))
        r = h.build_request("q", ["a", "b", "c"])
        self.assertEqual(r.questions["q1"]["criteria"], {"O1": "P1", "O2": "P2", "O3": "P3"})
        self.assertEqual(r.question_options, {"q1": {"O1": 0, "O2": 1, "O3": 2}})

    def test_pairwise_request_asks_every_pair_in_order(self):
        h = DecisionInferenceHandler(load("decision_pairwise_template"))
        flips = [False, True, False]  # pairs (P1,P2), (P1,P3), (P2,P3)
        r = h.build_request("q", ["a", "b", "c"], flips)
        self.assertEqual(list(r.questions), ["q1", "q2", "q3"])
        self.assertEqual(
            r.questions["q2"],
            {
                "type": "choice",
                "instructions": "Which of P3 or P1 is more relevant to the query?",
                "criteria": {"O1": "P3", "O2": "P1"},
            },
        )
        self.assertEqual(r.question_options["q2"], {"O1": 2, "O2": 0})
        self.assertEqual(r.question_options["q3"], {"O1": 1, "O2": 2})

    def test_seeded_name_order_needs_one_flip_per_pair(self):
        h = DecisionInferenceHandler(load("decision_pairwise_template"))
        with self.assertRaises(ValueError):
            h.build_request("q", ["a", "b", "c"])
        with self.assertRaises(ValueError):
            h.build_request("q", ["a", "b", "c"], [True])

    def test_window_name_order_names_the_earlier_passage_first(self):
        template = with_changes(
            "decision_pairwise_template",
            lambda t: t["questions"].update(name_order="window"),
        )
        r = DecisionInferenceHandler(template).build_request("q", ["a", "b", "c"])
        self.assertEqual(r.questions["q2"]["criteria"], {"O1": "P1", "O2": "P3"})

    def test_pointwise_request_holds_one_unlabelled_passage(self):
        h = DecisionInferenceHandler(load("decision_pointwise_score_template"))
        r = h.build_request("q", ["a"])
        self.assertEqual(list(r.state), ["query", "passage", "relevance_levels"])
        self.assertEqual(r.state["passage"], "a")
        self.assertEqual(
            r.questions["q1"]["instructions"], "How relevant is the passage to the query?"
        )
        with self.assertRaises(ValueError):
            h.build_request("q", ["a", "b"])

    def test_pointwise_noul_request(self):
        h = DecisionInferenceHandler(load("decision_pointwise_noul_template"))
        r = h.build_request("q", ["a"])
        self.assertEqual(r.state, {"query": "q", "passage": "a"})
        self.assertEqual(
            r.questions,
            {"q1": {"type": "noul", "instructions": "Is the passage relevant to the query?"}},
        )


class TestPassageText(unittest.TestCase):
    def result(self, text, query="what is [1] here", **doc):
        return Result(
            query=Query(text=query, qid="q"),
            candidates=[Candidate(docid="d", score=1.0, doc={"text": text, **doc})],
        )

    def test_raw_passages_keep_text_as_stored(self):
        h = DecisionInferenceHandler(load("decision_pointwise_noul_template"))
        text = "  def f(nums):\n\treturn nums[0]  # [1]\n"
        r = h.generate_prompt(self.result(text), 0, 1, max_passage_words=1000)
        self.assertEqual(r.state["passage"], text)
        self.assertEqual(r.state["query"], "what is [1] here")

    def test_raw_word_cap_keeps_whitespace_up_to_the_cut(self):
        h = DecisionInferenceHandler(load("decision_pointwise_noul_template"))
        r = h.generate_prompt(self.result("one  two\nthree four"), 0, 1, max_passage_words=3)
        self.assertEqual(r.state["passage"], "one  two\nthree")

    def test_raw_text_keeps_the_title_prefix(self):
        h = DecisionInferenceHandler(load("decision_pointwise_noul_template"))
        r = h.generate_prompt(self.result("body", title="T"), 0, 1, max_passage_words=10)
        self.assertEqual(r.state["passage"], "Title: T Content: body")

    def test_without_raw_passages_text_is_cleaned_as_for_listwise(self):
        template = with_changes(
            "decision_pointwise_noul_template", lambda t: t.update(raw_passages=False)
        )
        h = DecisionInferenceHandler(template)
        r = h.generate_prompt(self.result(" a  [2]\n b "), 0, 1, max_passage_words=10)
        self.assertEqual(r.state["passage"], "a (2) b")
        self.assertEqual(r.state["query"], "what is (1) here")


class TestExtraFields(unittest.TestCase):
    def test_extra_fields_in_instructions_and_state(self):
        def change(t):
            t["extra_fields"] = ["query_intent"]
            t["state"]["extra"] = ["query_intent"]
            t["questions"]["instructions"] = "Given {query_intent}, is passage {label} relevant?"

        h = DecisionInferenceHandler(with_changes("decision_listwise_noul_template", change))
        result = Result(
            query=Query(text="q", qid="1", extra_fields={"query_intent": "why"}),
            candidates=[Candidate(docid="d", score=1.0, doc={"text": "a"})],
        )
        r = h.generate_prompt(result, 0, 1)
        self.assertEqual(r.state, {"query": "q", "passages": {"P1": "a"}, "query_intent": "why"})
        self.assertEqual(r.questions["P1"]["instructions"], "Given why, is passage P1 relevant?")


class TestValidation(unittest.TestCase):
    def assertRejected(self, name, change, message):
        with self.assertRaisesRegex(ValueError, message):
            DecisionInferenceHandler(with_changes(name, change))

    def test_rejections(self):
        L, P, S = (
            "decision_listwise_score_template",
            "decision_pairwise_template",
            "decision_pointwise_score_template",
        )
        cases = [
            (L, lambda t: t.update(method="pointwise"), 'expected "decision"'),
            (L, lambda t: t.update(prefix="x"), "Unsupported decision template keys"),
            (L, lambda t: t.update(unit="query"), "'unit' must be one of"),
            (L, lambda t: t.update(raw_passages="yes"), "'raw_passages' must be"),
            (L, lambda t: t["state"].pop("passage_label"), "passage_label"),
            (S, lambda t: t["state"].update(passage_label="P{i}"), "unit: window only"),
            (L, lambda t: t["state"].update(passages_key="query"), "distinct names"),
            (L, lambda t: t["state"].update(extra=["intent"]), "'state.extra' must list"),
            (L, lambda t: t["questions"].pop("criteria"), "two or more level names"),
            (L, lambda t: t["questions"].update(key="q1"), "'questions.key' for each: passage"),
            (
                L,
                lambda t: t["questions"].update(instructions="Is {x} relevant?"),
                "Unsupported placeholders",
            ),
            (P, lambda t: t["questions"].pop("option_key"), "option_key"),
            (P, lambda t: t["questions"].update(name_order="random"), "name_order"),
            (S, lambda t: t["questions"].update(each="passage", key="{label}"), "cannot read"),
            (L, lambda t: t.update(readout="p_yes"), "cannot read"),
            (L, lambda t: t.update(readout="borda"), "'readout' must be one of"),
            (L, lambda t: t.update(extra_fields=["label"]), "built-in placeholders"),
        ]
        for name, change, message in cases:
            with self.subTest(message):
                self.assertRejected(name, change, message)

    def test_listwise_rerankers_reject_decision_templates(self):
        from rank_llm.rerank.rankllm import RankLLM

        with self.assertRaisesRegex(ValueError, "Invalid template method: decision"):
            RankLLM._create_handler(None, load("decision_listwise_score_template"))


if __name__ == "__main__":
    unittest.main()
