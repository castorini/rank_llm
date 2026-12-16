"""Recorded decision-model requests, replayed offline.

Each fixture in ``test/fixtures/decision/recorded_windows.jsonl`` is one
request recorded in an experiment run with decision models: the query and
passages as sent, the pair flips, the request hash recorded at run time, the
provider's answers (null when the provider blocked the input), the questions it
refused, and the values and local order the experiment's own code read from
those answers. The six decision templates must rebuild every request byte for
byte, and decode every answer to the same values.
"""

import json
import unittest
from collections import defaultdict
from importlib.resources import files
from pathlib import Path

import yaml

from rank_llm.data import Candidate, Query, Request
from rank_llm.rerank.decision import (
    READOUTS,
    DecisionInferenceHandler,
    DecisionReranker,
    ReplayDecisionBackend,
    no_information,
    pair_flips,
    request_sha256,
)
from rank_llm.rerank.decision.readouts import local_order

TEMPLATES = files("rank_llm.rerank.prompt_templates")
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "decision" / "recorded_windows.jsonl"


def load_fixtures():
    with FIXTURES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def handler_for(template_name):
    with (TEMPLATES / f"{template_name}.yaml").open(encoding="utf-8") as f:
        return DecisionInferenceHandler(yaml.safe_load(f))


def request_of(fixture, passages):
    return Request(
        query=Query(text=fixture["query"], qid=fixture["qid"]),
        candidates=[
            Candidate(docid=docid, score=float(len(passages) - i), doc={"text": text})
            for i, (docid, text) in enumerate(passages)
        ],
    )


class TestRecordedWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = load_fixtures()

    def test_fixtures_cover_every_decision_template(self):
        names = {f["template"] for f in self.fixtures}
        shipped = {
            Path(str(p)).stem
            for p in TEMPLATES.iterdir()
            if Path(str(p)).name.startswith("decision_") and str(p).endswith(".yaml")
        }
        self.assertEqual(names, shipped)
        self.assertTrue(any(f["refused"] and f["response"] for f in self.fixtures))
        self.assertTrue(any(f["response"] is None for f in self.fixtures))

    def test_every_request_rebuilds_byte_for_byte(self):
        for f in self.fixtures:
            with self.subTest(f["id"]):
                handler = handler_for(f["template"])
                request = handler.build_request(f["query"], f["passages"], f["flips"])
                body = {"model": f["model"], "state": request.state, "questions": request.questions}
                self.assertEqual(request_sha256(body), f["body_sha256"])

    def test_every_answer_decodes_to_the_recorded_values(self):
        for f in self.fixtures:
            with self.subTest(f["id"]):
                handler = handler_for(f["template"])
                request = handler.build_request(f["query"], f["passages"], f["flips"])
                response = f["response"]
                if response is None:  # blocked: every question counts as refused
                    refused, answers = list(request.questions), {}
                else:
                    refused = handler.refused_keys(request, response)
                    self.assertTrue(handler.answers_valid(request, response, skip=set(refused)))
                    answers = dict(response["answers"])
                self.assertEqual(sorted(refused), sorted(f["refused"]))
                values = READOUTS[handler.readout](
                    request, no_information(request, answers, refused)
                )
                self.assertEqual(values, f["values"])  # exact, not approximate
                self.assertEqual(local_order(values), f["local_order"])

    def test_seeded_flips_match_the_recorded_ones(self):
        # The runs seeded each pair's coin with (dataset, qid, seed, window).
        pairwise = [f for f in self.fixtures if f["flips"] is not None]
        self.assertTrue(pairwise)
        for f in pairwise:
            with self.subTest(f["id"]):
                flips = pair_flips(
                    len(f["passages"]), f["dataset"], f["qid"], f["seed"], f["window"]
                )
                self.assertEqual(flips, f["flips"])

    def test_reranker_replays_each_window(self):
        """One window through DecisionReranker (sliding scheduler, window = the
        recorded window): same request, and the window comes back in the
        recorded local order."""
        for f in self.fixtures:
            if f["template"].startswith("decision_pointwise"):
                continue
            if f["flips"] is not None:
                self.assertEqual(f["window"], "r1")  # the reranker's only window is r1
            with self.subTest(f["id"]):
                n = len(f["passages"])
                backend = ReplayDecisionBackend({f["body_sha256"]: f["response"]})
                reranker = DecisionReranker(
                    model=f["model"],
                    backend=backend,
                    prompt_template_path=TEMPLATES / f"{f['template']}.yaml",
                    window_size=n,
                    stride=n,
                    max_passage_words=10**9,
                    seed=f["seed"],
                    seed_namespace=f["dataset"],
                )
                result = reranker.rerank(
                    request_of(f, list(zip(f["docids"], f["passages"], strict=True))), rank_end=n
                )
                self.assertEqual(backend.served, [f["body_sha256"]])
                self.assertEqual(
                    [c.docid for c in result.candidates],
                    [f["docids"][i] for i in f["local_order"]],
                )

    def test_reranker_replays_pointwise_queries(self):
        """A query's recorded pointwise requests through DecisionReranker: one
        request per candidate, sorted by value, ties in candidate order."""
        groups = defaultdict(list)
        for f in self.fixtures:
            if f["template"].startswith("decision_pointwise"):
                groups[(f["model"], f["template"], f["qid"])].append(f)
        self.assertTrue(groups)
        for (model, template, _), fs in groups.items():
            with self.subTest(model=model, template=template):
                backend = ReplayDecisionBackend({f["body_sha256"]: f["response"] for f in fs})
                reranker = DecisionReranker(
                    model=model,
                    backend=backend,
                    prompt_template_path=TEMPLATES / f"{template}.yaml",
                    max_passage_words=10**9,
                )
                passages = [(f["docids"][0], f["passages"][0]) for f in fs]
                result = reranker.rerank(request_of(fs[0], passages), rank_end=len(fs))
                self.assertEqual(backend.served, [f["body_sha256"] for f in fs])
                values = [f["values"][0] for f in fs]
                self.assertEqual(
                    [c.docid for c in result.candidates],
                    [passages[i][0] for i in local_order(values)],
                )
                self.assertEqual([c.score for c in result.candidates], sorted(values, reverse=True))


if __name__ == "__main__":
    unittest.main()
