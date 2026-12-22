import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dacite import from_dict

from rank_llm.data import Candidate, DataWriter, Query, Request, Result
from rank_llm.rerank.identity_reranker import IdentityReranker
from rank_llm.rerank.rankllm import shuffle_and_rescore


class TestIdentityReranker(unittest.TestCase):
    def test_rerank_matches_first_of_batch(self):
        req = from_dict(
            data_class=Request,
            data={
                "query": {"text": "q", "qid": 1},
                "candidates": [
                    {"docid": "a", "score": 0.9, "doc": {"contents": "x"}},
                ],
            },
        )
        ir = IdentityReranker()
        one = ir.rerank(req, rank_end=1)
        many = ir.rerank_batch([req], rank_end=1)
        self.assertEqual(one.query.text, many[0].query.text)
        self.assertEqual(len(one.candidates), len(many[0].candidates))

    def test_shuffle_candidates_updates_scores_to_preserve_trec_order(self):
        req = Request(
            Query("q", "1"),
            [
                Candidate(docid, score, {})
                for docid, score in zip("ABC", [3.0, 2.0, 1.0], strict=True)
            ],
        )
        random.seed(0)
        result = IdentityReranker().rerank(req, shuffle_candidates=True)
        in_memory_order = [cand.docid for cand in result.candidates]
        scores = [cand.score for cand in result.candidates]
        self.assertEqual(scores, [1.0, 0.5, 1.0 / 3.0])

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.txt"
            DataWriter(result).write_in_trec_eval_format(str(path))
            lines = path.read_text().strip().splitlines()

        parsed = [(line.split()[2], float(line.split()[4])) for line in lines]
        score_sorted_docids = [
            docid for docid, _ in sorted(parsed, key=lambda x: x[1], reverse=True)
        ]
        self.assertEqual(score_sorted_docids, in_memory_order)

    def test_unshuffled_preserves_original_scores(self):
        req = Request(
            Query("q", "1"),
            [
                Candidate(docid, score, {})
                for docid, score in zip("ABC", [3.0, 2.0, 1.0], strict=True)
            ],
        )
        result = IdentityReranker().rerank(req, shuffle_candidates=False)
        self.assertEqual([cand.score for cand in result.candidates], [3.0, 2.0, 1.0])

    def test_shuffle_and_rescore_helper_respects_slice_bounds(self):
        result = Result(
            query=Query("q", "1"),
            candidates=[
                Candidate(docid, score, {})
                for docid, score in zip("ABCD", [4.0, 3.0, 2.0, 1.0], strict=True)
            ],
            invocations_history=[],
        )
        random.seed(0)
        shuffle_and_rescore([result], rank_start=1, rank_end=3)
        self.assertEqual(result.candidates[0].docid, "A")
        self.assertEqual(result.candidates[3].docid, "D")
        self.assertEqual([cand.score for cand in result.candidates], [1.0, 0.5, 1.0 / 3.0, 0.25])


if __name__ == "__main__":
    unittest.main()
