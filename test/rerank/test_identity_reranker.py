import unittest
from unittest.mock import patch

from dacite import from_dict

from rank_llm.data import Candidate, Query, Request
from rank_llm.rerank.identity_reranker import IdentityReranker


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

    def test_shuffled_scores_describe_the_shuffled_order(self):
        request = Request(
            query=Query(text="q", qid=1),
            candidates=[
                Candidate(docid=docid, score=score, doc={})
                for docid, score in zip("ABCDE", [5.0, 4.0, 3.0, 2.0, 1.0], strict=True)
            ],
        )

        with patch(
            "rank_llm.rerank.identity_reranker.random.sample",
            side_effect=lambda window, k: window[::-1],
        ):
            result = IdentityReranker().rerank(
                request, rank_start=1, rank_end=4, shuffle_candidates=True
            )

        self.assertEqual([c.docid for c in result.candidates], ["A", "D", "C", "B", "E"])
        self.assertEqual([c.score for c in result.candidates], [5.0, 4.0, 3.0, 2.0, 1.0])
        # The request isn't modified.
        self.assertEqual([c.score for c in request.candidates], [5.0, 4.0, 3.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
