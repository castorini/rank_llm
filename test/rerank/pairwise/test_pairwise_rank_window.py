import unittest

from rank_llm.data import Candidate, Query, Request, Result
from rank_llm.rerank.pairwise.pairwise_rankllm import PairwiseRankLLM


class LastCandidateWins(PairwiseRankLLM):
    """Prefers the second candidate of every pair, without a model."""

    def __init__(self) -> None:
        self._batch_size = 2
        self.compared: list[tuple[str, str]] = []

    def create_prompt(self, result: Result, index1: int, index2: int) -> tuple[str, int]:
        self.compared.append((result.candidates[index1].docid, result.candidates[index2].docid))
        return "", 0

    def run_llm_batched(self, prompts: list[str]) -> tuple[list[str], list[int], list[float]]:
        return [""] * len(prompts), [0] * len(prompts), [0.0] * len(prompts)

    def run_llm(self, prompt):
        raise NotImplementedError

    def num_output_tokens(self):
        raise NotImplementedError

    def cost_per_1k_token(self, input_token):
        raise NotImplementedError

    def get_num_tokens(self, prompt):
        raise NotImplementedError


def make_request(docids: str) -> Request:
    return Request(
        query=Query(text="q", qid="1"),
        candidates=[
            Candidate(docid=docid, score=float(10 - i), doc={}) for i, docid in enumerate(docids)
        ],
    )


class TestPairwiseRankWindow(unittest.TestCase):
    def test_only_the_window_is_reranked(self):
        reranker = LastCandidateWins()
        result = reranker.rerank_batch([make_request("ABCD")], rank_start=1, rank_end=3)[0]

        self.assertEqual(reranker.compared, [("B", "C")])
        self.assertEqual([c.docid for c in result.candidates], ["A", "C", "B", "D"])
        self.assertEqual([c.score for c in result.candidates], [10.0, 9.0, 8.0, 7.0])

    def test_default_window_covers_all_candidates(self):
        reranker = LastCandidateWins()
        results = reranker.rerank_batch([make_request("ABCD"), make_request("E")])

        self.assertEqual(len(reranker.compared), 6)
        self.assertEqual([c.docid for c in results[0].candidates], ["D", "C", "B", "A"])
        scores = [c.score for c in results[0].candidates]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([c.docid for c in results[1].candidates], ["E"])


if __name__ == "__main__":
    unittest.main()
