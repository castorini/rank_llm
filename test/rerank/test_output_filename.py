import unittest

from rank_llm.rerank.pairwise.pairwise_rankllm import PairwiseRankLLM
from rank_llm.rerank.pointwise.pointwise_rankllm import PointwiseRankLLM

_POINTWISE_TEMPLATE = "src/rank_llm/rerank/prompt_templates/monot5_template.yaml"
_PAIRWISE_TEMPLATE = "src/rank_llm/rerank/prompt_templates/duot5_template.yaml"


class _StubMixin:
    def run_llm_batched(self, prompts, **kwargs):
        return [], [], []

    def run_llm(self, prompt, **kwargs):
        return "", 0, 0.0

    def create_prompt(self, result, **kwargs):
        return "", 0

    def get_num_tokens(self, prompt):
        return 0

    def cost_per_1k_token(self, input_token):
        return 0.0

    def num_output_tokens(self):
        return 0


class _StubPointwise(_StubMixin, PointwiseRankLLM):
    pass


class _StubPairwise(_StubMixin, PairwiseRankLLM):
    pass


class TestOutputFilename(unittest.TestCase):
    def _check_names_follow_arguments(self, reranker):
        first = reranker.get_output_filename(100, "dl19", False)
        second = reranker.get_output_filename(20, "dl20", True)
        self.assertIn("_100_", first)
        self.assertIn("dl19", first)
        self.assertNotIn("shuffled", first)
        self.assertIn("_20_", second)
        self.assertIn("dl20", second)
        self.assertNotIn("dl19", second)
        self.assertIn("shuffled", second)

    def test_pointwise_name_is_not_reused_across_calls(self):
        reranker = _StubPointwise(
            model="castorini/monot5-3b-msmarco-10k",
            context_size=512,
            prompt_template_path=_POINTWISE_TEMPLATE,
            device="cpu",
        )
        self._check_names_follow_arguments(reranker)

    def test_pairwise_name_is_not_reused_across_calls(self):
        reranker = _StubPairwise(
            model="castorini/duot5-3b-msmarco-10k",
            context_size=512,
            prompt_template_path=_PAIRWISE_TEMPLATE,
            device="cpu",
        )
        self._check_names_follow_arguments(reranker)

    def test_explicit_filename_is_kept(self):
        reranker = _StubPointwise(
            model="castorini/monot5-3b-msmarco-10k",
            context_size=512,
            prompt_template_path=_POINTWISE_TEMPLATE,
            device="cpu",
            filename="my_run",
        )
        self.assertEqual(reranker.get_output_filename(100, "dl19", False), "my_run")
        self.assertEqual(reranker.get_output_filename(20, "dl20", True), "my_run")


if __name__ == "__main__":
    unittest.main()
