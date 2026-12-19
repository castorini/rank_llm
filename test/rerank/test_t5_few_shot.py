import unittest

from rank_llm.rerank.pairwise.duot5 import DuoT5
from rank_llm.rerank.pointwise.monot5 import MonoT5
from rank_llm.rerank.reranker import Reranker


class TestT5FewShotRejected(unittest.TestCase):
    """MonoT5 and DuoT5 reject few-shot settings before any model is loaded."""

    def test_monot5_rejects_fewshot_count(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            MonoT5(model="m", device="cpu", num_few_shot_examples=1, few_shot_file="x.json")

    def test_monot5_rejects_fewshot_file_alone(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            MonoT5(model="m", device="cpu", few_shot_file="x.json")

    def test_duot5_rejects_fewshot_count(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            DuoT5(model="m", device="cpu", num_few_shot_examples=1, few_shot_file="x.json")

    def test_duot5_rejects_fewshot_file_alone(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            DuoT5(model="m", device="cpu", few_shot_file="x.json")

    def test_factory_forwards_fewshot_to_monot5(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            Reranker.create_model_coordinator(
                "monot5", None, False, device="cpu", num_few_shot_examples=1, few_shot_file="x.json"
            )

    def test_factory_forwards_fewshot_to_duot5(self):
        with self.assertRaisesRegex(ValueError, "does not support few-shot"):
            Reranker.create_model_coordinator(
                "duot5", None, False, device="cpu", num_few_shot_examples=1, few_shot_file="x.json"
            )


if __name__ == "__main__":
    unittest.main()
