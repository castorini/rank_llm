from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from rank_llm.data import Candidate, Query
from rank_llm.rerank.pointwise.qwen3_reranker import Qwen3Reranker
from rank_llm.rerank.pointwise.rlhn_reranker import RLHNReranker
from rank_llm.rerank.reranker import Reranker


class Batch(dict):
    def to(self, device):
        return self


class TestTable1Rerankers(TestCase):
    def test_qwen3_uses_yes_no_logit_gap_and_field_caps(self):
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: list(text.encode())
        tokenizer.convert_tokens_to_ids.side_effect = lambda token: {"yes": 1, "no": 2}[token]
        tokenizer.pad.return_value = Batch(input_ids=torch.tensor([[1]]))
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        model.return_value = SimpleNamespace(logits=torch.tensor([[[0.0, 3.0, 1.0]]]))

        with (
            patch(
                "rank_llm.rerank.pointwise.qwen3_reranker.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch(
                "rank_llm.rerank.pointwise.qwen3_reranker.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ),
        ):
            reranker = Reranker.create_model_coordinator(
                "Qwen/Qwen3-Reranker-4B", None, False, device="cpu", batch_size=1
            )

        self.assertIsInstance(reranker, Qwen3Reranker)
        result = SimpleNamespace(
            query=Query("q" * 200, "q1"),
            candidates=[Candidate("d1", 0, {"contents": "d" * 600})],
        )
        ids, count = reranker.create_prompt(result, 0)
        self.assertEqual(count, len(ids))
        self.assertEqual(
            ids,
            reranker._prefix
            + list(("q" * 128).encode())
            + reranker._middle
            + list(("d" * 512).encode())
            + reranker._suffix,
        )
        self.assertEqual(reranker.run_llm_batched([ids])[2], [2.0])

    def test_rlhn_dispatch_uses_sequence_classifier(self):
        with patch("rank_llm.rerank.pointwise.rlhn_reranker.RLHNReranker") as cls:
            coordinator = Reranker.create_model_coordinator(
                "rlhn/Qwen2.5-3B-rlhn-680K-reranker", None, False, device="cpu"
            )
        self.assertIs(coordinator, cls.return_value)
        self.assertEqual(cls.call_args.kwargs["model"], "rlhn/Qwen2.5-3B-rlhn-680K-reranker")

    def test_rlhn_pair_format(self):
        reranker = RLHNReranker.__new__(RLHNReranker)
        reranker._tokenizer = MagicMock()
        reranker._tokenizer.encode.return_value = [1, 2, 3]
        result = SimpleNamespace(
            query=Query("waterloo", "q1"),
            candidates=[Candidate("d1", 0, {"title": "University", "contents": "Ontario"})],
        )
        prompt, count = reranker.create_prompt(result, 0)
        self.assertEqual(prompt, "query: waterloo passage: University Ontario")
        self.assertEqual(count, 3)
