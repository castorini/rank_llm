import sys
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rank_llm.api.runtime import ServerConfig, initialize_reranker
from rank_llm.data import Candidate, Query, Request
from rank_llm.rerank.pointwise.rlhn_reranker import RLHNReranker, _document_text
from rank_llm.rerank.reranker import Reranker


class TestRLHNReranker(unittest.TestCase):
    def test_http_cache_reuses_effective_settings(self):
        config = ServerConfig(model_path="rlhn/Qwen2.5-3B-rlhn-680K-reranker", batch_size=None)
        with patch.object(
            Reranker, "create_model_coordinator", return_value=MagicMock()
        ) as factory:
            first = initialize_reranker(config)
            second = initialize_reranker(config, replace(config, batch_size=16))
            third = initialize_reranker(config, replace(config, context_size=512))
            fourth = initialize_reranker(
                config,
                replace(
                    config,
                    prompt_template_path="src/rank_llm/rerank/prompt_templates/rlhn_reranker_template.yaml",
                ),
            )
        self.assertIs(first, second)
        self.assertIs(first, third)
        self.assertIs(first, fourth)
        factory.assert_called_once()

        provider = ServerConfig(
            model_path="Qwen/Qwen3-Reranker-4B",
            batch_size=None,
            base_url="http://localhost:8000/v1",
            pointwise_vllm=True,
            use_openrouter=True,
        )
        with patch.object(
            Reranker, "create_model_coordinator", return_value=MagicMock()
        ) as factory:
            first = initialize_reranker(provider)
            second = initialize_reranker(provider, replace(provider, batch_size=32))
        self.assertIs(first, second)
        factory.assert_called_once()

    def test_rejects_custom_prompt_template(self):
        with self.assertRaisesRegex(ValueError, "fixed prompt template"):
            RLHNReranker(prompt_template_path="custom.yaml")

    def test_greenhouse_document_format(self):
        cases = [
            ({"contents": "first", "text": "second"}, "first"),
            ({"contents": "", "text": "fallback"}, "fallback"),
            ({"title": "Headline", "text": "Article\n body"}, "Headline Article body"),
            ({"title": "Headline", "contents": "Headline\nArticle body"}, "Headline Article body"),
            ({"contents": "Title: Headline Content: Article body"}, "Headline Article body"),
            ({"contents": "Title: Headline Content:"}, "Headline"),
            ({"contents": "Title: Content: Article body"}, "Article body"),
            ({"contents": "Title: Headline Content: Headline body"}, "Headline body"),
            ({"contents": "Title: literal text"}, "Title: literal text"),
            ({"text": "Title: X Content: Y"}, "Title: X Content: Y"),
            ({"title": "Headline"}, "Headline"),
            ({"contents": "  a\t b\n c  "}, "a b c"),
            ({}, ""),
            *[
                ({key: "extra  field"}, "extra field")
                for key in ("segment", "content", "body", "passage")
            ],
        ]
        for doc, expected in cases:
            with self.subTest(doc=doc):
                self.assertEqual(_document_text(doc), expected)

    def test_factory_scores_and_sorts_candidates(self):
        peft = ModuleType("peft")
        peft.PeftConfig = MagicMock()
        peft.PeftModel = MagicMock()
        peft.PeftConfig.from_pretrained.return_value = SimpleNamespace(
            base_model_name_or_path="base"
        )

        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.encode.side_effect = lambda text, **kwargs: list(range(len(text)))
        tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([[1], [2], [3]])}

        base = MagicMock()
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        model.return_value.logits = torch.tensor([[2.0], [-1.0], [0.5]])
        peft.PeftModel.from_pretrained.return_value = model

        with (
            patch.dict(sys.modules, {"peft": peft}),
            patch(
                "rank_llm.rerank.pointwise.rlhn_reranker.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch(
                "rank_llm.rerank.pointwise.rlhn_reranker.AutoModelForSequenceClassification.from_pretrained",
                return_value=base,
            ),
        ):
            coordinator = Reranker.create_model_coordinator(
                "rlhn/Qwen2.5-3B-rlhn-680K-reranker", None, False, device="cpu", batch_size=3
            )
            request = Request(
                Query("best answer", "q1"),
                [
                    Candidate("a", 0, {"text": "ignored", "contents": "  first "}),
                    Candidate("b", 0, {"title": "second", "contents": "second"}),
                    Candidate("c", 0, {"title": "Third", "body": "last\n"}),
                ],
            )
            result = coordinator.rerank_batch([request])[0]

        self.assertIsInstance(coordinator, RLHNReranker)
        peft.PeftModel.from_pretrained.assert_called_once_with(
            base, "rlhn/Qwen2.5-3B-rlhn-680K-reranker"
        )
        self.assertEqual(base.config.pad_token_id, 0)
        self.assertEqual(
            tokenizer.call_args.args[0],
            [
                "query: best answer passage: first",
                "query: best answer passage: second",
                "query: best answer passage: Third last",
            ],
        )
        self.assertEqual([candidate.docid for candidate in result.candidates], ["a", "c", "b"])
        self.assertEqual([candidate.score for candidate in result.candidates], [2.0, 0.5, -1.0])


if __name__ == "__main__":
    unittest.main()
