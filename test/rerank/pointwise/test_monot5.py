import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rank_llm.data import Candidate, Query, Result
from rank_llm.rerank.pointwise.monot5 import MonoT5

EXAMPLES = [
    {
        "conversations": [
            {"role": "user", "value": "Query: what is a cat Document: A cat is a small animal."},
            {"role": "assistant", "value": "true"},
        ]
    },
    {
        "conversations": [
            {"role": "user", "value": "Query: what is a cat Document: Dogs bark at night."},
            {"role": "assistant", "value": "false"},
        ]
    },
]


class WordTokenizer:
    """One token per word; ids index the words seen so far."""

    def __init__(self):
        self._words = []

    def encode(self, text, truncation=False, max_length=None, **kwargs):
        words = text.split()[: max_length if truncation else None]
        start = len(self._words)
        self._words.extend(words)
        return list(range(start, start + len(words)))

    def decode(self, ids, **kwargs):
        return " ".join(self._words[i] for i in ids)


@patch("rank_llm.rerank.pointwise.monot5.T5ForConditionalGeneration")
@patch("rank_llm.rerank.pointwise.monot5.T5Tokenizer")
class TestMonoT5FewShot(unittest.TestCase):
    def setUp(self):
        self.result = Result(
            query=Query(text="what is a dog", qid="q1"),
            candidates=[Candidate(docid="d1", score=1.0, doc={"text": "A dog is a pet."})],
        )

    def _create_prompt(self, tokenizer_cls, num_examples):
        tokenizer_cls.from_pretrained.return_value = WordTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            few_shot_file = Path(tmp) / "examples.json"
            few_shot_file.write_text(json.dumps(EXAMPLES))
            reranker = MonoT5(
                model="monot5",
                num_few_shot_examples=num_examples,
                few_shot_file=str(few_shot_file),
                device="cpu",
            )
        prompt, token_count = reranker.create_prompt(self.result, 0)
        self.assertEqual(token_count, len(prompt.split()))
        return prompt

    def test_prompt_includes_requested_examples(self, tokenizer_cls, _):
        target = "Query: what is a dog Document: A dog is a pet. Relevant: "
        for num_examples in (1, 2):
            with self.subTest(num_examples=num_examples):
                prompt = self._create_prompt(tokenizer_cls, num_examples)

                self.assertIn("A cat is a small animal. Relevant: true", prompt)
                self.assertEqual("Dogs bark at night. Relevant: false" in prompt, num_examples == 2)
                self.assertTrue(prompt.endswith(target))

    def test_zero_shot_prompt_has_no_examples(self, tokenizer_cls, _):
        prompt = self._create_prompt(tokenizer_cls, 0)

        self.assertEqual(prompt, "Query: what is a dog Document: A dog is a pet. Relevant: ")


if __name__ == "__main__":
    unittest.main()
