"""RLHN Qwen2.5 sequence classification adapter."""

from importlib.resources import files
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rank_llm.data import Result
from rank_llm.rerank.pointwise.pointwise_rankllm import PointwiseRankLLM

TEMPLATES = files("rank_llm.rerank.prompt_templates")
TEMPLATE = TEMPLATES / "rlhn_reranker_template.yaml"


def _document_text(doc: dict[str, Any]) -> str:
    """Match Greenhouse eval/rerank_eval.py::doc_text, with RankLLM field fallbacks."""
    fields = ("contents", "text", "segment", "content", "body", "passage")
    passage = next((doc[key] for key in fields if doc.get(key)), "")
    title = doc.get("title")
    # Some cached BM25 runs serialize both fields into a single contents string.
    if not title and doc.get("contents") and passage.startswith("Title: "):
        headline, separator, body = passage.removeprefix("Title:").partition(" Content:")
        if separator and (not body or body.startswith(" ")):
            title, passage = headline.strip(), body.lstrip()
    if title and not passage.startswith(title):
        passage = f"{title}\n{passage}"
    return " ".join(passage.split())


class RLHNReranker(PointwiseRankLLM):
    def __init__(
        self,
        model: str = "rlhn/Qwen2.5-3B-rlhn-680K-reranker",
        prompt_template_path: str = TEMPLATE,
        device: str = "cuda",
        batch_size: int = 16,
    ):
        if Path(prompt_template_path).resolve() != Path(TEMPLATE).resolve():
            raise ValueError("RLHN reranker uses a fixed prompt template")
        super().__init__(
            model=model,
            context_size=512,
            prompt_template_path=prompt_template_path,
            device=device,
            batch_size=batch_size,
        )
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(model)
        self._tokenizer = AutoTokenizer.from_pretrained(adapter.base_model_name_or_path)
        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = AutoModelForSequenceClassification.from_pretrained(
            adapter.base_model_name_or_path, num_labels=1, dtype=dtype
        )
        base.config.pad_token_id = self._tokenizer.pad_token_id
        self._llm = PeftModel.from_pretrained(base, model).to(device).eval()

    def create_prompt(self, result: Result, index: int) -> tuple[str, int]:
        values = {
            "query": result.query.text,
            "doc_content": _document_text(result.candidates[index].doc or {}),
        }
        prompt = self._inference_handler._format_template("body", values)
        return prompt, self.get_num_tokens(prompt)

    @torch.no_grad()
    def run_llm_batched(self, prompts: list[str]) -> tuple[list[str], list[int], list[float]]:
        batch = self._tokenizer(
            prompts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self._device)
        scores = self._llm(**batch).logits.float().view(-1).tolist()
        return [str(score) for score in scores], [0] * len(scores), scores

    def run_llm(self, prompt: str) -> tuple[str, int, float]:
        output, counts, scores = self.run_llm_batched([prompt])
        return output[0], counts[0], scores[0]

    def get_num_tokens(self, prompt: str) -> int:
        return len(self._tokenizer.encode(prompt, truncation=True, max_length=512))

    def num_output_tokens(self) -> int:
        return 0

    def cost_per_1k_token(self, input_token: bool) -> float:
        return 0.0
