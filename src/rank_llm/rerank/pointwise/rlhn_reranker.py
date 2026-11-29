"""RLHN Qwen2.5 sequence classification adapter."""

from importlib.resources import files
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rank_llm.data import Result
from rank_llm.rerank.pointwise.pointwise_rankllm import PointwiseRankLLM

TEMPLATES = files("rank_llm.rerank.prompt_templates")


class RLHNReranker(PointwiseRankLLM):
    def __init__(
        self,
        model: str = "rlhn/Qwen2.5-3B-rlhn-680K-reranker",
        prompt_template_path: str = TEMPLATES / "rlhn_reranker_template.yaml",
        device: str = "cuda",
        batch_size: int = 16,
    ):
        if (
            Path(prompt_template_path).resolve()
            != Path(TEMPLATES / "rlhn_reranker_template.yaml").resolve()
        ):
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
        doc = result.candidates[index].doc
        passage = next(
            (
                doc[k]
                for k in ("text", "segment", "contents", "content", "body", "passage")
                if doc.get(k)
            ),
            None,
        )
        if passage is None:
            raise ValueError("Candidate document has no passage text")
        title = f"{doc['title']} " if doc.get("title") else ""
        prompt = self._inference_handler._format_template(
            "body", {"query": result.query.text, "doc_content": title + passage}
        )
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
