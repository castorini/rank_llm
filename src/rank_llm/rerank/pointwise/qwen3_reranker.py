"""Local Qwen3-Reranker scoring, matching the Greenhouse Table 1 setup."""

from importlib.resources import files
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rank_llm.data import Result
from rank_llm.rerank.pointwise.pointwise_rankllm import PointwiseRankLLM

TEMPLATES = files("rank_llm.rerank.prompt_templates")
TASK = "Given a web search query, retrieve relevant passages that answer the query"


class Qwen3Reranker(PointwiseRankLLM):
    def __init__(
        self,
        model: str,
        prompt_template_path: str = TEMPLATES / "qwen3_reranker_template.yaml",
        device: str = "cuda",
        batch_size: int = 4,
    ):
        if (
            Path(prompt_template_path).resolve()
            != Path(TEMPLATES / "qwen3_reranker_template.yaml").resolve()
        ):
            raise ValueError("Qwen3-Reranker uses a fixed prompt template")
        super().__init__(
            model=model,
            context_size=8192,
            prompt_template_path=prompt_template_path,
            device=device,
            batch_size=batch_size,
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self._llm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device).eval()
        self._yes = self._tokenizer.convert_tokens_to_ids("yes")
        self._no = self._tokenizer.convert_tokens_to_ids("no")
        self._prefix = self._encode(
            "<|im_start|>system\nJudge whether the Document meets the "
            "requirements based on the Query and the Instruct provided. Note "
            'that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
        ) + self._encode(f"<Instruct>: {TASK}\n<Query>: ")
        self._middle = self._encode("\n<Document>: ")
        self._suffix = self._encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)

    def create_prompt(self, result: Result, index: int) -> tuple[list[int], int]:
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
        if doc.get("title"):
            passage = f"{doc['title']}\n{passage}"
        ids = (
            self._prefix
            + self._encode(result.query.text)[:128]
            + self._middle
            + self._encode(passage)[:512]
            + self._suffix
        )
        return ids, len(ids)

    @torch.no_grad()
    def run_llm_batched(self, prompts: list[list[int]]) -> tuple[list[str], list[int], list[float]]:
        batch = self._tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(
            self._device
        )
        logits = self._llm(**batch).logits[:, -1, :].float()
        scores = (logits[:, self._yes] - logits[:, self._no]).tolist()
        return [str(score) for score in scores], [0] * len(scores), scores

    def run_llm(self, prompt: list[int]) -> tuple[str, int, float]:
        output, counts, scores = self.run_llm_batched([prompt])
        return output[0], counts[0], scores[0]

    def get_num_tokens(self, prompt: list[int]) -> int:
        return len(prompt)

    def num_output_tokens(self) -> int:
        return 0

    def cost_per_1k_token(self, input_token: bool) -> float:
        return 0.0
