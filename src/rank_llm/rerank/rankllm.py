import asyncio
import json
import logging
import os
import random
import warnings
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import yaml

from rank_llm.data import Request, Result
from rank_llm.rerank.inference_handler import BaseInferenceHandler

logger = logging.getLogger(__name__)


def shuffle_and_rescore(rerank_results: list[Result], rank_start: int, rank_end: int) -> None:
    """Shuffle candidates in ``[rank_start, rank_end)`` and rescore all candidates with ``1 / rank``."""
    for rerank_result in rerank_results:
        rerank_result.candidates[rank_start:rank_end] = random.sample(
            rerank_result.candidates[rank_start:rank_end],
            len(rerank_result.candidates[rank_start:rank_end]),
        )
        for i, cand in enumerate(rerank_result.candidates):
            cand.score = 1.0 / (i + 1)


# TODO(issue #236): Need to remove this after all the inference handlers are added
class PromptMode(Enum):
    UNSPECIFIED = "unspecified"
    RANK_GPT = "rank_GPT"
    RANK_GPT_APEER = "rank_GPT_APEER"
    LRL = "LRL"
    MONOT5 = "monot5"
    DUOT5 = "duot5"
    LiT5 = "LiT5"

    def __str__(self):
        return self.value


class RankLLM(ABC):
    def __init__(
        self,
        model: str,
        context_size: int,
        prompt_mode: PromptMode | None = None,
        prompt_template_path: str | None = None,
        num_few_shot_examples: int = 0,
        few_shot_file: str | None = None,
    ) -> None:
        self._model = model
        self._context_size = context_size
        self._prompt_mode = prompt_mode
        self._num_few_shot_examples = num_few_shot_examples
        self._few_shot_file = few_shot_file

        if prompt_mode:
            warnings.warn(
                "PromptMode is deprecated and will be removed in v0.30.0. "
                "It is ignored: prompt behavior is now driven by YAML templates. "
                "Please use the prompt_template_path argument with a valid YAML "
                "template instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        if not prompt_template_path:
            raise ValueError(
                "A YAML prompt template is required: pass prompt_template_path "
                "(CLI: --prompt-template-path) pointing to a template under "
                "src/rank_llm/rerank/prompt_templates/. The legacy prompt_mode "
                "argument no longer selects a template."
            )

        try:
            if not isinstance(prompt_template_path, str | os.PathLike):
                raise TypeError(f"Expected str or PathLike, got {type(prompt_template_path)}")

            with open(prompt_template_path) as file:
                data = yaml.safe_load(file)

                self._inference_handler = self._create_handler(data)
                print(f"Successfully created {data['method']} inference handler!")
        except FileNotFoundError as err:
            raise ValueError("Prompt template file missing or not found") from err

        if self._num_few_shot_examples > 0:
            if not few_shot_file:
                raise ValueError(
                    "few_shot_examples_file must be provided when num_few_shot_examples > 0"
                )
            self._load_few_shot_examples(few_shot_file)
        else:
            self._examples = []

    @abstractmethod
    def run_llm_batched(
        self, prompts: list[str | list[dict[str, str]]], **kwargs
    ) -> list[tuple[str, int]]:
        """
        Abstract method to run the target language model with a batch of prompts.

        Args:
            prompts (List[Union[str, List[Dict[str, str]]]): The list of prompts to be processed by the model.

        Returns:
            List[Tuple[str, int]]: A list of tuple objects containing the text responses and the number of tokens in the responses.
        """
        pass

    @abstractmethod
    def run_llm(self, prompt: str | list[dict[str, str]], **kwargs) -> tuple[str, int]:
        """
        Abstract method to run the target language model with a passed in prompt.

        Args:
            prompt (Union[str, List[Dict[str, str]]]): The prompt to be processed by the model.

        Returns:
            Tuple[str, int]: A tuple object containing the text response and the number of tokens in the response.
        """
        pass

    @abstractmethod
    def create_prompt_batched(
        self, results: list[Result], rank_start: int, rank_end: int
    ) -> list[tuple[str | list[dict[str, str]], int]]:
        """
        Abstract method to create a batch of prompts based on the results and given ranking range.

        Args:
            results (List[Result]): The list of result objects containing data for prompt generation.
            rank_start (int): The starting rank for prompt generation.
            rank_end (int): The ending rank for prompt generation.

        Returns:
            Tuple[List[Union[str, List[Dict[str, str]]], List[int]]: A tuple object containing the list of generated prompts and the list of number of tokens in the generated prompts.
        """
        pass

    @abstractmethod
    def create_prompt(
        self, result: Result, rank_start: int, rank_end: int
    ) -> tuple[str | list[dict[str, str]], int]:
        """
        Abstract method to create a prompt based on the result and given ranking range.

        Args:
            result (Result): The result object containing data for prompt generation.
            rank_start (int): The starting rank for prompt generation.
            rank_end (int): The ending rank for prompt generation.

        Returns:
            Tuple[Union[str, List[Dict[str, str]]], int]: A tuple object containing the generated prompt and the number of tokens in the generated prompt.
        """
        pass

    @abstractmethod
    def get_num_tokens(self, prompt: str | list[dict[str, str]]) -> int:
        """
        Abstract method to calculate the number of tokens contained in the given prompt.

        Args:
            prompt (Union[str, List[Dict[str, str]]]): The prompt for which to compute the token count for.

        Returns:
            int: The number of tokens in the given prompt.
        """
        pass

    @abstractmethod
    def cost_per_1k_token(self, input_token: bool) -> float:
        """
        Abstract method to calculate the cost per 1,000 tokens for the target language model.

        Args:
            input_token (bool): Flag to indicate if the cost is for input tokens or output tokens.

        Returns:
            float: The cost per 1,000 tokens.
        """
        pass

    @abstractmethod
    def num_output_tokens(self) -> int:
        """
        Abstract method to estimate the number of tokens in the model's output, constrained by max tokens for the target language model.

        Returns:
            int: The estimated number of output tokens.
        """
        pass

    @abstractmethod
    def rerank_batch(
        self,
        requests: list[Request],
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> list[Result]:
        """
        Reranks a list of requests using the RankLLM model_coordinator.

        This function applies a sliding window algorithm to rerank the results.
        Each window of results is processed by the RankLLM model_coordinator to obtain a new ranking.

        Args:
            requests (List[Request]): The list of requests. Each request has a query and a candidates list.
            rank_start (int, optional): The starting rank for processing. Defaults to 0.
            rank_end (int, optional): The end rank for processing. Defaults to 100.
            window_size (int, optional): The size of each sliding window. Defaults to 20.
            stride (int, optional): The stride size for moving the window. Defaults to 10.
            shuffle_candidates (bool, optional): Whether to shuffle candidates before reranking. Defaults to False.
            logging (bool, optional): Enables logging of the reranking process. Defaults to False.
            batched (bool, optional): Whether to use batched processing. Defaults to False.

        Returns:
            List[Result]: A list containing the reranked candidates.
        """
        pass

    async def rerank_batch_async(
        self,
        requests: list[Request],
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> list[Result]:
        """Async wrapper for backends without a native async path (runs sync rerank in a thread).

        Listwise subclasses that override this share an LLM concurrency limit per instance;
        for those, follow the contract documented on ``ListwiseRankLLM.rerank_batch_async``
        (one process, one long-lived event loop, one reranker instance).
        """
        return await asyncio.to_thread(
            self.rerank_batch,
            requests,
            rank_start,
            rank_end,
            shuffle_candidates,
            logging,
            **kwargs,
        )

    async def rerank_async(
        self,
        request: Request,
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> Result:
        """Async single-request rerank; implementations may override for cross-call concurrency.

        Listwise implementations document loop/instance constraints on ``rerank_batch_async``.
        """
        results = await self.rerank_batch_async(
            [request],
            rank_start=rank_start,
            rank_end=rank_end,
            shuffle_candidates=shuffle_candidates,
            logging=logging,
            **kwargs,
        )
        return results[0]

    @abstractmethod
    def get_output_filename(
        self,
        top_k_candidates: int,
        dataset_name: str,
        shuffle_candidates: bool,
        **kwargs: Any,
    ) -> str:
        """
        Returns the output filename used when writing rerank results to file
        """
        pass

    def _create_handler(self, template: dict[str, str]) -> BaseInferenceHandler:
        # TODO(issue #236 and #237): Need to modify function to select correct inference handler
        if "method" not in template:
            raise ValueError("Please provide a method section in the template")

        if template["method"] == "singleturn_listwise":
            from rank_llm.rerank.listwise.singleturn_listwise_inference_handler import (
                SingleTurnListwiseInferenceHandler,
            )

            return SingleTurnListwiseInferenceHandler(template)
        elif template["method"] == "multiturn_listwise":
            from rank_llm.rerank.listwise.multiturn_listwise_inference_handler import (
                MultiTurnListwiseInferenceHandler,
            )

            return MultiTurnListwiseInferenceHandler(template)
        elif template["method"] == "rankfid":
            from rank_llm.rerank.listwise.rankfid_inference_handler import (
                RankFIDInferenceHandler,
            )

            return RankFIDInferenceHandler(template)
        elif template["method"] == "pointwise":
            from rank_llm.rerank.pointwise.pointwise_inference_handler import (
                PointwiseInferenceHandler,
            )

            return PointwiseInferenceHandler(template)
        elif template["method"] == "pairwise":
            from rank_llm.rerank.pairwise.pairwise_inference_handler import (
                PairwiseInferenceHandler,
            )

            return PairwiseInferenceHandler(template)
        else:
            raise ValueError(f"Invalid template method: {template['method']}")

    def _load_few_shot_examples(self, file_path: str):
        try:
            with open(file_path) as json_file:
                self._examples = json.load(json_file)
        except FileNotFoundError as err:
            raise ValueError(f"Few-shot examples file not found: {file_path}") from err
        except json.JSONDecodeError as err:
            raise ValueError(f"Invalid JSON format in few-shot examples file: {file_path}") from err
