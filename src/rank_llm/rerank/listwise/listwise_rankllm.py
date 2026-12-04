import asyncio
import copy
import inspect
import logging
import math
import random
from abc import ABC
from collections import deque
from collections.abc import Callable
from datetime import datetime
from typing import Any

from tqdm import tqdm

from rank_llm.data import InferenceInvocation, Request, Result
from rank_llm.rerank.listwise.response_utils import clean_ranking_response
from rank_llm.rerank.listwise.singleturn_listwise_inference_handler import (
    SUBSET_SELECTION_KEY,
)
from rank_llm.rerank.rankllm import PromptMode, RankLLM
from rank_llm.utils import default_device

logger = logging.getLogger(__name__)

ALPH_START_IDX = ord("A") - 1


class ListwiseRankLLM(RankLLM, ABC):
    """
    Abstract base class that all listwise rerankers inherit.

    All children of ListwiseRankLLM must implement these functions:
        - rerank_batched
        - run_llm_batched
        - run_llm
        - create_prompt_batched
        - create_prompt
        - get_num_tokens
        - cost_per_1k_token
        - num_output_tokens
    """

    def __init__(
        self,
        model: str,
        context_size: int,
        prompt_mode: PromptMode | None = None,
        prompt_template_path: str | None = None,
        num_few_shot_examples: int = 0,
        few_shot_file: str | None = None,
        device: str | None = None,
        window_size: int = 20,
        stride: int = 10,
        use_alpha: bool = False,
        batch_size: int = 32,
        max_passage_words: int = 300,
    ) -> None:
        super().__init__(
            model=model,
            context_size=context_size,
            prompt_mode=prompt_mode,
            prompt_template_path=prompt_template_path,
            num_few_shot_examples=num_few_shot_examples,
            few_shot_file=few_shot_file,
        )
        self._window_size = window_size
        self._device = device or default_device()
        self._use_alpha = use_alpha
        self._batch_size = batch_size
        self._stride = stride
        self._max_passage_words = max_passage_words
        # Shared across concurrent rerank_batch_async / rerank_async calls on one instance.
        # Requires one process, one long-lived event loop, and one reranker instance (see rerank_async).
        self._llm_concurrency_sem: asyncio.Semaphore | None = None

        if self._stride <= 0 or self._stride > self._window_size:
            raise ValueError(
                f"stride must satisfy 0 < stride <= window_size "
                f"(got stride={stride}, window_size={window_size})"
            )

    def _get_llm_concurrency_sem(self) -> asyncio.Semaphore:
        """Semaphore limiting in-flight LLM calls across overlapping async rerank operations.

        The semaphore is tied to the event loop in which it is first created; reuse the same
        reranker only under that loop (see ``rerank_async``).
        """
        if self._llm_concurrency_sem is None:
            self._llm_concurrency_sem = asyncio.Semaphore(max(self._batch_size, 1))
        return self._llm_concurrency_sem

    def get_output_filename(
        self,
        top_k_candidates: int,
        dataset_name: str,
        shuffle_candidates: bool,
        **kwargs: Any,
    ) -> str:
        _modelname = self._model.split("/")[-1]
        if _modelname.startswith("checkpoint"):
            _modelname = self._model.split("/")[-2] + "_" + _modelname
        name = f"{_modelname}_{self._context_size}_{top_k_candidates}"
        if dataset_name:
            name = f"{name}_{dataset_name}"
        if self._num_few_shot_examples > 0:
            name += f"_{self._num_few_shot_examples}_shot"
        return (
            f"{name}_shuffled_{datetime.isoformat(datetime.now())}"
            if shuffle_candidates
            else f"{name}_{datetime.isoformat(datetime.now())}"
        )

    def max_tokens(self) -> int:
        """
        Returns the maximum number of tokens for a given model

        Returns:
            int: The maximum token count.
        """
        return self._context_size

    def reduce_max_passage_words(
        self,
        current_max_words: int,
        current_window_size: int,
        prompt_tokens: int,
    ) -> int:
        """Reduce a passage budget after an exact prompt-size check overflows."""
        if current_window_size <= 0:
            raise ValueError("current_window_size must be greater than 0")
        available_tokens = self.max_tokens() - self.num_output_tokens(current_window_size)
        overflow_tokens = max(prompt_tokens - available_tokens, 0)
        if overflow_tokens and current_max_words <= 1:
            raise ValueError("Prompt cannot fit within the model context at one word per passage")
        reduction = max(
            1,
            math.ceil(overflow_tokens * 0.75 / current_window_size),
        )
        return max(1, current_max_words - reduction)

    def fit_prompt_to_context(
        self,
        render_prompt: Callable[[int], tuple[Any, int]],
        current_window_size: int,
    ) -> tuple[Any, int]:
        """Find the largest passage limit whose rendered prompt fits.

        The configured passage limit is an upper bound. After an overflow, use
        a binary search between the last failing and last fitting limits so an
        approximate token-to-word ratio cannot permanently over-truncate text.
        """
        budget = self.max_tokens() - self.num_output_tokens(current_window_size)
        configured_limit = self._max_passage_words
        prompt, prompt_tokens = render_prompt(configured_limit)
        if prompt_tokens <= budget:
            return prompt, prompt_tokens

        # Use the measured overflow to seed the search near the fitting bound.
        # This is especially important for remote token counters such as
        # Gemini's, where every candidate check is an RPC.
        candidate = self.reduce_max_passage_words(
            current_max_words=configured_limit,
            current_window_size=current_window_size,
            prompt_tokens=prompt_tokens,
        )
        prompt, prompt_tokens = render_prompt(candidate)
        if prompt_tokens <= budget:
            best: tuple[Any, int] | None = (prompt, prompt_tokens)
            low, high = candidate + 1, configured_limit - 1
        else:
            best = None
            low, high = 1, candidate - 1

        while low <= high:
            candidate = (low + high) // 2
            prompt, prompt_tokens = render_prompt(candidate)
            if prompt_tokens <= budget:
                best = (prompt, prompt_tokens)
                low = candidate + 1
            else:
                high = candidate - 1

        if best is None:
            raise ValueError("Prompt cannot fit within the model context at one word per passage")
        return best

    async def run_llm_async(
        self,
        prompt: str | list[dict[str, str]],
        current_window_size: int | None = None,
    ) -> tuple:
        """
        Async wrapper around run_llm. Subclasses with native async backends
        (AsyncLLMEngine, AsyncOpenAI) should override this for true concurrency.
        The default implementation runs run_llm in a thread-pool executor so
        that synchronous backends don't block the event loop.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.run_llm(prompt, current_window_size=current_window_size)
        )

    def _apply_llm_output_to_result(
        self,
        result: Result,
        llm_out: tuple,
        prompt: str | list[dict[str, str]],
        in_token_count: int,
        rank_start: int,
        rank_end: int,
        logging: bool = False,
        populate_invocations_history: bool = False,
    ) -> Result:
        """
        Applies a single LLM output to a result object: records invocation history
        (if requested) and applies the permutation.
        """
        if len(llm_out) == 2:
            # Legacy format (text, out_token_count)
            permutation, out_token_count = llm_out
            if logging:
                logger.debug(f"output: {permutation}")
            if populate_invocations_history:
                if result.invocations_history is None:
                    result.invocations_history = []
                result.invocations_history.append(
                    InferenceInvocation(
                        prompt,
                        permutation,
                        in_token_count,
                        out_token_count,
                        output_validation_regex=self._inference_handler.template[
                            "output_validation_regex"
                        ],
                        output_extraction_regex=self._inference_handler.template[
                            "output_extraction_regex"
                        ],
                        **self._selection_record(result, rank_start, rank_end),
                    )
                )
        else:
            # New format (text, reasoning, usage)
            assert len(llm_out) == 3
            permutation, reasoning, usage = llm_out
            in_token_count = (
                usage.get("prompt_tokens") or usage.get("input_tokens") or in_token_count
            )
            out_token_count = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            if logging:
                logger.debug(f"output: {permutation}")
            if populate_invocations_history:
                if result.invocations_history is None:
                    result.invocations_history = []
                result.invocations_history.append(
                    InferenceInvocation(
                        prompt,
                        permutation,
                        in_token_count,
                        out_token_count,
                        reasoning=reasoning,
                        token_usage=usage,
                        output_validation_regex=self._inference_handler.template[
                            "output_validation_regex"
                        ],
                        output_extraction_regex=self._inference_handler.template[
                            "output_extraction_regex"
                        ],
                        **self._selection_record(result, rank_start, rank_end),
                    )
                )
        return self.receive_permutation(result, permutation, rank_start, rank_end, logging)

    def permutation_pipeline(
        self,
        result: Result,
        rank_start: int,
        rank_end: int,
        logging: bool = False,
        populate_invocations_history: bool = True,
    ) -> Result:
        """
        Runs the permutation pipeline on the passed in result set within the passed in rank range.

        Args:
            result (Result): The result object to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.

        Returns:
            Result: The processed result object after applying permutation.
        """
        prompt, in_token_count = self.create_prompt(result, rank_start, rank_end)
        if logging:
            logger.info(f"Prompt: {prompt}\n")
        llm_result = self.run_llm(prompt, current_window_size=rank_end - rank_start)
        ## Legacy format (text, out_token_count)
        if len(llm_result) == 2:
            permutation, out_token_count = llm_result
            if logging:
                print(f"Output: {permutation}")
            if populate_invocations_history:
                inference_invocation = InferenceInvocation(
                    prompt,
                    permutation,
                    in_token_count,
                    out_token_count,
                    output_validation_regex=self._inference_handler.template[
                        "output_validation_regex"
                    ],
                    output_extraction_regex=self._inference_handler.template[
                        "output_extraction_regex"
                    ],
                    **self._selection_record(result, rank_start, rank_end),
                )
                result.invocations_history.append(inference_invocation)
        else:
            ## New format (text, reasoning, usage)
            permutation, reasoning, usage = llm_result
            in_token_count = (
                usage.get("prompt_tokens") or usage.get("input_tokens") or in_token_count
            )
            out_token_count = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            if logging:
                print(f"Output: {permutation}")
            if populate_invocations_history:
                if result.invocations_history is None:
                    result.invocations_history = []
                inference_invocation = InferenceInvocation(
                    prompt,
                    permutation,
                    in_token_count,
                    out_token_count,
                    reasoning=reasoning,
                    token_usage=usage,
                    output_validation_regex=self._inference_handler.template[
                        "output_validation_regex"
                    ],
                    output_extraction_regex=self._inference_handler.template[
                        "output_extraction_regex"
                    ],
                    **self._selection_record(result, rank_start, rank_end),
                )
                result.invocations_history.append(inference_invocation)
        result = self.receive_permutation(result, permutation, rank_start, rank_end, logging)
        return result

    def shuffle_and_rescore(self, rerank_results: list[Result], rank_start: int, rank_end: int):
        """
        Shuffles candidates between rank_start and rank_end, and rescales scores based on new rank.

        Args:
            rerank_results (List[Result]): List of Result objects to process.
            rank_start (int): Start index for ranking.
            rank_end (int): End index for ranking.
        """
        for rerank_result in rerank_results:
            # Shuffle rerank_result hits between rank_start and rank_end
            rerank_result.candidates[rank_start:rank_end] = random.sample(
                rerank_result.candidates[rank_start:rank_end],
                len(rerank_result.candidates[rank_start:rank_end]),
            )
            # Rescore all candidates with 1/rank
            for i, cand in enumerate(rerank_result.candidates):
                cand.score = 1.0 / (i + 1)

    def _selects_subset(self) -> bool:
        """Whether the prompt template declares a selector (`subset_selection: true`)."""
        handler = getattr(self, "_inference_handler", None)
        template = getattr(handler, "template", None) or {}
        return template.get(SUBSET_SELECTION_KEY) is True

    def _selection_record(self, result: Result, rank_start: int, rank_end: int) -> dict[str, Any]:
        """Fields a selector call adds to its InferenceInvocation; empty otherwise.

        Besides the flag, a selector call records how many candidates its
        prompt showed. Response analysis uses that as the window size: counting
        identifiers in the prompt would also count a template's example
        identifiers, such as RubricRanker's "e.g. [2] [1] [4]".
        """
        if not self._selects_subset():
            return {}
        return {
            "subset_selection": True,
            "num_candidates": len(result.candidates[rank_start:rank_end]),
        }

    def _cost_stride(self) -> int:
        """The window step the cost estimates assume.

        A selector's step depends on how many candidates each window selects,
        but every window takes in at least one new candidate, so its estimates
        assume a step of 1: the most windows it can need.
        """
        return 1 if self._selects_subset() else self._stride

    def _num_selected(self, permutation: str, window_len: int) -> int:
        """How many candidates of a window the model's output names.

        These are the candidates receive_permutation moves to the front of the
        window; an output it cannot parse names none.
        """
        try:
            return len(self._parse_ranked_ids(permutation, window_len))
        except Exception:
            return 0

    def _next_selection_window(
        self, start: int, num_selected: int, window_size: int, rank_start: int
    ) -> tuple[int, int]:
        """The window after [start, ...) for a selector, as (start, end).

        The selection sits at [start, start + num_selected) and is carried up
        whole, in the model's order; the rest of the window is dropped, and new
        candidates from above fill the freed slots. The step is the number
        dropped, so the configured stride is not used. A window that selects
        every candidate would leave no slot, so its last-ranked one is dropped.
        """
        kept = num_selected
        if kept >= window_size:
            kept = window_size - 1
            logger.warning(
                f"Selector kept all {num_selected} candidates of the window at "
                f"[{start}, {start + num_selected}); dropping its last-ranked "
                f"candidate so the next window can take in a new one."
            )
        end = start + kept
        return max(end - window_size, rank_start), end

    @staticmethod
    def _keep_final_selection(result: Result, rank_start: int, num_selected: int) -> None:
        """After a selector's last window, keep only that window's selection.

        Candidates ranked above rank_start are outside the reranked range and
        stay; everything after the selection, including candidates past
        rank_end that no window judged, is dropped.
        """
        del result.candidates[rank_start + num_selected :]

    @staticmethod
    def _count_windows(
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        window_size: int,
        stride: int,
    ) -> int:
        """Return the number of sliding-window passes for a single request."""
        end_pos = min(rank_end, num_candidates)
        start_pos = max(end_pos - window_size, rank_start)
        count = 0
        prev_start_pos = None
        while end_pos > start_pos and prev_start_pos != rank_start:
            count += 1
            prev_start_pos = start_pos
            end_pos -= stride
            start_pos -= stride
            start_pos = max(start_pos, rank_start)
        return count

    async def _sliding_windows_batched_async(
        self,
        requests: list[Request],
        rank_start: int,
        rank_end: int,
        top_k_retrieve: int,
        shuffle_candidates: bool = False,
        logging: bool = False,
        populate_invocations_history: bool = False,
        *,
        isolate_llm_slots: bool = False,
    ) -> list[Result]:
        """
        Async sliding-window rerank for one or more requests.

        isolate_llm_slots: if True, use a fresh semaphore for this invocation only (legacy
        sync rerank_batch behavior). If False, use this instance's shared semaphore so
        overlapping rerank_async / rerank_batch_async calls share the same in-flight cap.
        """
        stride = self._stride
        window_size = min(self._window_size, top_k_retrieve)

        rerank_results = [
            Result(
                query=copy.deepcopy(request.query),
                candidates=copy.deepcopy(request.candidates),
                invocations_history=[],
            )
            for request in requests
        ]
        if shuffle_candidates:
            self.shuffle_and_rescore(rerank_results, rank_start, rank_end)

        work_queue: deque = deque()
        for idx in range(len(rerank_results)):
            end_pos = min(rank_end, len(rerank_results[idx].candidates))
            start_pos = max(end_pos - window_size, rank_start)
            if end_pos > start_pos:
                work_queue.append((idx, start_pos, end_pos))

        selects_subset = self._selects_subset()
        if selects_subset:
            # A selector's windows depend on its selections: each is counted
            # when it is scheduled.
            total_work = len(work_queue)
        else:
            total_work = sum(
                self._count_windows(len(r.candidates), rank_start, rank_end, window_size, stride)
                for r in rerank_results
            )
        progress = tqdm(total=total_work, desc="Sliding windows")

        if isolate_llm_slots:
            semaphore = asyncio.Semaphore(max(self._batch_size, 1))
        else:
            semaphore = self._get_llm_concurrency_sem()

        pending_tasks: set = set()

        async def _process_one(idx: int, s: int, e: int) -> None:
            async with semaphore:
                prompt, in_tok = self.create_prompt(rerank_results[idx], s, e)
                if logging:
                    logger.debug(f"[req {idx}] window [{s}, {e}] prompt: {prompt}\n")
                llm_out = await self.run_llm_async(prompt, e - s)
                rerank_results[idx] = self._apply_llm_output_to_result(
                    rerank_results[idx],
                    llm_out,
                    prompt,
                    in_tok,
                    s,
                    e,
                    logging,
                    populate_invocations_history,
                )
                progress.update(1)

                if selects_subset:
                    num_selected = self._num_selected(llm_out[0], e - s)
                    if s == rank_start:
                        self._keep_final_selection(rerank_results[idx], rank_start, num_selected)
                        return
                    next_start, next_end = self._next_selection_window(
                        s, num_selected, window_size, rank_start
                    )
                    progress.total += 1
                    progress.refresh()
                else:
                    next_end = e - stride
                    next_start = s - stride
                    next_start = max(next_start, rank_start)
                if next_end > next_start and s != rank_start:
                    task = asyncio.ensure_future(_process_one(idx, next_start, next_end))
                    pending_tasks.add(task)
                    task.add_done_callback(pending_tasks.discard)

        async def _run_all() -> None:
            for idx, s, e in work_queue:
                task = asyncio.ensure_future(_process_one(idx, s, e))
                pending_tasks.add(task)
                task.add_done_callback(pending_tasks.discard)
            while pending_tasks:
                await asyncio.wait(list(pending_tasks))

        await _run_all()
        progress.close()
        return rerank_results

    def sliding_windows_batched(
        self,
        requests: list[Request],
        rank_start: int,
        rank_end: int,
        top_k_retrieve: int,
        shuffle_candidates: bool = False,
        logging: bool = False,
        populate_invocations_history: bool = False,
    ) -> list[Result]:
        """
        Applies the sliding window algorithm to the reranking process for a batch of result objects.

        Uses a streaming work-queue approach: prompts are created lazily in mini-batches of
        self._batch_size, so at most batch_size prompts live in RAM at any time. Requests are
        processed independently — as soon as one request finishes a window its next window is
        immediately enqueued, keeping the LLM fully utilised without waiting for a lagging peer.

        Args:
            requests (List[Request]): The list of request objects to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            top_k_retrieve (int): The number of candidate documents retrieved from the first-stage retrieval system before reranking.
            shuffle_candidates (bool, optional): Flag to shuffle candidates before processing. Defaults to False.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.
            populate_invocations_history (bool, optional): Whether to record invocation history.
        Returns:
            List[Result]: The list of result objects after applying the sliding window technique.
        """

        async def _run() -> list[Result]:
            try:
                return await self._sliding_windows_batched_async(
                    requests,
                    rank_start,
                    rank_end,
                    top_k_retrieve,
                    shuffle_candidates,
                    logging,
                    populate_invocations_history,
                    isolate_llm_slots=True,
                )
            finally:
                # The loop ends with asyncio.run below; an OpenAI-SDK handler
                # must release its connections on it (see its aclose()).
                aclose = getattr(getattr(self, "_vllm_handler", None), "aclose", None)
                if aclose is not None:
                    result = aclose()
                    if inspect.isawaitable(result):
                        await result

        return asyncio.run(_run())

    async def rerank_batch_async(
        self,
        requests: list[Request],
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        *,
        isolate_llm_slots: bool = False,
        **kwargs: Any,
    ) -> list[Result]:
        """Async sliding-window rerank; overlapping calls share this instance's LLM slot cap.

        Contract: use **one process**, **one long-lived asyncio event loop**, and **one
        reranker instance** for concurrent ``rerank_batch_async`` / ``rerank_async`` calls.
        Do not reuse the same instance across separate ``asyncio.run()`` invocations or
        different loops; the shared semaphore is bound to the loop where it was created.
        """
        top_k_retrieve: int = kwargs.get("top_k_retrieve", rank_end)
        rank_end_adj = min(top_k_retrieve, rank_end)
        populate_invocations_history: bool = kwargs.get("populate_invocations_history", False)
        return await self._sliding_windows_batched_async(
            requests,
            rank_start=max(rank_start, 0),
            rank_end=rank_end_adj,
            top_k_retrieve=top_k_retrieve,
            shuffle_candidates=shuffle_candidates,
            logging=logging,
            populate_invocations_history=populate_invocations_history,
            isolate_llm_slots=isolate_llm_slots,
        )

    async def rerank_async(
        self,
        request: Request,
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        *,
        isolate_llm_slots: bool = False,
        **kwargs: Any,
    ) -> Result:
        """Rerank one request; overlaps with other rerank_async on the same instance.

        Same usage contract as :meth:`rerank_batch_async` (one process, one loop, one instance).
        """
        results = await self.rerank_batch_async(
            [request],
            rank_start=rank_start,
            rank_end=rank_end,
            shuffle_candidates=shuffle_candidates,
            logging=logging,
            isolate_llm_slots=isolate_llm_slots,
            **kwargs,
        )
        return results[0]

    def sliding_windows(
        self,
        request: Request,
        rank_start: int,
        rank_end: int,
        top_k_retrieve: int,
        shuffle_candidates: bool = False,
        logging: bool = False,
        populate_invocations_history: bool = True,
    ) -> Result:
        """
        Applies the sliding window algorithm to the reranking process for a single result object.

        Windows move from the bottom of the range to the top. With a selector
        template (`subset_selection: true`), only the candidates the model selects
        move up: the next window holds them plus as many new candidates as the
        window dropped (window 20, 6 selected: 14 new), and `stride` is not
        used. The result keeps only the last window's selection, so it can be
        shorter than the input. The batched and async paths do the same.

        Args:
            request (Request): The request object to process.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.
            top_k_retrieve (int): The number of candidate documents retrieved from the first-stage retrieval system before reranking.
            shuffle_candidates (bool, optional): Flag to shuffle candidates before processing. Defaults to False.
            logging (bool, optional): Flag to enable logging of operations. Defaults to False.
        Returns:
            Result: The result object after applying the sliding window technique.
        """
        stride = self._stride
        window_size = min(self._window_size, top_k_retrieve)
        rerank_result = Result(
            query=copy.deepcopy(request.query),
            candidates=copy.deepcopy(request.candidates),
            invocations_history=[],
        )
        if shuffle_candidates:
            self.shuffle_and_rescore([rerank_result], rank_start, rank_end)
        end_pos = rank_end
        start_pos = max(rank_end - window_size, rank_start)
        selects_subset = self._selects_subset()
        while end_pos > start_pos:
            if selects_subset:
                # A selector's next window depends on how many it selected.
                prompt, in_token_count = self.create_prompt(rerank_result, start_pos, end_pos)
                window_len = len(rerank_result.candidates[start_pos:end_pos])
                llm_out = self.run_llm(prompt, current_window_size=window_len)
                rerank_result = self._apply_llm_output_to_result(
                    rerank_result,
                    llm_out,
                    prompt,
                    in_token_count,
                    start_pos,
                    end_pos,
                    logging,
                    populate_invocations_history,
                )
                num_selected = self._num_selected(llm_out[0], window_len)
                if start_pos == rank_start:
                    self._keep_final_selection(rerank_result, rank_start, num_selected)
                    break
                start_pos, end_pos = self._next_selection_window(
                    start_pos, num_selected, window_size, rank_start
                )
                continue
            rerank_result = self.permutation_pipeline(
                rerank_result,
                start_pos,
                end_pos,
                logging,
                populate_invocations_history=populate_invocations_history,
            )
            # Once the first candidate is included, further windows are redundant.
            if start_pos == rank_start:
                break
            end_pos -= stride
            start_pos = max(start_pos - stride, rank_start)
        return rerank_result

    def get_ranking_cost_upperbound(
        self, num_q: int, rank_start: int, rank_end: int
    ) -> tuple[float, int]:
        """
        Calculates the upper bound of the ranking cost for a given set of parameters.

        Args:
            num_q (int): The number of queries.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.

        Returns:
            Tuple[float, int]: A tuple object containing the cost and the total number of tokens used (input tokens + output tokens).
        """
        # For every prompt generated for every query assume the max context size is used.
        num_prompts = self._count_windows(
            rank_end, max(rank_start, 0), rank_end, self._window_size, self._cost_stride()
        )
        input_token_count = num_q * num_prompts * (self._context_size - self.num_output_tokens())
        output_token_count = num_q * num_prompts * self.num_output_tokens()
        cost = (
            input_token_count * self.cost_per_1k_token(input_token=True)
            + output_token_count * self.cost_per_1k_token(input_token=False)
        ) / 1000.0
        return (cost, input_token_count + output_token_count)

    def get_ranking_cost(
        self,
        retrieved_results: list[Request],
        rank_start: int,
        rank_end: int,
    ) -> tuple[float, int]:
        """
        Calculates the ranking cost based on actual token counts from generated prompts.

        Args:
            retrieved_results (List[Request]): A list of retrieved results for processing.
            rank_start (int): The start index for ranking.
            rank_end (int): The end index for ranking.

        Returns:
            Tuple[float, int]: A tuple object containing the calculated cost and the total number of tokens used (input tokens + output tokens).
        """
        input_token_count = 0
        output_token_count = 0
        window_size = self._window_size
        # For a selector template the windows depend on its selections; this
        # counts the most it can need (see _cost_stride).
        stride = self._cost_stride()
        # Go through the retrieval result using the sliding window and count the number of tokens for generated prompts.
        # This is an estimated cost analysis since the actual prompts' length will depend on the ranking.
        rank_start = max(rank_start, 0)
        for result in tqdm(retrieved_results):
            end_pos = min(rank_end, len(result.candidates))
            start_pos = max(end_pos - window_size, rank_start)
            num_prompts = self._count_windows(
                len(result.candidates), rank_start, rank_end, window_size, stride
            )
            for _ in range(num_prompts):
                prompt, _ = self.create_prompt(result, start_pos, end_pos)
                input_token_count += self.get_num_tokens(prompt)
                output_token_count += self.num_output_tokens()
                end_pos -= stride
                start_pos = max(start_pos - stride, rank_start)
        cost = (
            input_token_count * self.cost_per_1k_token(input_token=True)
            + output_token_count * self.cost_per_1k_token(input_token=False)
        ) / 1000.0
        return (cost, input_token_count + output_token_count)

    def _remove_duplicate(self, response: list[int]) -> list[int]:
        new_response = []
        for c in response:
            if c not in new_response:
                new_response.append(c)
        return new_response

    def _parse_ranked_ids(self, permutation: str, window_len: int) -> list[int]:
        """The 0-based window positions the output names, in its order.

        Duplicates and positions outside the window are removed.
        """
        response = clean_ranking_response(
            permutation,
            use_alpha=self._use_alpha,
            alph_start_idx=ALPH_START_IDX,
        )
        response = [int(x) - 1 for x in response.split()]
        response = self._remove_duplicate(response)
        return [ss for ss in response if 0 <= ss < window_len]

    def receive_permutation(
        self,
        result: Result,
        permutation: str,
        rank_start: int,
        rank_end: int,
        logging: bool = False,
    ) -> Result:
        """
        Processes and applies a permutation to the ranking results.

        This function takes a permutation string, representing the new order of items,
        and applies it to a subset of the ranking results. It adjusts the ranks and scores in the
        'result' object based on this permutation.

        Args:
            result (Result): The result object containing the initial ranking results.
            permutation (str): A string representing the new order of items.
                            Each item in the string should correspond to a rank in the results.
            rank_start (int): The starting index of the range in the results to which the permutation is applied.
            rank_end (int): The ending index of the range in the results to which the permutation is applied.

        Returns:
            Result: The updated result object with the new ranking order applied.

        Note:
            This function assumes that the permutation string is a sequence of integers separated by spaces.
            Each integer in the permutation string corresponds to a 1-based index in the ranking results.
            The function first normalizes these to 0-based indices, removes duplicates, and then reorders
            the items in the specified range of the 'result.candidates' list according to the permutation.
            Items not mentioned in the permutation string remain in their original sequence but are moved after
            the permuted items.
        """
        # Extract the relevant candidates
        cut_range = copy.deepcopy(result.candidates[rank_start:rank_end])
        original_rank = [tt for tt in range(len(cut_range))]
        try:
            response = self._parse_ranked_ids(permutation, len(cut_range))
            # Create a mapping for new order
            response = response + [tt for tt in original_rank if tt not in response]
        except Exception as e:
            if logging:
                print(f"exception {e} happened while handling response {permutation}")
            response = original_rank

        # Update candidates in the new order
        for j, x in enumerate(response):
            result.candidates[j + rank_start] = copy.deepcopy(cut_range[x])
            if result.candidates[j + rank_start].score is not None:
                result.candidates[j + rank_start].score = cut_range[j].score

        return result
