"""Reranking with decision models.

``DecisionReranker`` asks a decision model (through a ``DecisionBackend``)
about a query's candidates, as a ``method: decision`` template says:

- ``unit: window`` templates: a scheduler plans the windows (sliding windows
  by default, as for listwise rerankers). Each window is one request; its
  readout gives every passage a value, and the window is reordered by value,
  ties keeping their order.
- ``unit: candidate`` (pointwise) templates: one request per candidate, no
  scheduler; the reranked range is sorted by value, ties keeping their order,
  and each candidate's score becomes its value.

A question the provider refuses, or every question of a request it blocks,
carries no information (``readouts.no_information``). Any other answer that
does not fit its question raises ``DecisionResponseError``.
"""

import asyncio
import copy
import hashlib
import json
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from rank_llm.data import InferenceInvocation, Request, Result
from rank_llm.rerank.decision.backend import BlockedRequest, DecisionBackend
from rank_llm.rerank.decision.decision_inference_handler import (
    DecisionInferenceHandler,
    DecisionRequest,
    pair_indices,
)
from rank_llm.rerank.decision.readouts import READOUTS, local_order, no_information
from rank_llm.scheduling import Scheduler, SlidingWindowScheduler, Window

logger = logging.getLogger(__name__)


class DecisionResponseError(ValueError):
    """A decision model's answer does not fit its question."""


def pair_flips(num_passages: int, *seed_parts: Any) -> list[bool]:
    """One seeded coin per pair, in question order: True names the later passage
    first. The same parts give the same coins in any process or host."""
    seed = int(
        hashlib.sha256("|".join(map(str, ("pairflip", *seed_parts))).encode()).hexdigest()[:16],
        16,
    )
    rng = random.Random(seed)
    return [rng.random() < 0.5 for _ in pair_indices(num_passages)]


class DecisionReranker:
    def __init__(
        self,
        model: str,
        backend: DecisionBackend,
        prompt_template_path: str | Path,
        scheduler: Scheduler | None = None,
        window_size: int = 20,
        stride: int = 10,
        max_passage_words: int = 300,
        seed: int = 0,
        seed_namespace: str = "",
    ) -> None:
        """
        Args:
            model: the provider's model name, sent with every request.
            backend: where requests go.
            prompt_template_path: a ``method: decision`` template.
            scheduler: plans the windows of ``unit: window`` templates; defaults
                to ``SlidingWindowScheduler(window_size, stride)``. Pointwise
                templates take none.
            max_passage_words: per-passage word cap.
            seed, seed_namespace: with ``name_order: seeded_flip``, which passage
                of a pair is named first is a coin seeded by (namespace, qid,
                seed, window); the namespace (e.g. a dataset name) keeps queries
                with the same qid in different datasets apart.
        """
        self._model = model
        self._backend = backend
        self._template_path = Path(prompt_template_path)
        with open(prompt_template_path) as f:
            template = yaml.safe_load(f)
        self._handler = DecisionInferenceHandler(template)
        self._readout = READOUTS[self._handler.readout]
        if self._handler.unit == "candidate":
            if scheduler is not None:
                raise ValueError(
                    "unit: candidate (pointwise) templates score every candidate and "
                    "sort by score; they take no scheduler"
                )
            self._scheduler = None
        else:
            self._scheduler = scheduler or SlidingWindowScheduler(window_size, stride)
        self._window_size = window_size
        self._max_passage_words = max_passage_words
        self._seed = seed
        self._seed_namespace = seed_namespace

    def rerank_batch(
        self,
        requests: list[Request],
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> list[Result]:
        """Rerank each request's candidates in ``[rank_start, rank_end)``.

        kwargs: ``populate_invocations_history`` (record every request and
        response) and ``top_k_retrieve`` (caps ``rank_end`` and the window size).
        """
        populate = kwargs.get("populate_invocations_history", False)
        top_k_retrieve = kwargs.get("top_k_retrieve", rank_end)
        rank_end = min(rank_end, top_k_retrieve)
        results = []
        for request in requests:
            result = Result(
                query=copy.deepcopy(request.query),
                candidates=copy.deepcopy(request.candidates),
                invocations_history=[],
            )
            if shuffle_candidates:
                self._shuffle_and_rescore(result, rank_start, rank_end)
            if self._scheduler is None:
                self._rerank_pointwise(result, rank_start, rank_end, logging, populate)
            else:
                self._rerank_windows(
                    result,
                    rank_start,
                    rank_end,
                    min(self._window_size, top_k_retrieve),
                    logging,
                    populate,
                )
            results.append(result)
        return results

    def rerank(
        self,
        request: Request,
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> Result:
        return self.rerank_batch(
            [request], rank_start, rank_end, shuffle_candidates, logging, **kwargs
        )[0]

    async def rerank_batch_async(
        self,
        requests: list[Request],
        rank_start: int = 0,
        rank_end: int = 100,
        shuffle_candidates: bool = False,
        logging: bool = False,
        **kwargs: Any,
    ) -> list[Result]:
        """``rerank_batch`` in a worker thread."""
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
        results = await self.rerank_batch_async(
            [request], rank_start, rank_end, shuffle_candidates, logging, **kwargs
        )
        return results[0]

    def get_output_filename(
        self,
        top_k_candidates: int,
        dataset_name: str,
        shuffle_candidates: bool,
        **kwargs: Any,
    ) -> str:
        name = f"{self._model.split('/')[-1]}_{self._template_path.stem}_{top_k_candidates}"
        if dataset_name:
            name = f"{name}_{dataset_name}"
        if shuffle_candidates:
            name = f"{name}_shuffled"
        return f"{name}_{datetime.isoformat(datetime.now())}"

    # ------------------------------------------------------------------ internals

    def _rerank_windows(
        self,
        result: Result,
        rank_start: int,
        rank_end: int,
        window_size: int,
        logging: bool,
        populate: bool,
    ) -> None:
        plan = self._scheduler.plan(
            len(result.candidates), rank_start, rank_end, max_window_size=window_size
        )
        asked = 0
        while not plan.done:
            for window in plan.ready():
                asked += 1
                self._run_window(result, window, f"r{asked}", logging, populate)
                plan.complete(window)

    def _run_window(
        self, result: Result, window: Window, tag: str, logging: bool, populate: bool
    ) -> None:
        flips = None
        if self._handler.seeded_name_order:
            flips = pair_flips(len(window), self._seed_namespace, result.query.qid, self._seed, tag)
        request = self._handler.generate_prompt(
            result, window.start, window.end, self._max_passage_words, flips
        )
        values = self._ask(result, request, logging, populate)
        order = local_order(values)
        window_candidates = copy.deepcopy(result.candidates[window.start : window.end])
        position_scores = [candidate.score for candidate in window_candidates]
        for position, index in enumerate(order):
            moved = window_candidates[index]
            # Scores stay with positions, as in listwise reranking.
            if moved.score is not None:
                moved.score = position_scores[position]
            result.candidates[window.start + position] = moved

    def _rerank_pointwise(
        self, result: Result, rank_start: int, rank_end: int, logging: bool, populate: bool
    ) -> None:
        end = min(rank_end, len(result.candidates))
        if end <= rank_start:
            return
        values = []
        for index in range(rank_start, end):
            request = self._handler.generate_prompt(
                result, index, index + 1, self._max_passage_words
            )
            values.append(self._ask(result, request, logging, populate)[0])
        scored = result.candidates[rank_start:end]
        for candidate, value in zip(scored, values, strict=True):
            candidate.score = value
        result.candidates[rank_start:end] = [scored[i] for i in local_order(values)]

    def _ask(
        self, result: Result, request: DecisionRequest, logging: bool, populate: bool
    ) -> list[float]:
        """Send ``request``; return one value per passage."""
        body = {"model": self._model, "state": request.state, "questions": request.questions}
        if logging:
            logger.debug(f"[{result.query.qid}] decision request: {json.dumps(body)}")
        try:
            response = self._backend.decide(body)
        except BlockedRequest as err:
            logger.warning(f"[{result.query.qid}] request blocked, no information: {err}")
            response, refused = None, list(request.questions)
        else:
            refused = self._handler.refused_keys(request, response)
            if not self._handler.answers_valid(request, response, skip=set(refused)):
                raise DecisionResponseError(
                    f"[{result.query.qid}] answers do not fit the questions: "
                    f"{json.dumps(response, ensure_ascii=False)[:500]}"
                )
        answers = dict(response["answers"]) if response is not None else {}
        answers = no_information(request, answers, refused)
        if populate:
            usage = (response or {}).get("usage") or {}
            result.invocations_history.append(
                InferenceInvocation(
                    prompt=body,
                    response=json.dumps(response, ensure_ascii=False) if response else "",
                    input_token_count=usage.get("input_tokens", 0) or 0,
                    output_token_count=usage.get("output_tokens", 0) or 0,
                    token_usage=usage or None,
                )
            )
        return self._readout(request, answers)

    @staticmethod
    def _shuffle_and_rescore(result: Result, rank_start: int, rank_end: int) -> None:
        """As ``ListwiseRankLLM.shuffle_and_rescore``: shuffle the range, then score
        every candidate 1 / rank."""
        result.candidates[rank_start:rank_end] = random.sample(
            result.candidates[rank_start:rank_end],
            len(result.candidates[rank_start:rank_end]),
        )
        for i, candidate in enumerate(result.candidates):
            candidate.score = 1.0 / (i + 1)
