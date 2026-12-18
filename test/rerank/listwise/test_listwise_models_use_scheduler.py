"""Every listwise model takes its windows from rank_llm.scheduling.

ListwiseRankLLM builds one SlidingWindowScheduler in `__init__`. Its window
loops (`sliding_windows`, `sliding_windows_batched` and the async loop behind
`rerank_batch_async`) and its cost estimates get their windows from a
scheduler. These tests check that every listwise model rank_llm ships still
goes through them, whatever its backend (vLLM, OpenAI, LiteLLM, Gemini, FiD):

- no model class overrides one of those methods, or the methods that hand
  out the scheduler;
- each model's `rerank_batch` and `rerank_batch_async` hand every request to
  one of the shared loops.

The Vicuna, Zephyr and LiT5 rerankers wrap RankListwiseOSLLM / RankFiD*, so
they are covered through those classes. A model that needs a different window
order belongs behind the Scheduler interface, not in a loop of its own.
"""

import asyncio
import importlib
import pkgutil
import threading
import unittest
from unittest.mock import patch

import rank_llm.rerank.listwise as listwise_package
from rank_llm.data import Candidate, Query, Request, Result
from rank_llm.rerank.listwise.listwise_rankllm import ListwiseRankLLM
from rank_llm.rerank.rankllm import RankLLM
from rank_llm.scheduling import SlidingWindowScheduler

WINDOW_METHODS = (
    "sliding_windows",
    "sliding_windows_batched",
    "_sliding_windows_batched_async",
    "_get_scheduler",
    "_cost_scheduler",
    "get_ranking_cost",
    "get_ranking_cost_upperbound",
)

# The listwise models rank_llm ships. The tests fail if one is no longer found
# (for example, its module stops importing), so they cannot pass by checking nothing.
EXPECTED_MODELS = {
    "RankListwiseOSLLM",
    "SafeOpenai",
    "SafeLiteLLM",
    "SafeGenai",
    "RankFiDDistill",
    "RankFiDScore",
}


def _subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def listwise_models() -> list[type]:
    """Every ListwiseRankLLM subclass defined in rank_llm.rerank.listwise."""
    for module in pkgutil.iter_modules(listwise_package.__path__):
        importlib.import_module(f"{listwise_package.__name__}.{module.name}")
    prefix = listwise_package.__name__ + "."
    return sorted(
        {cls for cls in _subclasses(ListwiseRankLLM) if cls.__module__.startswith(prefix)},
        key=lambda cls: cls.__name__,
    )


def make_requests(num_requests: int = 3, num_candidates: int = 5) -> list[Request]:
    return [
        Request(
            query=Query(text=f"query {q}", qid=q),
            candidates=[
                Candidate(
                    docid=f"d{q}-{c}", score=float(num_candidates - c), doc={"text": f"passage {c}"}
                )
                for c in range(num_candidates)
            ],
        )
        for q in range(num_requests)
    ]


class LoopRecorder:
    """Stands in for the shared window loops and records which requests reach them."""

    def __init__(self):
        self.qids: list[tuple[str, int]] = []
        self._lock = threading.Lock()

    def _record(self, loop: str, requests: list[Request]) -> list[Result]:
        with self._lock:
            self.qids.extend((loop, request.query.qid) for request in requests)
        return [
            Result(query=request.query, candidates=list(request.candidates)) for request in requests
        ]

    def install(self, model: ListwiseRankLLM) -> None:
        model.sliding_windows = lambda request, *args, **kwargs: self._record(
            "sliding_windows", [request]
        )[0]
        model.sliding_windows_batched = lambda requests, *args, **kwargs: self._record(
            "sliding_windows_batched", requests
        )

        async def batched_async(requests, *args, **kwargs):
            return self._record("_sliding_windows_batched_async", requests)

        model._sliding_windows_batched_async = batched_async


def bare_model(cls: type) -> ListwiseRankLLM:
    """An instance without its client or weights: enough to route requests."""
    model = cls.__new__(cls)
    model._batch_size = 2
    return model


class TestListwiseModelsUseScheduler(unittest.TestCase):
    def test_every_shipped_listwise_model_is_checked(self):
        found = {cls.__name__ for cls in listwise_models()}
        self.assertLessEqual(EXPECTED_MODELS, found)

    def test_init_builds_one_scheduler_from_window_and_stride(self):
        # Every model's constructor reaches ListwiseRankLLM.__init__, and none
        # overrides _get_scheduler (see the test below).
        with (
            patch.object(RankLLM, "__init__", return_value=None),
            patch.object(ListwiseRankLLM, "__abstractmethods__", frozenset()),
        ):
            model = ListwiseRankLLM(
                model="m", context_size=4096, device="cpu", window_size=7, stride=3
            )
        scheduler = model._get_scheduler()
        self.assertIsInstance(scheduler, SlidingWindowScheduler)
        self.assertEqual((scheduler.window_size, scheduler.stride), (7, 3))
        self.assertIs(model._get_scheduler(), scheduler)

    def test_no_listwise_model_steps_through_windows_itself(self):
        for cls in listwise_models():
            below_base = cls.__mro__[: cls.__mro__.index(ListwiseRankLLM)]
            for name in WINDOW_METHODS:
                with self.subTest(model=cls.__name__, method=name):
                    overriding = [k.__name__ for k in below_base if name in vars(k)]
                    self.assertEqual(overriding, [], f"{cls.__name__} overrides {name}")

    def test_rerank_batch_reaches_the_shared_loops(self):
        for cls in listwise_models():
            with self.subTest(model=cls.__name__):
                model, recorder = bare_model(cls), LoopRecorder()
                recorder.install(model)
                requests = make_requests()
                results = model.rerank_batch(requests, rank_start=0, rank_end=5, top_k_retrieve=5)
                self.assertEqual([r.query.qid for r in results], [0, 1, 2])
                self.assertEqual(sorted(qid for _, qid in recorder.qids), [0, 1, 2])

    def test_rerank_batch_async_reaches_the_shared_loops(self):
        for cls in listwise_models():
            with self.subTest(model=cls.__name__):
                model, recorder = bare_model(cls), LoopRecorder()
                recorder.install(model)
                requests = make_requests()
                results = asyncio.run(
                    model.rerank_batch_async(requests, rank_start=0, rank_end=5, top_k_retrieve=5)
                )
                self.assertEqual([r.query.qid for r in results], [0, 1, 2])
                self.assertEqual(sorted(qid for _, qid in recorder.qids), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
