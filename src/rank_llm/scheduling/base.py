"""Scheduler contract: which candidate windows a reranker asks about, and when.

A scheduler plans the windows of one query. The reranker that owns the model
asks the plan for the windows it can run now (``ready``), runs them, reports
each one back (``complete``), and stops when the plan is ``done``. The plan
never calls a model and never sees prompts; the reranker never decides which
window comes next. Today's sliding window is the first scheduler
(``rank_llm.scheduling.sliding``); others (e.g. BlitzRank) implement the same
contract.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """A contiguous range ``[start, end)`` of the query's current ranking."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.start < self.end:
            raise ValueError(f"a window needs start < end, got [{self.start}, {self.end})")

    def __len__(self) -> int:
        return self.end - self.start


class SchedulePlan(ABC):
    """The windows of one query, planned as their outcomes arrive."""

    @abstractmethod
    def ready(self) -> list[Window]:
        """Windows that can run now; they do not depend on each other.

        Empty while a window is out and its outcome decides what comes next, and
        once the plan is done.
        """

    @abstractmethod
    def complete(self, window: Window, num_selected: int | None = None) -> None:
        """Record that ``window`` ran. ``num_selected`` is how many of its
        candidates a selector template kept, from 0 to ``len(window)``
        (``None`` for full rankings)."""

    @property
    @abstractmethod
    def done(self) -> bool:
        """No window is left to run."""

    @property
    def keep(self) -> int | None:
        """After a selector's last window: how many candidates from the start of
        the reranked range the result keeps. ``None`` keeps them all."""
        return None


class Scheduler(ABC):
    """Plans windows for one query at a time; holds no per-query state."""

    @abstractmethod
    def plan(
        self,
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        *,
        selects_subset: bool = False,
        max_window_size: int | None = None,
    ) -> SchedulePlan:
        """A fresh plan for one query of ``num_candidates`` candidates, reranking
        ``[rank_start, rank_end)``. ``selects_subset``: the template returns a
        subset of each window (``subset_selection: true``). ``max_window_size``
        caps the window for this call (e.g. at the number of candidates retrieved)."""

    @abstractmethod
    def count_windows(
        self,
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        *,
        max_window_size: int | None = None,
    ) -> int:
        """How many windows a query needs when every window returns a full ranking."""
