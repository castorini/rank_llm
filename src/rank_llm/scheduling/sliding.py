"""Sliding windows, from the bottom of the reranked range to the top.

The windows are the ones ``ListwiseRankLLM`` steps through today, in its sync
loop, async loop, window counter and cost estimate (test/scheduling checks this
against copies of that code); ``ListwiseRankLLM`` itself still uses its own
loops until it is moved onto this scheduler in a separate change.

Full rankings: the first window holds the last ``window_size`` candidates of the
range; each next window moves up by ``stride``; the window that reaches
``rank_start`` is the last.

Selector templates (``subset_selection: true``): the candidates a window selects
move up whole into the next window, which takes in as many new candidates as
the window dropped, so the step depends on the answer and ``stride`` is not
used. A window that selects every candidate would leave no room, so its
last-ranked one is dropped. After the window at ``rank_start``, the result keeps
only that window's selection (``SchedulePlan.keep``).
"""

from rank_llm.scheduling.base import SchedulePlan, Scheduler, Window


def validate_window_and_stride(window_size: int, stride: int) -> None:
    if stride <= 0 or stride > window_size:
        raise ValueError(
            f"stride must satisfy 0 < stride <= window_size "
            f"(got stride={stride}, window_size={window_size})"
        )


def first_window(
    num_candidates: int, rank_start: int, rank_end: int, window_size: int
) -> Window | None:
    """The bottom window of the range, or ``None`` when the range is empty."""
    end = min(rank_end, num_candidates)
    start = max(end - window_size, rank_start)
    return Window(start, end) if end > start else None


def next_stride_window(window: Window, stride: int, rank_start: int) -> Window | None:
    """The window ``stride`` above ``window``; ``None`` after the window at ``rank_start``."""
    if window.start == rank_start:
        return None
    end = window.end - stride
    start = max(window.start - stride, rank_start)
    return Window(start, end) if end > start else None


def next_selection_window(
    window: Window, num_selected: int, window_size: int, rank_start: int
) -> Window | None:
    """The window after a selector's ``window``, or ``None`` after the one at ``rank_start``.

    The selection sits at ``[window.start, window.start + num_selected)`` and is
    carried up whole; new candidates from above fill the freed slots. A
    selection of the whole window is cut by its last-ranked candidate (the
    reranker logs it: it is a fact about the model's answer).
    """
    if window.start == rank_start:
        return None
    kept = min(num_selected, window_size - 1)
    end = window.start + kept
    start = max(end - window_size, rank_start)
    return Window(start, end) if end > start else None


class _SlidingWindowPlan(SchedulePlan):
    """One query's sliding windows; one window is out at a time.

    Built only by ``SlidingWindowScheduler.plan``, which checks the window size
    and stride.
    """

    def __init__(
        self,
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        window_size: int,
        stride: int,
        selects_subset: bool,
    ) -> None:
        self._rank_start = rank_start
        self._window_size = window_size
        self._stride = stride
        self._selects_subset = selects_subset
        self._next = first_window(num_candidates, rank_start, rank_end, window_size)
        self._out: Window | None = None
        self._keep: int | None = None

    def ready(self) -> list[Window]:
        if self._next is None or self._out is not None:
            return []
        self._out, self._next = self._next, None
        return [self._out]

    def complete(self, window: Window, num_selected: int | None = None) -> None:
        # Validate before changing any state, so a rejected call can be retried.
        if window != self._out:
            raise ValueError(f"{window} is not the window that is out ({self._out})")
        if self._selects_subset:
            if num_selected is None:
                raise ValueError("a selector's window needs num_selected")
            if not 0 <= num_selected <= len(window):
                raise ValueError(
                    f"num_selected must be between 0 and the window's {len(window)} "
                    f"candidates (got {num_selected})"
                )
        self._out = None
        if self._selects_subset:
            if window.start == self._rank_start:
                self._keep = num_selected
            self._next = next_selection_window(
                window, num_selected, self._window_size, self._rank_start
            )
        else:
            self._next = next_stride_window(window, self._stride, self._rank_start)

    @property
    def done(self) -> bool:
        return self._next is None and self._out is None

    @property
    def keep(self) -> int | None:
        return self._keep


def stride_windows(
    num_candidates: int, rank_start: int, rank_end: int, window_size: int, stride: int
) -> list[Window]:
    """Every window of a query whose windows all return full rankings, bottom first."""
    windows = []
    window = first_window(num_candidates, rank_start, rank_end, window_size)
    while window is not None:
        windows.append(window)
        window = next_stride_window(window, stride, rank_start)
    return windows


class SlidingWindowScheduler(Scheduler):
    """Sliding windows of ``window_size`` moving up by ``stride``."""

    def __init__(self, window_size: int = 20, stride: int = 10) -> None:
        validate_window_and_stride(window_size, stride)
        self.window_size = window_size
        self.stride = stride

    def _window_size(self, max_window_size: int | None) -> int:
        if max_window_size is None:
            return self.window_size
        return min(self.window_size, max_window_size)

    def plan(
        self,
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        *,
        selects_subset: bool = False,
        max_window_size: int | None = None,
    ) -> SchedulePlan:
        return _SlidingWindowPlan(
            num_candidates,
            rank_start,
            rank_end,
            self._window_size(max_window_size),
            self.stride,
            selects_subset,
        )

    def count_windows(
        self,
        num_candidates: int,
        rank_start: int,
        rank_end: int,
        *,
        max_window_size: int | None = None,
    ) -> int:
        return len(
            stride_windows(
                num_candidates,
                rank_start,
                rank_end,
                self._window_size(max_window_size),
                self.stride,
            )
        )
