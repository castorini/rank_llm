"""SlidingWindowScheduler: the windows ListwiseRankLLM stepped through itself.

ListwiseRankLLM used to step through windows in four places (sync loop, async
loop, window counter, cost estimate); all four now use SlidingWindowScheduler.
The `reference_*` functions below are copies of that earlier stepping code. The
plan must give the same windows, counts and final selection for every shape
tried.
"""

import random
import unittest

from rank_llm.rerank.listwise.listwise_rankllm import ListwiseRankLLM
from rank_llm.scheduling import SlidingWindowScheduler, Window


def reference_count_windows(num_candidates, rank_start, rank_end, window_size, stride):
    """ListwiseRankLLM._count_windows, copied."""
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


def reference_sync_windows(rank_start, rank_end, window_size, stride):
    """ListwiseRankLLM.sliding_windows' full-ranking steps (callers pass rank_end
    already capped at the number of candidates)."""
    windows = []
    end_pos = rank_end
    start_pos = max(rank_end - window_size, rank_start)
    while end_pos > start_pos:
        windows.append((start_pos, end_pos))
        if start_pos == rank_start:
            break
        end_pos -= stride
        start_pos = max(start_pos - stride, rank_start)
    return windows


def reference_async_windows(num_candidates, rank_start, rank_end, window_size, stride):
    """_sliding_windows_batched_async's full-ranking steps for one request."""
    end_pos = min(rank_end, num_candidates)
    start_pos = max(end_pos - window_size, rank_start)
    if not end_pos > start_pos:
        return []
    windows = []
    s, e = start_pos, end_pos
    while True:
        windows.append((s, e))
        next_end = e - stride
        next_start = max(s - stride, rank_start)
        if next_end > next_start and s != rank_start:
            s, e = next_start, next_end
        else:
            return windows


def reference_selection_windows(num_candidates, rank_start, rank_end, window_size, selections):
    """Both loops' selector steps (_next_selection_window, _keep_final_selection)."""
    end_pos = min(rank_end, num_candidates)
    start_pos = max(end_pos - window_size, rank_start)
    windows, keep = [], None
    selections = iter(selections)
    while end_pos > start_pos:
        windows.append((start_pos, end_pos))
        num_selected = next(selections)
        if start_pos == rank_start:
            keep = num_selected
            break
        kept = num_selected if num_selected < window_size else window_size - 1
        end_pos = start_pos + kept
        start_pos = max(end_pos - window_size, rank_start)
    return windows, keep


def run_plan(plan, selections=None):
    windows = []
    selections = iter(selections) if selections is not None else None
    while not plan.done:
        ready = plan.ready()
        assert len(ready) == 1, ready
        (window,) = ready
        windows.append((window.start, window.end))
        plan.complete(window, next(selections) if selections is not None else None)
    return windows, plan.keep


SIZES = list(range(0, 47)) + [99, 100, 101]
RANK_STARTS = [0, 1, 4, 9]
WINDOWS = [1, 2, 3, 4, 5, 7, 10, 20, 30]
STRIDES = [1, 2, 3, 5, 7, 10, 20, 30]


def shapes():
    for n in SIZES:
        for rank_start in RANK_STARTS:
            for rank_end in sorted({n, n + 3, 25}):
                for window_size in WINDOWS:
                    for stride in STRIDES:
                        if stride <= window_size:
                            yield n, rank_start, rank_end, window_size, stride


class TestFullRankingWindows(unittest.TestCase):
    def test_same_windows_as_the_old_loops(self):
        cases = 0
        for n, rank_start, rank_end, window_size, stride in shapes():
            scheduler = SlidingWindowScheduler(window_size, stride)
            windows, keep = run_plan(scheduler.plan(n, rank_start, rank_end))
            expected = reference_async_windows(n, rank_start, rank_end, window_size, stride)
            capped = min(rank_end, n)
            self.assertEqual(windows, expected, (n, rank_start, rank_end, window_size, stride))
            self.assertEqual(
                windows,
                reference_sync_windows(rank_start, capped, window_size, stride),
                (n, rank_start, rank_end, window_size, stride),
            )
            count = scheduler.count_windows(n, rank_start, rank_end)
            self.assertEqual(
                count, reference_count_windows(n, rank_start, rank_end, window_size, stride)
            )
            self.assertEqual(count, len(windows))
            # and the counter ListwiseRankLLM uses for its progress bar and cost estimates
            self.assertEqual(
                count, ListwiseRankLLM._count_windows(n, rank_start, rank_end, window_size, stride)
            )
            self.assertIsNone(keep)
            cases += 1
        self.assertGreater(cases, 20000)

    def test_window_cap_for_one_call(self):
        # The loops cap the window at the number retrieved (min(window_size, top_k)),
        # which may be smaller than the stride; the cap is not a configuration error.
        for n, rank_start, rank_end, window_size, stride in shapes():
            for cap in (1, 3, 15):
                scheduler = SlidingWindowScheduler(window_size, stride)
                effective = min(window_size, cap)
                windows, _ = run_plan(scheduler.plan(n, rank_start, rank_end, max_window_size=cap))
                self.assertEqual(
                    windows, reference_async_windows(n, rank_start, rank_end, effective, stride)
                )
                self.assertEqual(
                    scheduler.count_windows(n, rank_start, rank_end, max_window_size=cap),
                    len(windows),
                )

    def test_windows_stay_in_range_and_cover_it(self):
        for n, rank_start, rank_end, window_size, stride in shapes():
            windows, _ = run_plan(
                SlidingWindowScheduler(window_size, stride).plan(n, rank_start, rank_end)
            )
            top = min(rank_end, n)
            covered = set()
            for start, end in windows:
                self.assertTrue(rank_start <= start < end <= top)
                self.assertLessEqual(end - start, window_size)
                covered.update(range(start, end))
            self.assertEqual(covered, set(range(rank_start, top)) if top > rank_start else set())


class TestSelectorWindows(unittest.TestCase):
    def test_same_windows_and_selection_as_the_old_loops(self):
        rng = random.Random(20261208)
        cases = 0
        for n, rank_start, rank_end, window_size, _ in shapes():
            for mode in ("random", "all", "none", "one"):
                # Each window's selection count, decided when the window is seen.
                def choose(start, end, mode=mode):
                    size = end - start
                    return {
                        "random": rng.randint(0, size),
                        "all": size,
                        "none": 0,
                        "one": min(1, size),
                    }[mode]

                plan = SlidingWindowScheduler(window_size, 1).plan(
                    n, rank_start, rank_end, selects_subset=True
                )
                windows, selections = [], []
                while not plan.done:
                    (window,) = plan.ready()
                    k = choose(window.start, window.end)
                    windows.append((window.start, window.end))
                    selections.append(k)
                    plan.complete(window, k)
                expected = reference_selection_windows(
                    n, rank_start, rank_end, window_size, selections
                )
                self.assertEqual((windows, plan.keep), expected, (n, rank_start, rank_end, mode))
                cases += 1
        self.assertGreater(cases, 5000)

    def test_stride_is_not_used(self):
        # Window 20 at [80, 100) selects 6: the next window holds those 6 plus 14 new.
        for stride in (1, 10, 20):
            plan = SlidingWindowScheduler(20, stride).plan(100, 0, 100, selects_subset=True)
            (window,) = plan.ready()
            self.assertEqual(window, Window(80, 100))
            plan.complete(window, 6)
            self.assertEqual(plan.ready(), [Window(66, 86)])

    def test_last_window_sets_keep(self):
        plan = SlidingWindowScheduler(20, 10).plan(15, 0, 15, selects_subset=True)
        (window,) = plan.ready()
        self.assertEqual(window, Window(0, 15))
        plan.complete(window, 4)
        self.assertTrue(plan.done)
        self.assertEqual(plan.keep, 4)


class TestPlanContract(unittest.TestCase):
    def test_one_window_out_at_a_time(self):
        plan = SlidingWindowScheduler(20, 10).plan(100, 0, 100)
        (window,) = plan.ready()
        self.assertEqual(plan.ready(), [])
        self.assertFalse(plan.done)
        plan.complete(window)
        self.assertEqual(plan.ready(), [Window(70, 90)])

    def test_completing_another_window_fails(self):
        plan = SlidingWindowScheduler(20, 10).plan(100, 0, 100)
        plan.ready()
        with self.assertRaises(ValueError):
            plan.complete(Window(0, 20))

    def test_selector_needs_its_selection(self):
        plan = SlidingWindowScheduler(20, 10).plan(100, 0, 100, selects_subset=True)
        (window,) = plan.ready()
        with self.assertRaises(ValueError):
            plan.complete(window)

    def test_selection_must_fit_the_window(self):
        # 0 and len(window) are allowed (the selector tests above use both).
        for start, end, num_selected in ((80, 100, -1), (80, 100, 21), (0, 15, 16)):
            plan = SlidingWindowScheduler(20, 10).plan(end, start, end, selects_subset=True)
            (window,) = plan.ready()
            self.assertEqual(window, Window(start, end))
            with self.assertRaises(ValueError):
                plan.complete(window, num_selected)

    def test_rejected_completion_changes_nothing(self):
        # A rejected call keeps the window out and the rest of the schedule; a
        # corrected retry then continues as if the bad call never happened.
        for selects_subset, bad, good in (
            (True, dict(), dict(num_selected=6)),
            (True, dict(num_selected=-1), dict(num_selected=6)),
            (True, dict(num_selected=21), dict(num_selected=6)),
            (False, dict(window=Window(0, 20)), dict()),
        ):
            plan = SlidingWindowScheduler(20, 10).plan(100, 0, 100, selects_subset=selects_subset)
            (window,) = plan.ready()
            with self.assertRaises(ValueError):
                plan.complete(bad.pop("window", window), **bad)
            self.assertFalse(plan.done)
            self.assertEqual(plan.ready(), [])
            plan.complete(window, **good)
            self.assertEqual(plan.ready(), [Window(66, 86) if selects_subset else Window(70, 90)])

    def test_empty_range_is_done_at_once(self):
        for n, rank_start in ((0, 0), (5, 5), (5, 9)):
            plan = SlidingWindowScheduler(20, 10).plan(n, rank_start, 100)
            self.assertTrue(plan.done)
            self.assertEqual(plan.ready(), [])

    def test_stride_must_fit_the_window(self):
        for window_size, stride in ((20, 0), (20, 21), (5, -1)):
            with self.assertRaisesRegex(ValueError, "0 < stride <= window_size"):
                SlidingWindowScheduler(window_size, stride)

    def test_window_needs_start_below_end(self):
        with self.assertRaises(ValueError):
            Window(5, 5)
        self.assertEqual(len(Window(3, 10)), 7)


if __name__ == "__main__":
    unittest.main()
