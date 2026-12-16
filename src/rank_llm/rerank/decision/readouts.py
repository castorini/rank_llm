"""From a decision request's answers to one value per passage (higher = more relevant).

A readout is named by the template's ``readout`` key:

- ``expected_grade``: score questions; the expected level, 0 = lowest;
- ``p_yes``: noul questions; P(yes);
- ``option_probability``: one choice over the window; each passage's option probability;
- ``mean_win_probability``: pair choices; a passage's mean probability of being
  preferred over the passages it was compared with.

No-information rule (``no_information``): a question the provider refused, or
every question of a request the provider blocked, carries no information. A
refused pair is left unobserved; any other refused question gets a uniform
answer (P(yes) = 0.5 for noul).
"""

from collections.abc import Callable
from typing import Any

from rank_llm.rerank.decision.decision_inference_handler import DecisionRequest


def no_information(
    request: DecisionRequest, answers: dict[str, Any], refused: list[str]
) -> dict[str, Any]:
    """``answers`` with each refused question replaced by its no-information answer."""
    out = dict(answers)
    for key in refused:
        question = request.questions[key]
        if request.each == "pair":
            out.pop(key, None)
        elif question["type"] == "noul":
            out[key] = {"noul": 0.5}
        else:
            options = (
                [str(g) for g in range(len(question["criteria"]))]
                if question["type"] == "score"
                else list(question["criteria"])
            )
            out[key] = {"probabilities": {o: 1.0 / len(options) for o in options}}
    return out


def expected_grade(request: DecisionRequest, answers: dict[str, Any]) -> list[float]:
    values = [0.0] * request.num_passages
    for key, passage in request.question_passage.items():
        levels = len(request.questions[key]["criteria"])
        probabilities = answers[key]["probabilities"]
        values[passage] = sum(g * float(probabilities[str(g)]) for g in range(levels))
    return values


def p_yes(request: DecisionRequest, answers: dict[str, Any]) -> list[float]:
    values = [0.0] * request.num_passages
    for key, passage in request.question_passage.items():
        values[passage] = float(answers[key]["noul"])
    return values


def option_probability(request: DecisionRequest, answers: dict[str, Any]) -> list[float]:
    values = [0.0] * request.num_passages
    for key, options in request.question_options.items():
        probabilities = answers[key]["probabilities"]
        for option, passage in options.items():
            values[passage] = float(probabilities[option])
    return values


def mean_win_probability(request: DecisionRequest, answers: dict[str, Any]) -> list[float]:
    """Each passage's mean P(preferred) over the pairs answered (refused pairs are
    unobserved). A pair's two probabilities are normalized to sum to 1 (0.5 each
    when both are 0)."""
    n = request.num_passages
    wins = [[0.0] * n for _ in range(n)]
    observed = [[False] * n for _ in range(n)]
    for key, options in request.question_options.items():
        if key not in answers:
            continue
        probabilities = answers[key]["probabilities"]
        (first_option, first), (second_option, second) = options.items()
        p_first, p_second = float(probabilities[first_option]), float(probabilities[second_option])
        total = p_first + p_second
        p_first, p_second = (p_first / total, p_second / total) if total > 0 else (0.5, 0.5)
        # The earlier passage's probability is the one stored; the later one
        # gets its complement (the order the recorded runs computed it in).
        i, j = min(first, second), max(first, second)
        p_i = p_first if first == i else p_second
        wins[i][j], wins[j][i] = p_i, 1 - p_i
        observed[i][j] = observed[j][i] = True
    values = []
    for i in range(n):
        degree = sum(observed[i])
        row = [wins[i][j] if observed[i][j] else 0.0 for j in range(n)]
        values.append(_pairwise_sum(row) / (degree if degree > 0 else 1))
    return values


def _pairwise_sum(values: list[float]) -> float:
    """Sum in the order numpy's float add-reduce uses (eight running sums,
    split in halves above 128 items), so values match runs computed with numpy
    bit for bit. The summation order decides exact ties, and a tie keeps
    window order: over 36,854 recorded pairwise windows, a left-to-right sum
    changed the local order of 211."""
    n = len(values)
    if n < 8:
        total = -0.0
        for v in values:
            total += v
        return total
    if n <= 128:
        partial = list(values[:8])
        last = n - n % 8
        for start in range(8, last, 8):
            for k in range(8):
                partial[k] += values[start + k]
        total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) + (
            (partial[4] + partial[5]) + (partial[6] + partial[7])
        )
        for v in values[last:]:
            total += v
        return total
    half = n // 2
    half -= half % 8
    return _pairwise_sum(values[:half]) + _pairwise_sum(values[half:])


READOUTS: dict[str, Callable[[DecisionRequest, dict[str, Any]], list[float]]] = {
    "expected_grade": expected_grade,
    "p_yes": p_yes,
    "option_probability": option_probability,
    "mean_win_probability": mean_win_probability,
}


def local_order(values: list[float]) -> list[int]:
    """Positions best first; ties keep the earlier position first."""
    return sorted(range(len(values)), key=lambda i: (-values[i], i))
