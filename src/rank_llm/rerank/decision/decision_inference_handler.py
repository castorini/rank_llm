"""Requests for decision models, built from ``method: decision`` templates.

A decision model does not generate text. A request is a JSON ``state`` (the
query and the passages) plus a dict of typed questions, and every answer is a
probability distribution:

- ``score``: a distribution over ordered levels, keyed ``"0"`` (lowest) to ``"L-1"``;
- ``noul``: yes / no, answered as P(yes) under ``"noul"``;
- ``choice``: a distribution over the question's options.

A provider may answer a question with ``{"type": "refusal"}`` instead.

The template decides what one request holds and what it asks::

    method: decision
    unit: window              # window: the state holds a window of passages, labelled by
                              #   position; candidate: one passage per request (pointwise)
    raw_passages: true        # query and passages as stored, no clean-up; the word cap still applies
    state:
      query_key: query        # state key of the query text
      passages_key: passages  # state key of {label: text} (unit: window) or of the text (unit: candidate)
      passage_label: "P{i}"   # unit: window; {i} is the 1-based position in the window
      fixed: {...}            # optional entries copied into the state after the passages
      extra: [...]            # optional declared extra fields copied into the state
    questions:
      each: passage           # passage: one question per passage; request: one question;
                              #   pair: one question per pair of passages (i < j)
      key: "{label}"          # question key: "{label}" (each: passage), "q{n}" (each: pair, n from 1)
      type: score             # score | noul | choice
      instructions: "How relevant is passage {label} to the query?"   # {label}; {a}, {b} for pairs
      criteria: [...]         # score: level names, lowest first
      option_key: "O{i}"      # choice: option i names the question's i-th passage
      name_order: window      # each: pair; window: the earlier passage is named first;
                              #   seeded_flip: a seeded coin per pair decides
    readout: expected_grade   # how answers become one value per passage (readouts.py)
    extra_fields: [...]       # optional, as for other templates: placeholders for instructions

Valid combinations: ``unit: window`` with ``each: passage`` (score or noul),
``each: request`` (choice over the window) or ``each: pair`` (choice between
two); ``unit: candidate`` with ``each: request`` (score or noul).
"""

from dataclasses import dataclass, field
from typing import Any

from rank_llm.data import Result
from rank_llm.rerank.inference_handler import EXTRA_FIELDS_KEY, BaseInferenceHandler

UNITS = ("window", "candidate")
EACH = ("passage", "request", "pair")
QUESTION_TYPES = ("score", "noul", "choice")
NAME_ORDERS = ("window", "seeded_flip")
TEMPLATE_KEYS = {
    "method",
    "unit",
    "raw_passages",
    "state",
    "questions",
    "readout",
    EXTRA_FIELDS_KEY,
}
STATE_KEYS = {"query_key", "passages_key", "passage_label", "fixed", "extra"}
QUESTION_KEYS = {"each", "key", "type", "instructions", "criteria", "option_key", "name_order"}
# Placeholders each question form may use (besides declared extra fields).
KEY_PLACEHOLDERS = {"passage": {"label"}, "request": set(), "pair": {"n"}}
INSTRUCTION_PLACEHOLDERS = {"passage": {"label"}, "request": set(), "pair": {"a", "b"}}
# Readouts and the question forms they read: (unit, each, type).
READOUT_FORMS = {
    "expected_grade": {("window", "passage", "score"), ("candidate", "request", "score")},
    "p_yes": {("window", "passage", "noul"), ("candidate", "request", "noul")},
    "option_probability": {("window", "request", "choice")},
    "mean_win_probability": {("window", "pair", "choice")},
}


@dataclass(frozen=True)
class DecisionRequest:
    """One request's state and questions, and which passages each question is about.

    Passages are numbered by their position in the request (0-based).
    ``each``: the template's question form (passage, request or pair).
    ``question_passage``: per-passage questions -> the passage asked about.
    ``question_options``: choice questions -> {option key: passage it names}.
    """

    state: dict[str, Any]
    questions: dict[str, dict[str, Any]]
    num_passages: int
    each: str
    question_passage: dict[str, int] = field(default_factory=dict)
    question_options: dict[str, dict[str, int]] = field(default_factory=dict)


def pair_indices(num_passages: int) -> list[tuple[int, int]]:
    """Every pair ``(i, j)`` with ``i < j``, in question order."""
    return [(i, j) for i in range(num_passages) for j in range(i + 1, num_passages)]


class DecisionInferenceHandler(BaseInferenceHandler):
    """Builds decision-model requests from a ``method: decision`` template and
    checks the answers' shape."""

    def _validate_template(self, template: dict[str, Any]) -> None:
        if template.get("method") != "decision":
            raise ValueError(
                f'Incorrect method type, expected "decision", got {template.get("method")}'
            )
        unknown = set(template) - TEMPLATE_KEYS
        if unknown:
            raise ValueError(f"Unsupported decision template keys: {sorted(unknown)}")
        declared = set(self._declared_extra_fields(template))
        builtins = {"i", "label", "n", "a", "b"}
        if declared & builtins:
            raise ValueError(
                f"'{EXTRA_FIELDS_KEY}' names {sorted(declared & builtins)} are built-in "
                f"placeholders of decision templates; choose other names"
            )

        unit = template.get("unit")
        if unit not in UNITS:
            raise ValueError(f"'unit' must be one of {list(UNITS)}, got {unit!r}")
        if not isinstance(template.get("raw_passages", False), bool):
            raise ValueError("'raw_passages' must be true or false")

        state = template.get("state")
        if not isinstance(state, dict):
            raise ValueError("A decision template needs a 'state' mapping")
        unknown = set(state) - STATE_KEYS
        if unknown:
            raise ValueError(f"Unsupported 'state' keys: {sorted(unknown)}")
        for key in ("query_key", "passages_key"):
            if not isinstance(state.get(key), str) or not state[key]:
                raise ValueError(f"'state.{key}' must be a non-empty string")
        label = state.get("passage_label")
        if unit == "window":
            if not isinstance(label, str) or self._placeholders(label) != {"i"}:
                raise ValueError(
                    "'state.passage_label' must be a string with the placeholder {i}, e.g. \"P{i}\""
                )
        elif label is not None:
            raise ValueError("'state.passage_label' applies to unit: window only")
        fixed = state.get("fixed", {})
        if not isinstance(fixed, dict):
            raise ValueError("'state.fixed' must be a mapping")
        extra = state.get("extra", [])
        if not isinstance(extra, list) or not set(extra) <= declared:
            raise ValueError(
                f"'state.extra' must list fields declared in '{EXTRA_FIELDS_KEY}', got {extra!r}"
            )
        state_names = [state["query_key"], state["passages_key"], *fixed, *extra]
        if len(set(state_names)) != len(state_names):
            raise ValueError(f"State entries must have distinct names, got {state_names}")

        questions = template.get("questions")
        if not isinstance(questions, dict):
            raise ValueError("A decision template needs a 'questions' mapping")
        unknown = set(questions) - QUESTION_KEYS
        if unknown:
            raise ValueError(f"Unsupported 'questions' keys: {sorted(unknown)}")
        each, qtype = questions.get("each"), questions.get("type")
        if each not in EACH:
            raise ValueError(f"'questions.each' must be one of {list(EACH)}, got {each!r}")
        if qtype not in QUESTION_TYPES:
            raise ValueError(
                f"'questions.type' must be one of {list(QUESTION_TYPES)}, got {qtype!r}"
            )
        key = questions.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError("'questions.key' must be a non-empty string")
        if self._placeholders(key) != KEY_PLACEHOLDERS[each]:
            raise ValueError(
                f"'questions.key' for each: {each} must use exactly the placeholders "
                f"{sorted(KEY_PLACEHOLDERS[each])}, got {key!r}"
            )
        instructions = questions.get("instructions")
        if not isinstance(instructions, str) or not instructions:
            raise ValueError("'questions.instructions' must be a non-empty string")
        unsupported = self._placeholders(instructions) - INSTRUCTION_PLACEHOLDERS[each] - declared
        if unsupported:
            raise ValueError(
                f"Unsupported placeholders in 'questions.instructions': {sorted(unsupported)}; "
                f"each: {each} allows {sorted(INSTRUCTION_PLACEHOLDERS[each])} and the "
                f"declared extra fields"
            )
        criteria = questions.get("criteria")
        if qtype == "score":
            if (
                not isinstance(criteria, list)
                or len(criteria) < 2
                or not all(isinstance(c, str) and c for c in criteria)
            ):
                raise ValueError("Score questions need 'criteria': two or more level names")
        elif criteria is not None:
            raise ValueError(f"'questions.criteria' applies to score questions, not {qtype}")
        option_key = questions.get("option_key")
        if qtype == "choice":
            if not isinstance(option_key, str) or self._placeholders(option_key) != {"i"}:
                raise ValueError(
                    "Choice questions need 'option_key' with the placeholder {i}, e.g. \"O{i}\""
                )
        elif option_key is not None:
            raise ValueError("'questions.option_key' applies to choice questions only")
        name_order = questions.get("name_order")
        if each == "pair":
            if name_order is not None and name_order not in NAME_ORDERS:
                raise ValueError(
                    f"'questions.name_order' must be one of {list(NAME_ORDERS)}, got {name_order!r}"
                )
        elif name_order is not None:
            raise ValueError("'questions.name_order' applies to each: pair only")

        readout = template.get("readout")
        if readout not in READOUT_FORMS:
            raise ValueError(f"'readout' must be one of {sorted(READOUT_FORMS)}, got {readout!r}")
        form = (unit, each, qtype)
        if form not in READOUT_FORMS[readout]:
            raise ValueError(
                f"readout {readout} cannot read unit: {unit}, each: {each}, type: {qtype}"
            )

    def _placeholders(self, text: str) -> set[str]:
        return {name for _, name, _, _ in self._formatter.parse(text) if name is not None}

    @property
    def unit(self) -> str:
        return self.template["unit"]

    @property
    def readout(self) -> str:
        return self.template["readout"]

    @property
    def seeded_name_order(self) -> bool:
        """Whether pair questions name their passages in a seeded random order."""
        return self.template["questions"].get("name_order") == "seeded_flip"

    def passage_text(self, doc: dict[str, Any], max_passage_words: int) -> str:
        if self.template.get("raw_passages", False):
            return self._convert_doc_to_raw_prompt_content(doc, max_passage_words)
        return self._convert_doc_to_prompt_content(doc, max_passage_words)

    def query_text(self, query: str) -> str:
        if self.template.get("raw_passages", False):
            return query
        return self._replace_number(query)

    def build_request(
        self,
        query: str,
        passages: list[str],
        flips: list[bool] | None = None,
        extra_values: dict[str, Any] | None = None,
    ) -> DecisionRequest:
        """The request for ``passages`` (texts in presentation order).

        ``flips``: for pair questions with ``name_order: seeded_flip``, one flag
        per pair in question order; True names the later passage first.
        """
        extra_values = extra_values or {}
        state_spec, qspec = self.template["state"], self.template["questions"]
        n = len(passages)
        if self.unit == "candidate" and n != 1:
            raise ValueError(f"A unit: candidate request holds one passage, got {n}")
        if n == 0:
            raise ValueError("A decision request needs at least one passage")

        state: dict[str, Any] = {state_spec["query_key"]: query}
        labels: list[str] = []
        if self.unit == "window":
            labels = [state_spec["passage_label"].format(i=i + 1) for i in range(n)]
            state[state_spec["passages_key"]] = dict(zip(labels, passages, strict=True))
        else:
            state[state_spec["passages_key"]] = passages[0]
        for name, value in state_spec.get("fixed", {}).items():
            state[name] = value
        for name in state_spec.get("extra", []):
            state[name] = extra_values.get(name, "")

        each, qtype = qspec["each"], qspec["type"]
        questions: dict[str, dict[str, Any]] = {}
        question_passage: dict[str, int] = {}
        question_options: dict[str, dict[str, int]] = {}
        if each == "passage":
            for i, label in enumerate(labels):
                key = qspec["key"].format(label=label)
                questions[key] = self._question(
                    qspec["instructions"].format(label=label, **extra_values), qspec, []
                )
                question_passage[key] = i
        elif each == "request":
            key = qspec["key"]
            named = list(range(n)) if qtype == "choice" else []
            questions[key] = self._question(
                qspec["instructions"].format(**extra_values),
                qspec,
                [labels[i] for i in named],
            )
            if qtype == "choice":
                question_options[key] = self._options(qspec, named)
            else:
                question_passage[key] = 0
        else:
            pairs = pair_indices(n)
            if self.seeded_name_order:
                if flips is None or len(flips) != len(pairs):
                    raise ValueError(
                        f"name_order: seeded_flip needs one flip per pair ({len(pairs)}), "
                        f"got {None if flips is None else len(flips)}"
                    )
            elif flips is not None:
                raise ValueError("flips apply to name_order: seeded_flip only")
            for t, (i, j) in enumerate(pairs, start=1):
                first, second = (j, i) if flips is not None and flips[t - 1] else (i, j)
                key = qspec["key"].format(n=t)
                questions[key] = self._question(
                    qspec["instructions"].format(a=labels[first], b=labels[second], **extra_values),
                    qspec,
                    [labels[first], labels[second]],
                )
                question_options[key] = self._options(qspec, [first, second])
        return DecisionRequest(
            state=state,
            questions=questions,
            num_passages=n,
            each=each,
            question_passage=question_passage,
            question_options=question_options,
        )

    @staticmethod
    def _question(instructions: str, qspec: dict[str, Any], named: list[str]) -> dict[str, Any]:
        question: dict[str, Any] = {"type": qspec["type"], "instructions": instructions}
        if qspec["type"] == "score":
            question["criteria"] = list(qspec["criteria"])
        elif qspec["type"] == "choice":
            question["criteria"] = {
                qspec["option_key"].format(i=k + 1): label for k, label in enumerate(named)
            }
        return question

    @staticmethod
    def _options(qspec: dict[str, Any], passages: list[int]) -> dict[str, int]:
        return {qspec["option_key"].format(i=k + 1): p for k, p in enumerate(passages)}

    def generate_prompt(
        self,
        result: Result,
        rank_start: int = 0,
        rank_end: int | None = None,
        max_passage_words: int = 300,
        flips: list[bool] | None = None,
        **kwargs: Any,
    ) -> DecisionRequest:
        """The request for ``result``'s candidates in ``[rank_start, rank_end)``."""
        candidates = result.candidates[rank_start:rank_end]
        return self.build_request(
            self.query_text(result.query.text),
            [self.passage_text(c.doc, max_passage_words) for c in candidates],
            flips,
            self._extra_field_values(result),
        )

    def _generate_fewshot_prompt(
        self,
        num_examples: int = 0,
        examples: list[dict[str, list[dict[str, str]]]] | None = None,
    ) -> list[dict[str, str]]:
        """Decision requests carry no few-shot examples."""
        return []

    # ------------------------------------------------------------------ answers

    @staticmethod
    def refused_keys(request: DecisionRequest, response: dict[str, Any] | None) -> list[str]:
        """Questions answered with ``{"type": "refusal"}``."""
        answers = (response or {}).get("answers") or {}
        return sorted(
            key
            for key in request.questions
            if isinstance(answers.get(key), dict) and answers[key].get("type") == "refusal"
        )

    @staticmethod
    def answers_valid(
        request: DecisionRequest,
        response: dict[str, Any] | None,
        skip: frozenset[str] | set[str] = frozenset(),
    ) -> bool:
        """Whether every question outside ``skip`` has an answer of its type's shape:
        P(yes) in [0, 1] for noul; for score and choice, a distribution over exactly
        the question's levels or options that sums to 1 (within 0.02)."""
        answers = (response or {}).get("answers")
        if not isinstance(answers, dict):
            return False
        for key, question in request.questions.items():
            if key in skip:
                continue
            answer = answers.get(key)
            if question["type"] == "noul":
                p_yes = answer.get("noul") if isinstance(answer, dict) else None
                if (
                    isinstance(p_yes, bool)
                    or not isinstance(p_yes, int | float)
                    or not 0.0 <= float(p_yes) <= 1.0
                ):
                    return False
                continue
            if not isinstance(answer, dict) or not isinstance(answer.get("probabilities"), dict):
                return False
            probabilities = answer["probabilities"]
            if question["type"] == "score":
                expected = {str(g) for g in range(len(question["criteria"]))}
            else:
                expected = set(question["criteria"])
            if set(probabilities) != expected:
                return False
            try:
                total = sum(float(v) for v in probabilities.values())
            except (TypeError, ValueError):
                return False
            if abs(total - 1.0) > 0.02:
                return False
        return True
