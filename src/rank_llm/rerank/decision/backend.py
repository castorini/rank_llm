"""Where decision requests go: the backend contract and a replay backend.

A backend sends one request body (``{"model", "state", "questions"}``) and
returns the provider's response JSON, whose ``answers`` hold one answer per
question. A provider that refuses the input as a whole (a content filter)
raises ``BlockedRequest``; the reranker then counts every question of the
request as refused.
"""

import copy
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any


class BlockedRequest(Exception):
    """The provider refused the request's input as a whole."""


class UnrecordedRequestError(KeyError):
    """A replay backend was asked a request it has no recorded answer for."""


def request_sha256(body: dict[str, Any]) -> str:
    """A request body's hash: SHA-256 of its JSON with sorted keys, non-ASCII kept."""
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class DecisionBackend(ABC):
    @abstractmethod
    def decide(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send ``body``; return the response JSON. Raises ``BlockedRequest``."""


class ReplayDecisionBackend(DecisionBackend):
    """Answers recorded requests again, offline.

    ``recorded`` maps a request's hash (``request_sha256``) to the response
    recorded for it, or to ``None`` when the provider blocked it. A request
    whose body differs from every recorded one, even by a byte, raises
    ``UnrecordedRequestError``. ``served`` lists the hashes answered, in order.
    """

    def __init__(self, recorded: Mapping[str, dict[str, Any] | None]) -> None:
        self._recorded = dict(recorded)
        self.served: list[str] = []

    def decide(self, body: dict[str, Any]) -> dict[str, Any]:
        key = request_sha256(body)
        if key not in self._recorded:
            raise UnrecordedRequestError(
                f"no recorded answer for request {key} (model {body.get('model')!r})"
            )
        self.served.append(key)
        response = self._recorded[key]
        if response is None:
            raise BlockedRequest(f"request {key} was blocked when recorded")
        return copy.deepcopy(response)
