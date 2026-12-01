from __future__ import annotations

import dataclasses
from typing import Any

from rank_llm.data import Query, query_record


def make_data_artifact(name: str, value: Any) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "data",
        "value": value,
    }


def make_file_artifact(name: str, path: str) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "file",
        "path": path,
    }


def serialize_data(value: Any) -> Any:
    # A query goes through the same serialiser as DataWriter, so an empty
    # extra_fields is left out of CLI and HTTP responses too.
    if isinstance(value, Query):
        return serialize_data(query_record(value))
    # Walk dataclass fields one level at a time rather than calling
    # dataclasses.asdict, which would turn a nested Query into a plain dict
    # before the check above could see it.
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: serialize_data(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, (list, tuple)):
        return [serialize_data(item) for item in value]
    if isinstance(value, dict):
        return {key: serialize_data(item) for key, item in value.items()}
    return value
