"""Rerank and evaluate a frozen BEIR candidate bundle using existing coordinators."""

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from rank_llm.data import DataWriter, Result, read_requests_from_file
from rank_llm.evaluation.beir import (
    ARTIFACTS,
    BEIR_DATASETS,
    environment,
    evaluate,
    sha256,
    validate_records,
    write_json,
    write_run,
)
from rank_llm.retrieve.topics_dict import TOPICS


def load_bundle(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "beir_candidates":
        raise ValueError("Expected a completed BEIR candidate bundle (schema version 1)")
    dataset = manifest.get("dataset")
    if dataset not in BEIR_DATASETS or manifest.get("topics") != TOPICS[dataset]:
        raise ValueError("Invalid BEIR dataset/topics in manifest")
    k = manifest.get("k")
    if type(k) is not int or k <= 0:
        raise ValueError("Invalid candidate depth in manifest")
    for name in ARTIFACTS:
        if sha256(directory / name) != manifest.get("sha256", {}).get(name):
            raise ValueError(f"Checksum mismatch: {name}; regenerate the candidate bundle")
    requests = read_requests_from_file(str(directory / "candidates.jsonl"))
    qrels_lines = (directory / "qrels.txt").read_text(encoding="utf-8").splitlines()
    qids = set()
    for line in qrels_lines:
        columns = line.split()
        if len(columns) != 4:
            raise ValueError("Malformed qrels row")
        qids.add(columns[0])
    coverage = validate_records(requests, qids, k)
    if coverage != manifest.get("coverage"):
        raise ValueError("Manifest coverage does not match candidate records")
    return manifest, requests, qrels_lines


def create_coordinator(model_path: str, settings: dict):
    from rank_llm.rerank.reranker import Reranker

    coordinator = Reranker.create_model_coordinator(model_path, None, False, **settings)
    if coordinator is None:
        raise ValueError("Choose an actual reranking model, not an identity/random placeholder")
    return coordinator


def json_safe(value):
    """Convert path-like settings to values that can be stored in JSON."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def rerank_requests(coordinator, requests, model_path: str, **kwargs):
    """Dispatch LiT5 requests separately because its backend requires equal lengths."""
    if "lit5-" not in model_path.lower():
        return list(coordinator.rerank_batch(requests, **kwargs))
    results = []
    for request in requests:
        results.extend(coordinator.rerank_batch([request], **kwargs))
    return results


def validate_reranking(original, results, k):
    before = {str(request.query.qid): request for request in original}
    coverage = validate_records(results, set(before), k)
    for result in results:
        source = before[str(result.query.qid)]
        if result.query.text != source.query.text:
            raise ValueError(f"Query text changed during reranking: {result.query.qid}")
        documents = {str(candidate.docid): candidate.doc for candidate in source.candidates}
        reranked = {str(candidate.docid): candidate.doc for candidate in result.candidates}
        if documents != reranked:
            raise ValueError(f"Candidates changed during reranking: {result.query.qid}")
    return coverage


def benchmark(
    candidates_dir: Path,
    output: Path,
    model_path: str,
    settings: dict | None = None,
    num_queries: int | None = None,
    populate_invocations_history: bool = False,
) -> dict:
    if num_queries is not None and num_queries <= 0:
        raise ValueError("num_queries must be positive")
    settings = dict(settings or {})
    for name in ("batch_size", "context_size", "window_size", "stride", "num_gpus"):
        if name in settings and (type(settings[name]) is not int or settings[name] <= 0):
            raise ValueError(f"{name} must be a positive integer")
    if settings.get("stride", 10) > settings.get("window_size", 20):
        raise ValueError("stride must not exceed window_size")
    # Batch size 1 supports unequal candidate counts in listwise coordinators.
    settings.setdefault("batch_size", 1)
    settings.setdefault("variable_passages", True)
    source, requests, qrels_lines = load_bundle(candidates_dir)
    requests = requests[:num_queries]
    selected_qids = {str(request.query.qid) for request in requests}
    validate_records(requests, selected_qids, source["k"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "qrels.txt").write_text(
        "".join(line + "\n" for line in qrels_lines if line.split()[0] in selected_qids),
        encoding="utf-8",
    )
    write_run(output / "baseline.txt", requests)
    baseline = evaluate(output / "baseline.txt", output / "qrels.txt", output)
    (output / "evaluation.txt").rename(output / "baseline_evaluation.txt")

    started = perf_counter()
    coordinator = create_coordinator(model_path, settings)
    load_seconds = perf_counter() - started
    try:
        started = perf_counter()
        # Keep the original snapshot intact even if a backend mutates its input.
        nonempty = [copy.deepcopy(request) for request in requests if request.candidates]
        results = rerank_requests(
            coordinator,
            nonempty,
            model_path,
            rank_start=0,
            rank_end=source["k"],
            shuffle_candidates=False,
            populate_invocations_history=populate_invocations_history,
        )
        rerank_seconds = perf_counter() - started
        results = list(results) + [
            Result(copy.deepcopy(request.query), [])
            for request in requests
            if not request.candidates
        ]
        coverage = validate_reranking(requests, results, source["k"])
        by_qid = {str(result.query.qid): result for result in results}
        results = [by_qid[str(request.query.qid)] for request in requests]
        DataWriter(results).write_in_jsonl_format(str(output / "reranked.jsonl"))
        if populate_invocations_history:
            DataWriter(results).write_inference_invocations_history(
                str(output / "invocations.json")
            )
        write_run(output / "run.txt", results)
        metrics = evaluate(output / "run.txt", output / "qrels.txt", output)
    finally:
        close = getattr(coordinator, "close", None)
        if callable(close):
            close()

    manifest = {
        "schema_version": 1,
        "kind": "beir_reranking",
        "dataset": source["dataset"],
        "topics": source["topics"],
        "k": source["k"],
        "source_manifest_sha256": sha256(candidates_dir / "manifest.json"),
        "source_sha256": source["sha256"],
        "query_ids": [str(request.query.qid) for request in requests],
        "scope": "full" if len(requests) == source["coverage"]["queries"] else "subset",
        "model": model_path,
        "settings": json_safe(settings),
        "populate_invocations_history": populate_invocations_history,
        "coverage": coverage,
        "baseline_metrics": baseline,
        "metrics": metrics,
        "load_seconds": load_seconds,
        "rerank_seconds": rerank_seconds,
        "created_at": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "sha256": {
            name: sha256(output / name)
            for name in ("reranked.jsonl", "run.txt", "baseline.txt", "qrels.txt")
        },
    }
    if settings.get("prompt_template_path"):
        manifest["prompt_template_sha256"] = sha256(Path(settings["prompt_template_path"]))
    write_json(output / "manifest.json", manifest)
    return manifest
