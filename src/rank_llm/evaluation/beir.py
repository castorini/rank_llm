"""Prepare reusable BEIR candidates: python -m rank_llm.evaluation.beir prepare."""

import argparse
import hashlib
import json
import math
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from rank_llm.data import DataWriter, Request, Result
from rank_llm.evaluation.trec_eval import EvalFunction
from rank_llm.retrieve.topics_dict import TOPICS

BEIR_DATASETS = tuple(key for key, topics in TOPICS.items() if topics.startswith("beir-"))
ARTIFACTS = ("candidates.jsonl", "qrels.txt", "run.txt")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment() -> dict:
    packages = {}
    for name in ("rank-llm", "pyserini", "torch", "transformers", "vllm"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "packages": packages}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_records(records: list[Request | Result], expected_qids: set[str], k: int) -> dict:
    """Allow short/empty rankings, but never silently lose a query or duplicate a document."""
    seen = set()
    counts = []
    for record in records:
        qid = str(record.query.qid)
        if not qid or any(char.isspace() for char in qid) or qid in seen:
            raise ValueError(f"Invalid or duplicate query ID: {qid!r}")
        seen.add(qid)
        docids = set()
        for candidate in record.candidates:
            docid = str(candidate.docid)
            if not docid or any(char.isspace() for char in docid) or docid in docids:
                raise ValueError(f"Invalid or duplicate document ID for query {qid}: {docid!r}")
            if not math.isfinite(candidate.score):
                raise ValueError(f"Non-finite score for query {qid}, document {docid}")
            docids.add(docid)
        if len(docids) > k:
            raise ValueError(f"Query {qid} has {len(docids)} candidates, exceeding k={k}")
        counts.append(len(docids))
    if seen != expected_qids:
        raise ValueError(
            f"Query coverage mismatch: missing={sorted(expected_qids - seen)}, "
            f"unexpected={sorted(seen - expected_qids)}"
        )
    if not counts or not any(counts):
        raise ValueError("No candidates to evaluate")
    return {
        "queries": len(counts),
        "candidates": sum(counts),
        "min_candidates": min(counts),
        "max_candidates": max(counts),
        "empty_queries": counts.count(0),
        "short_queries": sum(count < k for count in counts),
    }


def write_run(path: Path, records: list[Request | Result]) -> None:
    """Encode list order with unique scores: trec_eval sorts scores, not the rank column.

    Raw model/retrieval scores remain in the JSONL. Rank-derived scores avoid
    evaluator tie-breaking changing the actual reranker output order.
    """
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            for rank, candidate in enumerate(record.candidates, 1):
                stream.write(f"{record.query.qid} Q0 {candidate.docid} {rank} {-rank} rank_llm\n")


def evaluate(run: Path, qrels: Path, output: Path) -> dict:
    text = EvalFunction.from_trec_runfile(str(run), str(qrels), ["-c", "-m", "ndcg_cut.10"])
    (output / "evaluation.txt").write_text(text + "\n", encoding="utf-8")
    matches = [
        line.split() for line in text.splitlines() if line.split()[:2] == ["ndcg_cut_10", "all"]
    ]
    if len(matches) != 1 or len(matches[0]) != 3:
        raise ValueError("trec_eval did not return exactly one aggregate ndcg_cut_10 result")
    score = float(matches[0][2])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid nDCG@10: {score}")
    return {"ndcg_cut_10": score}


def retrieve_bm25(dataset: str, k: int):
    """Load RankLLM's canonical cache, falling back to Pyserini when needed."""
    from pyserini.search import get_qrels

    from rank_llm.retrieve.retrieval_method import RetrievalMethod
    from rank_llm.retrieve.retriever import Retriever

    qrels = get_qrels(TOPICS[dataset])
    requests = Retriever.from_dataset_with_prebuilt_index(dataset, RetrievalMethod.BM25, k=k)
    requests = remove_self_matches(requests)
    return requests, qrels, "rank_llm_data/BM25 (cache with Pyserini fallback)"


def remove_self_matches(requests: list[Request]) -> list[Request]:
    """Apply BEIR's rule that a query document is not a retrieval candidate."""
    return [
        Request(
            request.query,
            [
                candidate
                for candidate in request.candidates
                if str(candidate.docid) != str(request.query.qid)
            ],
        )
        for request in requests
    ]


def prepare(dataset: str, output: Path, k: int = 100) -> dict:
    if dataset not in BEIR_DATASETS or k <= 0:
        raise ValueError("Expected a BEIR dataset alias and positive k")
    # An existing directory may contain an earlier experiment: never replace it.
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    requests, qrels, index = retrieve_bm25(dataset, k)
    retrieval_seconds = perf_counter() - started
    coverage = validate_records(requests, {str(qid) for qid in qrels}, k)
    DataWriter(requests).write_in_jsonl_format(str(output / "candidates.jsonl"))
    write_run(output / "run.txt", requests)
    with (output / "qrels.txt").open("w", encoding="utf-8") as stream:
        for qid, judgments in qrels.items():
            for docid, relevance in judgments.items():
                stream.write(f"{qid} 0 {docid} {int(relevance)}\n")
    metrics = evaluate(output / "run.txt", output / "qrels.txt", output)
    manifest = {
        "schema_version": 1,
        "kind": "beir_candidates",
        "dataset": dataset,
        "topics": TOPICS[dataset],
        "index": index,
        "retrieval_method": "bm25",
        "retrieval_settings": "RankLLM DATASET cache; Pyserini fallback",
        "k": k,
        "coverage": coverage,
        "metrics": metrics,
        "retrieval_seconds": retrieval_seconds,
        "created_at": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "sha256": {name: sha256(output / name) for name in ARTIFACTS},
    }
    # Written last: a failed retrieval/evaluation cannot look like a completed bundle.
    write_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproducible BEIR benchmark artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Retrieve and evaluate reusable BM25 candidates")
    command.add_argument("--dataset", choices=BEIR_DATASETS, required=True)
    command.add_argument("--k", type=positive_int, default=100)
    command.add_argument(
        "--output-dir", type=Path, required=True, help="New directory; must not exist"
    )
    command = commands.add_parser("rerank", help="Rerank a frozen candidate bundle and evaluate")
    command.add_argument("--candidates-dir", type=Path, required=True)
    command.add_argument(
        "--output-dir", type=Path, required=True, help="New directory; must not exist"
    )
    command.add_argument("--model-path", required=True)
    command.add_argument(
        "--num-queries", type=positive_int, help="Smoke test: evaluate only this prefix"
    )
    command.add_argument("--batch-size", type=positive_int, default=1)
    command.add_argument("--context-size", type=positive_int)
    command.add_argument("--window-size", type=positive_int, default=20)
    command.add_argument("--stride", type=positive_int, default=10)
    command.add_argument("--num-gpus", type=positive_int, default=1)
    command.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    command.add_argument("--prompt-template-path")
    command.add_argument("--populate-invocations-history", action="store_true")
    command = commands.add_parser("summarize", help="Tabulate comparable reranking experiments")
    command.add_argument("--runs", type=Path, nargs="+", required=True)
    command.add_argument(
        "--output-file", type=Path, help="Optional new JSON report; never overwritten"
    )
    args = parser.parse_args(argv)
    if args.command == "summarize":
        from rank_llm.evaluation.beir_summary import markdown_table, summarize

        rows = summarize(args.runs)
        if args.output_file:
            with args.output_file.open("x", encoding="utf-8") as stream:
                json.dump(rows, stream, indent=2, allow_nan=False)
                stream.write("\n")
        print(markdown_table(rows))
        return
    if args.command == "prepare":
        result = prepare(args.dataset, args.output_dir, args.k)
    else:
        from rank_llm.evaluation.beir_rerank import benchmark

        if args.stride > args.window_size:
            parser.error("stride must not exceed window_size")
        settings = {
            name: getattr(args, name)
            for name in (
                "batch_size",
                "context_size",
                "window_size",
                "stride",
                "num_gpus",
                "device",
                "prompt_template_path",
            )
            if getattr(args, name) is not None
        }
        result = benchmark(
            args.candidates_dir,
            args.output_dir,
            args.model_path,
            settings,
            args.num_queries,
            args.populate_invocations_history,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
