"""Build a per-collection table from comparable BEIR experiment manifests."""

import json
import math
from pathlib import Path

from rank_llm.evaluation.beir import BEIR_DATASETS, sha256


def summarize(directories: list[Path]) -> list[dict]:
    if not directories:
        raise ValueError("Provide at least one experiment directory")
    seen = set()
    collection_inputs = {}
    rows = []
    for directory in directories:
        directory = directory.resolve()
        if directory in seen:
            raise ValueError(f"Duplicate experiment: {directory}")
        seen.add(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("kind") != "beir_reranking":
            raise ValueError(f"Expected a completed BEIR reranking experiment: {directory}")
        dataset = manifest["dataset"]
        if dataset not in BEIR_DATASETS or manifest["scope"] not in ("full", "subset"):
            raise ValueError(f"Invalid dataset or scope: {directory}")
        for name in ("run.txt", "reranked.jsonl", "baseline.txt", "qrels.txt"):
            if sha256(directory / name) != manifest["sha256"][name]:
                raise ValueError(f"Checksum mismatch: {directory / name}")
        baseline = manifest["baseline_metrics"]["ndcg_cut_10"]
        score = manifest["metrics"]["ndcg_cut_10"]
        for metric in (baseline, score):
            if (
                not isinstance(metric, int | float)
                or not math.isfinite(metric)
                or not 0 <= metric <= 1
            ):
                raise ValueError(f"Invalid nDCG@10: {directory}")
        # Comparison scope is per collection; never average dissimilar BEIR tasks.
        signature = (
            manifest["source_sha256"]["candidates.jsonl"],
            manifest["source_sha256"]["qrels.txt"],
            manifest["sha256"]["qrels.txt"],
            manifest["sha256"]["baseline.txt"],
            manifest["topics"],
            manifest["k"],
            manifest["scope"],
            tuple(manifest["query_ids"]),
            baseline,
        )
        if dataset in collection_inputs and signature != collection_inputs[dataset]:
            raise ValueError(
                f"Incomparable runs for {dataset}: candidates, queries, depth or baseline differ"
            )
        collection_inputs[dataset] = signature
        rows.append(
            {
                "dataset": dataset,
                "experiment": str(directory),
                "model": manifest["model"],
                "scope": manifest["scope"],
                "queries": len(manifest["query_ids"]),
                "k": manifest["k"],
                "bm25_ndcg_cut_10": baseline,
                "ndcg_cut_10": score,
                "delta_ndcg_cut_10": round(score - baseline, 4),
                "rerank_seconds": manifest["rerank_seconds"],
            }
        )
    return sorted(rows, key=lambda row: (row["dataset"], row["model"], row["experiment"]))


def markdown_table(rows: list[dict]) -> str:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")

    lines = [
        "| Dataset | Model | Scope | Queries | k | BM25 | Reranked | Change |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {cell(row['dataset'])} | {cell(row['model'])} | {row['scope']} | "
            f"{row['queries']} | {row['k']} | {row['bm25_ndcg_cut_10']:.4f} | "
            f"{row['ndcg_cut_10']:.4f} | {row['delta_ndcg_cut_10']:+.4f} |"
        )
    return "\n".join(lines)
