import copy
import json
import tempfile
import unittest
from pathlib import Path

from rank_llm.evaluation import beir
from rank_llm.evaluation.beir_summary import markdown_table, summarize


class TestBeirSummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = {
            "schema_version": 1,
            "kind": "beir_reranking",
            "dataset": "scifact",
            "topics": "beir-v1.0.0-scifact-test",
            "scope": "full",
            "k": 100,
            "query_ids": ["q1", "q2"],
            "model": "model-a",
            "baseline_metrics": {"ndcg_cut_10": 0.5},
            "metrics": {"ndcg_cut_10": 0.7},
            "source_sha256": {"candidates.jsonl": "candidates", "qrels.txt": "judgments"},
            "rerank_seconds": 10.0,
        }

    def experiment(self, name, manifest=None):
        directory = self.root / name
        directory.mkdir()
        manifest = copy.deepcopy(manifest or self.manifest)
        manifest["sha256"] = {}
        for filename in ("run.txt", "reranked.jsonl", "baseline.txt", "qrels.txt"):
            path = directory / filename
            path.write_text(filename)
            manifest["sha256"][filename] = beir.sha256(path)
        beir.write_json(directory / "manifest.json", manifest)
        return directory

    def test_table_compares_models_on_same_inputs(self):
        a = self.experiment("a")
        b = self.experiment(
            "b", {**self.manifest, "model": "model-b", "metrics": {"ndcg_cut_10": 0.4}}
        )
        rows = summarize([b, a])
        self.assertEqual([row["delta_ndcg_cut_10"] for row in rows], [0.2, -0.1])
        table = markdown_table(rows)
        self.assertIn("| scifact | model-a | full | 2 | 100 | 0.5000 | 0.7000 | +0.2000 |", table)
        self.assertEqual(len(table.splitlines()), 4)

    def test_different_collections_are_not_averaged(self):
        a = self.experiment("a")
        b = self.experiment(
            "b", {**self.manifest, "dataset": "nfc", "topics": "beir-v1.0.0-nfcorpus-test"}
        )
        self.assertEqual(len(summarize([a, b])), 2)

    def test_mismatched_candidates_queries_depth_or_baseline_fail(self):
        a = self.experiment("a")
        changes = [
            {"source_sha256": {"candidates.jsonl": "other", "qrels.txt": "judgments"}},
            {"source_sha256": {"candidates.jsonl": "candidates", "qrels.txt": "other"}},
            {"query_ids": ["q1"]},
            {"k": 10},
            {"scope": "subset"},
            {"baseline_metrics": {"ndcg_cut_10": 0.4}},
        ]
        for i, change in enumerate(changes):
            b = self.experiment(f"b{i}", {**self.manifest, **change})
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Incomparable"):
                summarize([a, b])

    def test_tampered_runs_fail(self):
        a = self.experiment("a")
        (a / "run.txt").write_text("changed run")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            summarize([a])

    def test_incomplete_or_duplicate_runs_fail(self):
        a = self.experiment("a")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([a, a])
        (a / "manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            summarize([a])
        with self.assertRaises(ValueError):
            summarize([])

    def test_subset_stays_labeled_as_subset(self):
        a = self.experiment("a", {**self.manifest, "scope": "subset"})
        self.assertIn("| subset |", markdown_table(summarize([a])))

    def test_nonfinite_metrics_fail(self):
        a = self.experiment("a")
        manifest = json.loads((a / "manifest.json").read_text())
        manifest["metrics"]["ndcg_cut_10"] = float("nan")
        (a / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Invalid nDCG"):
            summarize([a])

    def test_cli_report_does_not_overwrite(self):
        a = self.experiment("a")
        output = self.root / "report.json"
        output.write_text("keep")
        with self.assertRaises(FileExistsError):
            beir.main(["summarize", "--runs", str(a), "--output-file", str(output)])
        self.assertEqual(output.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
