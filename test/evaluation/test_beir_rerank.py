import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rank_llm.data import Candidate, Query, Request, Result
from rank_llm.evaluation import beir, beir_rerank


class TestBeirBenchmark(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "candidates"
        self.output = self.root / "model"
        self.requests = [
            Request(
                Query("query", "q1"),
                [
                    Candidate("a", 5.0, {"text": "a"}),
                    Candidate("b", 4.0, {"text": "b"}),
                ],
            ),
            Request(Query("query two", "q2"), [Candidate("c", 2.0, {"text": "c"})]),
            Request(Query("empty", "q3"), []),
        ]
        qrels = {"q1": {"b": 1}, "q2": {"c": 1}, "q3": {"d": 1}}
        with (
            patch.object(beir, "retrieve_bm25", return_value=(self.requests, qrels, "index")),
            patch.object(
                beir.EvalFunction, "from_trec_runfile", return_value="ndcg_cut_10 all 0.5"
            ),
        ):
            beir.prepare("scifact", self.source, k=150)
        self.coordinator = Mock()
        self.coordinator.rerank_batch.side_effect = self.reverse

    @staticmethod
    def reverse(requests, **kwargs):
        for request in requests:
            request.candidates.reverse()
        return [Result(request.query, request.candidates) for request in requests]

    def run_benchmark(self, model_path="test-model", **kwargs):
        with (
            patch.object(
                beir_rerank, "create_coordinator", return_value=self.coordinator
            ) as factory,
            patch.object(
                beir.EvalFunction, "from_trec_runfile", return_value="ndcg_cut_10 all 0.7"
            ) as evaluate,
        ):
            result = beir_rerank.benchmark(self.source, self.output, model_path, **kwargs)
        return result, factory, evaluate

    def test_same_candidates_full_depth_order_and_cleanup(self):
        result, factory, _ = self.run_benchmark()
        self.assertEqual(result["scope"], "full")
        self.assertEqual(result["query_ids"], ["q1", "q2", "q3"])
        self.assertEqual(result["coverage"]["empty_queries"], 1)
        self.assertEqual(self.coordinator.rerank_batch.call_args.kwargs["rank_end"], 150)
        self.assertEqual(len(self.coordinator.rerank_batch.call_args.args[0]), 2)
        self.assertEqual(factory.call_args.args[1]["batch_size"], 1)
        self.coordinator.close.assert_called_once()
        self.assertTrue((self.output / "run.txt").read_text().startswith("q1 Q0 b 1 -1"))
        self.assertTrue((self.output / "baseline.txt").read_text().startswith("q1 Q0 a 1 -1"))
        self.assertFalse((self.output / "invocations.json").exists())
        self.assertEqual(
            result["source_sha256"]["candidates.jsonl"],
            beir.sha256(self.source / "candidates.jsonl"),
        )

    def test_subset_restricts_both_evaluations_and_records_settings(self):
        result, factory, evaluate = self.run_benchmark(
            num_queries=1,
            settings={"batch_size": 2, "context_size": 512},
            populate_invocations_history=True,
        )
        self.assertEqual(result["scope"], "subset")
        self.assertEqual(result["query_ids"], ["q1"])
        self.assertEqual((self.output / "qrels.txt").read_text(), "q1 0 b 1\n")
        self.assertEqual(factory.call_args.args[1]["context_size"], 512)
        self.assertEqual(len(evaluate.call_args_list), 2)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[1], str(self.output / "qrels.txt"))
        self.assertTrue((self.output / "invocations.json").is_file())

    def test_lit5_dispatches_unequal_rankings_separately(self):
        result, _, _ = self.run_benchmark(model_path="castorini/lit5-distill")
        self.assertEqual(result["scope"], "full")
        self.assertEqual(self.coordinator.rerank_batch.call_count, 2)
        for call in self.coordinator.rerank_batch.call_args_list:
            self.assertEqual(len(call.args[0]), 1)

    def test_path_settings_are_serialized_in_manifest(self):
        template = self.root / "template.yaml"
        template.write_text("template", encoding="utf-8")
        result, _, _ = self.run_benchmark(
            settings={"prompt_template_path": template},
        )
        self.assertEqual(result["settings"]["prompt_template_path"], str(template))
        self.assertTrue((self.output / "manifest.json").is_file())

    def test_tampered_artifacts_fail_before_loading_model(self):
        for name in beir.ARTIFACTS:
            path = self.source / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with (
                self.subTest(name=name),
                patch.object(beir_rerank, "create_coordinator") as factory,
                self.assertRaisesRegex(ValueError, "Checksum"),
            ):
                beir_rerank.benchmark(self.source, self.output, "test-model")
            factory.assert_not_called()
            self.assertFalse(self.output.exists())
            path.write_bytes(original)

    def test_mutating_backend_cannot_hide_lost_candidate(self):
        def lose_candidate(requests, **kwargs):
            requests[0].candidates.pop()
            return self.reverse(requests)

        self.coordinator.rerank_batch.side_effect = lose_candidate
        with self.assertRaisesRegex(ValueError, "Candidates changed"):
            self.run_benchmark()
        self.coordinator.close.assert_called_once()
        self.assertFalse((self.output / "manifest.json").exists())

    def test_extra_missing_duplicate_and_changed_queries_fail(self):
        valid = [Result(copy.deepcopy(r.query), copy.deepcopy(r.candidates)) for r in self.requests]
        cases = [valid[:-1], valid + [valid[0]], valid + [Result(Query("extra", "q4"), [])]]
        changed = copy.deepcopy(valid)
        changed[0].query.text = "wrong"
        cases.append(changed)
        for results in cases:
            with self.subTest(results=results), self.assertRaises(ValueError):
                beir_rerank.validate_reranking(self.requests, results, 150)

    def test_changed_passage_or_replacement_document_fails(self):
        for candidate in (
            Candidate("a", 1.0, {"text": "changed"}),
            Candidate("new", 1.0, {"text": "a"}),
        ):
            results = copy.deepcopy(self.requests)
            results[0].candidates[0] = candidate
            with (
                self.subTest(candidate=candidate),
                self.assertRaisesRegex(ValueError, "Candidates changed"),
            ):
                beir_rerank.validate_reranking(self.requests, results, 150)

    def test_inference_failure_closes_model_without_success_manifest(self):
        self.coordinator.rerank_batch.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.run_benchmark()
        self.coordinator.close.assert_called_once()
        self.assertFalse((self.output / "manifest.json").exists())

    def test_output_cannot_overwrite_another_experiment(self):
        self.output.mkdir()
        with (
            patch.object(beir_rerank, "create_coordinator") as factory,
            self.assertRaises(FileExistsError),
        ):
            beir_rerank.benchmark(self.source, self.output, "test-model")
        factory.assert_not_called()

    def test_manifest_schema_and_coverage_are_verified(self):
        path = self.source / "manifest.json"
        original = json.loads(path.read_text())
        for key, value in (("schema_version", 2), ("k", 0), ("coverage", {}), ("topics", "wrong")):
            path.write_text(json.dumps({**original, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                beir_rerank.load_bundle(self.source)

    def test_numeric_options_are_validated_before_loading_model(self):
        for name in ("batch_size", "context_size", "window_size", "stride", "num_gpus"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_benchmark(settings={name: 0})
        with self.assertRaises(ValueError):
            self.run_benchmark(settings={"window_size": 2, "stride": 3})
        with self.assertRaises(ValueError):
            self.run_benchmark(num_queries=0)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
