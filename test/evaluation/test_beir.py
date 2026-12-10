import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rank_llm.data import Candidate, Query, Request, read_requests_from_file
from rank_llm.evaluation import beir


class TestBeirCandidates(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "experiment"
        self.requests = [
            Request(
                Query("first query", "q1"),
                [
                    Candidate("z", 1.0, {"text": "relevant"}),
                    Candidate("a", 1.0, {"text": "irrelevant"}),
                ],
            ),
            Request(Query("second query", "q2"), []),
        ]
        self.qrels = {"q1": {"z": 1}, "q2": {"missing": 1}}

    def prepare(self):
        with (
            patch.object(
                beir, "retrieve_bm25", return_value=(self.requests, self.qrels, "test-index")
            ),
            patch.object(
                beir.EvalFunction, "from_trec_runfile", return_value="ndcg_cut_10 all 0.5000"
            ) as evaluate,
        ):
            manifest = beir.prepare("scifact", self.output, k=3)
        return manifest, evaluate

    def test_bundle_roundtrip_coverage_and_hashes(self):
        manifest, evaluate = self.prepare()
        self.assertEqual(
            read_requests_from_file(str(self.output / "candidates.jsonl")), self.requests
        )
        self.assertEqual(manifest, json.loads((self.output / "manifest.json").read_text()))
        self.assertEqual(manifest["coverage"]["empty_queries"], 1)
        self.assertEqual(manifest["coverage"]["short_queries"], 2)
        self.assertEqual(manifest["metrics"], {"ndcg_cut_10": 0.5})
        for name, digest in manifest["sha256"].items():
            self.assertEqual(beir.sha256(self.output / name), digest)
        self.assertIn("q2 0 missing 1", (self.output / "qrels.txt").read_text())
        self.assertIn("-c", evaluate.call_args.args[2])

    def test_trec_order_is_unambiguous_even_with_tied_raw_scores(self):
        self.prepare()
        self.assertEqual(
            (self.output / "run.txt").read_text().splitlines(),
            ["q1 Q0 z 1 -1 rank_llm", "q1 Q0 a 2 -2 rank_llm"],
        )
        self.assertEqual(self.requests[0].candidates[0].score, 1.0)

    def test_refuses_overwrite_before_retrieval(self):
        self.output.mkdir()
        with patch.object(beir, "retrieve_bm25") as retrieve, self.assertRaises(FileExistsError):
            beir.prepare("scifact", self.output)
        retrieve.assert_not_called()

    def test_failure_does_not_write_completion_manifest(self):
        with (
            patch.object(beir, "retrieve_bm25", return_value=(self.requests, self.qrels, "index")),
            patch.object(beir.EvalFunction, "from_trec_runfile", return_value="evaluation failed"),
            self.assertRaises(ValueError),
        ):
            beir.prepare("scifact", self.output)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_missing_and_extra_queries_are_rejected(self):
        for qids in ({"q1"}, {"q1", "q2", "q3"}):
            with self.subTest(qids=qids), self.assertRaisesRegex(ValueError, "coverage"):
                beir.validate_records(self.requests, qids, 3)

    def test_duplicate_queries_and_documents_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "query ID"):
            beir.validate_records([self.requests[0], self.requests[0]], {"q1"}, 3)
        self.requests[0].candidates.append(copy.deepcopy(self.requests[0].candidates[0]))
        with self.assertRaisesRegex(ValueError, "document ID"):
            beir.validate_records(self.requests, {"q1", "q2"}, 3)

    def test_bad_scores_ids_and_depth_are_rejected(self):
        for score in (float("nan"), float("inf"), -float("inf")):
            records = copy.deepcopy(self.requests)
            records[0].candidates[0].score = score
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "Non-finite"):
                beir.validate_records(records, {"q1", "q2"}, 3)
        self.requests[0].candidates[0].docid = "bad id"
        with self.assertRaisesRegex(ValueError, "document ID"):
            beir.validate_records(self.requests, {"q1", "q2"}, 3)
        self.requests[0].candidates[0].docid = "z"
        with self.assertRaisesRegex(ValueError, "exceeding"):
            beir.validate_records(self.requests, {"q1", "q2"}, 1)

    def test_invalid_cli_arguments_fail_before_work(self):
        for arguments in (("--k", "0"), ("--k", "-1"), ("--dataset", "dl19")):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                beir.main(
                    [
                        "prepare",
                        "--dataset",
                        "scifact",
                        "--output-dir",
                        str(self.output),
                        *arguments,
                    ]
                )
        self.assertFalse(self.output.exists())

    def test_invalid_metric_output_is_rejected(self):
        self.output.mkdir()
        for result in ("", "ndcg_cut_10 all nan", "ndcg_cut_10 all 1.1", "ndcg_cut_10 q1 0.5"):
            with (
                self.subTest(result=result),
                patch.object(beir.EvalFunction, "from_trec_runfile", return_value=result),
                self.assertRaises(ValueError),
            ):
                beir.evaluate(Path("run"), Path("qrels"), self.output)

    def test_self_matches_are_removed_before_scoring(self):
        requests = [
            Request(
                Query("query", "q1"),
                [Candidate("q1", 2.0, {"text": "self"}), Candidate("d1", 1.0, {})],
            )
        ]
        filtered = beir.remove_self_matches(requests)
        self.assertEqual([candidate.docid for candidate in filtered[0].candidates], ["d1"])


if __name__ == "__main__":
    unittest.main()
