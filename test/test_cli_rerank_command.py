import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rank_llm.cli.main import main


class TestCLIRerankCommand(unittest.TestCase):
    def test_rerank_dataset_mode_uses_retrieve_handler(self):
        stdout = io.StringIO()
        with (
            patch(
                "rank_llm.cli.main.run_mcp_retrieve_and_rerank",
                return_value=[{"dataset": True}],
            ) as mocked,
            contextlib.redirect_stdout(stdout),
        ):
            exit_code = main(
                [
                    "--output",
                    "json",
                    "rerank",
                    "--model-path",
                    "model",
                    "--dataset",
                    "dl19",
                    "--retrieval-method",
                    "bm25",
                    "--query",
                    "cats",
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["query"], "cats")
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["command"], "rerank")
        self.assertEqual(payload["inputs"]["mode"], "dataset")
        self.assertEqual(mocked.call_args.kwargs["reasoning_effort"], None)
        self.assertEqual(mocked.call_args.kwargs["max_passage_words"], 300)

    def test_rerank_requests_file_mode_uses_retrieve_handler(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            requests_file = Path(temp_dir) / "requests.jsonl"
            requests_file.write_text(
                '{"query":"cats","candidates":["doc"]}\n',
                encoding="utf-8",
            )
            with patch(
                "rank_llm.cli.main.run_mcp_retrieve_and_rerank",
                return_value=[{"requests_file": True}],
            ) as mocked:
                exit_code = main(
                    [
                        "rerank",
                        "--model-path",
                        "model",
                        "--requests-file",
                        str(requests_file),
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            mocked.call_args.kwargs["requests_file"],
            str(requests_file),
        )

    def test_rerank_direct_json_mode_uses_inline_handler(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        stdout = io.StringIO()
        with (
            patch(
                "rank_llm.cli.main.run_mcp_rerank",
                return_value=[{"direct": True}],
            ) as mocked,
            contextlib.redirect_stdout(stdout),
        ):
            exit_code = main(
                [
                    "--output",
                    "json",
                    "rerank",
                    "--model-path",
                    "model",
                    "--input-json",
                    payload,
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["query_text"], "cats")
        self.assertEqual(mocked.call_args.kwargs["candidates"][0]["doc"], "doc one")
        self.assertEqual(mocked.call_args.kwargs["reasoning_effort"], None)
        self.assertEqual(mocked.call_args.kwargs["max_passage_words"], 300)
        envelope = json.loads(stdout.getvalue())
        self.assertEqual(envelope["artifacts"][0]["value"], [{"direct": True}])

    def test_rerank_model_batch_defaults(self):
        cases = (
            ("model", [], 32),
            ("Qwen/Qwen3-Reranker-4B", [], 4),
            ("Qwen/Qwen3-Reranker-8B", [], 2),
            ("rlhn/Qwen2.5-3B-rlhn-680K-reranker", [], 16),
            ("Qwen/Qwen3-Reranker-8B", ["--batch-size", "7"], 7),
        )
        for model, options, expected in cases:
            with self.subTest(model=model, options=options):
                with patch("rank_llm.cli.main.run_mcp_rerank", return_value=[]) as mocked:
                    exit_code = main(
                        [
                            "rerank",
                            "--model-path",
                            model,
                            "--input-json",
                            '{"query":"cats","candidates":["doc"]}',
                            *options,
                        ]
                    )
                self.assertEqual(exit_code, 0)
                self.assertEqual(mocked.call_args.kwargs["batch_size"], expected)

    def test_rerank_rejects_conflicting_backend_flags(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        conflicting_flags = (
            ("--use-litellm", "--use-openrouter"),
            ("--use-litellm", "--use-azure-openai"),
            ("--use-openrouter", "--use-azure-openai"),
        )

        for first_flag, second_flag in conflicting_flags:
            with self.subTest(first_flag=first_flag, second_flag=second_flag):
                stdout = io.StringIO()
                with (
                    patch("rank_llm.cli.main.run_mcp_rerank") as mocked,
                    contextlib.redirect_stdout(stdout),
                ):
                    exit_code = main(
                        [
                            "--output",
                            "json",
                            "rerank",
                            "--model-path",
                            "model",
                            "--input-json",
                            payload,
                            first_flag,
                            second_flag,
                        ]
                    )

                self.assertEqual(exit_code, 2)
                mocked.assert_not_called()
                response = json.loads(stdout.getvalue())
                self.assertEqual(response["status"], "validation_error")
                self.assertIn(
                    "backend selectors cannot be combined",
                    response["errors"][0]["message"],
                )

    def test_rerank_accepts_single_backend_flag(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        with patch("rank_llm.cli.main.run_mcp_rerank", return_value=[]) as mocked:
            exit_code = main(
                [
                    "rerank",
                    "--model-path",
                    "model",
                    "--input-json",
                    payload,
                    "--use-litellm",
                ]
            )

        self.assertEqual(exit_code, 0)
        mocked.assert_called_once()

    def test_rerank_stdin_mode_uses_inline_handler(self):
        stdout = io.StringIO()
        stdin = io.StringIO('{"query":{"text":"cats","qid":"q1"},"candidates":[{"text":"doc"}]}')
        with (
            patch(
                "rank_llm.cli.main.run_mcp_rerank",
                return_value=[{"stdin": True}],
            ) as mocked,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
            patch(
                "sys.stdin",
                stdin,
            ),
        ):
            exit_code = main(["--output", "json", "rerank", "--model-path", "model", "--stdin"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["query_id"], "q1")
        self.assertEqual(mocked.call_args.kwargs["candidates"][0]["doc"], "doc")

    def test_rerank_requires_one_input_source(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(["--output", "json", "rerank", "--model-path", "model"])
        self.assertEqual(exit_code, 2)
        self.assertEqual("", stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "validation_error")
        self.assertEqual(payload["errors"][0]["code"], "missing_input_source")

    def test_rerank_invalid_inline_json_returns_validation_error(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "--output",
                    "json",
                    "rerank",
                    "--model-path",
                    "model",
                    "--input-json",
                    '{"query":',
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertEqual("", stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "validation_error")
        self.assertEqual(payload["errors"][0]["code"], "invalid_json")

    def test_rerank_forwards_reasoning_options(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        with (
            patch(
                "rank_llm.cli.main.run_mcp_rerank",
                return_value=[{"direct": True}],
            ) as direct_mock,
            patch(
                "rank_llm.cli.main.run_mcp_retrieve_and_rerank",
                return_value=[{"dataset": True}],
            ) as dataset_mock,
        ):
            direct_exit = main(
                [
                    "rerank",
                    "--model-path",
                    "model",
                    "--input-json",
                    payload,
                    "--reasoning-effort",
                    "high",
                    "--max-passage-words",
                    "111",
                ]
            )
            dataset_exit = main(
                [
                    "rerank",
                    "--model-path",
                    "model",
                    "--dataset",
                    "dl19",
                    "--retrieval-method",
                    "bm25",
                    "--reasoning-effort",
                    "medium",
                    "--max-passage-words",
                    "222",
                ]
            )
        self.assertEqual(direct_exit, 0)
        self.assertEqual(dataset_exit, 0)
        self.assertEqual(direct_mock.call_args.kwargs["reasoning_effort"], "high")
        self.assertEqual(direct_mock.call_args.kwargs["max_passage_words"], 111)
        self.assertEqual(dataset_mock.call_args.kwargs["reasoning_effort"], "medium")
        self.assertEqual(dataset_mock.call_args.kwargs["max_passage_words"], 222)

    def test_rerank_applies_repo_local_config_defaults(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / ".rank-llm.toml").write_text(
                'base_url = "http://localhost:9000"\nmax_passage_words = 444\n',
                encoding="utf-8",
            )
            stdout = io.StringIO()
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                with (
                    patch(
                        "rank_llm.cli.main.run_mcp_rerank",
                        return_value=[{"direct": True}],
                    ) as mocked,
                    contextlib.redirect_stdout(stdout),
                ):
                    exit_code = main(
                        [
                            "--output",
                            "json",
                            "rerank",
                            "--model-path",
                            "model",
                            "--input-json",
                            payload,
                        ]
                    )
            finally:
                os.chdir(old_cwd)
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["base_url"], "http://localhost:9000")
        self.assertEqual(mocked.call_args.kwargs["max_passage_words"], 444)

    def test_rerank_explicit_cli_flags_override_config_defaults(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / ".rank-llm.toml").write_text(
                'base_url = "http://localhost:9000"\nmax_passage_words = 444\n',
                encoding="utf-8",
            )
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                with patch(
                    "rank_llm.cli.main.run_mcp_rerank",
                    return_value=[{"direct": True}],
                ) as mocked:
                    exit_code = main(
                        [
                            "rerank",
                            "--model-path",
                            "model",
                            "--input-json",
                            payload,
                            "--base-url=http://localhost:9001",
                            "--max-passage-words",
                            "555",
                        ]
                    )
            finally:
                os.chdir(old_cwd)
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["base_url"], "http://localhost:9001")
        self.assertEqual(mocked.call_args.kwargs["max_passage_words"], 555)

    def test_rerank_uses_xdg_config_when_repo_local_file_absent(self):
        payload = '{"query":"cats","candidates":["doc one"]}'
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            xdg_home = root / "xdg"
            config_dir = xdg_home / "rank_llm"
            config_dir.mkdir(parents=True)
            (config_dir / "config.toml").write_text(
                'base_url = "http://localhost:9010"\n',
                encoding="utf-8",
            )
            old_cwd = Path.cwd()
            old_xdg = os.environ.get("XDG_CONFIG_HOME")
            try:
                os.chdir(root)
                os.environ["XDG_CONFIG_HOME"] = str(xdg_home)
                with patch(
                    "rank_llm.cli.main.run_mcp_rerank",
                    return_value=[{"direct": True}],
                ) as mocked:
                    exit_code = main(
                        [
                            "rerank",
                            "--model-path",
                            "model",
                            "--input-json",
                            payload,
                        ]
                    )
            finally:
                os.chdir(old_cwd)
                if old_xdg is None:
                    os.environ.pop("XDG_CONFIG_HOME", None)
                else:
                    os.environ["XDG_CONFIG_HOME"] = old_xdg
        self.assertEqual(exit_code, 0)
        self.assertEqual(mocked.call_args.kwargs["base_url"], "http://localhost:9010")


if __name__ == "__main__":
    unittest.main()
