import importlib
import subprocess
import tomllib
import unittest
from fnmatch import fnmatchcase
from pathlib import Path
from shutil import which

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLIPackaging(unittest.TestCase):
    def test_cli_module_imports(self):
        module = importlib.import_module("rank_llm.cli.main")
        self.assertTrue(callable(module.main))

    def test_server_mcp_module_imports(self):
        module = importlib.import_module("rank_llm.server.mcp")
        self.assertIsNotNone(module)

    def test_every_package_is_in_the_wheel_include_list(self):
        # pyproject.toml lists the packages a wheel ships; tests that import from
        # src/ or an editable install cannot see one that is missing from it.
        config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        include = config["tool"]["setuptools"]["packages"]["find"]["include"]
        src = REPO_ROOT / "src"
        packages = [
            ".".join(init.parent.relative_to(src).parts)
            for init in sorted(src.glob("rank_llm/**/__init__.py"))
        ]
        self.assertIn("rank_llm", packages)
        missing = [p for p in packages if not any(fnmatchcase(p, pattern) for pattern in include)]
        self.assertEqual(missing, [], msg="add these to [tool.setuptools.packages.find] include")

    def test_console_entrypoint_help_resolves(self):
        cli = which("rank-llm")
        self.assertIsNotNone(cli, msg="rank-llm is not installed in PATH")

        help_result = subprocess.run(
            [cli, "--help"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_result.returncode, 0, msg=help_result.stderr)
        self.assertIn("Packaged CLI entrypoint for RankLLM", help_result.stdout)


if __name__ == "__main__":
    unittest.main()
