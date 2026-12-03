"""Environment setup for Colab.

Sent to a Colab runtime with:

    colab exec -s rankllm -f scripts/colab_setup.py --timeout 3600

Installs JDK 21 (needed by Pyserini/Anserini for first-stage retrieval and
trec_eval), clones rank_llm, and installs it with uv with the pyserini and vllm extras.
"""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def sh(cmd):
    """Run a shell command, streaming its output back to the caller.

    The Colab kernel only forwards Python-level stdout, not the OS-level
    output of child processes, so we merge stderr into stdout and re-print
    line by line -- otherwise errors from apt/git/uv would be invisible.
    """
    print(f"\n>>> {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise SystemExit(f"command failed: {cmd}")


sh("apt-get update -qq && apt-get install -y -qq openjdk-21-jdk-headless")

# Reuse an existing checkout so reruns preserve local edits and results.
checkout = Path("/content/rank_llm")
if not checkout.exists():
    sh("git clone https://github.com/castorini/rank_llm.git /content/rank_llm")
elif not (checkout / ".git").is_dir():
    raise SystemExit(f"{checkout} exists but is not a Git checkout; leaving it untouched")

# Install uv with the official installer, as the README does, unless the
# Colab image already ships it.
if shutil.which("uv") is None:
    install_dir = Path.home() / ".local" / "bin"
    scratch = checkout / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp_dir:
        installer = shlex.quote(str(Path(temp_dir) / "uv-install.sh"))
        sh(f"curl -LsSf https://astral.sh/uv/install.sh -o {installer}")
        sh(f"env UV_UNMANAGED_INSTALL={shlex.quote(str(install_dir))} sh {installer}")
    os.environ["PATH"] = str(install_dir) + os.pathsep + os.environ["PATH"]

# Install into the Python environment running this script.
python = shlex.quote(sys.executable)
sh(f"uv pip install -q --python {python} -e '/content/rank_llm[pyserini,vllm]'")

# Check the installed environment before reporting success. Use the full CLI
# path because a separate console may have a different PATH from this kernel.
sh("java -version")
sh(f'{python} -c "from pyserini.search.lucene import LuceneSearcher"')
cli = Path(sysconfig.get_path("scripts")) / "rank-llm"
sh(f"{shlex.quote(str(cli))} --help")
print(f"\nCLI installed at {cli}; add {cli.parent} to your console PATH if needed.")

print("\nsetup ok")
