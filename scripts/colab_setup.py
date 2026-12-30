"""Environment setup for Colab.

Sent to a Colab runtime with:

    colab exec -s rankllm -f scripts/colab_setup.py --timeout 3600

Installs JDK 21 (needed by Pyserini/Anserini for first-stage retrieval and
trec_eval), clones rank_llm, and installs it with uv with the pyserini and vllm extras.
"""

import os
import re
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
    output = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        output.append(line)
    if proc.wait() != 0:
        raise SystemExit(f"command failed: {cmd}")
    return "".join(output)


sh("apt-get update -qq && apt-get install -y -qq openjdk-21-jdk-headless")

# Discover the installed JDK without assuming an architecture-specific path.
package_files = sh("dpkg-query -L openjdk-21-jdk-headless")
compilers = [Path(line) for line in package_files.splitlines() if line.endswith("/bin/javac")]
if len(compilers) != 1:
    raise SystemExit("Expected exactly one javac in openjdk-21-jdk-headless")
java_home = compilers[0].resolve(strict=True).parent.parent
os.environ["JAVA_HOME"] = str(java_home)
os.environ["PATH"] = str(java_home / "bin") + os.pathsep + os.environ["PATH"]
java_version = sh(f"{shlex.quote(str(java_home / 'bin' / 'java'))} -version")
if not re.search(r'\bversion "21(?:\.|\")', java_version):
    raise SystemExit(f"Expected Java 21 at {java_home}")

# Pyserini 2.4.0 parses trec_eval's stdout as metric rows. Keep HotSpot's
# Colab cgroup warnings on stderr so they do not reach that parser.
cgroup_logging = "-Xlog:os+container=off:stdout -Xlog:os+container=warning:stderr"
java_options = os.environ.get("JDK_JAVA_OPTIONS", "")
if cgroup_logging not in java_options:
    os.environ["JDK_JAVA_OPTIONS"] = f"{java_options} {cgroup_logging}".strip()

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
# SentencePiece 0.2.3's generated code requires Protobuf >=7.36.1, but its metadata omits that minimum.
# Transformers and vLLM also allow older versions, so uv can retain an incompatible Protobuf in Colab.
# Require the minimum explicitly so uv upgrades older installations.
python = shlex.quote(sys.executable)
sh(f"uv pip install -q --python {python} -e '/content/rank_llm[pyserini,vllm]' 'protobuf>=7.36.1'")

# Check the installed environment before reporting success. Use the full CLI
# path because a separate console may have a different PATH from this kernel.
sh(f'{python} -c "from pyserini.search.lucene import LuceneSearcher"')
cli = Path(sysconfig.get_path("scripts")) / "rank-llm"
sh(f"{shlex.quote(str(cli))} --help")
print(f"\nCLI installed at {cli}; add {cli.parent} to your console PATH if needed.")
print(f"For a separate console: export JAVA_HOME={shlex.quote(str(java_home))}")
print(f'export JDK_JAVA_OPTIONS="${{JDK_JAVA_OPTIONS:+$JDK_JAVA_OPTIONS }}{cgroup_logging}"')

print("\nsetup ok")
