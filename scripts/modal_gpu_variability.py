"""Run the docs/gpu-variability.md RankZephyr experiment on a Modal A100.

Results from this script are reported in docs/gpu-variability.md, in the NVIDIA A100 section.

For one dataset and batch size, this runs the RankZephyr command from docs/onboarding-rz.md n
times in one container, adding --batch-size, and saves every trial's log and run file to the
volume:

    /cache/variability/{tag}/{dataset}-bs{batch_size}/env.txt
    /cache/variability/{tag}/{dataset}-bs{batch_size}/run-001.log, run-001.txt, ...

Launch one configuration per app, from the repo root:

    modal run --detach scripts/modal_gpu_variability.py --dataset dl19 --batch-size 32 --tag a100

Add --wipe-compile-cache to delete vLLM's torch.compile cache before every trial, so every trial
compiles fresh instead of only the first one in the container.

Fetch the results with:

    modal volume get rank-llm-onboarding-cache /variability/a100 .
"""

import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import modal

# The pinned image scripts/modal_setup.py used through 2026-12-04 (vllm 0.11.0, torch 2.8.0,
# transformers 4.55.4), kept here on purpose so these trials rerun on the same versions.
# scripts/modal_setup.py now installs from uv.lock instead (#516). Same volume as that script.
root = Path(__file__).resolve().parents[1]
CU128 = "https://download.pytorch.org/whl/cu128"

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("openjdk-21-jdk-headless")
    .add_local_file(str(root / "pyproject.toml"), "/opt/rank_llm/pyproject.toml", copy=True)
    .add_local_file(str(root / "requirements.txt"), "/opt/rank_llm/requirements.txt", copy=True)
    .add_local_file(str(root / "README.md"), "/opt/rank_llm/README.md", copy=True)
    .add_local_file(str(root / "LICENSE"), "/opt/rank_llm/LICENSE", copy=True)
    .add_local_dir(str(root / "src"), "/opt/rank_llm/src", copy=True)
    .run_commands("pip install -e '/opt/rank_llm[vllm,pyserini]' onnxruntime")
    .run_commands(
        f"pip install --force-reinstall 'vllm==0.11.0' 'torch==2.8.0' --extra-index-url {CU128}"
    )
    .run_commands("pip install 'transformers==4.55.4'")
    # 2026-12-04: kernels 0.19.1 needs hub>=1.32, and transformers 4.55.4 imports it if installed.
    .run_commands("pip uninstall -y kernels")
    .workdir("/opt/rank_llm")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "PYSERINI_CACHE": "/cache/pyserini",
            "JAVA_HOME": "/usr/lib/jvm/java-21-openjdk-amd64",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    .apt_install("build-essential")
)
cache = modal.Volume.from_name("rank-llm-onboarding-cache", create_if_missing=True)
app = modal.App("rank-llm-gpu-variability", image=image)

RERANK_RESULTS = Path("/opt/rank_llm/rerank_results")
# vLLM 0.11.0 keeps its torch.compile cache under ~/.cache/vllm/torch_compile_cache and points
# TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR inside it (compilation/compiler_interface.py).
# The last two entries are the torch and Triton defaults, wiped in case anything compiles there.
COMPILE_CACHES = (Path("/root/.cache/vllm"), Path("/tmp/torchinductor_root"), Path("/root/.triton"))


def _gpu() -> str:
    query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True).stdout.strip()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _wipe_compile_caches() -> str:
    """Delete the compile caches; return what existed before, for the trial log."""
    found = []
    for path in COMPILE_CACHES:
        if path.exists():
            files = [f for f in path.rglob("*") if f.is_file()]
            size = sum(f.stat().st_size for f in files)
            found.append(f"{path} existed ({len(files)} files, {size / 1e6:.1f} MB), wiped")
            shutil.rmtree(path)
        else:
            found.append(f"{path} absent")
    return "; ".join(found)


@app.function(gpu="A100-40GB", memory=32768, timeout=14400, volumes={"/cache": cache})
def trials(
    dataset: str, batch_size: int, tag: str, n: int = 10, wipe_compile_cache: bool = False
) -> list[str]:
    """Run n trials of one configuration; commit the volume after each one."""
    import torch

    out_dir = Path("/cache/variability") / tag / f"{dataset}-bs{batch_size}"
    if any(out_dir.glob("run-*")):
        raise RuntimeError(f"{out_dir} already holds trials; pick a new --tag")
    out_dir.mkdir(parents=True, exist_ok=True)

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout
    (out_dir / "env.txt").write_text(
        f"gpu: {_gpu()}\ntorch cuda build: {torch.version.cuda}\n"
        f"wipe compile cache before every trial: {wipe_compile_cache}\n\n{freeze}"
    )
    cache.commit()

    # The RankZephyr command from docs/onboarding-rz.md, plus --batch-size.
    command = [
        "rank-llm",
        "rerank",
        "--model-path",
        "castorini/rank_zephyr_7b_v1_full",
        "--dataset",
        dataset,
        "--retrieval-method",
        "SPLADE++_EnsembleDistil_ONNX",
        "--top-k-candidates",
        "100",
        "--context-size",
        "4096",
        "--batch-size",
        str(batch_size),
    ]

    summary: list[str] = []
    for i in range(1, n + 1):
        shutil.rmtree(RERANK_RESULTS, ignore_errors=True)
        gpu, ndcg, windows = _gpu(), "", ""
        compile_mode, compile_time = "unknown", "?"
        wiped = _wipe_compile_caches() if wipe_compile_cache else "not wiped"
        with (out_dir / f"run-{i:03d}.log").open("w") as log:
            log.write(f"gpu: {gpu}\nstart: {_now()}\ncommand: {' '.join(command)}\n")
            log.write(f"compile cache before trial: {wiped}\n\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd="/opt/rank_llm",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if line.startswith("ndcg_cut_10"):
                    ndcg = line.strip()
                elif "Sliding windows: 100%" in line:
                    windows = line.strip()
                elif "Compiling a graph" in line:
                    compile_mode = "fresh"
                elif "Directly load the compiled graph" in line:
                    compile_mode = "loaded from cache"
                elif "torch.compile takes" in line:
                    compile_time = (
                        line.split("torch.compile takes")[1].split(" in total")[0].strip()
                    )
            code = process.wait()
            log.write(f"\nend: {_now()}\nexit: {code}\n")
            log.write(f"compile: {compile_mode}, torch.compile {compile_time}\n")

        run_files = sorted(
            RERANK_RESULTS.glob(f"SPLADE_P_P_ENSEMBLE_DISTIL/rank_zephyr*{dataset}*.txt"),
            key=lambda p: p.stat().st_mtime,
        )
        if code == 0 and run_files:
            shutil.copyfile(run_files[-1], out_dir / f"run-{i:03d}.txt")
        shutil.rmtree(RERANK_RESULTS, ignore_errors=True)
        cache.commit()

        line = (
            f"[{dataset} bs{batch_size} run-{i:03d}] {gpu} | {ndcg or 'no ndcg'} | {windows}"
            f" | compile {compile_mode}, {compile_time}"
        )
        print(line, flush=True)
        summary.append(line)
        if code != 0 or not run_files:
            raise RuntimeError(f"run-{i:03d} failed (exit {code}); its log is in {out_dir}")
    return summary


@app.local_entrypoint()
def main(dataset: str, batch_size: int, tag: str, n: int = 10, wipe_compile_cache: bool = False):
    for line in trials.remote(dataset, batch_size, tag, n, wipe_compile_cache):
        print(line)
