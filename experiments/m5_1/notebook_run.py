"""Notebook entry point. The builder embeds all sources and the compatibility report."""
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# EMBED_COMPATIBILITY

wall_start = datetime.now(timezone.utc)
monotonic_start = time.monotonic()
working = Path.cwd().resolve()
root = working / "m5_1" / wall_start.strftime("%Y%m%dT%H%M%S%fZ")
root.mkdir(parents=True)
(root / "turboquant.md").write_text(COMPATIBILITY)


def pack(root):
    archive = working / f"m5_1-evidence-{root.name}.zip"
    pending = archive.with_suffix(".pending")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix not in (".tmp", ".pending"):
                bundle.write(path, path.relative_to(root))
    pending.replace(archive)


def run_notebook(runtime):
    from workflow import (COMPETITION_END, VLLM_VERSION, Run, digest, json_write,
                          preflight_router, runtime_deadline, verify_harness)

    deadline = runtime_deadline(wall_start, monotonic_start, RUNTIME_MINUTES)

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("M5.1 run is beyond its configured deadline")
        return seconds

    if sys.version_info < (3, 12):
        raise RuntimeError("M5.1 request evidence needs CPython 3.12+")
    verify_harness(runtime / "bench.py")
    try:
        installed = importlib.metadata.version("vllm") == VLLM_VERSION
    except importlib.metadata.PackageNotFoundError:
        installed = False
    with (root / "setup.log").open("w") as log:
        if installed:
            log.write(f"vllm=={VLLM_VERSION} already installed; skipping pip install.\n")
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"vllm=={VLLM_VERSION}"],
                           check=True, timeout=remaining(), stdout=log, stderr=subprocess.STDOUT)
    if importlib.metadata.version("vllm") != VLLM_VERSION:
        raise ValueError("Unexpected vLLM version after setup")

    preflight = preflight_router(runtime)
    print(f"Router preflight passed: {preflight}", flush=True)

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,driver_version", "--format=csv"],
        text=True, timeout=min(15, remaining()))
    (root / "hardware.csv").write_text(gpu_info)
    devices = gpu_info.strip().splitlines()[1:]
    if len(devices) != 2 or any("Tesla T4" not in row or row.split(",")[2].strip() != "7.5" for row in devices):
        raise ValueError(f"M5.1 requires two SM75 Tesla T4 GPUs. Found {devices}")
    topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True,
                              timeout=min(15, remaining()))
    (root / "gpu-topology.txt").write_text(topology.stdout + topology.stderr)
    help_text = subprocess.check_output(["vllm", "serve", "--help=all"], text=True,
                                        stderr=subprocess.STDOUT, timeout=min(90, remaining()))
    (root / "serve-help.txt").write_text(help_text)
    import bench

    verify_harness(Path(bench.__file__))
    data = bench.find_data_dir()
    versions = {name: importlib.metadata.version(name) for name in
                ("vllm", "torch", "transformers", "httpx", "uvicorn", "triton")}
    backend_source = Path(importlib.metadata.distribution("vllm").locate_file(
        "vllm/v1/attention/backends/turboquant_attn.py"))
    tq_source_present = backend_source.is_file() and "TurboQuantAttentionBackend" in backend_source.read_text()
    json_write(root / "protocol.json", {
        "hosted_versions": versions,
        "runtime_minutes": RUNTIME_MINUTES,
        "competition_end_utc": COMPETITION_END.isoformat(),
        "actual_budget_s": deadline - monotonic_start,
        "attempt_seconds": ATTEMPT_SECONDS,
        "official_seconds": OFFICIAL_SECONDS,
        "adaptive_limit": ADAPTIVE_LIMIT,
        "kernel_profile": ENABLE_KERNEL_PROFILE,
        "sweeps": ENABLE_SWEEPS,
        "router_preflight": preflight,
        "source_sha256": {name: digest(runtime / name) for name in M5_1_SOURCES},
        "data_sha256": {name: digest(data / name) for name in ("workload.jsonl", "dev.csv", "test.csv", "sample_submission.csv")},
        "warmup": {"positions": [0, 1], "concurrency": 1},
        "workload": {"requests": 300, "concurrency": 32},
        "validation_repeats": 3,
        "tq_installed_backend_source": tq_source_present,
        "tq_installed_presets": [preset for preset in ("turboquant_4bit_nc", "turboquant_k8v4") if preset in help_text],
    })
    result = Run(root, runtime, deadline, ATTEMPT_SECONDS, OFFICIAL_SECONDS, help_text, ADAPTIVE_LIMIT)
    decision = result.execute(working / "submission.csv", sweeps=ENABLE_SWEEPS, profile=ENABLE_KERNEL_PROFILE)
    print(decision, flush=True)


with tempfile.TemporaryDirectory(prefix="m5-1-runtime-") as location:
    runtime = Path(location)
    for name, contents in M5_1_SOURCES.items():
        (runtime / name).write_bytes(contents.encode())
    sys.path.insert(0, location)
    try:
        run_notebook(runtime)
    except Exception as error:
        (root / "notebook-error.txt").write_text(traceback.format_exc())
        if not (root / "decision.json").exists():
            (root / "decision.json").write_text(json.dumps({"status": "workflow failed",
                                                            "reason": str(error), "selection": None}, indent=2) + "\n")
        print((root / "notebook-error.txt").read_text(), flush=True)
    finally:
        pack(root)
        sys.path.remove(location)
