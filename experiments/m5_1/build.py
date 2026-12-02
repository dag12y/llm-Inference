"""Build the standalone M5.1 copy of the competition starter notebook."""
import hashlib
import json
from pathlib import Path

from workflow import BENCH_SHA

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTEBOOK = HERE / "inference-sprint-m5_1.ipynb"


def source(cell):
    return "".join(cell["source"])


def build():
    starter = json.loads((REPO / "llm-inference-sprint-2026-starter.ipynb").read_text())
    bench_magic = next(source(c) for c in starter["cells"] if source(c).startswith("%%writefile bench.py\n"))
    bench = bench_magic.split("\n", 1)[1] + "\n"
    if hashlib.sha256(bench.encode()).hexdigest() != BENCH_SHA:
        raise ValueError("Starter harness has changed")
    files = {
        "bench.py": bench,
        "workflow.py": (HERE / "workflow.py").read_text(),
        "worker.py": (HERE / "worker.py").read_text(),
        "m5_1_router.py": (HERE / "m5_1_router.py").read_text(),
    }
    payload = "M5_1_SOURCES = " + repr(files) + "\n"
    specs = [
        ("intro", "markdown", """# LLM Inference Sprint 2026 · M5.1 Final vLLM Optimization & AWQ Replica Repair

Run All on Kaggle with **GPU T4 ×2**, Internet enabled, and the competition data attached. M5.1 uses the starter benchmark unchanged, runs an immediate router subprocess preflight before GPU initialization, repairs `m5_1_router` module discovery, and keeps `R0` eligible for validation alongside independent AWQ replicas (`R1`–`R3`), TP2 CUDA graph buckets (`R4`), and TP2 prefill cap (`R5`). The incumbent official M5 result is 679.5 tok/s.
"""),
        ("settings", "code", """RUNTIME_MINUTES = 90
ATTEMPT_SECONDS = 480
OFFICIAL_SECONDS = 660
ADAPTIVE_LIMIT = 2
ENABLE_SWEEPS = False
ENABLE_KERNEL_PROFILE = False
"""),
        ("embedded", "code", payload),
        ("run", "code", (HERE / "notebook_run.py").read_text().replace(
            "# EMBED_COMPATIBILITY", "COMPATIBILITY = " + repr((HERE / "turboquant.md").read_text()), 1)),
        ("memo", "markdown", (HERE / "scaling-memo.md").read_text()),
    ]
    starter["cells"] = []
    starter["nbformat_minor"] = max(5, starter["nbformat_minor"])
    for name, kind, text in specs:
        cell = {"id": name, "cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        starter["cells"].append(cell)
    return json.dumps(starter, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build())
