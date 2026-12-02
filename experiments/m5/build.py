"""Build the standalone M5 copy of the competition starter notebook."""
import hashlib
import json
from pathlib import Path

from workflow import BENCH_SHA

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTEBOOK = HERE / "inference-sprint-m5.ipynb"


def source(cell):
    return "".join(cell["source"])


def tuned_router(original):
    """Keep the M4 request transport and add optional least-inflight dispatch."""
    patches = [
        ("import json\n", "import json\nimport os\n"),
        ("        self.client = None", """        self.client = None
        self.active = [0] * len(upstreams)
        self.least_inflight = os.getenv("M5_ROUTE") == "least_inflight" """.rstrip()),
        ("            self.counts[replica] += 1", """            if self.least_inflight:
                replica = min(range(len(self.upstreams)), key=lambda i: (self.active[i], i != replica))
            self.counts[replica] += 1"""),
        ("        try:\n            done, _ = await asyncio.wait", """        if method == "POST" and self.least_inflight:
            self.active[replica] += 1
        try:
            done, _ = await asyncio.wait"""),
        ("            await asyncio.gather(relay, disconnect, return_exceptions=True)", """            if method == "POST" and self.least_inflight:
                self.active[replica] -= 1
            await asyncio.gather(relay, disconnect, return_exceptions=True)"""),
    ]
    for old, new in patches:
        if original.count(old) != 1:
            raise ValueError(f"M4 router changed near {old!r}")
        original = original.replace(old, new, 1)
    return original


def build():
    starter = json.loads((REPO / "llm-inference-sprint-2026-starter.ipynb").read_text())
    bench_magic = next(source(c) for c in starter["cells"] if source(c).startswith("%%writefile bench.py\n"))
    bench = bench_magic.split("\n", 1)[1] + "\n"
    if hashlib.sha256(bench.encode()).hexdigest() != BENCH_SHA:
        raise ValueError("Starter harness has changed")
    existing = json.loads((REPO / "experiments/combined/inference-sprint-combined.ipynb").read_text())
    stack = next(source(c) for c in existing["cells"] if c["id"] == "stack")
    helpers = stack[:stack.index("@contextmanager")] + stack[stack.index("def wait_ready("):]
    files = {
        "bench.py": bench,
        "workflow.py": (HERE / "workflow.py").read_text(),
        "worker.py": (HERE / "worker.py").read_text() + "\n\n" + helpers.rstrip() +
        '\n\n\nif __name__ == "__main__":\n    main(Path(sys.argv[1]))\n',
        "m5_router.py": tuned_router((REPO / "experiments/m4/router.py").read_text()),
    }
    payload = "M5_SOURCES = " + repr(files) + "\n"
    specs = [
        ("intro", "markdown", """# LLM Inference Sprint 2026 · M5 vLLM optimization

Run All on Kaggle with **GPU T4 ×2**, Internet enabled, and the competition data attached. M5 uses the starter benchmark unchanged. The notebook screens AWQ scheduling and topology, requires three fresh qualifying repeats, then measures a separate official workload and generates the 200 test answers. The incumbent result is 668.1 tok/s.

Each attempt saves its plan, results and diagnostics under a timestamped M5 directory. TurboQuant is experimental and excluded from submission selection. Optional sweeps run after the official build. See the exported compatibility report for hardware and rule findings.
"""),
        ("settings", "code", """RUNTIME_MINUTES = 120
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
