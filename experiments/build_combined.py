"""Assemble the standalone Kaggle notebook from the stable M4 cells and adaptive plan."""
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
M4 = EXPERIMENTS / "m4"
DEST = EXPERIMENTS / "combined"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"M4 source changed near {before!r}")
    return source.replace(before, after, 1)


def build():
    notebook = json.loads((M4 / "inference-sprint-m4.ipynb").read_text())
    old = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    cells = []

    def add(name, source, kind="code"):
        cell = {"id": name, "cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("intro", """# Combined optimization and final validation on T4 ×2

This notebook screens configurations on fresh server stacks at concurrency 32, then validates finalists, sweeps concurrency and builds an official submission when a candidate qualifies. Run All includes the final CSV build. The stable M4 notebook and the historical M2 and M3 evidence are retained in the source repository.

The ledger records each prediction and its control before starting a trial. The three-hour budget includes setup and keeps time available for final validation and the official CSV. The sweep yields time to the official build if the deadline is close. A candidate with fewer than three repeat passes can be used when time runs out and no validation attempt failed. The decision records the actual repeat count. A fresh official measurement must pass before writing the competition CSV.
""", "markdown")
    add("budget", """import time

RUNTIME_MINUTES = 180
ATTEMPT_SECONDS = 600
ENABLE_SPECULATION = True
DEADLINE = time.monotonic() + RUNTIME_MINUTES * 60
FINAL_RESERVE = min(5 * ATTEMPT_SECONDS, max(ATTEMPT_SECONDS, RUNTIME_MINUTES * 30))
""")
    add("setup", replace_once(old["setup"], "check=True)", "check=True, timeout=max(1, DEADLINE - time.monotonic()))"))
    for name in ("bench", "router"):
        add(name, old[name])
    inputs = old["inputs"]
    start, end = inputs.index("REPLICA_COMMANDS = "), inputs.index("M3_CONTROL = ")
    inputs = inputs[:start] + inputs[end:]
    inputs = inputs.replace("import math\n", "import math\nimport re\nfrom dataclasses import asdict, dataclass, replace\n")
    inputs = inputs.replace('Path("m4")', 'Path("combined")')
    inputs = replace_once(inputs, 'text=True)\n(ROOT / "serve-help.txt")',
                          'text=True, timeout=min(60, max(1, DEADLINE - time.monotonic())))\n(ROOT / "serve-help.txt")')
    inputs = replace_once(inputs, '''    "hypothesis": "Two 2048-token replicas reduce first-wave TTFT and improve throughput",
    "replica_commands": REPLICA_COMMANDS, "gpu_mapping": {"0": 8001, "1": 8002},
    "router": "round_robin", "warmup": {"positions": [0, 1], "concurrency": 1},
    "trials": 3, "requests": 300, "concurrency": 32, "dev_questions": 50,''',
        '''    "runtime_minutes": RUNTIME_MINUTES, "attempt_seconds": ATTEMPT_SECONDS,
    "reserved_seconds_for_final_stages": FINAL_RESERVE, "speculation_enabled": ENABLE_SPECULATION,
    "warmup": {"positions": [0, 1], "concurrency": 1},
    "validation_repeats": 3, "requests": 300, "concurrency": 32, "dev_questions": 50,''')
    add("inputs", inputs)
    stack = old["stack"]
    start, end = stack.index("def serving("), stack.index("    for port")
    stack = stack[:start] + "def serving(folder, commands, deadline):\n" + stack[end:]
    stack = replace_once(stack, 'prefix="m4-"', 'prefix="combined-"')
    stack = replace_once(stack, "    processes = []\n", "    processes = []\n    watchdog = None\n")
    stack = replace_once(stack, '''            for index, cmd in enumerate([*commands, router]):
                tag = f"gpu{index}" if index < 2 else "router"''',
        '''            for tag, cmd, devices, endpoint in commands:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Attempt expired before process launch")''')
    stack = replace_once(stack, 'str(index) if index < 2 else ""', "devices")
    stack = replace_once(stack, '''                endpoint = REPLICA_URLS[index] if index < 2 else URL
                wait_ready(endpoint, processes, tag)
            yield
        finally:''',
        '''                wait_ready(endpoint, processes, tag, deadline)
            watchdog = threading.Timer(max(0, deadline - time.monotonic()), expire_stack, args=(processes,))
            watchdog.daemon = True
            watchdog.start()
            yield
        finally:
            if watchdog is not None:
                watchdog.cancel()
                watchdog.join()''')
    stack = replace_once(stack, '''def wait_ready(url, processes, name):
    deadline = time.monotonic() + 900''',
        '''def expire_stack(processes):
    # Close sockets to release official-harness clients waiting for a response.
    for proc in reversed(processes):
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)

def wait_ready(url, processes, name, deadline):''')
    add("stack", stack)
    add("memory", old["memory"])
    workload = old["workload"]
    workload = replace_once(workload, "timed_samples(items):", "timed_samples(items, concurrency):")
    workload = replace_once(workload, "    concurrency = 32\n", "")
    workload = replace_once(workload, "measure(folder):", "measure(folder, concurrency):")
    workload = replace_once(workload, "timed_samples(WORKLOAD)", "timed_samples(WORKLOAD, concurrency)")
    workload = replace_once(workload, '''[("initial_32", frame.iloc[:32]), ("subsequent_268", frame.iloc[32:])]}''',
        '''[(f"initial_{concurrency}", frame.iloc[:concurrency]),
               (f"subsequent_{len(frame) - concurrency}", frame.iloc[concurrency:])]}''')
    add("workload", workload)
    add("telemetry", old["telemetry"])
    add("adaptive", (EXPERIMENTS / "combined_workflow.py").read_text())
    add("run", """adaptive_run()
""")
    notebook["cells"] = cells
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    (DEST / "inference-sprint-combined.ipynb").write_text(build())
