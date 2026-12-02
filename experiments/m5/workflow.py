"""M5 experiment plan and decision logic. Imported by the notebook and each trial worker."""

import csv
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
AWQ = MODEL + "-AWQ"
REVISION = "a298116d06e0f244ab0e6cbd41cd533a642c9e71"
VLLM_VERSION = "0.34.0"
BENCH_SHA = "5facd15a8e6f616bb50fc820c75600488b84c990ab868b1581df806b185f0aca"
URL = "http://127.0.0.1:8000"
REPLICA_URLS = ("http://127.0.0.1:8001", "http://127.0.0.1:8002")
INCUMBENT = 668.1
LEADER = 739.8
VALIDATIONS = 3
COMPETITION_END = datetime(2026, 12, 3, 20, 59, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Config:
    architecture: str = "tp2"
    tokens: int = 2048
    seqs: int | None = None
    prefill_cap: int | None = None
    graph_sizes: tuple[int, ...] = ()
    prefill_interval: int | None = None
    route: str = "round_robin"
    kv_dtype: str = "auto"


@dataclass(frozen=True)
class Trial:
    id: str
    config: Config
    hypothesis: str
    control: str | None = None


BASE = Config()
REPLICAS = replace(BASE, architecture="replicas")
LADDER = (
    Trial("E0", BASE, "Reproduce the incumbent AWQ TP2 performance on a fresh stack."),
    Trial("E1", REPLICAS, "Remove per-layer TP collectives and split the opening burst. Duplicated weights and smaller decode batches may offset the gain.", "E0"),
    Trial("E2", replace(BASE, tokens=1024), "Smaller prefill steps may shorten opening TTFT at the cost of additional scheduling steps.", "E0"),
    Trial("E3", replace(BASE, tokens=512), "Finer prefill chunks may further limit decode stalls, with more launches per prompt.", "E0"),
    Trial("E4", replace(REPLICAS, tokens=1024), "Reduce prefill interference on each replica while retaining separate decode queues.", "E1"),
    Trial("E5", replace(REPLICAS, tokens=512), "Test whether the smaller per-replica opening batch benefits from finer chunks.", "E1"),
)


def json_write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_harness(path):
    if digest(path) != BENCH_SHA:
        raise ValueError("Starter benchmark SHA-256 mismatch")


def stack_commands(config):
    base = ["vllm", "serve", AWQ, "--host", "127.0.0.1", "--dtype", "half",
            "--revision", REVISION, "--max-num-batched-tokens", str(config.tokens),
            "--enable-chunked-prefill", "--enable-prefix-caching",
            "--quantization", "awq", "--served-model-name", MODEL]
    if config.seqs:
        base += ["--max-num-seqs", str(config.seqs)]
    if config.prefill_cap:
        base += ["--long-prefill-token-threshold", str(config.prefill_cap)]
    if config.graph_sizes:
        base += ["--cudagraph-capture-sizes", *map(str, config.graph_sizes)]
    if config.prefill_interval:
        base += ["--prefill-schedule-interval", str(config.prefill_interval)]
    if config.architecture == "tp2":
        return [("tp2", base + ["--port", "8000", "--tensor-parallel-size", "2"], "0,1", URL)]
    router = [sys.executable, "-m", "uvicorn", "m5_router:app", "--host", "127.0.0.1",
              "--port", "8000", "--no-access-log", "--timeout-graceful-shutdown", "5"]
    return [("gpu0", base + ["--port", "8001"], "0", REPLICA_URLS[0]),
            ("gpu1", base + ["--port", "8002"], "1", REPLICA_URLS[1]),
            ("router", router, "", URL)]


def unsupported(config, commands, help_text):
    flags = {word for line in help_text.splitlines() if line.lstrip().startswith("--")
             for word in line.replace(",", " ").split() if word.startswith("--")}
    missing = sorted({arg for _, cmd, _, _ in commands if cmd[0] == "vllm"
                      for arg in cmd if arg.startswith("--")} - flags)
    if config.tokens < (config.seqs or 256):
        return "Token budget is smaller than the sequence limit"
    if missing:
        return "Installed CLI missing " + ", ".join(missing)
    if config.kv_dtype != "auto":
        return "M5 uses the incumbent uncompressed KV cache"
    return None


def usable(row):
    return (row.get("status") == "complete" and row.get("successes") == row.get("requests") == 300
            and row.get("errors") == 0 and row.get("concurrency") == 32)


def beats_incumbent(row):
    return (usable(row) and row["output_tok_s"] > INCUMBENT and row["ttft_p99_s"] <= 1.5
            and row.get("ttft_p99_raw_s", row["ttft_p99_s"]) <= 1.5)


def qualifies(row):
    return beats_incumbent(row) and row.get("dev_correct", 0) >= 22


def candidate_order(rows):
    pending = sorted((r for r in rows if qualifies(r) and r["config"]["kv_dtype"] == "auto"),
                     key=lambda r: -r["output_tok_s"])
    while pending:
        cutoff = pending[0]["output_tok_s"] * .99
        close = [row for row in pending if row["output_tok_s"] >= cutoff]
        chosen = min(close, key=lambda r: (-r["dev_correct"], r["ttft_p99_s"], -r["output_tok_s"]))
        pending.remove(chosen)
        yield chosen


def adaptive_trials(rows):
    valid = [row for row in rows if usable(row) and row.get("dev_correct", 0) >= 22]
    if not valid:
        return []
    best = max(valid, key=lambda row: (row["ttft_p99_s"] <= 1.5, row["output_tok_s"]))
    cfg = Config(**best["config"])
    name = best["id"]
    slots = 16 if cfg.architecture == "replicas" else 32
    options = []
    if best["ttft_p99_s"] >= 1.30 and (best.get("opening_ttft_p99_s") or 0) >= 1.30:
        options.append(Trial("A-cap", replace(cfg, prefill_cap=256),
                             "Limit one long prefill to 256 tokens per shared step to shorten opening TTFT.", name))
    if cfg.architecture == "replicas" and best.get("replica_token_imbalance", 0) >= .10:
        options.append(Trial("A-route", replace(cfg, route="least_inflight"),
                             "Send new requests to the replica with fewer active streams to reduce measured work imbalance.", name))
    options.append(Trial("A-seqs", replace(cfg, seqs=slots),
                         "Match scheduler capacity to the expected live decode batch and reduce graph/scheduler footprint.", name))
    if best.get("median_iteration_tokens", 0) >= slots * .70:
        sizes = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)
        options.append(Trial("A-graphs", replace(cfg, graph_sizes=sizes),
                             "Denser graph buckets near observed occupancy may reduce padded decode work.", name))
    peer = [row for row in valid if row["config"]["architecture"] == cfg.architecture
            and row["config"]["tokens"] < cfg.tokens]
    if cfg.tokens == 2048 and best["ttft_p99_s"] <= 1.30 and peer and all(
            best["output_tok_s"] > row["output_tok_s"] * 1.03 for row in peer):
        options.append(Trial("A-budget", replace(cfg, tokens=4096),
                             "Growing budgets increased throughput with TTFT headroom, so test fewer, larger prefill steps.", name))
    if (best["ttft_p99_s"] <= 1.30 and best.get("tpot_p50_ms", 0) > 0
            and best.get("tpot_p99_ms", 0) > 2 * best["tpot_p50_ms"]):
        options.append(Trial("A-interval", replace(cfg, prefill_interval=2),
                             "Admit prefill every second step to protect decode when TPOT has a wide tail.", name))
    return options


def validation_stats(rows):
    keys = ("output_tok_s", "ttft_p50_s", "ttft_p99_s", "ttft_max_s", "tpot_p50_ms", "tpot_p99_ms")
    return {key: {"mean": statistics.mean(values), "stdev": statistics.stdev(values),
                  "min": min(values), "max": max(values)}
            for key in keys if len(values := [r[key] for r in rows if r.get(key) is not None]) >= 2}


def cleanup_group(proc, grace=2):
    # A dedicated session owns the worker, API servers and spawned vLLM workers.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            stop = time.monotonic() + grace
            while time.monotonic() < stop:
                proc.poll()
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(.05)
    proc.wait()


def runtime_deadline(wall_start, monotonic_start, runtime_minutes):
    remaining = (COMPETITION_END - wall_start).total_seconds()
    cap = runtime_minutes * 60
    # The hosts rerun top submissions after the competition cutoff.
    return monotonic_start + (min(cap, remaining) if remaining > 0 else cap)


def enough_time(deadline, allowance, reserve=0):
    return deadline - time.monotonic() >= allowance + reserve


class Run:
    def __init__(self, root, runtime_dir, deadline, attempt_seconds, official_seconds,
                 help_text, adaptive_limit=2):
        self.root = root
        self.runtime_dir = runtime_dir
        self.deadline = deadline
        self.attempt_seconds = attempt_seconds
        self.official_seconds = official_seconds
        self.help_text = help_text
        self.adaptive_limit = adaptive_limit
        self.rows = []

    def attempt(self, trial, phase, reserve=0, concurrency=32):
        allowance = self.official_seconds if phase == "official" else self.attempt_seconds
        folder = self.root / trial.id
        folder.mkdir()
        commands = stack_commands(trial.config)
        if phase == "profile":
            commands = [(tag, cmd + (["--profiler-config", json.dumps({
                "profiler": "torch", "torch_profiler_dir": str(folder / tag / "trace"),
                "ignore_frontend": True, "delay_iterations": 128, "max_iterations": 100,
            })] if cmd[0] == "vllm" else []), gpus, endpoint)
                        for tag, cmd, gpus, endpoint in commands]
        row = {"id": trial.id, "phase": phase, "control": trial.control, "hypothesis": trial.hypothesis,
               "config": asdict(trial.config), "concurrency": concurrency}
        json_write(folder / "plan.json", {**row, "commands": commands, "allowance_s": allowance})
        missing = unsupported(trial.config, commands, self.help_text)
        start = time.monotonic()
        if missing:
            row.update(status="unsupported", reason=missing)
        elif not enough_time(self.deadline, allowance, reserve):
            row.update(status="skipped", reason="Time reserved for downstream runs")
        else:
            print(f"{trial.id} [{phase}] {trial.hypothesis}", flush=True)
            with tempfile.TemporaryDirectory(dir=self.runtime_dir) as scratch, (folder / "worker.log").open("w") as log:
                try:
                    proc = subprocess.Popen([sys.executable, str(self.runtime_dir / "worker.py"), str(folder)],
                                            env={**os.environ, "PYTHONUNBUFFERED": "1", "M5_TRIAL_DIR": scratch},
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as exc:
                    row.update(status="failed", reason=f"Could not start trial worker: {exc}")
                else:
                    try:
                        code = proc.wait(timeout=min(allowance, self.deadline - reserve - time.monotonic()))
                        row.update(status="complete" if code == 0 else "failed", exit_code=code)
                    except subprocess.TimeoutExpired:
                        row.update(status="timeout", reason="Trial exceeded its time allowance")
                    finally:
                        cleanup_group(proc)
            if (folder / "measurement.json").exists():
                row.update(json.loads((folder / "measurement.json").read_text()))
            if row["status"] == "complete" and "output_tok_s" not in row:
                row.update(status="failed", reason="Worker exited without a measurement")
        row["elapsed_s"] = round(time.monotonic() - start, 2)
        control = next((r for r in self.rows if r["id"] == trial.control), {})
        for key in ("output_tok_s", "ttft_p99_s", "tpot_p99_ms", "dev_correct"):
            if row.get(key) is not None and control.get(key) is not None:
                row[f"delta_{key}"] = row[key] - control[key]
        if row.get("delta_output_tok_s") is not None:
            row["notes"] = (f"Against {trial.control}, throughput changed by "
                            f"{row['delta_output_tok_s']:+.1f} tok/s and p99 TTFT by "
                            f"{row['delta_ttft_p99_s']:+.3f} s. Hypothesis: {trial.hypothesis}")
        json_write(folder / "result.json", row)
        self.rows.append(row)
        keys = list(dict.fromkeys(key for result in self.rows for key in result))
        temp = self.root / "results.csv.tmp"
        with temp.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)
        temp.replace(self.root / "results.csv")
        return row

    def validate(self, row):
        cfg = Config(**row["config"])
        reserve = self.official_seconds + 5
        if not enough_time(self.deadline, VALIDATIONS * (self.attempt_seconds + 3), reserve):
            return {"passes": [], "qualified": False, "reason": "Insufficient time for three fresh validations"}
        passes = []
        for i in range(1, VALIDATIONS + 1):
            trial = Trial(f"V-{row['id']}-{i}", cfg, "Check repeatability on a fresh server stack.", row["id"])
            extra = (VALIDATIONS - i) * (self.attempt_seconds + 3)
            result = self.attempt(trial, "validation", reserve + extra)
            if not qualifies(result):
                return {"passes": [r["id"] for r in passes], "qualified": False,
                        "reason": f"{result['id']} failed qualification", "statistics": validation_stats(passes)}
            passes.append(result)
        return {"passes": [r["id"] for r in passes], "qualified": True, "statistics": validation_stats(passes)}

    def execute(self, submission, sweeps=False, profile=False):
        reserve = VALIDATIONS * (self.attempt_seconds + 3) + self.official_seconds + 10
        screens = [self.attempt(trial, "screen", reserve) for trial in LADDER]
        options = adaptive_trials(screens)
        for trial in options[:self.adaptive_limit]:
            screens.append(self.attempt(trial, "screen", reserve))
        decision = {"status": "no reliable improvement", "incumbent_tok_s": INCUMBENT,
                    "leader_target_tok_s": LEADER, "validations": {}, "selection": None,
                    "adaptation_considered": [asdict(t) for t in options],
                    "turboquant": {"status": "unsupported on SM75 with the pinned CUDA prefill path",
                                   "skipped": ["TQ1", "TQ2", "TQ3", "TQ4"], "eligible_for_submission": False}}
        json_write(self.root / "decision.json", decision)
        for candidate in candidate_order(row for row in screens if row["id"] != "E0"):
            cfg = Config(**candidate["config"])
            validation = self.validate(candidate)
            decision["validations"][candidate["id"]] = validation
            json_write(self.root / "decision.json", decision)
            if not validation["qualified"]:
                continue
            official = self.attempt(Trial("O-" + candidate["id"], cfg,
                                          "Measure a separate fresh official run and export all 200 answers.",
                                          candidate["id"]), "official")
            if not qualifies(official) or not official.get("valid_export"):
                continue
            artifact = self.root / official["id"] / "submission.csv"
            if submission.exists():
                decision["publish_note"] = f"Existing {submission} was preserved. Use {artifact}."
            else:
                os.link(artifact, submission)
            selection = {"screen": candidate["id"], "official": official["id"], "config": asdict(cfg),
                         "submission": artifact.relative_to(self.root).as_posix(), "output_tok_s": official["output_tok_s"],
                         "ttft_p99_s": official["ttft_p99_s"], "dev_correct": official["dev_correct"],
                         "projected_leaderboard_score": official["output_tok_s"] / 30,
                         "beats_leader_target": official["output_tok_s"] > LEADER,
                         "preferred_latency": official["ttft_p99_s"] <= 1.3,
                         "preferred_accuracy": official["dev_correct"] >= 24}
            decision.update(status="qualified local improvement", selection=selection)
            json_write(self.root / "decision.json", decision)
            break
        selected = decision["selection"]
        if profile:
            control = next((row for row in screens if row["id"] == (selected or {}).get("screen")), None)
            if control is None:
                control = next((row for row in screens if usable(row)), None)
            if control:
                self.attempt(Trial("P-" + control["id"], Config(**control["config"]),
                                   "Attribute CPU launch, GPU kernels and collective time under the starter workload.",
                                   control["id"]), "profile")
        if selected and sweeps:
            for c in (1, 4, 16, 32, 64):
                self.attempt(Trial(f"S-C{c}", Config(**selected["config"]),
                                   f"Measure fresh throughput and TTFT at concurrency {c}.",
                                   selected["official"]), "sweep", concurrency=c)
        json_write(self.root / "decision.json", decision)
        return decision
