"""One isolated trial, serving the starter harness and collecting evidence."""

import csv
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families

import bench
from workflow import (MODEL, REPLICA_URLS, URL, beats_incumbent, json_write,
                      qualifies, router_env, verify_harness)

RUNTIME_DIR = Path(__file__).resolve().parent


class RequestEvidence:
    """Observe the starter coroutine's return events without rebinding its functions."""

    def __init__(self, items):
        self.positions = {id(item["messages"]): i for i, item in enumerate(items)}
        self.warmups = {}
        self.samples = {}

    def __enter__(self):
        self.monitor = sys.monitoring
        self.slot = next(i for i in (3, 4) if self.monitor.get_tool(i) is None)
        self.monitor.use_tool_id(self.slot, "M5.1 request evidence")
        code = bench._one.__code__
        events = self.monitor.events
        self.monitor.register_callback(self.slot, events.PY_RETURN, self.returned)
        self.monitor.set_local_events(self.slot, code, events.PY_RETURN)
        return self

    def __exit__(self, *_):
        self.monitor.set_local_events(self.slot, bench._one.__code__, 0)
        self.monitor.register_callback(self.slot, self.monitor.events.PY_RETURN, None)
        self.monitor.free_tool_id(self.slot)

    def collect(self, frame, value):
        position = self.positions.get(id(frame.f_locals["messages"]))
        if position is None:
            return
        target = self.warmups if position < 2 and position not in self.warmups else self.samples
        target[position] = value

    def returned(self, code, offset, value):
        self.collect(sys._getframe(1), value)


def valid_sample(row):
    return bool(row.get("text") and row.get("out_tokens", 0) > 0 and
                all(math.isfinite(row[key]) and row[key] >= 0 for key in ("ttft", "tpot", "e2e")))


def write_samples(folder, items, observed):
    count_fields = ["position", "id", "out_tokens", "ttft", "tpot", "e2e", "text_sha256", "error"]
    raw = []
    for position, item in enumerate(items):
        sample = observed.samples.get(position, {})
        row = {key: sample[key] for key in ("out_tokens", "ttft", "tpot", "e2e") if key in sample}
        text = sample.get("text", "")
        error = "" if valid_sample(sample) else sample.get("error", "empty completion" if sample else "no observation")
        raw.append({"position": position, "id": item["id"], **row, "error": error,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest() if text else ""})
    with (folder / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=count_fields)
        writer.writeheader()
        writer.writerows(raw)
    warm = [{**{k: v for k, v in row.items() if k != "text"}, "ok": valid_sample(row), "position": i}
            for i, row in sorted(observed.warmups.items())]
    json_write(folder / "warmup.json", warm)
    return raw


def percentile(rows, key, q, scale=1):
    return float(np.percentile([row[key] for row in rows], q) * scale)


def benchmark(folder, workload, concurrency, endpoints, processes):
    observed = RequestEvidence(workload)
    before = [snapshot(folder, "before", i, url) for i, url in enumerate(endpoints)]
    with Telemetry(folder, processes) as gpu:
        try:
            with observed:
                metrics = bench.run_workload(URL, MODEL, workload, concurrency=concurrency)
            json_write(folder / "harness-metrics.json", metrics)
        finally:
            raw = write_samples(folder, workload, observed)
            after = [snapshot(folder, "after", i, url) for i, url in enumerate(endpoints)]
            counters = engine_summary(before, after, folder)
    ok = [row for row in raw if not row["error"]]
    if len(observed.warmups) != 2 or not all(map(valid_sample, observed.warmups.values())):
        raise ValueError("Incomplete starter warmup. See warmup.json.")
    if len(ok) == len(workload) and sum(row["out_tokens"] for row in ok) != metrics["output_tokens"]:
        raise ValueError("Raw output token counts disagree with the starter harness")
    expected = len(workload) + 2
    if len(endpoints) == 2:
        response = httpx.get(URL + "/_m4/routes", timeout=5)
        response.raise_for_status()
        routes = response.json()
        json_write(folder / "routes.json", routes)
        if set(routes) != set(endpoints) or sum(routes.values()) != expected or min(routes.values()) < 1:
            raise ValueError("Unexpected workload dispatch counts")
        counters.update({f"engine{i}_routes": routes[url] for i, url in enumerate(endpoints)})
    complete_count = counters.get("engine_normal_finishes")
    abnormal_count = counters.get("engine_abnormal_finishes")
    verified = complete_count == expected and abnormal_count == 0
    if not verified and len(ok) == len(workload):
        raise ValueError(f"Engine finish counts fail verification: expected {expected}, got {complete_count=} {abnormal_count=}")
    detail = {}
    if ok:
        opening = [row for row in ok if row["position"] < concurrency]
        detail = {"ttft_max_s": max(row["ttft"] for row in ok),
                  "ttft_p99_raw_s": percentile(ok, "ttft", 99),
                  "ttft_p50_raw_s": percentile(ok, "ttft", 50),
                  "tpot_p50_raw_ms": percentile(ok, "tpot", 50, 1000),
                  "tpot_p99_ms": percentile(ok, "tpot", 99, 1000),
                  "opening_ttft_p99_s": percentile(opening, "ttft", 99) if opening else None}
    return {**metrics, **detail, **counters, **gpu.report(), "successes": len(ok), "errors": len(raw) - len(ok)}


@contextmanager
def profiler(endpoints, enabled):
    active = []
    try:
        if enabled:
            for url in endpoints:
                response = httpx.post(url + "/start_profile", timeout=30)
                response.raise_for_status()
                active.append(url)
        yield
    finally:
        for url in active:
            try:
                response = httpx.post(url + "/stop_profile", timeout=45)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"Profiler stop failed at {url}: {exc}", flush=True)


class Telemetry:
    """Lightweight device and process samples alongside the starter's own VRAM counter."""

    def __init__(self, folder, processes):
        self.folder = folder
        self.processes = processes
        self.rows = []
        self.stop = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def sample(self):
        try:
            import psutil
            import pynvml as nv
            nv.nvmlInit()
            devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            columns = ["monotonic_s", "gpu", "used_mib", "util_pct", "memory_busy_pct", "sm_mhz",
                       "memory_mhz", "pcie_rx_kib_s", "pcie_tx_kib_s"]
            with (self.folder / "gpu-samples.csv").open("w", newline="") as gpu, (
                    self.folder / "cpu-samples.csv").open("w", newline="") as cpu:
                device_writer = csv.DictWriter(gpu, fieldnames=columns)
                device_writer.writeheader()
                cpu_writer = csv.writer(cpu)
                cpu_writer.writerow(["monotonic_s", "server", "pid", "name", "user_s", "system_s"])

                def read(fn, *args):
                    try:
                        return fn(*args)
                    except nv.NVMLError:
                        return None

                while not self.stop.is_set():
                    now = time.monotonic()
                    for index, device in enumerate(devices):
                        utilization = nv.nvmlDeviceGetUtilizationRates(device)
                        row = dict(monotonic_s=now, gpu=index, used_mib=nv.nvmlDeviceGetMemoryInfo(device).used / 2**20,
                                   util_pct=utilization.gpu, memory_busy_pct=utilization.memory,
                                   sm_mhz=read(nv.nvmlDeviceGetClockInfo, device, nv.NVML_CLOCK_SM),
                                   memory_mhz=read(nv.nvmlDeviceGetClockInfo, device, nv.NVML_CLOCK_MEM),
                                   pcie_rx_kib_s=read(nv.nvmlDeviceGetPcieThroughput, device, nv.NVML_PCIE_UTIL_RX_BYTES),
                                   pcie_tx_kib_s=read(nv.nvmlDeviceGetPcieThroughput, device, nv.NVML_PCIE_UTIL_TX_BYTES))
                        device_writer.writerow(row)
                        self.rows.append(row)
                    for label, process in self.processes:
                        with suppress(psutil.Error):
                            server = psutil.Process(process.pid)
                            for child in [server, *server.children(recursive=True)]:
                                with suppress(psutil.Error):
                                    times = child.cpu_times()
                                    cpu_writer.writerow([now, label, child.pid, child.name(), times.user, times.system])
                    gpu.flush()
                    cpu.flush()
                    self.stop.wait(1)
        except Exception as exc:
            (self.folder / "telemetry-error.txt").write_text(str(exc))

    def report(self):
        return {f"gpu{index}_{key}": value for index in range(2) if
                (part := [r for r in self.rows if r["gpu"] == index])
                for key, value in (("peak_mib", max(r["used_mib"] for r in part)),
                                   ("mean_util_pct", sum(r["util_pct"] for r in part) / len(part)))}


def snapshot(folder, stage, index, url):
    try:
        response = httpx.get(url + "/metrics", timeout=5)
        response.raise_for_status()
        (folder / f"engine{index}-{stage}.prom").write_text(response.text)
        return {(sample.name, tuple(sorted(sample.labels.items()))): sample.value
                for family in text_string_to_metric_families(response.text) for sample in family.samples}
    except (httpx.HTTPError, ValueError) as exc:
        (folder / f"engine{index}-{stage}-error.txt").write_text(str(exc))
        return {}


def engine_summary(before, after, folder):
    report = {}
    medians = []
    generation = []
    finishes = []
    for index, (start, finish) in enumerate(zip(before, after, strict=True)):
        delta = {key: val - start.get(key, 0) for key, val in finish.items() if start and math.isfinite(val)
                 and key[0].endswith(("_total", "_sum", "_count", "_bucket"))}

        def total(name):
            return sum(values) if (values := [v for (k, _), v in delta.items() if k == "vllm:" + name]) else None

        buckets = {}
        for (metric, labels), value in delta.items():
            if metric == "vllm:iteration_tokens_total_bucket":
                cutoff = float(dict(labels)["le"])
                buckets[cutoff] = buckets.get(cutoff, 0) + value
        iterations = buckets.get(math.inf, 0)
        median = next((k for k, v in sorted(buckets.items()) if iterations and v >= iterations / 2), None)
        if median is not None and math.isfinite(median):
            medians.append(median)
        gen = total("generation_tokens_total")
        if gen is not None:
            generation.append(gen)
        reasons = {}
        for (metric, labels), value in delta.items():
            if metric == "vllm:request_success_total":
                reason = dict(labels)["finished_reason"]
                reasons[reason] = reasons.get(reason, 0) + value
        if reasons:
            finishes.append((sum(reasons.get(k, 0) for k in ("stop", "length")),
                             sum(v for k, v in reasons.items() if k not in ("stop", "length"))))
        hits = total("prefix_cache_hits_total")
        queries = total("prefix_cache_queries_total")
        engine = {"prefix_hit_fraction": hits / queries if queries and hits is not None else None,
                  "prefix_hits": hits, "prefix_queries": queries, "generation_tokens": gen,
                  "finished_reasons": reasons,
                  "preemptions": total("num_preemptions_total"),
                  "queue_time_s": total("request_queue_time_seconds_sum"),
                  "prefill_time_s": total("request_prefill_time_seconds_sum"),
                  "decode_time_s": total("request_decode_time_seconds_sum"),
                  "iteration_tokens_cumulative_buckets": {str(k): v for k, v in buckets.items()}}
        json_write(folder / f"engine{index}-metrics.json", engine)
        report[f"engine{index}_prefix_hit_fraction"] = engine["prefix_hit_fraction"]
        report[f"engine{index}_generation_tokens"] = gen
    if len(finishes) == len(before):
        report["engine_normal_finishes"], report["engine_abnormal_finishes"] = map(sum, zip(*finishes))
    if medians:
        report["median_iteration_tokens"] = min(medians)
    if len(generation) == 2 and sum(generation):
        report["replica_token_imbalance"] = abs(generation[0] - generation[1]) / sum(generation)
    return report


def effective_config(folder, commands, config):
    observed = {}
    backend = r"Using ([A-Z][A-Z0-9_]+) attention backend"
    signatures = re.compile(r"non-default args|Initializing a V1|Using .* Attention|attention backend|"
                            r"quantiz|[Mm]arlin|[Aa][Ww][Qq]|[Gg]raph captur|[Aa]ll.?reduce|"
                            r"NCCL|GPU KV cache|GPU P2P|Chunked prefill", re.IGNORECASE)
    for tag, command, _, _ in commands:
        if command[0] != "vllm" or not (folder / f"{tag}.log").exists():
            continue
        lines = (folder / f"{tag}.log").read_text(errors="replace").splitlines()
        text = "\n".join(line for line in lines if signatures.search(line))
        attn = sorted(set(re.findall(backend, text)))
        kv = re.findall(r"\bkv_cache_dtype=['\"]?([\w]+)", text)
        engine = next((line for line in lines if "Initializing a V1 LLM engine" in line), None)
        storage = "float16" if "auto" in kv and engine and "dtype=torch.float16" in engine else None
        observed[tag] = {"attention": attn, "kv_cache_requested": config["kv_dtype"],
                         "kv_cache_dtype_logged": kv, "kv_cache_storage": storage,
                         "weight_kernel": sorted(set(re.findall(r"Using (\w+) for AutoAWQ\w+", text))),
                         "engine_config": engine}
        (folder / f"{tag}-effective.txt").write_text(text + "\n")
    json_write(folder / "effective.json", observed)
    return {tag + "_attention": ",".join(value["attention"]) for tag, value in observed.items()} | {
        tag + "_weight_kernel": ",".join(value["weight_kernel"]) for tag, value in observed.items()}


def compare_outputs(folder, control):
    pairs = {}
    for name in ("dev", "requests"):
        left, right = folder / f"{name}.csv", control / f"{name}.csv"
        if left.exists() and right.exists():
            a = pd.read_csv(left, dtype=str, keep_default_na=False)
            b = pd.read_csv(right, dtype=str, keep_default_na=False)
            pairs[name] = a.merge(b, on="id", suffixes=("", "_control"), validate="one_to_one")
    summary = {}
    if "dev" in pairs:
        dev = pairs["dev"]
        changed = [item.id for item in dev.itertuples()
                   if item.prediction != item.prediction_control
                   and not bench.same_number(item.prediction or None, item.prediction_control)]
        summary.update(dev_compared=len(dev), dev_changed_ids=changed)
    if "requests" in pairs:
        raw = pairs["requests"]
        paired = raw[raw.error.eq("") & raw.error_control.eq("")]
        changed = paired[paired.text_sha256.ne(paired.text_sha256_control)]
        summary.update(workload_compared=len(paired), workload_changed_ids=changed.id.tolist())
    if summary:
        json_write(folder / "generation-comparison.json", summary)
    return {metric: len(summary[key]) for metric, key in (("dev_changed", "dev_changed_ids"),
                                                         ("workload_changed", "workload_changed_ids"))
            if key in summary}


def write_submission(folder, data, test, answers, metrics):
    sample = pd.read_csv(data / "sample_submission.csv", dtype=str, keep_default_na=False)
    columns = ["id", "answer", "tok_s", "ttft_p99_s"]
    if (list(sample.columns) != columns or len(test) != 200 or test.id.nunique() != 200
            or "" in set(test.id) or set(test.id) != set(sample.id)):
        raise ValueError("Test IDs or submission schema differ from the starter")
    if len(answers) != 200 or any(not answer or not math.isfinite(float(answer)) for answer in answers):
        raise ValueError("Missing or non-finite official answer")
    if not qualifies({"status": "complete", **metrics}):
        raise ValueError("Official result fails qualification")
    verify_harness(Path(bench.__file__))
    frame = pd.DataFrame({"id": test.id, "answer": answers, "tok_s": metrics["output_tok_s"],
                          "ttft_p99_s": metrics["ttft_p99_s"]}, columns=columns)
    temp = folder / "submission.pending"
    frame.to_csv(temp, index=False)
    check = pd.read_csv(temp, dtype=str, keep_default_na=False)
    if (list(check.columns) != columns or len(check) != 200 or check.id.tolist() != test.id.tolist()
            or check.answer.tolist() != list(answers)
            or any(set(check[key].astype(float)) != {metrics[src]} for key, src in
                   (("tok_s", "output_tok_s"), ("ttft_p99_s", "ttft_p99_s")))):
        raise ValueError("Submission failed round-trip verification")
    temp.replace(folder / "submission.csv")


def compiler_cache_env(cache):
    return {var: str(Path(cache) / name) for var, name in [
        ("VLLM_CACHE_ROOT", "vllm"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]}


def wait_ready(url, processes, name, deadline):
    while time.monotonic() < deadline:
        if any(proc.poll() is not None for proc in processes):
            raise RuntimeError(f"A process exited while starting {name}; see trial logs")
        try:
            response = httpx.get(url + "/v1/models", timeout=2)
            if response.is_success and any(item["id"] == MODEL for item in response.json()["data"]):
                return
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise TimeoutError(f"{name} did not become ready")


@contextmanager
def serving(folder, commands, config):
    for port in (8000, 8001, 8002):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} already has a listener")
    processes = []
    cache = Path(os.environ["M5_TRIAL_DIR"])
    for tag, cmd, devices, endpoint in commands:
        if tag == "router":
            env = router_env(RUNTIME_DIR, route=config["route"], base_env=os.environ)
            cwd = str(RUNTIME_DIR)
        else:
            env = {**os.environ, **compiler_cache_env(cache / tag), "CUDA_VISIBLE_DEVICES": devices}
            cwd = None
        env.pop("PROMETHEUS_MULTIPROC_DIR", None)
        with (folder / f"{tag}.log").open("w") as log:
            processes.append((tag, subprocess.Popen(cmd, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)))
        wait_ready(endpoint, [p for _, p in processes], tag, math.inf)
    yield processes


def main(folder):
    plan = json.loads((folder / "plan.json").read_text())
    cfg = plan["config"]
    verify_harness(Path(bench.__file__))
    data = bench.find_data_dir()
    workload = bench.load_jsonl(data / "workload.jsonl")
    dev = pd.read_csv(data / "dev.csv", dtype=str)
    if len(workload) != 300 or len({r["id"] for r in workload}) != 300 or len(dev) != 50 or dev.id.nunique() != 50:
        raise ValueError("Unexpected workload or development IDs")
    endpoints = REPLICA_URLS if cfg["architecture"] == "replicas" else (URL,)
    commands = plan["commands"]
    row = {}
    result_file = folder / "measurement.json"
    try:
        with serving(folder, commands, cfg) as processes:
            row.update(effective_config(folder, commands, cfg))
            with profiler(endpoints, plan["phase"] == "profile"):
                row.update(benchmark(folder, workload, plan["concurrency"], endpoints, processes))
            json_write(result_file, row)
            official = plan["phase"] == "official"
            exportable = official and beats_incumbent({"status": "complete", **row})
            if exportable:
                test = pd.read_csv(data / "test.csv", dtype=str, keep_default_na=False)
                test_answers = bench.run_answers(URL, MODEL, test.question.tolist())
            if plan["phase"] not in ("sweep", "profile"):
                answers = bench.run_answers(URL, MODEL, dev.question.tolist())
                correct = [bench.same_number(a, b) for a, b in zip(answers, dev.answer, strict=True)]
                dev[["id", "answer"]].assign(prediction=answers, correct=correct).to_csv(folder / "dev.csv", index=False)
                row.update(dev_correct=sum(correct), dev_accuracy=sum(correct) / len(dev))
                json_write(result_file, row)
            if plan["control"]:
                row.update(compare_outputs(folder, folder.parent / plan["control"]))
            if exportable and qualifies({"status": "complete", **row}):
                write_submission(folder, data, test, test_answers, row)
                row.update(valid_export=True)
                print(f"SUBMISSION METRICS: {row['output_tok_s']:.1f} tok/s, p99 TTFT {row['ttft_p99_s']:.3f} s")
    finally:
        json_write(result_file, row)
        effective_config(folder, commands, cfg)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
