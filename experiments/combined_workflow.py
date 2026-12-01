"""Adaptive plan embedded by build_combined.py. The notebook supplies the M4 helpers."""

FP16_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
AWQ = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
AWQ_REVISION = "a298116d06e0f244ab0e6cbd41cd533a642c9e71"


@dataclass(frozen=True)
class Config:
    architecture: str = "replicas"
    tokens: int = 2048
    prefix: bool = True
    awq: bool = False
    ngram: bool = False
    prefill_cap: int = 0


def stack_commands(config):
    checkpoint, revision = (AWQ, AWQ_REVISION) if config.awq else (MODEL, FP16_REVISION)
    args = ["--host", "127.0.0.1", "--dtype", "half", "--revision", revision,
            "--max-num-batched-tokens", str(config.tokens), "--enable-chunked-prefill",
            "--enable-prefix-caching" if config.prefix else "--disable-prefix-caching"]
    if config.awq:
        args += ["--quantization", "awq", "--served-model-name", MODEL]
    if config.prefill_cap:
        args += ["--long-prefill-token-threshold", str(config.prefill_cap)]
    if config.ngram:
        spec = {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4}
        args += ["--speculative-config", json.dumps(spec)]
    base = ["vllm", "serve", checkpoint, *args]
    if config.architecture == "tp2":
        return [("tp2", base + ["--port", "8000", "--tensor-parallel-size", "2"], "0,1", URL)]
    router = [sys.executable, "-m", "uvicorn", "router:app", "--host", "127.0.0.1",
              "--port", "8000", "--no-access-log", "--timeout-graceful-shutdown", "5"]
    return [("gpu0", base + ["--port", "8001"], "0", REPLICA_URLS[0]),
            ("gpu1", base + ["--port", "8002"], "1", REPLICA_URLS[1]),
            ("router", router, "", URL)]


def qualifies(result):
    return (result["status"] == "complete" and result.get("concurrency") == 32
            and result.get("successes") == 300 and result.get("errors") == 0
            and result["ttft_p99_s"] <= 1.5 and result["output_tok_s"] >= 300
            and result.get("dev_correct", 0) >= 22)


def rank(result):
    if qualifies(result):
        return (0, -result["output_tok_s"], result["ttft_p99_s"])
    if result["status"] == "complete" and result.get("successes") == 300:
        return (1, result["ttft_p99_s"], -result["output_tok_s"])
    return (2, math.inf, math.inf)


def choose(*rows):
    return min(rows, key=rank)


def write_record(folder, row, ledger):
    save_json(folder / "result.json", row)
    ledger.append(row)
    pd.DataFrame(ledger).to_csv(ROOT / "results.csv", index=False)
    print(row, flush=True)
    return row


def run_attempt(ledger, slug, phase, config, prediction, control=None, concurrency=32,
                reserve=0, check_dev=True):
    folder = ROOT / slug
    folder.mkdir()
    commands = stack_commands(config)
    row = {"id": slug, "phase": phase, "control": control and control["id"],
           "prediction": prediction, "config": asdict(config), "concurrency": concurrency}
    save_json(folder / "plan.json", {**row, "processes": commands})
    flags = {arg for _, cmd, _, _ in commands for arg in cmd if arg.startswith("--")}
    cli_flags = {"--speculative-config", "--long-prefill-token-threshold", "--quantization",
                 "--disable-prefix-caching"}
    missing = sorted(flag for flag in flags & cli_flags if not re.search(rf"(?<![\w-]){flag}(?![\w-])", help_text))
    allowance = ATTEMPT_SECONDS + (300 if phase == "sweep" and concurrency == 1 else 0)
    available = DEADLINE - reserve - time.monotonic()
    if missing:
        row.update(status="unsupported", notes=f"Installed vLLM help lacks {', '.join(missing)}")
    elif available <= 0 or (phase != "submission" and available < allowance):
        row.update(status="skipped", notes="Insufficient time after reserving downstream stages")
    else:
        print(f"Starting {slug} • {prediction}", flush=True)
        end = min(DEADLINE - reserve, time.monotonic() + allowance)
        try:
            with serving(folder, commands, end):
                if phase == "submission":
                    row.update(official_build(folder))
                else:
                    row.update(benchmark(folder, config, concurrency, check_dev))
            if time.monotonic() >= end and phase != "submission":
                raise TimeoutError("Attempt exceeded its deadline")
            if phase == "submission" and row.get("valid_export"):
                pending = Path("submission.pending")
                pending.write_bytes((folder / "submission.csv").read_bytes())
                pending.replace("submission.csv")
            row["status"] = "complete"
            row["notes"] = ("Measured against the named fresh control; see deltas."
                            if control else "Measured on a fresh stack.")
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) or time.monotonic() >= end else "failed"
            row.update(status=status, notes=f"{type(exc).__name__}: {exc}")
            (folder / "failure.txt").write_text(traceback.format_exc())
    if row["status"] == "complete" and control and control["status"] == "complete":
        for metric in ("output_tok_s", "ttft_p99_s", "opening_32_p99_s", "tpot_p99_ms", "dev_correct"):
            a, b = row.get(metric), control.get(metric)
            if a is not None and b is not None:
                row[f"delta_{metric}"] = a - b
        delta = row.get("delta_ttft_p99_s")
        if delta is not None:
            change = "fell" if delta < 0 else "rose" if delta > 0 else "held steady"
            row["notes"] = f"Full p99 {change} ({delta:+.3f} s); throughput delta {row['delta_output_tok_s']:+.1f} tok/s."
    return write_record(folder, row, ledger)


def router_counts():
    response = httpx.get(URL + "/_m4/routes", timeout=5)
    response.raise_for_status()
    return response.json()


def benchmark(folder, config, concurrency, check_dev):
    warm = bench._arun(bench._run(URL, MODEL, WORKLOAD[:2], 1, None))
    if len(warm) != 2 or any(not r["text"] or r["out_tokens"] <= 0 for r in warm):
        raise ValueError("Incomplete official warm-up")
    replicas = config.architecture == "replicas"
    endpoints = REPLICA_URLS if replicas else (URL,)
    initial_routes = router_counts() if replicas else {}
    if replicas and [initial_routes[url] for url in endpoints] != [1, 1]:
        raise ValueError("Expected one official warm-up on each replica")
    before = [cache_snapshot(folder, f"engine{i}-after-warmup", url) for i, url in enumerate(endpoints)]
    row = measure(folder, concurrency)
    cohorts = json.loads((folder / "cohorts.json").read_text())
    if concurrency == 32:
        row["opening_32_p99_s"] = cohorts["initial_32"]["ttft_p99_s"]
    final_routes = router_counts() if replicas else {}
    if replicas:
        save_json(folder / "routes.json", {"after_warmup": initial_routes, "after_timing": final_routes})
    for i, url in enumerate(endpoints):
        after = cache_snapshot(folder, f"engine{i}-after-timing", url)
        report = cache_report(before[i], after)
        save_json(folder / f"engine{i}-cache.json", report)
        row[f"engine{i}_prefix_hit_fraction"] = report["prefix_hit_fraction"]
        row[f"engine{i}_generation_tokens"] = report["deltas"].get("vllm:generation_tokens_total")
        if replicas:
            row[f"engine{i}_routes"] = final_routes[url] - initial_routes[url]
    if check_dev:
        row.update(quality(folder))
    return row


def official_build(folder):
    metrics = bench.run_workload(URL, MODEL, WORKLOAD, concurrency=32)
    save_json(folder / "official-metrics.json", metrics)
    row = {**metrics, "valid_export": False}
    if metrics["ttft_p99_s"] > 1.5 or metrics["output_tok_s"] < 300:
        return row
    test = pd.read_csv(DATA / "test.csv", dtype=str)
    assert len(test) == test["id"].nunique() == 200
    answers = bench.run_answers(URL, MODEL, test.question.tolist())
    if len(answers) != 200 or any(not answer or not math.isfinite(float(answer)) for answer in answers):
        raise ValueError("Official answer generation produced missing or invalid numbers")
    submission = pd.DataFrame({"id": test.id, "answer": answers, "tok_s": metrics["output_tok_s"],
                               "ttft_p99_s": metrics["ttft_p99_s"]})
    submission.to_csv(folder / "submission.csv", index=False)
    return {**row, "valid_export": True}


def adaptive_run():
    ledger = []
    screens = []
    def screen(name, config, prediction, control=None):
        row = run_attempt(ledger, name, "screen", config, prediction, control, reserve=FINAL_RESERVE)
        screens.append(row)
        return row

    def config_for(row):
        return Config(**row["config"])

    replica = screen("replicas-2048", Config(),
                     "Split the first wave across two GPUs to lower TTFT and improve aggregate decode throughput.")
    tp = screen("tp2-2048", Config(architecture="tp2"),
                "Sharding may shorten GPU work per step, while per-layer communication can erode throughput.", replica)
    architecture = choose(replica, tp)
    if all(rank(row)[0] == 2 for row in (replica, tp)):
        save_json(ROOT / "decision.json", {"reason": "No usable architecture screen", "valid_export": False})
        return

    smaller = screen("budget-1024", replace(config_for(architecture), tokens=1024),
                     "Smaller prefill steps may shorten first-wave stalls, with more scheduler iterations.", architecture)
    budget = choose(architecture, smaller)
    uncached = screen("prefix-off", replace(config_for(budget), prefix=False),
                      "Recomputing the shared prefix should raise TTFT and reduce throughput.", budget)
    tuned = choose(budget, uncached)
    if not any(qualifies(row) for row in screens):
        capped = screen("latency-prefill-cap", replace(config_for(tuned), prefill_cap=256),
                        "Limit the prefill tokens from any one request per step so a miss leaves room for other requests.", tuned)
        tuned = choose(tuned, capped)
    quantized = screen("awq", replace(config_for(tuned), awq=True),
                       "Four-bit weights may improve bandwidth-limited decode. Dequantization and rounding can affect latency and quality.", tuned)
    tuned = choose(tuned, quantized)
    if ENABLE_SPECULATION and any(qualifies(row) for row in screens):
        screen("ngram", replace(config_for(tuned), ngram=True),
               "Prompt n-grams may accept multiple tokens per step and reduce TPOT. Verify fresh latency and dev accuracy.", tuned)
    else:
        folder = ROOT / "ngram"
        folder.mkdir()
        write_record(folder, {"id": "ngram", "phase": "screen", "status": "skipped", "control": tuned["id"],
                               "notes": "Disabled or no qualifying screen. Remaining time favors latency and validation."}, ledger)

    # Validate in measured rank order. An observed failure disqualifies the candidate.
    qualified = sorted((row for row in screens if qualifies(row)), key=rank)
    selected = None
    submission = None
    for candidate in qualified:
        config = config_for(candidate)
        validated = []
        rejected = False
        for i in (1, 2, 3):
            row = run_attempt(ledger, f"validate-{candidate['id']}-{i}", "validation", config,
                              "Check whether the qualifying screen replicates on another fresh stack.", candidate,
                              reserve=ATTEMPT_SECONDS)
            if row["status"] == "skipped":
                break
            if not qualifies(row):
                rejected = True
                break
            validated.append(row["id"])
        if rejected:
            continue
        for concurrency in (1, 4, 16, 64):
            run_attempt(ledger, f"sweep-{candidate['id']}-c{concurrency}", "sweep", config,
                        f"Measure the throughput and TTFT trade-off at concurrency {concurrency}.", concurrency=concurrency,
                        reserve=ATTEMPT_SECONDS, check_dev=False)
        row = run_attempt(ledger, f"official-{candidate['id']}", "submission", config,
                          "Re-measure with the official harness, then generate all 200 test answers.", candidate)
        if row["status"] == "complete" and row.get("valid_export"):
            selected = {"screen": candidate["id"], "config": asdict(config), "fresh_validation_passes": validated,
                        "three_fresh_passes": len(validated) == 3, "official_run": row["id"]}
            submission = row
            break

    decision = {"selection": selected, "valid_export": selected is not None,
                "reason": None if selected else "No qualifying candidate produced a passing official export",
                "official_meets_600_target": bool(submission and submission["output_tok_s"] >= 600)}
    save_json(ROOT / "decision.json", decision)
    display(pd.DataFrame(ledger))
    print(decision)
