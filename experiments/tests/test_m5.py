"""CPU regression tests for the generated M5 notebook and streaming path."""

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path

import httpx
import nbformat
import pandas as pd
import pytest

from test_m4 import serve

REPO = Path(__file__).resolve().parents[2]
M5 = REPO / "experiments/m5"
sys.path.insert(0, str(M5))
from build import build
from workflow import (BASE, COMPETITION_END, LADDER, Run, adaptive_trials, candidate_order,
                      cleanup_group, qualifies, runtime_deadline, stack_commands, unsupported,
                      validation_stats)


@pytest.fixture()
def embedded(tmp_path, monkeypatch):
    generated = nbformat.reads(build(), as_version=4)
    scope = {}
    exec(generated.cells[2].source, scope)
    for name, source in scope["M5_SOURCES"].items():
        (tmp_path / name).write_bytes(source.encode())
    monkeypatch.syspath_prepend(str(tmp_path))
    import m5_router
    import worker

    return worker, m5_router


def result(trial, **changes):
    return {"id": trial.id, "config": asdict(trial.config), "status": "complete",
            "requests": 300, "successes": 300, "errors": 0, "concurrency": 32,
            "output_tok_s": 705, "ttft_p99_s": 1.26, "dev_correct": 23, **changes}


def test_notebook_and_harness(embedded):
    metadata = json.loads((M5 / "kernel-metadata.json").read_text())
    notebook = M5 / metadata["code_file"]
    assert notebook.read_text() == build()
    assert metadata["enable_gpu"] and metadata["enable_internet"] and metadata["is_private"]
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["competition_sources"] == ["llm-inference-sprint-2026"]
    parsed = nbformat.read(notebook, as_version=4)
    nbformat.validate(parsed)
    for cell in parsed.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    assert "Scaling memo" in parsed.cells[-1].source
    worker, _ = embedded
    harness = Path(worker.bench.__file__)
    assert harness.read_bytes() == (REPO / "results/m2/bench.py").read_bytes()
    assert harness.read_bytes() == (REPO / "results/m3/bench.py").read_bytes()
    worker.verify_harness(harness)


def test_configuration_and_cli():
    earlier = {None: BASE}
    for trial in LADDER:
        control = earlier[trial.control]
        changed = [k for k, v in asdict(trial.config).items() if v != getattr(control, k)]
        assert len(changed) == (0 if trial.id == "E0" else 1)
        earlier[trial.id] = trial.config
        commands = stack_commands(trial.config)
        help_text = "\n".join(arg for arg in commands[0][1] if arg.startswith("--"))
        assert unsupported(trial.config, commands, help_text) is None
        assert "CLI missing" in unsupported(trial.config, commands, "")
        assert all("--enable-prefix-caching" in cmd and "--enable-chunked-prefill" in cmd
                   for _, cmd, _, _ in commands if cmd[0] == "vllm")
    over = replace(BASE, tokens=512, seqs=1024)
    assert "sequence limit" in unsupported(over, stack_commands(over), "")


def test_optional_triggers_and_candidate_ranking():
    e0, e1, _, _, e4, e5 = LADDER
    primary = result(e1, output_tok_s=730, ttft_p99_s=1.37, opening_ttft_p99_s=1.38,
                     replica_token_imbalance=.13, median_iteration_tokens=16)
    assert [t.id for t in adaptive_trials([primary, result(e0)])] == ["A-cap", "A-route", "A-seqs", "A-graphs"]
    control = {**primary, "ttft_p99_s": 1.23}
    assert [t.id for t in adaptive_trials([control, result(e4, output_tok_s=650), result(e5, output_tok_s=620)])][-1] == "A-budget"
    alternate = result(e0, output_tok_s=726, dev_correct=24)
    assert [r["id"] for r in candidate_order([primary, alternate])] == ["E0", "E1"]
    for change in ({"output_tok_s": 668.1}, {"ttft_p99_raw_s": 1.5001},
                   {"concurrency": 64}, {"successes": 299}, {"dev_correct": 21}, {"status": "failed"}):
        assert not qualifies({**primary, **change})


def test_deadline_and_atomic_evidence(tmp_path):
    assert runtime_deadline(COMPETITION_END - timedelta(minutes=10), 5, 120) == 605
    assert runtime_deadline(COMPETITION_END - timedelta(minutes=180), 5, 120) == 7205
    assert runtime_deadline(COMPETITION_END + timedelta(days=1), 5, 120) == 7205
    run = Run(tmp_path, tmp_path, time.monotonic() + 100, 60, 120, "")
    config = LADDER[0]
    row = run.attempt(config, "screen")
    assert row["status"] == "unsupported"
    assert (tmp_path / "E0/plan.json").exists()
    assert (tmp_path / "results.csv").exists()
    run.help_text = "\n".join(arg for arg in stack_commands(BASE)[0][1] if arg.startswith("--"))
    row = run.attempt(LADDER[2], "screen", reserve=60)
    assert row["status"] == "skipped"
    validation = run.validate(result(config))
    assert validation["passes"] == [] and not validation["qualified"]
    assert "three fresh" in validation["reason"]


def test_validation_fallback_official_before_sweeps(tmp_path, monkeypatch):
    run = Run(tmp_path, tmp_path, time.monotonic() + 1000, 10, 10, "", adaptive_limit=0)
    calls = []

    def attempt(trial, phase, reserve=0, concurrency=32):
        calls.append((trial.id, phase, concurrency))
        if phase == "screen":
            return result(trial, output_tok_s={"E1": 760, "E2": 740}.get(trial.id, 660))
        if trial.id == "V-E1-2":
            return result(trial, ttft_p99_s=1.501)
        if phase == "official":
            path = tmp_path / trial.id
            path.mkdir()
            (path / "submission.csv").write_text("new")
            return result(trial, output_tok_s=744, valid_export=True)
        return result(trial)

    monkeypatch.setattr(run, "attempt", attempt)
    existing = tmp_path / "submission.csv"
    existing.write_text("incumbent")
    decision = run.execute(existing, sweeps=True)
    assert existing.read_text() == "incumbent"
    assert decision["selection"]["screen"] == "E2"
    assert decision["selection"]["projected_leaderboard_score"] == 24.8
    assert decision["validations"]["E1"]["passes"] == ["V-E1-1"]
    assert decision["validations"]["E2"]["passes"] == [f"V-E2-{i}" for i in (1, 2, 3)]
    assert calls[6:12] == [("V-E1-1", "validation", 32), ("V-E1-2", "validation", 32),
                            ("V-E2-1", "validation", 32), ("V-E2-2", "validation", 32),
                            ("V-E2-3", "validation", 32), ("O-E2", "official", 32)]
    assert [c for _, phase, c in calls[12:] if phase == "sweep"] == [1, 4, 16, 32, 64]


def test_no_improvement_does_not_export(tmp_path, monkeypatch):
    run = Run(tmp_path, tmp_path, time.monotonic() + 1000, 10, 10, "", adaptive_limit=0)
    calls = []

    def attempt(trial, phase, *args):
        calls.append(phase)
        return result(trial, output_tok_s=675 if trial.id == "E0" else 668.1)

    monkeypatch.setattr(run, "attempt", attempt)
    path = tmp_path / "submission.csv"
    report = run.execute(path)
    assert calls == ["screen"] * 6
    assert not path.exists() and report["status"] == "no reliable improvement"
    assert validation_stats([{"output_tok_s": 700}, {"output_tok_s": 704}, {"output_tok_s": 708}]) == {
        "output_tok_s": {"mean": 704, "stdev": 4, "min": 700, "max": 708}}


def test_group_cleanup_kills_descendant_even_after_leader_exit(tmp_path):
    child = tmp_path / "child"
    code = (
        "import pathlib, subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', "
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid))\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, str(child)], start_new_session=True)
    try:
        proc.wait(timeout=5)
        pid = int(child.read_text())
        cleanup_group(proc, grace=.05)
        end = time.monotonic() + 3
        state = ""
        while time.monotonic() < end:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[0]
            except FileNotFoundError:
                return
            if state == "Z":
                return
            time.sleep(.02)
        pytest.fail(f"Descendant {pid} is still running ({state})")
    finally:
        cleanup_group(proc, grace=.05)


def test_timed_out_worker_preserves_its_measurement(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import pathlib, sys, time\n"
        "p = pathlib.Path(sys.argv[1]) / 'measurement.json'\n"
        "p.write_text('{\"output_tok_s\": 700}')\n"
        "time.sleep(60)\n"
    )
    help_text = "\n".join(arg for arg in stack_commands(BASE)[0][1] if arg.startswith("--"))
    run = Run(tmp_path, tmp_path, time.monotonic() + 30, .5, 10, help_text)
    row = run.attempt(LADDER[0], "screen")
    assert row["status"] == "timeout"
    assert row["output_tok_s"] == 700
    assert not qualifies(row)
    assert (tmp_path / "results.csv").exists()


def test_submission_guards(embedded, tmp_path):
    worker, _ = embedded
    data = tmp_path / "data"
    data.mkdir()
    test = pd.DataFrame({"id": [f"q{n:03}" for n in range(200)], "question": ["problem"] * 200})
    test[["id"]].assign(answer="0", tok_s="30", ttft_p99_s=".5").to_csv(data / "sample_submission.csv", index=False)
    answers = ["-1.25"] * 200
    metrics = result(LADDER[0])
    for bad_test, bad_answers, bad_metrics in (
        (test.assign(id="duplicate"), answers, metrics),
        (test.assign(id=[f"x{n}" for n in range(200)]), answers, metrics),
        (test, answers[:-1], metrics),
        (test, answers[:-1] + [""], metrics),
        (test, answers[:-1] + ["inf"], metrics),
        (test, answers, {**metrics, "ttft_p99_s": 1.6}),
    ):
        with pytest.raises(ValueError):
            worker.write_submission(tmp_path, data, bad_test, bad_answers, bad_metrics)
    assert not (tmp_path / "submission.csv").exists()
    worker.write_submission(tmp_path, data, test, answers, metrics)
    actual = pd.read_csv(tmp_path / "submission.csv")
    assert len(actual) == actual.id.nunique() == 200
    assert actual.tok_s.unique().tolist() == [705]
    assert actual.ttft_p99_s.unique().tolist() == [1.26]


def test_live_router_starter_observer_and_imbalance(embedded, tmp_path, monkeypatch):
    worker, router = embedded
    monkeypatch.setenv("M5_ROUTE", "least_inflight")

    async def drive():
        hold = asyncio.Event()
        routed = []
        finishes = [0, 0]

        def upstream(index):
            async def app(scope, receive, send):
                if scope["type"] == "lifespan":
                    await receive()
                    await send({"type": "lifespan.startup.complete"})
                    await receive()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
                event = await receive()
                if scope["path"] == "/metrics":
                    text = (f'# TYPE vllm:request_success counter\n'
                            f'vllm:request_success_total{{finished_reason="stop"}} {finishes[index]}\n')
                    await send({"type": "http.response.start", "status": 200, "headers": []})
                    await send({"type": "http.response.body", "body": text.encode()})
                    return
                body = json.loads(event["body"])
                routed.append((index, body))
                await send({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", b"text/event-stream")]})
                await send({"type": "http.response.body", "more_body": True,
                            "body": b'data: {"choices":[{"delta":{"content":"7"}}]}\n\n'})
                if body.get("hold"):
                    await hold.wait()
                finishes[index] += 1
                await send({"type": "http.response.body",
                            "body": b'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'})
            return app

        async with serve(upstream(0)) as a, serve(upstream(1)) as b:
            proxy = router.Router((a, b))
            async with serve(proxy) as url, httpx.AsyncClient(base_url=url, timeout=5) as client:
                items = [{"id": str(i), "messages": [{"role": "user", "content": str(i)}], "max_tokens": 19}
                         for i in range(40)]
                monkeypatch.setattr(worker, "URL", url)
                stats = await asyncio.to_thread(worker.benchmark, tmp_path, items, 32, (a, b), [])
                assert stats["output_tokens"] == len(items)
                assert stats["errors"] == 0 and stats["engine_normal_finishes"] == 42
                assert [item[0] for item in routed[:2]] == [0, 1]
                assert all(body["temperature"] == 0 and body["max_tokens"] == 19 for _, body in routed)
                raw = pd.read_csv(tmp_path / "requests.csv", keep_default_na=False)
                warmup = json.loads((tmp_path / "warmup.json").read_text())
                assert len(warmup) == 2 and len(raw) == 40 and not raw.error.any()
                assert raw.out_tokens.eq(1).all()

                async with client.stream("POST", "/v1/chat/completions", json={"hold": True}) as long:
                    try:
                        chunks = long.aiter_raw()
                        assert b'"content":"7"' in await asyncio.wait_for(anext(chunks), 2)
                        first = routed[-1][0]
                        for _ in range(2):
                            async with asyncio.timeout(2):
                                while proxy.active[1 - first]:
                                    await asyncio.sleep(.01)
                            reply = await client.post("/v1/chat/completions", json={})
                            assert reply.is_success and routed[-1][0] == 1 - first
                    finally:
                        hold.set()
                    assert b"[DONE]" in b"".join([chunk async for chunk in chunks])
                async with asyncio.timeout(2):
                    while any(proxy.active):
                        await asyncio.sleep(.01)

    asyncio.run(drive())
