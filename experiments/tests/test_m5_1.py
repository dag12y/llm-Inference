"""CPU regression tests for M5.1 extracted-runtime router subprocess, selection, and notebook."""

import asyncio
import importlib.util
import json
import socket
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
M5_1 = REPO / "experiments/m5_1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(M5_1))
m5_1_workflow = _load("m5_1_workflow", M5_1 / "workflow.py")
sys.modules["workflow"] = m5_1_workflow
m5_1_build = _load("m5_1_build", M5_1 / "build.py")
build = m5_1_build.build
BASE = m5_1_workflow.BASE
COMPETITION_END = m5_1_workflow.COMPETITION_END
INCUMBENT = m5_1_workflow.INCUMBENT
LADDER = m5_1_workflow.LADDER
REPLICAS = m5_1_workflow.REPLICAS
Run = m5_1_workflow.Run
adaptive_trials = m5_1_workflow.adaptive_trials
candidate_order = m5_1_workflow.candidate_order
cleanup_group = m5_1_workflow.cleanup_group
preflight_router = m5_1_workflow.preflight_router
qualifies = m5_1_workflow.qualifies
router_env = m5_1_workflow.router_env
runtime_deadline = m5_1_workflow.runtime_deadline
stack_commands = m5_1_workflow.stack_commands
unsupported = m5_1_workflow.unsupported
validation_stats = m5_1_workflow.validation_stats


@pytest.fixture()
def extracted_runtime(tmp_path):
    """Extract M5_1_SOURCES into an isolated temp dir without adding it to sys.path."""
    generated = nbformat.reads(build(), as_version=4)
    scope = {}
    exec(generated.cells[2].source, scope)
    runtime_dir = tmp_path / "m5-1-runtime-isolated"
    runtime_dir.mkdir()
    for name, source in scope["M5_1_SOURCES"].items():
        (runtime_dir / name).write_bytes(source.encode())
    return runtime_dir


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def result(trial, **changes):
    return {"id": trial.id, "config": asdict(trial.config), "status": "complete",
            "requests": 300, "successes": 300, "errors": 0, "concurrency": 32,
            "output_tok_s": 715.0, "ttft_p99_s": 1.26, "dev_correct": 23, **changes}


def test_notebook_metadata_and_harness(extracted_runtime):
    metadata = json.loads((M5_1 / "kernel-metadata.json").read_text())
    notebook = M5_1 / metadata["code_file"]
    assert notebook.read_text() == build()
    assert metadata["enable_gpu"] and metadata["enable_internet"] and metadata["is_private"]
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["competition_sources"] == ["llm-inference-sprint-2026"]
    parsed = nbformat.read(notebook, as_version=4)
    nbformat.validate(parsed)
    for cell in parsed.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    assert "M5.1 Scaling memo" in parsed.cells[-1].source
    harness = extracted_runtime / "bench.py"
    assert harness.read_bytes() == (REPO / "results/m2/bench.py").read_bytes()
    assert harness.read_bytes() == (REPO / "results/m3/bench.py").read_bytes()


def test_ladder_and_cli_flags():
    assert [t.id for t in LADDER] == ["R0", "R1", "R2", "R3", "R4", "R5"]
    earlier = {None: BASE}
    for trial in LADDER:
        control = earlier[trial.control]
        changed = [k for k, v in asdict(trial.config).items() if v != getattr(control, k)]
        assert len(changed) == (0 if trial.id == "R0" else 1)
        earlier[trial.id] = trial.config
        commands = stack_commands(trial.config)
        help_text = "\n".join(arg for arg in commands[0][1] if arg.startswith("--"))
        assert unsupported(trial.config, commands, help_text) is None
        assert "CLI missing" in unsupported(trial.config, commands, "")
        assert all("--enable-prefix-caching" in cmd and "--enable-chunked-prefill" in cmd
                   for _, cmd, _, _ in commands if cmd[0] == "vllm")
    over = replace(BASE, tokens=512, seqs=1024)
    assert "sequence limit" in unsupported(over, stack_commands(over), "")


def test_preflight_router_from_unrelated_cwd(extracted_runtime, tmp_path, monkeypatch):
    unrelated = tmp_path / "unrelated_cwd"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    info = preflight_router(extracted_runtime, timeout_s=10.0)
    assert info["status"] == "ok"
    assert info["app_dir"] == str(extracted_runtime.resolve())

    # Broken runtime dir fails immediately with actionable diagnostics.
    broken = tmp_path / "broken_runtime"
    broken.mkdir()
    with pytest.raises(RuntimeError, match="Router preflight exited early"):
        preflight_router(broken, timeout_s=5.0)


def test_extracted_router_subprocess_streaming_distribution_and_errors(extracted_runtime, tmp_path, monkeypatch):
    unrelated = tmp_path / "unrelated_cwd"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    port = free_port()

    async def drive():
        routed = []
        hold = asyncio.Event()

        def upstream(index):
            async def app(scope, receive, send):
                if scope["type"] == "lifespan":
                    await receive()
                    await send({"type": "lifespan.startup.complete"})
                    await receive()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
                event = await receive()
                body = json.loads(event["body"]) if event.get("body") else {}
                routed.append((index, scope["path"], body))
                await send({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", b"text/event-stream")]})
                await send({"type": "http.response.body", "more_body": True,
                            "body": f'data: {{"replica":{index}}}\n\n'.encode()})
                if body.get("hold"):
                    try:
                        await asyncio.wait_for(hold.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
            return app

        async with serve(upstream(0)) as u0, serve(upstream(1)) as u1:
            cmd = next(c for tag, c, _, _ in stack_commands(REPLICAS, runtime_dir=extracted_runtime, router_port=port)
                       if tag == "router")
            env = router_env(extracted_runtime, route="least_inflight")
            env["M5_1_UPSTREAMS"] = f"{u0},{u1}"
            proc = subprocess.Popen(cmd, cwd=str(unrelated), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                base_url = f"http://127.0.0.1:{port}"
                async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
                    for _ in range(50):
                        if proc.poll() is not None:
                            pytest.fail(f"Router exited prematurely: {proc.stdout.read().decode()}")
                        try:
                            r = await client.get("/health")
                            if r.status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.1)
                    else:
                        pytest.fail("Router did not become healthy")

                    # Streaming + least_inflight distribution: hold one stream on replica 0, send 2 more to replica 1.
                    async with client.stream("POST", "/v1/chat/completions", json={"hold": True}) as stream_req:
                        chunks = stream_req.aiter_raw()
                        first_chunk = await asyncio.wait_for(anext(chunks), timeout=2.0)
                        held_replica = 0 if b'"replica":0' in first_chunk else 1
                        r_a = await client.post("/v1/chat/completions", json={"n": 1})
                        r_b = await client.post("/v1/chat/completions", json={"n": 2})
                        assert r_a.status_code == 200 and r_b.status_code == 200
                        assert f'"replica":{1 - held_replica}'.encode() in r_a.content
                        assert f'"replica":{1 - held_replica}'.encode() in r_b.content
                        hold.set()
                        rest = b"".join([c async for c in chunks])
                        assert b"[DONE]" in rest

                    # Client cancellation on a held stream should not crash router or leak active count.
                    hold.clear()
                    async with client.stream("POST", "/v1/chat/completions", json={"hold": True}) as cancel_req:
                        await asyncio.wait_for(anext(cancel_req.aiter_raw()), timeout=2.0)
                    hold.set()

                    routes = (await client.get("/_m4/routes")).json()
                    assert sum(routes.values()) == 4
                    assert routes[u0] >= 1 and routes[u1] >= 1
            finally:
                cleanup_group(proc, grace=2)
                assert proc.returncode is not None

        # Error handling: unreachable upstream returns 502 JSON.
        port2 = free_port()
        dead_port = free_port()
        cmd2 = next(c for tag, c, _, _ in stack_commands(REPLICAS, runtime_dir=extracted_runtime, router_port=port2)
                    if tag == "router")
        env2 = router_env(extracted_runtime, route="round_robin")
        env2["M5_1_UPSTREAMS"] = f"http://127.0.0.1:{dead_port},http://127.0.0.1:{dead_port}"
        proc2 = subprocess.Popen(cmd2, cwd=str(unrelated), env=env2,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port2}", timeout=5.0) as client:
                for _ in range(50):
                    try:
                        if (await client.get("/health")).status_code == 200:
                            break
                    except httpx.HTTPError:
                        await asyncio.sleep(0.1)
                err_resp = await client.post("/v1/chat/completions", json={})
                assert err_resp.status_code == 502
                assert err_resp.json()["error"]["type"] == "upstream_error"
        finally:
            cleanup_group(proc2, grace=2)

    asyncio.run(drive())


def test_control_r0_eligible_and_tie_breaking(tmp_path, monkeypatch):
    assert INCUMBENT == 679.5
    r0, r1, r2, _, _, _ = LADDER
    # R0 beats incumbent and must NOT be excluded.
    run = Run(tmp_path, tmp_path, time.monotonic() + 1000, 10, 10, "", adaptive_limit=0)

    def attempt(trial, phase, reserve=0, concurrency=32):
        if phase == "screen":
            scores = {"R0": 715.0, "R1": 670.0, "R2": 675.0, "R3": 660.0, "R4": 700.0, "R5": 695.0}
            return result(trial, output_tok_s=scores[trial.id])
        if phase == "official":
            path = tmp_path / trial.id
            path.mkdir()
            (path / "submission.csv").write_text("r0-sub")
            return result(trial, output_tok_s=714.0, valid_export=True)
        return result(trial, output_tok_s=713.0)

    monkeypatch.setattr(run, "attempt", attempt)
    decision = run.execute(tmp_path / "submission.csv")
    assert decision["status"] == "qualified local improvement"
    assert decision["selection"]["screen"] == "R0"
    assert decision["selection"]["official"] == "O-R0"

    # Near-tie (within 1%) prefers higher dev_correct, then lower ttft_p99_s.
    cand_a = result(r0, output_tok_s=720.0, dev_correct=22, ttft_p99_s=1.35)
    cand_b = result(r1, output_tok_s=715.0, dev_correct=24, ttft_p99_s=1.30)
    assert [r["id"] for r in candidate_order([cand_a, cand_b])] == ["R1", "R0"]

    # Must exceed 679.5 tok/s incumbent.
    assert not qualifies(result(r0, output_tok_s=679.5))
    assert qualifies(result(r0, output_tok_s=679.6))


def test_adaptive_trials_deduplication_and_triggers():
    r0, r1, r2, r3, r4, r5 = LADDER
    s_r0 = result(r0, output_tok_s=711.0, ttft_p99_s=1.35, opening_ttft_p99_s=1.35, median_iteration_tokens=32)
    s_r1 = result(r1, output_tok_s=745.0, ttft_p99_s=1.25, opening_ttft_p99_s=1.25,
                  replica_token_imbalance=0.08, median_iteration_tokens=16)
    s_r2 = result(r2, output_tok_s=710.0, ttft_p99_s=1.28)
    s_r4 = result(r4, output_tok_s=705.0)
    s_r5 = result(r5, output_tok_s=693.0)
    trials = adaptive_trials([s_r0, s_r1, s_r2, s_r4, s_r5])
    assert [t.id for t in trials] == ["A-route", "A-budget", "A-graphs", "A-seqs"]

    # If R0 is best and R4/R5 already ran, A-graphs and A-cap are deduplicated out.
    trials_tp2 = adaptive_trials([s_r0, s_r4, s_r5])
    assert all(t.id not in ("A-graphs", "A-cap") for t in trials_tp2)


def test_deadline_cleanup_and_submission_guards(extracted_runtime, tmp_path):
    assert runtime_deadline(COMPETITION_END - timedelta(minutes=10), 5, 90) == 605
    assert runtime_deadline(COMPETITION_END - timedelta(minutes=180), 5, 90) == 5405
    sys.path.insert(0, str(extracted_runtime))
    try:
        import worker
        data = tmp_path / "data"
        data.mkdir()
        test = pd.DataFrame({"id": [f"q{n:03}" for n in range(200)], "question": ["problem"] * 200})
        test[["id"]].assign(answer="0", tok_s="30", ttft_p99_s=".5").to_csv(data / "sample_submission.csv", index=False)
        answers = ["-1.25"] * 200
        metrics = result(LADDER[0])
        with pytest.raises(ValueError):
            worker.write_submission(tmp_path, data, test, answers, {**metrics, "output_tok_s": 679.5})
        worker.write_submission(tmp_path, data, test, answers, metrics)
        assert (tmp_path / "submission.csv").exists()
    finally:
        sys.path.remove(str(extracted_runtime))

    assert validation_stats([{"output_tok_s": 700}, {"output_tok_s": 704}, {"output_tok_s": 708}]) == {
        "output_tok_s": {"mean": 704, "stdev": 4, "min": 700, "max": 708}}
