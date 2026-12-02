# bench.py: benchmark harness shared by every configuration. DO NOT EDIT. If you
# change the measuring stick, your numbers stop being comparable to anyone else's.
#
# It talks to ANY OpenAI-compatible endpoint (the baseline server, vLLM, SGLang, ...),
# streams every response, and measures per request:
#   TTFT  time to first token      (queueing + prefill)
#   TPOT  time per output token    (decode speed after the first token)
#   E2E   end-to-end latency
# and for the whole run: output tokens/s, requests/s and peak GPU memory.
import asyncio, json, re, subprocess, threading, time, os, signal, sys
from pathlib import Path

import httpx
import numpy as np


# --------------------------------------------------------------------------- data
def find_data_dir():
    for p in sorted(Path("/kaggle/input").rglob("test.csv")):
        if (p.parent / "workload.jsonl").exists():
            return p.parent
    raise FileNotFoundError("Attach the dataset natnaelyohanes/llm-inference-sprint-2026-data (or the competition data) to this notebook.")


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


# --------------------------------------------------------------------------- servers
def start_server(cmd, port=8000, log="server.log", timeout=900, env=None):
    """Start a server command in the background and wait until /v1/models answers."""
    logf = open(log, "w")
    proc = subprocess.Popen(cmd, shell=True, stdout=logf, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid, env={**os.environ, **(env or {})})
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            print(open(log).read()[-3000:])
            raise RuntimeError(f"server exited with code {proc.returncode}; see {log}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            if r.status_code == 200:
                print(f"server ready in {time.time() - t0:.0f}s: {r.json()['data'][0]['id']}")
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(2)
    stop_server(proc)
    raise TimeoutError(f"server not ready after {timeout}s; see {log}")


def stop_server(proc):
    """Kill the server and its children, and wait until the GPU memory is released."""
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    for _ in range(60):
        if max(gpu_mem_used_mib()) < 1000:
            break
        time.sleep(1)


# --------------------------------------------------------------------------- GPU memory
def gpu_mem_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [int(x) for x in out.split() if x.isdigit()] or [0]
    except Exception:
        return [0]


class VramPoller:
    """Samples nvidia-smi every 0.5 s; reports the peak total across all GPUs."""
    def __enter__(self):
        self.peak, self._stop = 0, threading.Event()
        def loop():
            while not self._stop.is_set():
                self.peak = max(self.peak, sum(gpu_mem_used_mib()))
                self._stop.wait(0.5)
        self._t = threading.Thread(target=loop, daemon=True); self._t.start()
        return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()


# --------------------------------------------------------------------------- one request
async def _one(client, url, model, messages, max_tokens, extra):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
               "stream": True, "stream_options": {"include_usage": True}, **(extra or {})}
    t0 = time.perf_counter()
    ttft, text, n_out, last = None, [], None, t0
    async with client.stream("POST", url, json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                n_out = d["usage"].get("completion_tokens", n_out)
            for ch in d.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    text.append(piece); last = now
    e2e = time.perf_counter() - t0
    n_out = n_out if n_out is not None else len(text)
    ttft = ttft if ttft is not None else e2e
    tpot = (last - t0 - ttft) / (n_out - 1) if n_out > 1 else 0.0
    return {"ttft": ttft, "tpot": tpot, "e2e": e2e, "out_tokens": n_out, "text": "".join(text)}


async def _run(base_url, model, items, concurrency, extra):
    url = f"{base_url}/v1/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0), limits=limits) as client:
        async def guarded(it):
            async with sem:
                return await _one(client, url, model, it["messages"], it["max_tokens"], extra)
        return await asyncio.gather(*(guarded(it) for it in items))


def _arun(coro):
    """Run a coroutine from a notebook (which already has an event loop) or a script."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:       # a fresh event loop in a worker thread
        return ex.submit(asyncio.run, coro).result()


# --------------------------------------------------------------------------- public API
def run_workload(base_url, model, requests, concurrency=32, extra=None, warmup=2):
    """Send `requests` with at most `concurrency` in flight. Returns a metrics dict."""
    if warmup:
        _arun(_run(base_url, model, requests[:warmup], 1, extra))
    with VramPoller() as vram:
        t0 = time.perf_counter()
        res = _arun(_run(base_url, model, requests, concurrency, extra))
        wall = time.perf_counter() - t0
    ttft = np.array([r["ttft"] for r in res]); tpot = np.array([r["tpot"] for r in res])
    e2e = np.array([r["e2e"] for r in res]); toks = sum(r["out_tokens"] for r in res)
    return {
        "requests": len(res), "concurrency": concurrency, "wall_s": round(wall, 1),
        "output_tok_s": round(toks / wall, 1), "req_s": round(len(res) / wall, 3),
        "ttft_p50_s": round(float(np.percentile(ttft, 50)), 3), "ttft_p99_s": round(float(np.percentile(ttft, 99)), 3),
        "tpot_p50_ms": round(float(np.percentile(tpot, 50)) * 1000, 1),
        "e2e_p50_s": round(float(np.percentile(e2e, 50)), 2), "e2e_p99_s": round(float(np.percentile(e2e, 99)), 2),
        "peak_vram_mib": vram.peak, "output_tokens": toks,
    }


EVAL_INSTRUCTION = "Solve the problem step by step, then give the final answer as a number on the last line."


def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def run_answers(base_url, model, questions, concurrency=16, max_tokens=320, extra=None):
    """Greedy-decode each test question; return the predicted answers (last number in each reply)."""
    items = [{"messages": [{"role": "user", "content": f"{q}\n\n{EVAL_INSTRUCTION}"}],
              "max_tokens": max_tokens} for q in questions]
    res = _arun(_run(base_url, model, items, concurrency, extra))
    return [last_number(r["text"]) or "" for r in res]


def agreement(pred, ref):
    """Fraction of questions where two answer lists give the same number."""
    return round(sum(same_number(a, b) for a, b in zip(pred, ref)) / max(len(ref), 1), 3)
