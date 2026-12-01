"""Test the M4 router over real local HTTP connections without GPU resources."""
import asyncio
import importlib.util
import json
import socket
import sys
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
M4 = ROOT / "experiments/m4"
sys.path.insert(0, str(M4))
from router import Router, json_response


@asynccontextmanager
async def serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="critical", access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Server exited before readiness")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


class M4RouterTest(unittest.IsolatedAsyncioTestCase):
    async def test_live_http_and_starter_harness(self):
        active = [0, 0]
        peaks = [0, 0]
        cancelled = asyncio.Event()
        stream_release = asyncio.Event()
        payloads = []

        def mock(replica):
            async def app(scope, receive, send):
                if scope["type"] == "lifespan":
                    await receive()
                    await send({"type": "lifespan.startup.complete"})
                    await receive()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
                event = await receive()
                if scope["path"] == "/v1/models":
                    await json_response(send, 200, {"data": [{"id": "mock"}]})
                    return
                body = json.loads(event["body"])
                payloads.append((replica, body, scope["query_string"]))
                if body.get("fail"):
                    await json_response(send, 429, {"error": {"message": "replica rate limit"}})
                    return
                active[replica] += 1
                peaks[replica] = max(peaks[replica], active[replica])
                try:
                    await send({"type": "http.response.start", "status": 200,
                                "headers": [(b"content-type", b"text/event-stream"),
                                            (b"x-replica", str(replica).encode())]})
                    await send({"type": "http.response.body", "more_body": True,
                                "body": b'data: {"choices":[{"delta":{"content":"7"}}]}\n\n'})
                    if body.get("cancel"):
                        if (await receive())["type"] == "http.disconnect":
                            cancelled.set()
                        return
                    if body.get("hold"):
                        await stream_release.wait()
                    await asyncio.sleep(0.035)
                    await send({"type": "http.response.body",
                                "body": b'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'})
                finally:
                    active[replica] -= 1
            return app

        async with serve(mock(0)) as a, serve(mock(1)) as b, serve(Router((a, b))) as proxy:
            async with httpx.AsyncClient(base_url=proxy, timeout=5) as client:
                self.assertEqual((await client.get("/v1/models")).json()["data"][0]["id"], "mock")
                self.assertEqual((await client.get("/_m4/routes")).json(), {a: 0, b: 0})
                spec = importlib.util.spec_from_file_location("starter_bench", ROOT / "results/m2/bench.py")
                bench = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(bench)
                items = [{"messages": [{"role": "user", "content": "question"}], "max_tokens": 13}] * 300
                # Exercise the original client, including its two sequential warm-ups.
                await bench._run(proxy, "mock", items[:2], 1, None)
                replies = await bench._run(proxy, "mock", items, 32, None)
                self.assertTrue(all(r["out_tokens"] == 1 and r["text"] == "7" for r in replies))
                self.assertEqual((await client.get("/_m4/routes")).json(), {a: 151, b: 151})
                self.assertTrue(all(1 < peak < 32 for peak in peaks), peaks)
                self.assertEqual([item[0] for item in payloads[:2]], [0, 1])
                self.assertTrue(all(body["temperature"] == 0 and body["max_tokens"] == 13
                                    for _, body, _ in payloads))

                async with client.stream("POST", "/v1/chat/completions?x=1",
                                         json={"hold": True, "top_p": 0.9}) as r:
                    self.assertEqual(r.headers["content-type"], "text/event-stream")
                    self.assertEqual(r.headers["x-replica"], "0")
                    chunks = r.aiter_raw()
                    self.assertIn(b'"content":"7"', await asyncio.wait_for(anext(chunks), 2))
                    stream_release.set()
                    self.assertIn(b"[DONE]", b"".join([part async for part in chunks]))
                self.assertEqual(payloads[-1], (0, {"hold": True, "top_p": 0.9}, b"x=1"))

                error = await client.post("/v1/chat/completions", json={"fail": True})
                self.assertEqual(error.status_code, 429)
                self.assertEqual(error.json()["error"]["message"], "replica rate limit")
                async with client.stream("POST", "/v1/chat/completions", json={"cancel": True}) as r:
                    self.assertIn(b"data:", await anext(r.aiter_raw()))
                await asyncio.wait_for(cancelled.wait(), 2)
                self.assertEqual((await client.get("/_m4/routes")).json(), {a: 153, b: 152})
                # These are the two public harness calls used by the submission writer.
                bench.gpu_mem_used_mib = lambda: [100, 101]
                summary = await asyncio.to_thread(bench.run_workload, proxy, "mock", items[:8])
                answers = await asyncio.to_thread(bench.run_answers, proxy, "mock", ["question"] * 4)
                self.assertEqual(summary["output_tokens"], 8)
                self.assertEqual(answers, ["7"] * 4)

    async def test_unreachable_replica_returns_502(self):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{unused.getsockname()[1]}"
            async with serve(Router((url,))) as proxy, httpx.AsyncClient() as client:
                response = await client.post(proxy + "/v1/chat/completions", json={})
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["type"], "upstream_error")

    def test_self_contained_notebook_and_decision(self):
        metadata = json.loads((M4 / "kernel-metadata.json").read_text())
        package = json.loads((M4 / metadata["code_file"]).read_text())
        code = {c["id"]: "".join(c["source"]) for c in package["cells"] if c["cell_type"] == "code"}
        for name, source in code.items():
            body = source.split("\n", 1)[1] if source.startswith("%%writefile ") else source
            compile(body, name, "exec")
        self.assertEqual(code["bench"].split("\n", 1)[1].strip(),
                         (ROOT / "results/m2/bench.py").read_text().strip())
        self.assertEqual(code["router"].split("\n", 1)[1] + "\n", (M4 / "router.py").read_text())
        scope = {}
        exec(code["trial"], scope)
        evaluate = scope["evaluate"]
        row = dict(status="complete", requests=300, successes=300, errors=0, ttft_p99_s=1.5,
                   dev_correct=22, output_tok_s=600, gpu0_generation_tokens=110, gpu1_generation_tokens=95,
                   gpu0_routes=150, gpu1_routes=150)
        self.assertTrue(evaluate(row)["passes"])
        for changes in ({"gpu1_generation_tokens": 0}, {"gpu1_routes": 149}, {"ttft_p99_s": 1.501},
                        {"gpu1_generation_tokens": 300}, {"status": "failed"}):
            self.assertFalse(evaluate({**row, **changes})["passes"])


if __name__ == "__main__":
    unittest.main()
