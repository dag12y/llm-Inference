"""CPU protocol regression. Uses memory-backed HTTP streams and fake server lifetimes."""
import asyncio
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import nbformat

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "experiments/m3"


class M3Protocol(unittest.TestCase):
    def test_six_trials_and_failure_accounting(self):
        metadata = json.loads((PACKAGE / "kernel-metadata.json").read_text())
        notebook = nbformat.read(PACKAGE / metadata["code_file"], as_version=4)
        nbformat.validate(notebook)
        cells = {cell.id: cell.source for cell in notebook.cells}
        starter = json.loads((REPO / "llm-inference-sprint-2026-starter.ipynb").read_text())
        self.assertTrue(any("".join(cell["source"]) == cells["bench"] for cell in starter["cells"]))
        self.assertTrue(any("".join(cell["source"]) == cells["submission-writer"] for cell in starter["cells"]))
        for cell in notebook.cells:
            if cell.cell_type == "code":
                body = cell.source.split("\n", 1)[1] if cell.source.startswith("%%writefile") else cell.source
                compile(body, cell.id, "exec")

        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.ExitStack() as mocks:
            bench_file = Path(tmp) / "bench.py"
            bench_file.write_text(cells["bench"].split("\n", 1)[1] + "\n")
            spec = importlib.util.spec_from_file_location("bench", bench_file)
            bench = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bench)
            mocks.enter_context(patch.dict(sys.modules, bench=bench))
            mocks.enter_context(patch.object(bench, "find_data_dir", return_value=REPO / "data"))
            mocks.enter_context(patch("subprocess.check_output", return_value="0, Tesla T4"))
            scope = {"display": lambda *_: None, "version": lambda _: "fixture"}
            exec("import os\nimport sys\nimport subprocess", scope)
            mocks.enter_context(patch.dict(scope["os"].environ, CUDA_VISIBLE_DEVICES="0"))
            exec(cells["inputs"], scope)
            for key in ("workload", "telemetry", "launch"):
                exec(cells[key], scope)
            scope["configs"] = {"A": {"max_num_batched_tokens": 2048}, "B": {"max_num_batched_tokens": 4096}}
            workload, dev = scope["WORKLOAD"], scope["DEV"]
            trace, cache_dirs = [], set()
            active = 0
            transport_client = httpx.AsyncClient

            def start(cmd, log, env):
                self.assertEqual(active, 0)
                self.assertTrue(cache_dirs.isdisjoint(env.values()))
                cache_dirs.update(env.values())
                trace.append({"cmd": cmd, "sessions": [], "active": True, "log": Path(log)})
                Path(log).write_text("compile range (1, 2048)\n")
                return object()

            def stop(proc):
                trace[-1]["active"] = False

            def client(**kwargs):
                requests = []
                trace[-1]["sessions"].append(requests)

                async def respond(request):
                    nonlocal active
                    body = json.loads(request.content)
                    self.assertTrue(trace[-1]["active"])
                    self.assertEqual(body["temperature"], 0.0)
                    self.assertTrue(body["stream"] and body["stream_options"]["include_usage"])
                    requests.append((body["messages"], body["max_tokens"]))
                    position = len(requests)
                    active += 1
                    await asyncio.sleep(0)
                    self.assertLessEqual(active, [1, 32, 16][len(trace[-1]["sessions"]) - 1])
                    active -= 1
                    # One stream fails in B2. The remaining 299 must still be counted.
                    if len(trace) == 4 and len(trace[-1]["sessions"]) == 2 and position == 15:
                        return httpx.Response(503)
                    answer = dev.answer.iloc[position - 1] if len(trace[-1]["sessions"]) == 3 else "1"
                    data = {"choices": [{"delta": {"content": answer}}], "usage": {"completion_tokens": 3}}
                    return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")

                return transport_client(transport=httpx.MockTransport(respond), **kwargs)

            def scrape(*args, **kwargs):
                n = len(trace[-1]["sessions"])
                return httpx.Response(200, request=httpx.Request("GET", scope["URL"] + "/metrics"),
                                      text=f"vllm:prefix_cache_hits_total {n * 9}\nvllm:prefix_cache_queries_total {n * 10}\n")

            for obj, name, value in [(bench, "start_server", start), (bench, "stop_server", stop),
                                     (bench, "gpu_mem_used_mib", lambda: [42, 0]),
                                     (httpx, "AsyncClient", client), (httpx, "get", scrape)]:
                mocks.enter_context(patch.object(obj, name, value))
            scope["socket"] = MagicMock()
            scope["socket"].socket.return_value.__enter__.return_value.connect_ex.return_value = 111
            with contextlib.redirect_stdout(io.StringIO()):
                for key in ("run", "analysis", "submission-writer", "build-submission"):
                    exec(cells[key], scope)
            self.assertEqual(len(trace), 6, scope["trials"])
            self.assertEqual([(r["arm"], r["pair"]) for r in scope["trials"]],
                             [(a, n) for n in (1, 2, 3) for a in "AB"])
            expected = [(r["messages"], r["max_tokens"]) for r in workload]
            for index, trial in enumerate(trace):
                arm = "AB"[index % 2]
                self.assertEqual(trial["cmd"], scope["shlex"].join(scope["COMMANDS"][arm]))
                warm, timed, quality = trial["sessions"]
                self.assertEqual(warm, expected[:2])
                self.assertEqual(timed, expected)
                self.assertEqual(len(quality), 50)
                self.assertTrue(all(cap == 320 for _, cap in quality))
                self.assertFalse(trial["active"])
                folder = scope["ROOT"] / f"{arm}{index // 2 + 1}"
                row = json.loads((folder / "result.json").read_text())
                self.assertEqual(row["dev_correct"], 50)
                self.assertEqual(row["errors"], int(index == 3))
                self.assertEqual(row["prefix_hit_fraction"], 0.9)
                cohorts = json.loads((folder / "cohorts.json").read_text())
                self.assertEqual(cohorts["initial_32"]["errors"], int(index == 3))
                self.assertEqual(cohorts["subsequent_268"]["successes"], 268)
            self.assertFalse(scope["decision"]["advance_B"])
            self.assertFalse(Path("submission.csv").exists())
            # Guard boundaries use unrounded values and fail closed on incomplete trials.
            row = dict(scope["trials"][0], ttft_p99_s=1.5, output_tok_s=300, dev_correct=22)
            self.assertTrue(scope["meets_guards"](row))
            for changes in ({"ttft_p99_s": 1.50001}, {"output_tok_s": 299.99},
                            {"dev_correct": 21}, {"status": "failed"}):
                self.assertFalse(scope["meets_guards"]({**row, **changes}))


if __name__ == "__main__":
    unittest.main()
