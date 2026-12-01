"""CPU regression checks for the combined notebook's decisions and packaging."""
import dataclasses
import json
import math
import re
import os
import signal
import subprocess
import threading
from contextlib import contextmanager, suppress
from types import SimpleNamespace
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
from build_combined import build


class AdaptivePlanTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        notebook = json.loads(build())
        self.code = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
        self.scope = dict(vars(dataclasses), __name__=__name__, math=math, sys=sys, json=json,
                          MODEL="Qwen/Qwen2.5-1.5B-Instruct", URL="http://localhost:8000",
                          REPLICA_URLS=("http://localhost:8001", "http://localhost:8002"),
                          ROOT=self.root, ENABLE_SPECULATION=True, FINAL_RESERVE=3000, ATTEMPT_SECONDS=600,
                          display=lambda _: None, save_json=lambda path, obj: path.write_text(json.dumps(obj)),
                          time=time, re=re, help_text="--speculative-config")
        exec(self.code["adaptive"], self.scope)

    def run_script(self, overrides):
        calls = []

        def attempt(ledger, name, phase, config, prediction, control=None, **kwargs):
            calls.append((name, phase, config, control and control["id"], kwargs))
            self.assertTrue(prediction)
            result = {"id": name, "status": "complete", "config": dataclasses.asdict(config),
                      "concurrency": kwargs.get("concurrency", 32), "successes": 300, "errors": 0,
                      "ttft_p99_s": 1.1, "output_tok_s": 650, "dev_correct": 24}
            result.update(overrides.get(name, {}))
            ledger.append(result)
            return result

        def record(folder, row, ledger):
            ledger.append(row)

        self.scope.update(run_attempt=attempt, write_record=record, pd=SimpleNamespace(DataFrame=list))
        self.scope["adaptive_run"]()
        return calls, json.loads((self.root / "decision.json").read_text())

    def test_failure_falls_back_and_runs_one_change_screens(self):
        calls, decision = self.run_script({
            "tp2-2048": {"output_tok_s": 700},
            "budget-1024": {"output_tok_s": 710},
            "prefix-off": {"ttft_p99_s": 1.9},
            "awq": {"status": "failed"},
            "ngram": {"status": "unsupported"},
            "validate-budget-1024-1": {"ttft_p99_s": 1.51},
            "official-tp2-2048": {"valid_export": True},
        })
        self.assertEqual([c[0] for c in calls[:6]],
                         ["replicas-2048", "tp2-2048", "budget-1024", "prefix-off", "awq", "ngram"])
        configs = {c[0]: c[2] for c in calls}
        for name, field in [("tp2-2048", "architecture"), ("budget-1024", "tokens"), ("prefix-off", "prefix"),
                            ("awq", "awq"), ("ngram", "ngram")]:
            attempt = next(c for c in calls if c[0] == name)
            fields = dataclasses.asdict(configs[attempt[3]])
            self.assertEqual([k for k, v in dataclasses.asdict(attempt[2]).items() if fields[k] != v], [field])
        self.assertEqual(decision["selection"]["screen"], "tp2-2048")
        self.assertTrue(decision["selection"]["three_fresh_passes"])
        self.assertEqual([c[4]["concurrency"] for c in calls if c[1] == "sweep"], [1, 4, 16, 64])
        self.assertEqual(calls[-1][1], "submission")

    def test_budget_skip_retains_official_and_reports_partial_validation(self):
        overrides = {k: {"status": "skipped"} for k in
                     ("tp2-2048", "budget-1024", "prefix-off", "awq", "ngram", "validate-replicas-2048-2",
                      *(f"sweep-replicas-2048-c{n}" for n in (1, 4, 16, 64)))}
        overrides["official-replicas-2048"] = {"valid_export": True}
        calls, decision = self.run_script(overrides)
        self.assertEqual(calls[-1][1], "submission")
        self.assertTrue(decision["valid_export"])
        self.assertFalse(decision["selection"]["three_fresh_passes"])
        self.assertEqual(decision["selection"]["fresh_validation_passes"], ["validate-replicas-2048-1"])

    def test_no_pass_prefers_latency_rescue_and_omits_submission(self):
        calls, decision = self.run_script({name: {"ttft_p99_s": 2} for name in
            ("replicas-2048", "tp2-2048", "budget-1024", "prefix-off", "latency-prefill-cap", "awq")})
        self.assertEqual([c[0] for c in calls[-2:]], ["latency-prefill-cap", "awq"])
        self.assertFalse(decision["valid_export"])

    def test_unsupported_and_budget_are_saved_before_any_launch(self):
        def record(folder, row, ledger):
            ledger.append(row)
            return row
        self.scope.update(DEADLINE=time.monotonic() + 30, write_record=record)
        attempt, config = self.scope["run_attempt"], self.scope["Config"]
        for slug, cfg, expected in [("off", config(prefix=False), "unsupported"), ("short", config(), "skipped")]:
            row = attempt([], slug, "screen", cfg, "Prediction before launch")
            self.assertEqual(row["status"], expected)
            self.assertEqual(json.loads((self.root / slug / "plan.json").read_text())["prediction"],
                             "Prediction before launch")

    def test_official_metrics_guard_preserves_measurement(self):
        bench = SimpleNamespace(run_workload=lambda *_args, **_kwargs: {"ttft_p99_s": 1.501, "output_tok_s": 650})
        self.scope.update(bench=bench, WORKLOAD=[])
        with patch.object(Path, "replace", side_effect=AssertionError("CSV must stay unpublished")):
            result = self.scope["official_build"](self.root)
        self.assertFalse(result["valid_export"])
        self.assertTrue((self.root / "official-metrics.json").exists())

    def test_lifecycle_reaps_processes_on_error_and_deadline(self):
        proc_list = []
        self.scope.update(os=os, signal=signal, threading=threading, subprocess=subprocess,
                          socket=SimpleNamespace(), tempfile=tempfile, suppress=suppress,
                          contextmanager=contextmanager, Path=Path)
        exec(self.code["stack"], self.scope)

        @contextmanager
        def socket():
            yield SimpleNamespace(connect_ex=lambda _: 111)

        self.scope["socket"].socket = socket
        self.scope["wait_ready"] = lambda url, procs, tag, deadline: proc_list.append(procs[-1])
        commands = [("fixture", [sys.executable, "-c", "import time; time.sleep(20)"], "", self.scope["URL"])]
        (self.root / "error").mkdir()
        (self.root / "deadline").mkdir()
        with self.assertRaisesRegex(ValueError, "fixture error"):
            with self.scope["serving"](self.root / "error", commands, time.monotonic() + 4):
                raise ValueError("fixture error")
        self.assertIsNotNone(proc_list[-1].poll())
        with self.scope["serving"](self.root / "deadline", commands, time.monotonic() + 0.5):
            self.assertEqual(proc_list[-1].wait(timeout=3), -signal.SIGKILL)

    def test_notebook_matches_builder_and_starter(self):
        file = EXPERIMENTS / "combined/inference-sprint-combined.ipynb"
        self.assertEqual(file.read_text(), build())
        for name, code in self.code.items():
            compile(code.split("\n", 1)[1] if code.startswith("%%writefile ") else code, name, "exec")
        self.assertEqual(self.code["router"].split("\n", 1)[1].rstrip() + "\n",
                         (EXPERIMENTS / "m4/router.py").read_text())
        self.assertEqual(self.code["bench"].split("\n", 1)[1].rstrip() + "\n",
                         (EXPERIMENTS.parent / "results/m2/bench.py").read_text())
        config = self.scope["Config"]
        stack = self.scope["stack_commands"]
        self.assertEqual([process[2] for process in stack(config())], ["0", "1", ""])
        tp = stack(config(architecture="tp2", awq=True, prefix=False, ngram=True))
        self.assertEqual(tp[0][2], "0,1")
        for flag in ("--tensor-parallel-size", "--served-model-name", "--disable-prefix-caching", "--speculative-config"):
            self.assertIn(flag, tp[0][1])


if __name__ == "__main__":
    unittest.main()
