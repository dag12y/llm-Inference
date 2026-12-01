# M3 • Scheduler token budget on one T4

## M2 evidence

M2 ran Qwen2.5-1.5B-Instruct in FP16 on GPU 0 of a two-T4 allocation. Both dev checks scored 24/50. All 760 timed requests in the six instrumented passes completed. The fresh submission file contained 200 test answers. Its 364.2 output tok/s equaled 12.14× the official 30 tok/s baseline, but its 2.244 s p99 TTFT exceeded the 1.5 s guard. Hidden accuracy is unknown. [Execution log](../results/m2/llm-inference-sprint-m2.log) · [GPU snapshots](../results/m2/m2/gpu_memory.csv) · [Submission](../results/m2/submission.csv)

| Workload | Output tok/s | TTFT p99 (s) | TPOT p50 (ms) | Peak MiB |
|---|---:|---:|---:|---:|
| HF, first 40 serial, two passes | 30.66 / 30.73 | 0.433 / 0.437 | 28.01 / 27.99 | 3,573 |
| Default vLLM, first 40 serial, after full-workload replay | 55.78 / 55.75 | 0.092 / 0.092 | 16.72 / 16.77 | 13,507 |
| Default vLLM, 300 at concurrency 32, first pass | 368.48 | 2.249 | 76.32 | 13,507 |
| Same process, 300 at concurrency 32, replay | 436.21 | 1.077 | 64.63 | 13,507 |
| Fresh submission server, 300 at concurrency 32 | 364.20 | 2.244 | 77.80 | 13,577 |

All 18 first-pass TTFTs above 1.5 s belonged to req-014 through req-031. The remaining 268 requests peaked at 0.9714 s. vLLM V1 0.34.0 used Triton attention, prefix caching and chunked prefill. Full-workload cache hit readings reached 94.9% on replay, sampled KV utilization peaked at 2.7%, and the server logged early Triton JIT compilation. These observations motivate a scheduler experiment. They do not establish how much of the first wave was spent on compilation, queueing or prefill. [Request rows](../results/m2/m2/vllm_c32_pass1.csv) · [Run summaries](../results/m2/results.csv) · [Engine log](../results/m2/server_vllm_default.log)

## M1 predictions checked against M2

| Quantity | M1 | M2 | Interpretation |
|---|---|---|---|
| Weight memory | 3.08 GB | 3,087,428,608 parameter bytes | +0.24%, consistent with the rounded parameter count. The engine reported 2.98 GiB for model loading. |
| KV bytes per token | 28,672 | 28,672 HF tensor bytes/token | Exact agreement for tensor payload. |
| KV capacity | ~330,000 slots | 348,160 slots, 5,440 blocks | +5.50%. The engine profiled runtime allocations and used a 1.0 utilization target. M1 assumed 0.9. The final cache occupied 9.30 GiB. |
| Serial decode | 104 tok/s ceiling | HF 35.70–35.73, vLLM 59.62–59.81 tok/s | Reciprocal median TPOT was ~65.7% and ~42.5–42.7% below the ideal weight-streaming ceiling. Attention, kernel launches and serving also cost time. |
| Uncached prefill | 173 ms at 1,464 tokens, 178 ms at 1,500 | 242.710 ms HF median at 1,464 | +40.3% at the matched length. Dense-model implied compute was 18.58 TFLOP/s versus 26 assumed. No isolated 1,500-token or vLLM timing was collected. |
| Roofline | 203 FLOPs/byte ridge, memory-bound batch-1 decode and compute-bound dense prefill | GEMV kernels took 54.051 of 70.827 ms of HF kernel time across four decode steps | Consistent with the decode hypothesis. Prefill has elapsed timing only. Neither achieved arithmetic intensity nor bandwidth saturation was measured. |

[Original M1 calculations](predictions.md) · [HF profile](../results/m2/m2/hf_profile.json) · [Operator table](../results/m2/m2/hf_decode_operators.txt) · [Chrome trace](../results/m2/m2/hf_decode_trace.json) · [KV block allocation](../results/m2/server_vllm_default.log)

## M3 hypothesis recorded before measurement

Doubling the per-iteration token budget from 2,048 to 4,096 may let more of the opening 32 requests complete their residual prefill in fewer iterations. We expect lower opening-wave and whole-workload p99 TTFT. Longer iterations could worsen TPOT or throughput. A passing replay alone would leave fresh-server readiness unresolved. The pinned API-server defaults for this GPU class are 2,048 batched tokens and 256 sequences. M2 logged a compiled range ending at 2,048. The M3 preflight resolves both actual commands on the Kaggle hardware before measurement. [v0.34.0 batch defaults](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L2903-L2912) · [Supported scheduler flag](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1687-L1699)

Run A1, B1, A2, B2, A3, B3 in that order. Each trial gets a new engine and private compiler cache directories. Model downloads may be reused. Each engine receives exactly the starter's first two requests sequentially before the single timed pass over all 300 at concurrency 32. Score all 50 dev questions after timing. There is no warm-cache replay in M3. Retain every trial, including failures. Use unrounded metrics for guards.

Advance B only if every candidate trial has p99 TTFT ≤1.5 s, 300 successes, zero workload errors, ≥22 correct dev answers and ≥300 output tok/s. Report separately whether every trial exceeds 364.2 tok/s. Compare paired opening-wave and subsequent-268 latency, TPOT and throughput against A. A failed launch or incomplete dev check cannot qualify.

## Launch after authorization

Run from the repository root. The first command uploads the M3 notebook and starts the experiment on Kaggle.

```bash
kaggle kernels push -p experiments/m3 --accelerator NvidiaTeslaT4
kaggle kernels status dagmyibabe/llm-inference-sprint-m3
kaggle kernels output dagmyibabe/llm-inference-sprint-m3 -p results/m3
```

Allow approximately **25–40 minutes** of notebook execution, plus Kaggle queue time. M2 took about 4.5 minutes to set up, 83–120 seconds per vLLM startup, and 64–65 seconds per fresh workload. M3 adds six dev checks, the config probe and compilation in each fresh cache. The candidate runtime remains unmeasured. [M2 execution timestamps](../results/m2/llm-inference-sprint-m2.log)

The self-contained [M3 notebook](../experiments/m3/inference-sprint-m3.ipynb) writes one report directory per invocation. Each trial retains its command, log, telemetry, request rows, dev results and status. The final cell compares all planned trials. The starter submission writer is available in an opt-in cell for a later authorized build using an eligible configuration.

## Local validation

With the competition files in `data/` and Python packages `nbformat`, `numpy`, `pandas`, `httpx` and `prometheus-client` installed, run `python experiments/tests/test_m3.py`. The CPU test validates the notebook schema and cell syntax, compares the harness and final writer with the starter, and exercises six simulated server lifetimes. A simulated HTTP failure in B2 checks request retention, cohort counts and the all-runs decision.
