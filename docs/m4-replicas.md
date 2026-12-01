# M4 • Independent replicas on two T4s

## M3 result

M3 completed all six launches in 45 min 44 s. The 4,096-token candidate increased full-workload p99 TTFT in every pair. Retain the 2,048-token budget. All runs had zero request errors. Across the six launches, all 114 TTFTs over 1.5 s were among the opening 32 requests of their respective run. Prefix caching and chunked prefill were enabled. The timed prefix-cache hit fraction was 93.148% for every launch, no KV preemptions were recorded and sampled KV occupancy stayed at or below 2.8%. [Full M3 results](../results/m3/m3/20261201T194411110546Z/fresh-runs.csv) · [Cohorts](../results/m3/m3/20261201T194411110546Z/fresh-cohorts.csv) · [Paired deltas](../results/m3/m3/20261201T194411110546Z/paired-B-minus-A.csv) · [Kaggle log](../results/m3/llm-inference-sprint-m3.log)

| Historical M3 trial | Budget | Output tok/s | Full p99 TTFT (s) | Opening 32 p99 (s) | Dev |
|---|---:|---:|---:|---:|---:|
| A1 | 2,048 | 373.17 | 2.192 | 2.193 | 24/50 |
| B1 | 4,096 | 353.21 | 2.334 | 2.334 | 24/50 |
| A2 | 2,048 | 353.08 | 1.903 | 2.367 | 24/50 |
| B2 | 4,096 | 353.20 | 2.333 | 2.334 | 24/50 |
| A3 | 2,048 | 353.68 | 2.166 | 2.389 | 24/50 |
| B3 | 4,096 | 354.90 | 2.384 | 2.384 | 23/50 |

The M3 control means were **360.0 tok/s**, **2.087 s full p99 TTFT** and **2.316 s opening p99 TTFT**. The notebook compares the fresh M4 trials to these historical single-GPU measurements. Run-to-run Kaggle differences may contribute to the observed change.

## Experiment

M4 tests whether two independent FP16 Qwen2.5-1.5B-Instruct replicas can reduce the opening burst per GPU and increase aggregate throughput. Both use vLLM 0.34.0, an explicit 2,048-token budget, prefix caching and chunked prefill. The processes bind to localhost on ports 8001 and 8002 and receive distinct CUDA device masks. The proxy binds to port 8000. POST requests take turns between replicas. Model discovery uses the first replica. The proxy forwards request bodies and response bytes, propagates upstream HTTP errors and closes the upstream stream when the caller disconnects.

Three fresh trials start two engines and a new router per trial. Each trial sends the official two sequential warm-up requests through the router, one per replica, then the 300-request workload at concurrency 32. We run the 50 dev questions afterward. Separate per-replica Prometheus scrapes around the timed pass capture cache and generation counters. The router counts requests per replica. The trial also samples memory and utilization per GPU and writes the raw request timings, opening and later cohort summaries, logs and the comparison to M3.

Every trial must meet p99 TTFT ≤1.5 s, zero request errors, dev ≥22/50 and throughput ≥300 tok/s. The target is ≥600 tok/s. For balance, the notebook checks that each replica received 150 timed requests and generated 40–60% of the combined tokens. This last range is the operational balance threshold for M4. The per-GPU utilization samples help interpret any imbalance. The opt-in submission build starts a fresh stack and uses the starter workload and answer-generation calls through the same endpoint.

## Local validation

Run `python experiments/tests/test_m4.py` with `httpx`, `uvicorn` and `numpy` installed. The tests exercise live mock HTTP servers with the starter client at concurrency 32, verify exact route counts, check forwarding and early streaming, observe upstream cancellation after disconnect and verify error status and body propagation. They also check that the embedded router and starter harness match the local sources.

## Launch after authorization

Allow **40–60 minutes** of Kaggle execution plus queue time. M3 spent about 22 minutes installing dependencies on its run and about 21 minutes on six single-engine startups, timed workloads and dev checks. M4 starts six engines sequentially across three trials and runs three measured workloads. Install times and dual-GPU throughput may vary.

```bash
kaggle kernels push -p experiments/m4 --accelerator NvidiaTeslaT4
kaggle kernels status dagmyibabe/llm-inference-sprint-m4
kaggle kernels output dagmyibabe/llm-inference-sprint-m4 -p results/m4
```
