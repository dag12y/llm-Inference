# M5 vLLM optimization

M5 is a standalone copy of the competition starter that embeds its byte-identical `bench.py`, the prior M4 streaming router and the M5 workflow. The notebook ends with the competition's required scaling memo. The M5 kernel and outputs use new names. Historical experiments and the incumbent submission remain available at their original paths. [Competition rules](https://www.kaggle.com/competitions/llm-inference-sprint-2026/rules)

## Experiment ladder

All six required screens use Qwen's pinned 4-bit AWQ checkpoint, FP16 compute and KV, CUDA graphs, prefix caching, chunked prefill, and the stock vLLM 0.34.0 scheduler. The replica baseline uses round-robin dispatch. C32 and all 300 requests are fixed for screening, validation, and submission.

| ID | Configuration | Fresh control |
|---|---|---|
| E0 | AWQ TP2, 2,048 batched tokens | Incumbent configuration |
| E1 | AWQ TP1 ×2, 2,048 batched tokens | E0 |
| E2 | AWQ TP2, 1,024 batched tokens | E0 |
| E3 | AWQ TP2, 512 batched tokens | E0 |
| E4 | AWQ TP1 ×2, 1,024 batched tokens | E1 |
| E5 | AWQ TP1 ×2, 512 batched tokens | E1 |

The installed CLI and the pinned scheduler's token-budget versus sequence-count constraint gate each launch. The pinned source allows a budget below model context length with chunked prefill enabled. The official workload retains full model context. The selected adaptive control is the fastest usable screen that meets the latency and dev thresholds, with fastest usable latency-miss recovery when needed. M5 considers these experiments in order and runs up to two by default. Increase `ADAPTIVE_LIMIT` to allow more when the validation reserve can be maintained. [Pinned scheduler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py)

| ID | Trigger | One change |
|---|---|---|
| A-cap | Overall and opening p99 TTFT reach 1.30 s | Cap a long prefill at 256 per shared step |
| A-route | Best control is replicas with ≥10% per-engine generation-token imbalance, normalized by total tokens | Least-inflight dispatch with round-robin ties and the original two warmup destinations |
| A-seqs | Usable dev-qualified control | Set `max_num_seqs` to 32 for TP2 or 16 per replica |
| A-graphs | Median iteration-token histogram bucket reaches 70% of expected concurrency per engine | Capture additional sizes at 12, 20 and 28, restricting the tested set to ≤32 |
| A-budget | 2,048 wins over every usable smaller budget on the same topology by more than 3%, with p99 ≤1.30 s | Increase to 4,096 batched tokens |
| A-interval | p99 TTFT ≤1.30 s and p99 TPOT exceeds twice median TPOT | Admit prefill every second scheduler step |

The graph trigger uses vLLM's iteration-token histogram, which includes prefill and gives bucketed occupancy rather than exact decode batch sizes. Smaller capture sets also remove graphs for larger mixed batches, so startup savings can come with slower prefill. The 4,096 trial needs AWQ-specific evidence to revisit the earlier scheduler result. The historic replica run's token split was about 44/56 despite equal request counts, which is why A-route uses load evidence. [Historical combined evidence](../../results/combined/combined/20261201T204613226230Z/results.csv)

Archived logs from both TP workers identify `AutoAWQMarlinLinearMethod` and `MarlinLinearKernel` with `TRITON_ATTN`. Changing `awq` to `awq_marlin` aliases to the same AutoAWQ selection in the pinned version. The fallback AWQ kernel is selected for unsupported layers or batch-invariant mode, which changes more than the linear kernel. No alternative checkpoint or kernel override was justified from the available evidence. The same T4 logs list FlexAttention as an alternate selector candidate. Its build and graph behavior are unmeasured here. FlashAttention 2/3/4 and FlashInfer's standard CUDA attention paths require newer hardware. Partial-prefill request-count flags are absent from the archived CLI. The long-prefill threshold and prefill admission interval are exposed, as are graph sizes and eager execution. Eager, FlexAttention, memory utilization and context limits lack supporting evidence for this run. [Pinned AWQ implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py) · [Pinned attention backend matrix](https://docs.vllm.ai/en/v0.34.0/design/attention_backends/)

## Validation and evidence

M5 calls the public starter workload function for every measured attempt. An external CPython return-event observer collects the starter's request results after their timings are calculated. The two sequential warmups are the starter's default. Engine finish counters independently verify completion of both warmups and all timed requests. Official answers are generated immediately after the separate official workload, followed by the 50-question dev check. Candidate outputs must have 200 finite numeric answers with IDs matching the sample schema.

E0 establishes the same-session control. A faster rerun of E0 preserves the incumbent submission. A new configuration's screen, each of its three additional fresh validations, and the separate official measurement must clear 668.1 tok/s, p99 TTFT ≤1.5 s, zero failures and dev ≥22/50. Candidates within one percent of the fastest screen are ordered by dev accuracy, p99 TTFT and throughput. An observed validation failure rejects the candidate. The next finalist can start when the full validation and official reserve still fits. Submission throughput and TTFT are the starter's measured values, while the unrounded p99 must also clear the limit. The projected score is official output tok/s ÷ 30 and depends on Kaggle's hidden guard. Host rerun drift, floating-point effects, and limited dev sample size remain risks.

`results.csv`, `decision.json` and each trial's plan and measurement track the comparison, hypotheses, outcome, validation sample statistics and selection. Request CSVs record TTFT, TPOT, E2E, output-token counts, failures or missing observations, and generation hashes. Dev CSVs record predictions and correctness. Control comparisons retain changed IDs for generation hashes and dev answers. NVML samples VRAM, utilization, clock rates and PCIe traffic. Process CPU times, vLLM queue/prefill/decode totals, iteration histograms, prefix-cache statistics, configuration and startup logs provide profiling evidence. Prometheus deltas include the two warmups. CPU utilization and PCIe traffic are coarse proxies. Setting `ENABLE_KERNEL_PROFILE` adds a separate, unscored PyTorch trace of the selected configuration or the first usable screen after selection, time permitting. It records 100 engine iterations after a 128-iteration delay to inspect launch gaps, graph replay, GPU kernel time and NCCL. CUPTI availability depends on the runtime. SM occupancy needs hardware counters. [Pinned vLLM profiling guide](https://docs.vllm.ai/en/v0.34.0/contributing/profiling/) A hard-killed trial can retain setup logs and its plan without complete request metrics. Kaggle's artifact availability after infrastructure termination depends on its output retention.

Each worker and its servers own a dedicated process group. The notebook supervisor terminates and reaps the group before another attempt. Results are written after each trial, with a ZIP bundle at notebook finalization. Optional C1/C4/C16/C32/C64 sweeps run only after a valid official file is already saved. [TurboQuant compatibility](turboquant.md)

## Reproduce

From the repository root, rebuild the checked-in notebook with `python experiments/m5/build.py`. Local regression tests require Python 3.12+ and the Python packages `pytest httpx numpy pandas nbformat uvicorn prometheus-client`.

```bash
python -m pytest -q experiments/tests
kaggle kernels push -p experiments/m5 --accelerator NvidiaTeslaT4 --timeout 7500
kaggle kernels status dagmyibabe/llm-inference-sprint-m5
kaggle kernels output dagmyibabe/llm-inference-sprint-m5 -p results/m5 --page-size 200 --file-pattern 'm5-evidence-.*[.]zip|^submission[.]csv$'
```

The push command starts a charged T4 ×2 job. Allow roughly **55–95 minutes** of execution for setup, six required screens, up to two adaptive screens, one finalist's three validations and the official build. The prior combined run took about 71 minutes including setup, validation and four sweeps. M5's internal cap is **120 minutes**, shortened by the Dec 3 23:59 EAT cutoff for sessions that start before it. Later sessions retain the full budget for host verification. The Kaggle timeout allows another five minutes for teardown and outputs. Budget about **two session hours** plus queue time. The platform cap of 125 minutes corresponds to **4 hours 10 minutes of T4 GPU capacity**. Run time and whether a fallback finalist fits depend on installation, model download, compilation, and topology. Optional sweeps are disabled by default. Inspect the ZIP and decision before any submission.
