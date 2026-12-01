# Combined adaptive optimization and final validation

Run All screens the candidates, validates the finalists, sweeps concurrency and builds the official CSV when a configuration qualifies. The separate M4 kernel remains the stable replica-only fallback. The combined notebook embeds the original benchmark harness and the M4 router. Its builder reads the M4 benchmark, telemetry and process lifecycle cells and adapts the combined copy for TP2 and time limits. [Combined notebook](../experiments/combined/inference-sprint-combined.ipynb) · [Stable M4 notebook](../experiments/m4/inference-sprint-m4.ipynb) · [Builder](../experiments/build_combined.py)

## Experiments

| Stage | Fresh control | One change |
|---|---|---|
| Architecture | M4-style FP16 replicas at 2,048 tokens | Tensor parallel size 2 on the same two T4s |
| Scheduler | Better measured architecture at 2,048 | Set the budget to 1,024 |
| Prefix | Better scheduler result with prefix caching enabled | Disable prefix caching |
| Latency recovery, if needed | Fastest usable result by p99 | Cap one prefill at 256 tokens per iteration |
| Quantization | Best result so far | Serve Qwen's 4-bit AWQ checkpoint with FP16 activations and the same API model name |
| Speculation, if eligible | Best qualifying result so far | Propose three n-gram tokens per step with a maximum lookup window of four |

Each screen uses a fresh server stack, two sequential starter warm-ups, all 300 requests at concurrency 32 and the 50-question dev check. A qualifying screen needs zero errors, p99 TTFT ≤1.5 s, ≥300 output tok/s and ≥22 correct dev answers. The preferred target is 600 tok/s. Among qualifying results, throughput ranks first. Until any result qualifies, usable screens rank by p99 TTFT. The 4,096-token setting remains rejected based on M3. Checkpoint revisions are fixed and snapshots are shared through the Hugging Face cache. No extra requests are sent to prime KV caches. [M3 result](m4-replicas.md) · [Qwen AWQ checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-AWQ/commit/a298116d06e0f244ab0e6cbd41cd533a642c9e71) · [Pinned AWQ support](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/__init__.py#L143-L146) · [Pinned n-gram settings](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/speculative.py#L516-L522)

Each attempt writes its configuration, prediction and control before launch. The notebook retains server logs, per-request timings, per-engine cache and generation counters, per-GPU samples, dev results and a running CSV ledger. The official round measures with the original public harness and writes the 200 answers only if that measurement clears latency and throughput. Hidden accuracy is assessed by the competition. All files save locally as notebook outputs.

## Deadline behavior

The budget starts before dependency installation and defaults to 180 minutes, with a 50-minute reserve for later stages at the default settings. Each standard attempt gets up to 10 minutes and the serial sweep gets up to 15. Startup or benchmark failures have their own result rows and logs. Process-group cleanup covers replicas, router and TP workers. The deadline watchdog closes server connections so in-flight requests can return if the budget expires.

A screen finalist normally needs three additional fresh passes. A failed repeat rejects that configuration and the next qualifying screen can be tried. Under time pressure, the sweep at 1, 4, 16 and 64 yields to the official CSV. The notebook can build from a qualifying screen with fewer than three completed repeats if all attempted repeats passed. The decision records the exact repeat count and whether the official build reached 600 tok/s. If no qualifying candidate yields a passing official run with 200 numeric answers, the decision records the outcome.

## Validation and launch

Run `python experiments/build_combined.py` after changing the workflow source, then run `python experiments/tests/test_combined.py`. The existing M4 tests cover live mock servers and the starter client.

Plan for **90–150 minutes** of execution with the full sequence and one finalist, plus Kaggle queue time. The configurable 180-minute budget can accommodate additional tuning or fallback validation. Reserve up to **3 hours of Kaggle T4 ×2 accelerator-session quota**, equivalent to **6 T4 GPU-hours** of capacity. The estimate depends on installation, model loading, compilation and which candidates converge. M3 took about 46 minutes including installation. [M3 execution log](../results/m3/llm-inference-sprint-m3.log) · [Combined kernel metadata](../experiments/combined/kernel-metadata.json)

From the repository root, the first command uploads and starts the combined GPU run. The tool timeout allows final artifact export after the notebook's internal budget.

```bash
kaggle kernels push -p experiments/combined --accelerator NvidiaTeslaT4 --timeout 11100
kaggle kernels status dagmyibabe/llm-inference-sprint-combined
kaggle kernels output dagmyibabe/llm-inference-sprint-combined -p results/combined --page-size 200
```
