## Theoretical Predictions Before Measurement

### Verified model and workload

Qwen2.5-1.5B-Instruct has approximately 1.54 billion parameters, 28 layers, 12 query heads and 2 key/value (KV) heads. Its hidden width of 1,536 gives a head dimension of 1,536 / 12 = 128. The starter loads FP16 weights on one T4 for the baseline. [Model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Model configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json)

All 300 requests in `data/workload.jsonl` contain the same system message followed by one user message. Their output caps range from 32 to 512 tokens and sum to 57,152. The starter runs the first 40 requests at concurrency 1 for the baseline and the full workload at concurrency 32 for scoring.

The counts below use the official tokenizer on CPU. For each complete prompt, the baseline renders `tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` and counts `len(tok(prompt).input_ids)`. This includes role markers and the assistant generation prefix. [Tokenizer and chat template revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

| Input counted across 300 requests | Min tokens | Median tokens | Max tokens |
| --- | ---: | ---: | ---: |
| System message content | 1,436 | 1,436 | 1,436 |
| User message content | 4 | 15 | 561 |
| Complete prompt sent to prefill | 1,453 | 1,464 | 2,010 |

### Assumptions and calculations

Each estimate covers one T4 holding one unsharded FP16 replica. GB and GB/s use decimal bytes (1 GB = 10⁹ bytes). KiB and GiB use binary bytes (2¹⁰ and 2³⁰ bytes respectively).

1. **Weight memory.** At 2 bytes per parameter, 1.54 × 10⁹ × 2 ≈ **3.08 GB** (2.87 GiB) for weights alone.
2. **KV cache per resident token.** Each layer stores a key and a value for each KV head. At FP16 precision this costs 2 × 28 layers × 2 KV heads × 128 elements × 2 bytes = **28,672 bytes (28 KiB) per token**, before allocator overhead.
3. **KV capacity.** Assume 15.6 GB of GPU memory, a 90% utilization budget and 1.5 GB of non-weight runtime overhead. The KV budget is 0.90 × 15.6 − 3.08 − 1.5 = 9.46 GB. Dividing 9.46 × 10⁹ bytes by 28,672 bytes/token gives **about 330,000 resident token slots** across all sequences. Runtime allocations and rounding to cache blocks can reduce this count.
4. **Batch-1 decode.** Assume each decode step streams the weights once at 320 GB/s to generate one token. The weight-bandwidth ceiling is 320 GB/s ÷ 3.08 GB/token ≈ **104 tokens/s**, or 9.63 ms/token. KV traffic, kernel launches and bandwidth below peak can all slow decode.
5. **Uncached prefill.** Use the dense forward-pass approximation of two FLOPs per parameter per input token, counting a multiply-add as two FLOPs. At 40% of a 65 TFLOP/s FP16 peak, effective compute is 26 TFLOP/s. For 1,500 input tokens the estimate is (2 × 1.54 × 10⁹ × 1,500) / (26 × 10¹²) ≈ **178 ms**. Substituting the verified median of 1,464 tokens gives **173 ms**. Both estimates omit explicit attention-score work and assume the entire shared prefix needs processing.
6. **Roofline.** Peak compute divided by peak bandwidth gives (65 × 10¹² FLOP/s) / (320 × 10⁹ bytes/s) ≈ **203 FLOPs/byte**. Counting only weight traffic, batch-1 decode does about 1 FLOP/byte. Reusing those weights across 1,500 prompt tokens gives about 1,500 FLOPs/byte for prefill. These fall on opposite sides of the ridge, predicting **memory-bound batch-1 decode** and **compute-bound prefill** for the dominant dense matrix operations. Activation and KV traffic lower actual arithmetic intensity.

### Predicted versus measured

| Quantity | Prediction | Measured |
| --- | --- | --- |
| FP16 weight memory per GPU | 3.08 GB | 3.08743 GB of HF parameter tensors (+0.24%) |
| FP16 KV bytes per resident token | 28,672 bytes | 28,672 bytes in HF KV tensors (exact match) |
| KV capacity per GPU | ≈330,000 token slots | 348,160 vLLM slots (+5.50%) |
| Batch-1 decode | ≤104 tokens/s under the bandwidth model | Reciprocal median TPOT gave HF 35.70–35.73 and vLLM 59.62–59.81 tokens/s |
| Uncached prefill | 178 ms at 1,500 tokens · 173 ms at 1,464 | HF median 242.710 ms at 1,464 tokens (+40.3%). The 1,500-token case was unmeasured. |
| Roofline ridge and limiting resource | 203 FLOPs/byte · prefill compute · batch-1 decode memory | GEMV accounted for 76.3% of HF decode kernel time. Achieved arithmetic intensity and the prefill limiting resource remain unmeasured. |

The M2 report gives the timing protocol, percentage comparisons, scope of the profiler evidence and links to the underlying files. [M2 evidence and M3 hypothesis](m3-scheduler-budget.md)

For comparison, the engine's weight allocation and KV block count describe memory components. The harness reports peak **total** VRAM across GPUs in MiB. Its batch-1 `tpot_p50_ms` can be compared with 9.63 ms/token. Workload throughput includes prefill and concurrent requests, and TTFT includes queueing and serving overhead. An isolated prefill timing and a kernel profile would test the prefill and roofline predictions directly.
