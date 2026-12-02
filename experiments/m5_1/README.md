# M5.1 — Final vLLM Optimization & AWQ Replica Repair

Standalone Kaggle T4 ×2 experiment reusing M5's verified harness and telemetry stack with:

1. **Router subprocess repair (`m5_1_router.py`, `workflow.py`, `worker.py`)**: passes `--app-dir`, `cwd`, and `PYTHONPATH` pointing to the extracted runtime directory so `uvicorn` reliably imports `m5_1_router:app` from any working directory.
2. **Router preflight (`preflight_router`)**: validates router startup and `GET /health` on an ephemeral port before loading any GPU engines.
3. **Control eligibility (`candidate_order`)**: removes the M5 `E0` exclusion so `R0` remains eligible for 3-run validation and official export when exceeding the `679.5 tok/s` M5 incumbent.
4. **M5.1 experiment ladder (`R0`–`R5` + adaptive)**:
   - `R0`: AWQ TP2, budget 2048 (control)
   - `R1`: AWQ independent replicas, budget 2048
   - `R2`: AWQ independent replicas, budget 1024
   - `R3`: AWQ independent replicas, budget 512
   - `R4`: AWQ TP2, dense CUDA graph capture sizes `(1, 2, 4, 8, 12, 16, 20, 24, 28, 32)`
   - `R5`: AWQ TP2, 256-token per-request prefill cap
   - Adaptive (`ADAPTIVE_LIMIT = 2`): `A-route` (`least_inflight`), `A-budget` (4096), `A-graphs`, `A-cap`, `A-seqs`, `A-interval`, deduplicated against already-tested configs.
