# megakernel-runtime

Persistent CUDA Transformer Decode Megakernel + Static Barrier/Deadlock Verifier.

Fuses a full Llama-style decode layer (**RMSNorm → QKV + RoPE + KV-cache → GQA Online-Softmax Attention → Out Proj + Residual → RMSNorm → SwiGLU → Down Proj + Residual**) across `L` layers into **one single persistent CUDA kernel launch**, eliminating `~13 * L` sequential host kernel launches per decode step.

## Architecture

| Component | Path | Purpose |
|---|---|---|
| Persistent Megakernel | `csrc/megakernel.cu` | 1-launch persistent decode kernel with on-device atomic work-queue (`stage_cursors`) and monotonic release-acquire inter-CTA grid barriers (`grid_barrier_sync`) — runs on `sm_75` (T4) / `sm_80` (A100) / `sm_89` (L4) / `sm_90` (H100) without cooperative-launch constraints |
| Multi-Kernel Baseline | `csrc/baseline_kernels.cu` | Exact same math split into 13 sequential CUDA kernel launches per layer for apples-to-apples latency comparison |
| Static Barrier Verifier | `src/megakernel_verifier/` | Recursive-descent CUDA `.cu`/`.cuh` parser + abstract-interpretation & explicit-state verifier checking uniform `__syncthreads()`, inter-CTA arrival balance, monotonic stage targets, and `__threadfence()` release-acquire ordering |
| Colab GPU Benchmark | `notebooks/megakernel_colab_bench.ipynb` | Self-contained Google Colab notebook: auto-detects GPU arch, runs static verifier, compiles with `nvcc -O3`, checks FP32 parity vs PyTorch, and benchmarks 1-layer & 16-layer decode latency (µs) vs PyTorch eager, `torch.compile`, and multi-kernel CUDA |

## Quickstart

```bash
# Run static verifier + unit tests (CPU)
make verify
make test

# Compile shared library on a CUDA GPU (set ARCH=sm_75|sm_80|sm_89|sm_90)
make build-cuda ARCH=sm_89
```

## Static Verifier Coverage

Verified on real `.cu` sources (`csrc/megakernel.cu`, `csrc/baseline_kernels.cu`, and 6 seeded buggy kernels in `tests/buggy_kernels/`):

- `CTA_DIVERGENT_SYNCTHREADS` — thread-varying `if` around `__syncthreads()`
- `CTA_DIVERGENT_LOOP_BARRIER` — thread-varying loop trip count around `__syncthreads()`
- `GRID_BARRIER_UNDERFLOW` — block-divergent arrival or early return before grid barrier
- `GRID_BARRIER_OVERFLOW` — unguarded or duplicate `atomicAdd` before spin-wait
- `GRID_BARRIER_NON_MONOTONIC_TARGET` — static spin-wait target inside multi-stage loop
- `GRID_BARRIER_MISSING_RELEASE_FENCE` — inter-CTA arrival without preceding `__threadfence()`

Result: **100% precision (6/6 TP, 0 FP) and 100% recall (6/6 TP, 0 FN)**; `csrc/megakernel.cu` passes with 7 verified task-graph stages and 23 checked `__syncthreads()` sites.
