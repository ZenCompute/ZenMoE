# ZenMoE

**Unified SM120 NVFP4 SwiGLU MoE CUDA kernels (exact-W4A16 decode + fused NVFP4 1L/2L prefill) for NVIDIA Blackwell RTX GPUs (SM120 / SM121)** — with drop-in integration for [SGLang](https://github.com/sgl-project/sglang) (upstream PR: [sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)).

ZenMoE operates **in-place on canonical FlashInfer-CUTLASS / ModelOpt NVFP4 weights (zero weight duplication, 23.47 GB VRAM on RTX 5090)** and resolves the SM120 prefill-vs-decode trade-off on `RadixArk/Qwen4-35B-A3B-NVFP4` (`E=256, top_k=8, H=2048, I=512`):

- **4.60× faster 32K MoE prefill vs Marlin** and **1.52× faster vs FlashInfer CUTLASS (`+fused_finalize`)** inside SGLang (`394.5 ms → 85.8 ms`, **`536 µs`/layer = `769 TFLOPS` end-to-end**).
- **Zero decode regression — beats both Marlin and CUTLASS**: `bs=1` decode is **`+10.0% to +11.1%` faster than `flashinfer_cutlass`** (fixing its `-8.2% to -9.1%` decode regression) and **`+1.3% to +3.6%` faster than Marlin** (`16.1 µs` DRAM-cold at `T=1`, **17.3× vs Marlin**, **11.1× vs CUTLASS**).
- **Combined with [ZenQSA](https://github.com/ZenCompute/ZenQSA) ([sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960))**: cuts end-to-end TTFT on RTX 5090 by **`-29.8%` at 8K (`1.42×`)**, **`-27.9%` at 32K (`-470 ms`, `1.39×`)**, **`-26.5%` at 64K (`-903 ms`, `1.36×`)**, and **`-24.1%` at 128K (`-1.69 s`, `1.32×`)**, while keeping **100% Needle-in-a-Haystack (13/13, 32K–128K)** and **94.31% (1244/1319) full GSM8K** (vs `93.78%` baseline).

---

## Key Ideas & Architecture

Both regimes share the exact same canonical NVFP4 weight tensors (`w13 [256, 1024, 1024]`, `w13_sf`, `w2 [256, 2048, 256]`, `w2_sf` with `128×4` swizzled UE4M3 block scales):

1. **Low-M Decode / Verify (`T <= 16`) — Exact W4A16, Zero Weight Duplication, Zero Spills**:
   - Dequantizes canonical NVFP4 weights on-the-fly via SM120's native `cvt.rn.f16x2.e2m1x2` and multiplies directly with BF16/FP32 activations (`0.265%` rel L2 error, `cos = 0.999997` vs FP32 reference).
   - Dedicated zero-routing `T=1` 2-kernel path (`56–59` regs, `0` spills) + warp-specialized `T=2..16` path with dropped-route (`expert_id < 0`) protection and deterministic fixed-order top-k reduction (CUDA-graph safe).
   - Reaches **877–1,084 GB/s** DRAM-cold on GDDR7 (`16.1 µs` at `T=1`, `94.4 µs` at `T=8`, `163.3 µs` at `T=16`).

2. **Medium/Large-M Prefill (`T > 16`) — Fully Fused Native SM120 `m16n8k64` NVFP4 Grouped GEMM**:
   - **Single-pass prologue**: Overlaps 32-CTA parallel routing histogram with per-token dynamic UE4M3 FP4 activation quantization and output zeroing.
   - **Fused GEMM1 + SwiGLU + NVFP4 intermediate requantization (`gemm1_swiglu_quant_kernel`)**: Native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, `BM=128/64, BK=128`, 2–3 stage `cp.async`, `ldmatrix.x4`, 2 CTAs/SM, 0 spills — eliminates `expandInputRows`, `doActivation`, and the `134 MB` BF16 intermediate round-trip.
   - **Fused GEMM2 + vectorized scatter-reduce (`gemm2_reduce_kernel`)**: Accumulates directly into the BF16 output via `red.global.add.noftz.bf16x2`, eliminating `finalizeMoeRouting` and `67 MB` of FP32 intermediate staging.
   - **Dual precision modes**:
     - **Mode 1 (`mode=1`, Dynamic Per-Row `W4A4-1L`)**: Standalone Layer 0 `T=8192`: **`597.4 µs` (`690.2 TFLOPS`)** — `4.58×` vs Marlin, `2.05×` vs CUTLASS-tuned, `1.71×` vs CUTLASS+fused_finalize, `1.40×` vs `b12x_fp4`.
     - **Mode 2 (`mode=2`, [ZenMargin](https://github.com/ZenCompute/ZenMargin) `W4A4-2L`)**: Residual 2-limb NVFP4 activation decomposition with zero extra weight copy and zero extra accumulator registers. Cuts activation quantization rel L2 error by **10×** (`13.98% → 1.34%` even under 2% 10× heavy-tail outliers) at parity with single-limb CUTLASS TTFT (`1,276 ms`) while `+11%` faster on decode.

---

## Benchmarks on NVIDIA GeForce RTX 5090 (32 GB)

### 1. Same-Machine 5-Arm End-to-End SGLang Benchmark (`RadixArk/Qwen4-35B-A3B-NVFP4`)

Identical server flags across all 5 runs (`--ple-offload-embedding --mem-fraction-static 0.86 --context-length 140000 --max-total-tokens 140000 --disable-radix-cache --chunked-prefill-size 8192 --max-running-requests 32 --cuda-graph-backend-prefill=disabled`):

| Metric | 1. Pure Baseline (`QSA=0, Marlin`) | 2. + ZenQSA (`QSA=1, Marlin`) | 3. + ZenQSA + CUTLASS (`cutlass+fusedfin`) | 4. + ZenQSA + **ZenMoE Mode 2** (`2L + W4A16 dec`) | 5. + ZenQSA + **ZenMoE Mode 1** (`1L + W4A16 dec`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Model Weights VRAM** | `23.37 GB` | `23.37 GB` | `23.47 GB` | `23.47 GB` | **`23.47 GB`** |
| **32K Total GPU Time (Prof)** | `1,663.8 ms` | `1,513.1 ms` | `1,234.8 ms` | `1,249.8 ms` | **`1,189.9 ms` (`-28.5%`)** |
| **32K MoE GPU Time (Prof)** | `394.5 ms` (`23.7%`) | `394.6 ms` (`26.1%`) | `130.4 ms` (`10.6%`) | `143.5 ms` (`11.5%`, `2.75×`) | **`85.8 ms` (`7.21%`, `4.60×` vs Marlin, `1.52×` vs CUTLASS)** |
| **8K TTFT (median)** | `416.7 ms` | `372.4 ms` (`-10.6%`) | `308.6 ms` (`-25.9%`) | `309.3 ms` (`-25.8%`) | **`292.6 ms` (`-29.8%` / `1.42×`)** |
| **32K TTFT (median)** | `1,682.2 ms` | `1,532.4 ms` (`-8.9%`) | `1,276.4 ms` (`-24.1%`) | `1,276.4 ms` (`-24.1%`) | **`1,212.3 ms` (`-27.9%` / `-470 ms` / `1.39×`)** |
| **64K TTFT (median)** | `3,410.3 ms` | `3,154.3 ms` (`-7.5%`) | `2,642.9 ms` (`-22.5%`) | `2,631.8 ms` (`-22.8%`) | **`2,507.2 ms` (`-26.5%` / `-903 ms` / `1.36×`)** |
| **128K TTFT (median)** | `7,017.5 ms` | `6,625.9 ms` (`-5.6%`) | `5,607.6 ms` (`-20.1%`) | `5,584.6 ms` (`-20.4%`) | **`5,328.3 ms` (`-24.1%` / `-1.69 s` / `1.32×`)** |
| **`bs=1` Decode @ 2K** | `5.40 ms` (`185.2 t/s`) | `5.39 ms` (`185.6 t/s`) | `5.84 ms` (`171.2 t/s`, **-8.2%**) | `5.32 ms` (`187.9 t/s`) | **`5.26 ms` (`190.3 t/s`, `+2.7%` vs Base, `+11.1%` vs CUTLASS)** |
| **`bs=1` Decode @ 8K** | `5.40 ms` (`185.4 t/s`) | `5.42 ms` (`184.5 t/s`) | `5.88 ms` (`170.0 t/s`, **-9.1%**) | `5.31 ms` (`188.3 t/s`) | **`5.31 ms` (`188.4 t/s`, `+1.6%` vs Base, `+10.9%` vs CUTLASS)** |
| **`bs=1` Decode @ 32K** | `5.45 ms` (`183.4 t/s`) | `5.45 ms` (`183.6 t/s`) | `5.93 ms` (`168.7 t/s`, **-8.7%**) | `5.34 ms` (`187.3 t/s`) | **`5.34 ms` (`187.4 t/s`, `+2.2%` vs Base, `+11.1%` vs CUTLASS)** |
| **`bs=1` Decode @ 128K** | `5.68 ms` (`176.2 t/s`) | `5.67 ms` (`176.5 t/s`) | `6.16 ms` (`162.4 t/s`, **-8.5%**) | **`5.48 ms` (`182.6 t/s`, `+3.6%`)** | **`5.60 ms` (`178.6 t/s`, `+1.3%` vs Base, `+10.0%` vs CUTLASS)** |
| **NIAH (32K/64K/128K)** | `13 / 13` | `13 / 13` | — | **`13 / 13 (100%)`** | **`13 / 13 (100%)`** |
| **Full GSM8K (1,319)** | `93.78%` | `94.16%` | `95.67%` (300-prob screen) | **`93.93%` (1239/1319)** | **`94.31%` (1244/1319)** |

### 2. Standalone Real Layer 0 Microbenchmarks (RTX 5090, `E=256, K=8, H=2048, I=512`)

| Backend | `T=1` (Decode) | `T=8` (Decode) | `T=2048` (Prefill) | `T=8192` (Prefill) | `T=8192` TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marlin W4A16 (SGLang SM120 default) | `277.9 µs` | `300.3 µs` | `972.5 µs` | `2,736.4 µs` | `150.7` |
| FlashInfer CUTLASS (autotuned) | `187.9 µs` | `188.3 µs` | `587.8 µs` | `1,222.5 µs` | `337.3` |
| FlashInfer CUTLASS (`fused_finalize=True`) | `178.0 µs` | `183.1 µs` | `544.3 µs` | `1,021.6 µs` | `403.6` |
| FlashInfer `sm12x_nvfp4` (CuTe-DSL) | `131.6 µs` | `136.6 µs` | `490.3 µs` | `1,125.4 µs` | `366.4` |
| FlashInfer `b12x_fp4` | `494.3 µs` | `678.2 µs` | — | `837.9 µs` | `492.1` |
| **ZenMoE Mode 2 (`W4A16 dec + ZenMargin 2L`)** | **`16.1 µs`** *(DRAM-cold)* | **`94.4 µs`** *(DRAM-cold)* | **`343.3 µs`** | **`1,017 µs`** | **`405.5`** |
| **ZenMoE Mode 1 (`W4A16 dec + W4A4-1L Dyn`)** | **`16.1 µs`** *(DRAM-cold)* | **`94.4 µs`** *(DRAM-cold)* | **`317.3 µs`** | **`597.4 µs`** | **`690.2`** |

---

## Quick Start

### Requirements
- NVIDIA Blackwell RTX / Workstation GPU (SM120 / SM121, e.g. RTX 5090, RTX PRO 6000 Blackwell)
- CUDA Toolkit >= 12.8 (tested on CUDA 13.2) & PyTorch >= 2.4

### Install

```bash
git clone https://github.com/ZenCompute/ZenMoE.git
cd ZenMoE

# Option A: JIT build on first call (fastest install)
pip install -e .

# Option B: AOT CUDA extension build
ZEN_MOE_BUILD_EXT=1 pip install -e . --no-build-isolation
```

### Standalone Usage

```python
import torch
import torch.nn.functional as F
from zen_moe import (
    nvfp4_moe_sm120,
    quantize_nvfp4_weights,
    swizzle_blockscale_128x4,
)

device = "cuda"
# Quantize canonical [up, gate] w13 and down w2 weights to ModelOpt/CUTLASS NVFP4
w13_q, w13_sf_lin, w13_s2 = quantize_nvfp4_weights(torch.randn(256, 1024, 2048, dtype=torch.bfloat16, device=device) * 0.04)
w2_q, w2_sf_lin, w2_s2 = quantize_nvfp4_weights(torch.randn(256, 2048, 512, dtype=torch.bfloat16, device=device) * 0.04)
gs1 = torch.tensor([500.0], dtype=torch.float32, device=device)
gs2 = torch.tensor([200.0], dtype=torch.float32, device=device)
quant_scales = [
    gs1,
    swizzle_blockscale_128x4(w13_sf_lin).view(torch.int32),
    w13_s2 / gs1,
    gs2,
    swizzle_blockscale_128x4(w2_sf_lin).view(torch.int32),
    w2_s2 / gs2,
]

x = torch.randn(64, 2048, dtype=torch.bfloat16, device=device) * 0.5
vals, topk_ids = torch.topk(torch.randn(64, 256, device=device), 8, dim=-1)
topk_weights = F.softmax(vals, dim=-1).float()

# mode=1: exact-W4A16 decode (T<=16) + dynamic W4A4-1L prefill (T>16)
# mode=2: exact-W4A16 decode (T<=16) + ZenMargin W4A4-2L prefill (10x outlier resilience)
out = nvfp4_moe_sm120(x, w13_q, w2_q, quant_scales, topk_ids, topk_weights, mode=1)
```

### Run Tests & Benchmarks

```bash
pytest -v tests/test_zen_moe_sm120.py
python benchmarks/bench_synthetic.py
```

---

## Using ZenMoE with SGLang

See [`integrations/sglang/README.md`](integrations/sglang/README.md) for full details. Two ways to integrate:

1. **Install native SGLang JIT kernel directly into your SGLang checkout**:
   ```bash
   python integrations/sglang/apply_to_sglang.py /path/to/sglang
   ```
   Then launch SGLang with `--moe-runner-backend flashinfer_cutlass` and `SGLANG_SM120_NVFP4_MOE_ZEN=1` (or `=2`).

2. **Zero-edit runtime monkey-patch**:
   ```python
   import zen_moe
   zen_moe.patch_sglang(mode=1)  # or mode=2
   ```

---

## Related Projects

Part of [**ZenCompute**](https://github.com/ZenCompute) — *hardware × model co-design*:
- [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) — one-command RTX 5090 SGLang accelerator uniting ZenQSA + ZenMoE (`1.34×–1.44×` TTFT, `194.6 tok/s` `bs=1` decode).
- [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) ([sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)) — companion in-place NVFP4 QSA sparse prefill CUDA kernel for Qwen4-35B-A3B on SM120/SM121 (`3.44×–3.90×` QSA speedup).
- [**ZenMargin**](https://github.com/ZenCompute/ZenMargin) — residual two-limb NVFP4 activation decomposition enabling 10× lower quantization error on SM120 FP4 Tensor Cores.
- [**ZenAttention**](https://github.com/ZenCompute/ZenAttention) — SM120 FP8-f16acc attention and rounded-P softmax normalization.

## License

Apache License 2.0. See [LICENSE](LICENSE).
