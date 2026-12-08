# Integrating ZenMoE into SGLang (RTX 5090 / SM120)

On NVIDIA Blackwell consumer/workstation GPUs (SM120/SM121), SGLang's default Marlin W4A16 MoE path for `RadixArk/Qwen4-35B-A3B-NVFP4` is slow in prefill (`394.5 ms` at 32K = `23.7%` of total GPU time), while `--moe-runner-backend flashinfer_cutlass` regresses `bs=1` decode by `-8.2% to -9.1%`.

ZenMoE operates **in place on `flashinfer_cutlass`'s canonical NVFP4 weights (zero weight duplication, 23.47 GB VRAM)**, delivering **4.60× faster 32K MoE prefill vs Marlin** (`1.52×` vs CUTLASS) and **`+10% to +11%` faster `bs=1` decode vs CUTLASS** (`+1.3% to +3.6%` faster than Marlin).

## Option 1: Install Directly Into an SGLang Source Tree (Recommended)

Works on `sgl-project/sglang` (`qwen4` branch; upstream PR: [sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)):

```bash
python integrations/sglang/apply_to_sglang.py /path/to/sglang
```

This installs:
- `python/sglang/kernels/jit/csrc/moe/sm120_nvfp4_moe_zen.cuh`
- `python/sglang/kernels/ops/moe/sm120_nvfp4_moe_zen.py`
- `test/registered/kernels/ops/moe/test_sm120_nvfp4_moe_zen.py`

and registers `moe.nvfp4_moe_zen_sm120` plus `SGLANG_SM120_NVFP4_MOE_ZEN` in `python/sglang/srt/environ.py`:

| Environment Variable | Value | Meaning |
| --- | --- | --- |
| `SGLANG_SM120_NVFP4_MOE_ZEN` | `0` (default) | Disabled (standard `flashinfer_cutlass`) |
| `SGLANG_SM120_NVFP4_MOE_ZEN` | `1` | Exact-W4A16 decode (`T<=16`) + dynamic per-row `W4A4-1L` fused prefill (`T>16`) — max speed |
| `SGLANG_SM120_NVFP4_MOE_ZEN` | `2` | Exact-W4A16 decode (`T<=16`) + ZenMargin `W4A4-2L` fused prefill (`T>16`) — 10× outlier resilience |

Launch `RadixArk/Qwen4-35B-A3B-NVFP4` on RTX 5090 (combine with [ZenQSA](https://github.com/ZenCompute/ZenQSA) / PR #55960 for `-24.1%` to `-29.8%` end-to-end TTFT):

```bash
SGLANG_SM120_NVFP4_MOE_ZEN=1 \
python -m sglang.launch_server \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --moe-runner-backend flashinfer_cutlass \
  --ple-offload-embedding \
  --chunked-prefill-size 8192
```

## Option 2: Zero-Edit Runtime Patch

If you installed `zen-moe` into an existing SGLang Python environment without editing SGLang's files:

```python
import zen_moe
zen_moe.patch_sglang(mode=1)  # or mode=2 for ZenMargin 2-limb prefill
```
