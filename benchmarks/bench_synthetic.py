# SPDX-License-Identifier: Apache-2.0
"""Standalone SM120 microbenchmark for ZenMoE (DRAM-cold decode + CUDA-graph prefill)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from zen_moe import (
    fp32_w4a16_reference,
    is_sm120_available,
    nvfp4_moe_sm120,
    quantize_nvfp4_weights,
    swizzle_blockscale_128x4,
)
from zen_moe.ops import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K


def bench_graph(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main() -> None:
    if not is_sm120_available():
        raise RuntimeError("ZenMoE requires an NVIDIA SM120/SM121 GPU (e.g., RTX 5090).")

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"Shape : E={NUM_EXPERTS}, top_k={TOP_K}, H={HIDDEN_SIZE}, I={INTERMEDIATE_SIZE}")

    g = torch.Generator(device=device).manual_seed(42)
    w13_bf16 = (
        torch.randn(
            NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE,
            dtype=torch.bfloat16, device=device, generator=g,
        )
        * 0.04
    )
    w2_bf16 = (
        torch.randn(
            NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE,
            dtype=torch.bfloat16, device=device, generator=g,
        )
        * 0.04
    )
    w13_q, w13_sf_lin, w13_s2 = quantize_nvfp4_weights(w13_bf16)
    w2_q, w2_sf_lin, w2_s2 = quantize_nvfp4_weights(w2_bf16)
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

    print("\n=== [1] Exact-W4A16 Decode (T = 1..16, Warm vs DRAM-Cold Rotating) ===")
    for T in (1, 2, 4, 8, 16):
        x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
        logits = torch.randn(T, NUM_EXPERTS, dtype=torch.float32, device=device, generator=g)
        vals, ids = torch.topk(logits, TOP_K, dim=-1)
        ids = ids.to(torch.int32).contiguous()
        weights = F.softmax(vals, dim=-1).to(torch.float32).contiguous()
        out = torch.empty_like(x)

        fn = lambda: nvfp4_moe_sm120(x, w13_q, w2_q, quant_scales, ids, weights, mode=1, out=out)
        fn()
        ref = fp32_w4a16_reference(x, ids, weights, w13_q, w13_sf_lin, w13_s2, w2_q, w2_sf_lin, w2_s2)
        rel = (out.float() - ref).norm().item() / ref.norm().item()

        us_warm = bench_graph(fn, warmup=10, iters=100)
        n_act = ids.unique().numel()
        bytes_read = n_act * (
            2 * INTERMEDIATE_SIZE * HIDDEN_SIZE // 2
            + 2 * INTERMEDIATE_SIZE * HIDDEN_SIZE // 16
            + HIDDEN_SIZE * INTERMEDIATE_SIZE // 2
            + HIDDEN_SIZE * INTERMEDIATE_SIZE // 16
        )
        bw_warm = bytes_read / (us_warm * 1e-6) / 1e9

        ids_rot = [((ids + s * 16) % NUM_EXPERTS).contiguous() for s in range(16)]
        def fn_cold():
            for ti in ids_rot:
                nvfp4_moe_sm120(x, w13_q, w2_q, quant_scales, ti, weights, mode=1, out=out)

        us_cold = bench_graph(fn_cold, warmup=4, iters=20) / 16.0
        bw_cold = bytes_read / (us_cold * 1e-6) / 1e9
        print(
            f"  T={T:2d} (activeE={n_act:3d}): warm={us_warm:5.1f} us ({bw_warm:6.0f} GB/s)"
            f" | DRAM-cold={us_cold:5.1f} us ({bw_cold:6.0f} GB/s) | relL2={rel*100:.3f}%"
        )

    print("\n=== [2] Fused NVFP4 Prefill (CUDA Graph, Mode 1 W4A4-1L vs Mode 2 ZenMargin W4A4-2L) ===")
    for T in (512, 2048, 8192):
        x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
        logits = torch.randn(T, NUM_EXPERTS, dtype=torch.float32, device=device, generator=g)
        vals, ids = torch.topk(logits, TOP_K, dim=-1)
        ids = ids.to(torch.int32).contiguous()
        weights = F.softmax(vals, dim=-1).to(torch.float32).contiguous()
        out = torch.empty_like(x)
        flops = 2.0 * T * TOP_K * (2 * INTERMEDIATE_SIZE * HIDDEN_SIZE + HIDDEN_SIZE * INTERMEDIATE_SIZE)

        for mode, label in ((1, "Mode 1 (W4A4-1L Dyn)"), (2, "Mode 2 (ZenMargin 2L)")):
            fn = lambda: nvfp4_moe_sm120(x, w13_q, w2_q, quant_scales, ids, weights, mode=mode, out=out)
            us = bench_graph(fn, warmup=6, iters=30)
            tflops = flops / (us * 1e-6) / 1e12
            print(f"  T={T:4d} | {label:22s}: {us:7.1f} us ({tflops:6.1f} TFLOPS)")


if __name__ == "__main__":
    main()
