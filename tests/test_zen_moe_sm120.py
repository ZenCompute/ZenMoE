# SPDX-License-Identifier: Apache-2.0
"""Standalone unit tests for ZenMoE-SM120 (zero SGLang dependency)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from zen_moe import (
    can_use_nvfp4_moe_sm120,
    fp32_w4a16_reference,
    is_sm120_available,
    nvfp4_moe_sm120,
    quantize_nvfp4_weights,
    swizzle_blockscale_128x4,
)
from zen_moe.ops import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K

pytestmark = pytest.mark.skipif(
    not is_sm120_available(),
    reason="Requires SM120/SM121 CUDA GPU",
)


@pytest.fixture(scope="module")
def nvfp4_weights():
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(2026)
    w13_bf16 = (
        torch.randn(
            NUM_EXPERTS,
            2 * INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.04
    )
    w2_bf16 = (
        torch.randn(
            NUM_EXPERTS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.04
    )
    w13_q, w13_sf_lin, w13_s2 = quantize_nvfp4_weights(w13_bf16)
    w2_q, w2_sf_lin, w2_s2 = quantize_nvfp4_weights(w2_bf16)
    w13_sf_swz = swizzle_blockscale_128x4(w13_sf_lin)
    w2_sf_swz = swizzle_blockscale_128x4(w2_sf_lin)

    gs1 = torch.tensor([500.0], dtype=torch.float32, device=device)
    gs2 = torch.tensor([200.0], dtype=torch.float32, device=device)
    g1_alpha = w13_s2 / gs1
    g2_alpha = w2_s2 / gs2
    quant_scales = [
        gs1,
        w13_sf_swz.view(torch.int32),
        g1_alpha,
        gs2,
        w2_sf_swz.view(torch.int32),
        g2_alpha,
    ]
    return {
        "w13": w13_q,
        "w2": w2_q,
        "quant_scales": quant_scales,
        "w13_sf_lin": w13_sf_lin,
        "w2_sf_lin": w2_sf_lin,
        "w13_s2": w13_s2,
        "w2_s2": w2_s2,
    }


def _make_routing(T: int, seed: int, drop_routes: bool = False):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(
        T, NUM_EXPERTS, dtype=torch.float32, device=device, generator=g
    )
    vals, ids = torch.topk(logits, TOP_K, dim=-1)
    weights = F.softmax(vals, dim=-1).to(torch.float32)
    ids = ids.to(torch.int32)
    if drop_routes:
        ids[0, :3] = -1
        if T > 1:
            ids[-1, :] = -1
    return ids.contiguous(), weights.contiguous()


def _ref(x, ids, weights, W):
    return fp32_w4a16_reference(
        x,
        ids,
        weights,
        W["w13"],
        W["w13_sf_lin"],
        W["w13_s2"],
        W["w2"],
        W["w2_sf_lin"],
        W["w2_s2"],
    )


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("drop_routes", [False, True])
def test_decode_exact_w4a16_parity_and_determinism(nvfp4_weights, T, drop_routes):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(100 + T)
    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
    ids, weights = _make_routing(T, seed=200 + T, drop_routes=drop_routes)

    assert can_use_nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
    )

    out1 = torch.full(
        (T, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device
    )
    nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
        out=out1,
    )
    out2 = nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out1).all()
    assert torch.equal(out1, out2)
    if drop_routes and T > 1:
        assert (out1[-1] == 0).all()

    ref = _ref(x, ids, weights, nvfp4_weights)
    rel = (out1.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    cos = F.cosine_similarity(out1.float().flatten(), ref.flatten(), dim=0).item()
    assert rel < 0.01
    assert cos > 0.9999


@pytest.mark.parametrize(
    "T,mode,tol_rel,min_cos",
    [
        (17, 1, 0.22, 0.975),
        (64, 1, 0.22, 0.975),
        (512, 1, 0.22, 0.975),
        (4096, 1, 0.22, 0.975),
        (17, 2, 0.035, 0.999),
        (64, 2, 0.035, 0.999),
        (512, 2, 0.035, 0.999),
    ],
)
def test_prefill_parity(nvfp4_weights, T, mode, tol_rel, min_cos):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(300 + T + mode)
    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
    ids, weights = _make_routing(T, seed=400 + T, drop_routes=(T <= 64))

    out = torch.full(
        (T, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device
    )
    nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=mode,
        out=out,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    if T <= 64:
        assert (out[-1] == 0).all()

    check_n = min(T, 64)
    ref = _ref(x[:check_n], ids[:check_n], weights[:check_n], nvfp4_weights)
    rel = (out[:check_n].float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    cos = F.cosine_similarity(
        out[:check_n].float().flatten(), ref.flatten(), dim=0
    ).item()
    assert rel < tol_rel
    assert cos > min_cos


def test_prefill_mode2_outlier_resilience(nvfp4_weights):
    device = torch.device("cuda")
    T = 64
    g = torch.Generator(device=device).manual_seed(777)
    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
    mask = torch.rand(T, HIDDEN_SIZE, device=device, generator=g) < 0.02
    x = torch.where(mask, x * 10.0, x)
    ids, weights = _make_routing(T, seed=778)

    out1 = nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
    )
    out2 = nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=2,
    )
    torch.cuda.synchronize()
    ref = _ref(x, ids, weights, nvfp4_weights)
    rel1 = (out1.float() - ref).norm().item() / ref.norm().item()
    rel2 = (out2.float() - ref).norm().item() / ref.norm().item()
    assert rel2 < 0.035
    assert rel2 < rel1 * 0.35


@pytest.mark.parametrize("T,mode", [(1, 1), (8, 1), (16, 1), (64, 1), (64, 2)])
def test_cuda_graph_capture_and_replay(nvfp4_weights, T, mode):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(900 + T + mode)
    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g) * 0.5
    ids, weights = _make_routing(T, seed=950 + T)
    out = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

    eager = nvfp4_moe_sm120(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=mode,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        nvfp4_moe_sm120(
            x,
            nvfp4_weights["w13"],
            nvfp4_weights["w2"],
            nvfp4_weights["quant_scales"],
            ids,
            weights,
            mode=mode,
            out=out,
        )
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    if T <= 16:
        assert torch.equal(out, eager)
    else:
        rel = (out.float() - eager.float()).norm().item() / max(
            eager.float().norm().item(), 1e-6
        )
        assert rel < 0.005
