# SPDX-License-Identifier: Apache-2.0
"""Python interface, JIT/AOT loader, and NVFP4 reference helpers for ZenMoE."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 512
MAX_DECODE_T = 16

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def is_sm120_available(device: Optional[torch.device] = None) -> bool:
    """Return True when running on an NVIDIA Blackwell RTX (SM120/SM121) GPU."""
    if not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 12 and minor in (0, 1)


@functools.lru_cache(maxsize=1)
def _load_ext():
    try:
        import zen_moe._C as ext

        ext.init()
        return ext
    except ImportError:
        pass

    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    if not csrc_dir.exists():
        raise RuntimeError(f"ZenMoE CUDA sources not found at {csrc_dir}")
    major, minor = torch.cuda.get_device_capability()
    arch_flag = (
        "-gencode=arch=compute_120a,code=sm_120a"
        if (major, minor) == (12, 0)
        else "-gencode=arch=compute_120f,code=sm_120f"
    )
    ext = load(
        name="zen_moe_sm120_ext",
        sources=[str(csrc_dir / "torch_bindings.cu")],
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--use_fast_math",
            arch_flag,
        ],
    )
    ext.init()
    return ext


def _align256(n: int) -> int:
    return (n + 255) & ~255


def can_use_nvfp4_moe_sm120(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    quant_scales: Optional[list[torch.Tensor]],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    mode: int = 1,
    out: Optional[torch.Tensor] = None,
) -> bool:
    """Return True if all inputs satisfy ZenMoE-SM120's shape, dtype, alignment, and scale contracts."""
    if not is_sm120_available(x.device):
        return False
    return (
        mode in (1, 2)
        and quant_scales is not None
        and len(quant_scales) == 6
        and x.ndim == 2
        and x.shape[0] >= 1
        and x.shape[1] == HIDDEN_SIZE
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.dtype == torch.bfloat16
        and w13.shape == (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        and w13.is_contiguous()
        and w2.shape == (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2)
        and w2.is_contiguous()
        and topk_ids.shape == (x.shape[0], TOP_K)
        and topk_weights.shape == (x.shape[0], TOP_K)
        and quant_scales[0].numel() == 1
        and quant_scales[2].numel() == NUM_EXPERTS
        and quant_scales[3].numel() == 1
        and quant_scales[5].numel() == NUM_EXPERTS
        and all(s.is_contiguous() for s in quant_scales)
        and (
            out is None
            or (
                out.shape == x.shape
                and out.dtype == torch.bfloat16
                and out.is_contiguous()
                and out.device == x.device
                and out.data_ptr() % 16 == 0
            )
        )
    )


def nvfp4_moe_sm120(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    quant_scales: list[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    mode: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run unified SM120 ZenMoE on canonical FlashInfer-CUTLASS / ModelOpt NVFP4 weights.

    Args:
        x: ``[T, 2048]`` contiguous BF16 activations.
        w13: ``[256, 1024, 1024]`` uint8 packed NVFP4 weights (``[up (0..511), gate (512..1023)]``).
        w2: ``[256, 2048, 256]`` uint8 packed NVFP4 down-projection weights.
        quant_scales: 6-element list ``[gs1, w13_sf_swz, g1_alpha, gs2, w2_sf_swz, g2_alpha]``
            matching SGLang's ``flashinfer_cutlass`` NVFP4 scale layout.
        topk_ids: ``[T, 8]`` int32/int64 expert indices (``< 0`` treated as dropped routes).
        topk_weights: ``[T, 8]`` routing weights.
        mode: ``1`` = exact-W4A16 decode + dynamic W4A4-1L prefill (max speed);
              ``2`` = exact-W4A16 decode + ZenMargin W4A4-2L prefill (10x outlier resilience).
        out: Optional pre-allocated ``[T, 2048]`` BF16 output tensor.
    """
    if mode not in (1, 2):
        raise ValueError(f"mode must be 1 or 2, got {mode}")
    T = x.shape[0]
    device = x.device
    ext = _load_ext()

    if out is None:
        out = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

    ids_i32 = (
        topk_ids
        if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    weights_f32 = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )

    gs1 = quant_scales[0].view(-1)
    w13_sf = quant_scales[1].view(torch.uint8).view(-1)
    g1_alpha = quant_scales[2].view(-1)
    gs2 = quant_scales[3].view(-1)
    w2_sf = quant_scales[4].view(torch.uint8).view(-1)
    g2_alpha = quant_scales[5].view(-1)
    w13_u8 = w13.view(torch.uint8)
    w2_u8 = w2.view(torch.uint8)

    TR = T * TOP_K
    if T <= MAX_DECODE_T:
        max_active = min(NUM_EXPERTS, TR)
        ws_i32 = torch.empty(
            1 + 2 * max_active + 2 * max_active * MAX_DECODE_T,
            dtype=torch.int32,
            device=device,
        )
        ws_f32 = torch.empty(
            max_active * MAX_DECODE_T, dtype=torch.float32, device=device
        )
        ws_bf16 = torch.empty(
            TR * (INTERMEDIATE_SIZE + HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
        ext.run_decode(
            x,
            w13_u8,
            w13_sf,
            g1_alpha,
            gs1,
            w2_u8,
            w2_sf,
            g2_alpha,
            gs2,
            ids_i32,
            weights_f32,
            ws_i32,
            ws_f32,
            ws_bf16,
            out,
        )
        return out

    two_limb = mode == 2
    bm = 128 if (not two_limb and T > 3072) else 64
    max_m_tiles = NUM_EXPERTS + (TR + bm - 1) // bm
    limbs = 2 if two_limb else 1
    u8_bytes = limbs * (
        _align256(T * (HIDDEN_SIZE // 2))
        + _align256(T * (HIDDEN_SIZE // 16))
        + _align256(TR * (INTERMEDIATE_SIZE // 2))
        + _align256(TR * (INTERMEDIATE_SIZE // 16))
    )
    ws_u8 = torch.empty(u8_bytes, dtype=torch.uint8, device=device)
    ws_i32 = torch.empty(
        34 * NUM_EXPERTS + TR + max_m_tiles + 1, dtype=torch.int32, device=device
    )
    ws_f32 = torch.empty(TR + T, dtype=torch.float32, device=device)

    if two_limb:
        fn = ext.run_prefill_2l_bm64
    elif bm == 128:
        fn = ext.run_prefill_1l_bm128
    else:
        fn = ext.run_prefill_1l_bm64

    fn(
        x,
        w13_u8,
        w13_sf,
        g1_alpha,
        gs1,
        w2_u8,
        w2_sf,
        g2_alpha,
        gs2,
        ids_i32,
        weights_f32,
        ws_u8,
        ws_i32,
        ws_f32,
        out,
    )
    return out


# ---------------------------------------------------------------------------
# Pure-PyTorch Canonical NVFP4 Quantization, Swizzling & Reference Helpers
# ---------------------------------------------------------------------------


def swizzle_blockscale_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Swizzle ``[E, M, K_blk]`` uint8/fp8 scales into CUTLASS 128x4 MMA layout."""
    e, m, kb = sf.shape
    assert m % 128 == 0 and kb % 4 == 0
    return (
        sf.reshape(e, m // 128, 4, 32, kb // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m, kb)
    )


def quantize_nvfp4_weights(
    w_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[E, N, K]`` BF16 weights into canonical ModelOpt/CUTLASS NVFP4.

    Returns:
        ``(codes_u8 [E, N, K//2], sf_u8_linear [E, N, K//16], s2_fp32 [E])``
    """
    e, n, k = w_bf16.shape
    # Quantization is independent per expert; chunk to keep temporary FP32 peak
    # memory bounded on 16-24 GiB SM120 workstations.
    if e > 16:
        chunks = [quantize_nvfp4_weights(part) for part in w_bf16.split(16)]
        return tuple(
            torch.cat([chunk[i] for chunk in chunks], dim=0) for i in range(3)
        )  # type: ignore[return-value]
    assert k % 16 == 0
    wf = w_bf16.float()
    amax_e = wf.abs().amax(dim=(1, 2)).clamp(min=1e-6)
    s2 = amax_e / (448.0 * 6.0)
    w_blk = wf.reshape(e, n, k // 16, 16)
    amax_b = w_blk.abs().amax(dim=-1)
    sf_f = (amax_b / (6.0 * s2[:, None, None])).clamp(min=0.0, max=448.0)
    sf_fp8 = sf_f.to(torch.float8_e4m3fn)
    step = sf_fp8.float() * s2[:, None, None]
    inv_step = torch.where(step > 0, 1.0 / step, torch.zeros_like(step))
    s = (w_blk * inv_step.unsqueeze(-1)).clamp(-6.0, 6.0)
    a = s.abs()
    qstep = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0))
    q = torch.round(a / qstep) * qstep * torch.sign(s)
    qa = q.abs()
    mag = torch.where(
        qa < 2.0, qa * 2.0, torch.where(qa < 4.0, qa + 2.0, qa * 0.5 + 4.0)
    )
    nib = (mag.to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)).reshape(
        e, n, k // 2, 2
    )
    codes = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return codes, sf_fp8.view(torch.uint8).contiguous(), s2.float().contiguous()


def dequantize_nvfp4_expert(
    codes: torch.Tensor, sf_u8: torch.Tensor, s2: torch.Tensor
) -> torch.Tensor:
    """Dequantize a single expert ``[N, K//2]`` back to FP32."""
    lut = _E2M1_LUT.to(codes.device)
    lo = lut[(codes & 0x0F).long()]
    hi = lut[((codes >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(codes.shape[0], -1)
    sf = sf_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return w * sf * s2.float()


def fp32_w4a16_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf_lin: torch.Tensor,
    w13_s2: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf_lin: torch.Tensor,
    w2_s2: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 W4A16 SwiGLU MoE reference (``w13`` layout: ``[up, gate]``)."""
    out = torch.zeros(x.shape[0], HIDDEN_SIZE, dtype=torch.float32, device=x.device)
    xf = x.float()
    active = [e for e in topk_ids.unique().tolist() if 0 <= e < NUM_EXPERTS]
    for e in active:
        t_idx, k_idx = torch.where(topk_ids == e)
        if t_idx.numel() == 0:
            continue
        w13 = dequantize_nvfp4_expert(w13_q[e], w13_sf_lin[e], w13_s2[e])
        w2 = dequantize_nvfp4_expert(w2_q[e], w2_sf_lin[e], w2_s2[e])
        ug = xf[t_idx] @ w13.T
        act = F.silu(ug[:, INTERMEDIATE_SIZE:]) * ug[:, :INTERMEDIATE_SIZE]
        y2 = act @ w2.T
        out.index_add_(0, t_idx, y2 * topk_weights[t_idx, k_idx].unsqueeze(-1))
    return out
