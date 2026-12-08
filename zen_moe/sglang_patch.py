# SPDX-License-Identifier: Apache-2.0
"""Zero-edit runtime monkey-patch to accelerate SGLang's flashinfer_cutlass MoE runner on SM120."""

from __future__ import annotations

import logging
import os

from zen_moe.ops import can_use_nvfp4_moe_sm120, nvfp4_moe_sm120

logger = logging.getLogger(__name__)
_PATCHED = False


def patch_sglang(mode: int | None = None) -> bool:
    """Monkey-patch SGLang's ``_run_flashinfer_cutlass`` to dispatch SM120 SwiGLU NVFP4 MoE
    to ZenMoE-SM120 (exact-W4A16 decode + fused NVFP4 1L/2L prefill) with zero weight duplication.

    Call once before launching SGLang workers (or import via ``sitecustomize.py``).
    """
    global _PATCHED
    if _PATCHED:
        return True

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as mod

    orig = mod._run_flashinfer_cutlass
    zen_mode = (
        int(mode)
        if mode is not None
        else int(os.environ.get("ZEN_MOE_MODE", "1"))
    )
    if zen_mode not in (1, 2):
        raise ValueError(f"ZenMoE mode must be 1 or 2, got {zen_mode}")

    def _patched_run_flashinfer_cutlass(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
        enable_alltoall: bool = False,
    ):
        if (
            quant_info.quant_type == "fp4"
            and runner_config.is_gated
            and runner_config.activation == "silu"
            and runner_config.moe_ep_size == runner_config.moe_tp_size == 1
            and not enable_alltoall
            and quant_info.swiglu_alpha is None
            and quant_info.swiglu_beta is None
            and quant_info.swiglu_limit is None
            and not is_batch_invariant_mode_enabled()
            and not mod._flashinfer_autotune_active()
        ):
            prescaled = mod._prescale_router_weight_on_input(
                dispatch_output, runner_config
            )
            topk_output = prescaled.topk_output
            topk_weights = topk_output.topk_weights.float()
            topk_ids = topk_output.topk_ids
            x, x_sf, output_dtype, _ = mod._prepare_input(
                prescaled, quant_info, runner_config
            )
            if (
                x_sf is None
                and output_dtype == x.dtype
                and can_use_nvfp4_moe_sm120(
                    x,
                    quant_info.w13_weight,
                    quant_info.w2_weight,
                    quant_info.quant_scales,
                    topk_ids,
                    topk_weights,
                    mode=zen_mode,
                    out=output,
                )
            ):
                result = nvfp4_moe_sm120(
                    x,
                    quant_info.w13_weight,
                    quant_info.w2_weight,
                    quant_info.quant_scales,
                    topk_ids,
                    topk_weights,
                    mode=zen_mode,
                    out=output,
                )
                return mod._maybe_apply_routed_scaling_factor(
                    result, quant_info, runner_config
                )
        return orig(
            dispatch_output=dispatch_output,
            quant_info=quant_info,
            runner_config=runner_config,
            output=output,
            enable_alltoall=enable_alltoall,
        )

    mod._run_flashinfer_cutlass = _patched_run_flashinfer_cutlass
    _PATCHED = True
    logger.info("ZenMoE: patched SGLang flashinfer_cutlass MoE runner (mode=%d)", zen_mode)
    return True
