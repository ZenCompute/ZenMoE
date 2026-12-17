#!/usr/bin/env python3
"""Install ZenMoE's native SGLang JIT SM120 NVFP4 SwiGLU MoE kernel into an SGLang checkout."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} /path/to/sglang")
        sys.exit(1)

    sglang_root = Path(sys.argv[1]).resolve()
    src_dir = Path(__file__).resolve().parent

    # 1. Copy CUDA JIT header, Python op, and registered unit test
    targets = [
        (
            src_dir / "sm120_nvfp4_moe_zen.cuh",
            sglang_root / "python/sglang/kernels/jit/csrc/moe/sm120_nvfp4_moe_zen.cuh",
        ),
        (
            src_dir / "sm120_nvfp4_moe_zen.py",
            sglang_root / "python/sglang/kernels/ops/moe/sm120_nvfp4_moe_zen.py",
        ),
        (
            src_dir / "test_sm120_nvfp4_moe_zen.py",
            sglang_root / "test/registered/kernels/ops/moe/test_sm120_nvfp4_moe_zen.py",
        ),
    ]
    for src, dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied {dst.relative_to(sglang_root)}")

    # 2. Patch python/sglang/srt/environ.py
    p_env = sglang_root / "python/sglang/srt/environ.py"
    txt = p_env.read_text()
    if "SGLANG_SM120_NVFP4_MOE_ZEN" not in txt:
        needle = "    SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT = EnvBool(False)\n"
        assert needle in txt, f"Could not find {needle!r} in {p_env}"
        add = (
            needle
            + "    # Unified SM120 NVFP4 SwiGLU MoE (0=off, 1=W4A16 decode + dynamic W4A4-1L prefill, 2=W4A16 decode + ZenMargin W4A4-2L prefill).\n"
            + "    SGLANG_SM120_NVFP4_MOE_ZEN = EnvInt(0)\n"
        )
        p_env.write_text(txt.replace(needle, add, 1))
        print("Patched python/sglang/srt/environ.py")

    # 3. Register kernel in python/sglang/kernels/ops/moe/__init__.py
    p_init = sglang_root / "python/sglang/kernels/ops/moe/__init__.py"
    txt = p_init.read_text()
    if "moe.nvfp4_moe_zen_sm120" not in txt:
        if "register_op(" in txt:
            reg = """
register_op(
    "moe.nvfp4_moe_zen_sm120",
    KernelBackend.JIT,
    spec.CUDA_SM12X,
    target="sglang.kernels.ops.moe.sm120_nvfp4_moe_zen:nvfp4_moe_zen",
)
"""
        else:
            reg = """
register_kernel(
    KernelSpec(
        op="moe.nvfp4_moe_zen_sm120",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.moe.sm120_nvfp4_moe_zen:nvfp4_moe_zen",
        capabilities=_SM12X,
    )
)
"""
        p_init.write_text(txt + reg)
        print("Patched python/sglang/kernels/ops/moe/__init__.py")

    # 4. Wire into flashinfer_cutlass.py
    p_fc = sglang_root / "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py"
    txt = p_fc.read_text()
    if "SGLANG_SM120_NVFP4_MOE_ZEN" not in txt:
        imp_needle = "from sglang.srt.environ import envs\n"
        assert imp_needle in txt, f"Could not find {imp_needle!r} in {p_fc}"
        if "is_batch_invariant_mode_enabled" not in txt:
            txt = txt.replace(
                imp_needle,
                "from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n"
                + imp_needle,
                1,
            )

        hook_needle = """        if result is not None:
            return _maybe_apply_routed_scaling_factor(result, quant_info, runner_config)
    if quant_info.pair_w2_weight is not None:"""
        assert hook_needle in txt, f"Could not find dispatch hook anchor in {p_fc}"
        hook_add = """        if result is not None:
            return _maybe_apply_routed_scaling_factor(result, quant_info, runner_config)
    zen_moe_mode = envs.SGLANG_SM120_NVFP4_MOE_ZEN.get()
    if (
        zen_moe_mode > 0
        and quant_info.quant_type == "fp4"
        and runner_config.is_gated
        and runner_config.activation == "silu"
        and runner_config.moe_ep_size == runner_config.moe_tp_size == 1
        and x_sf is None
        and not enable_alltoall
        and quant_info.swiglu_alpha is None
        and quant_info.swiglu_beta is None
        and quant_info.swiglu_limit is None
        and is_sm120()
        and not is_batch_invariant_mode_enabled()
        and not _flashinfer_autotune_active()
    ):
        from sglang.kernels.ops.moe.sm120_nvfp4_moe_zen import try_zen_nvfp4_moe

        result = try_zen_nvfp4_moe(
            x,
            quant_info.w13_weight,
            quant_info.w2_weight,
            quant_info.quant_scales,
            topk_ids,
            topk_weights,
            output_dtype=output_dtype,
            mode=zen_moe_mode,
            out=output,
        )
        if result is not None:
            return _maybe_apply_routed_scaling_factor(result, quant_info, runner_config)
    if quant_info.pair_w2_weight is not None:"""
        p_fc.write_text(txt.replace(hook_needle, hook_add, 1))
        print("Patched python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py")

    print(
        "\nDone! Launch SGLang with --moe-runner-backend flashinfer_cutlass and "
        "SGLANG_SM120_NVFP4_MOE_ZEN=1 (or =2 for ZenMargin 2-limb prefill)."
    )


if __name__ == "__main__":
    main()
