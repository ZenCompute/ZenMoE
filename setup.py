"""Setup script for ZenMoE (supports both AOT CUDA build and pure-Python JIT fallback)."""

import os
from setuptools import find_packages, setup

ext_modules = []
cmdclass = {}

if os.environ.get("ZEN_MOE_BUILD_EXT", "0") == "1":
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    major, minor = (
        torch.cuda.get_device_capability() if torch.cuda.is_available() else (12, 0)
    )
    arch_flag = (
        "-gencode=arch=compute_120a,code=sm_120a"
        if (major, minor) == (12, 0)
        else "-gencode=arch=compute_120f,code=sm_120f"
    )
    ext_modules = [
        CUDAExtension(
            name="zen_moe._C",
            sources=["csrc/torch_bindings.cu"],
            include_dirs=["csrc"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--use_fast_math",
                    arch_flag,
                ],
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension}

setup(
    name="zen-moe",
    version="0.1.0",
    packages=find_packages(),
    package_data={"zen_moe": ["../csrc/*.cuh", "../csrc/*.cu"]},
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
