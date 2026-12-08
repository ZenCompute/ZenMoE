// SPDX-License-Identifier: Apache-2.0
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "zen_moe_sm120_core.cuh"

namespace {

constexpr int kE = 256;
constexpr int kTopK = 8;
constexpr int kH = 2048;
constexpr int kI = 512;

namespace k = sglang::zen_nvfp4_moe_sm120;

void init_kernels() {
  auto cfg = [](auto kernel, int bytes) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  };
  cfg(k::gemm1_swiglu_quant_kernel<kE, kH, kI, 64, 3, false>,
      k::StageLayout<64, 3, false>::kSmemBytes);
  cfg(k::gemm2_reduce_kernel<kE, kH, kI, 64, 3, false>,
      k::StageLayout<64, 3, false>::kSmemBytes);
  cfg(k::gemm1_swiglu_quant_kernel<kE, kH, kI, 128, 2, false>,
      k::StageLayout<128, 2, false>::kSmemBytes);
  cfg(k::gemm2_reduce_kernel<kE, kH, kI, 128, 2, false>,
      k::StageLayout<128, 2, false>::kSmemBytes);
  cfg(k::gemm1_swiglu_quant_kernel<kE, kH, kI, 64, 2, true>,
      k::StageLayout<64, 2, true>::kSmemBytes);
  cfg(k::gemm2_reduce_kernel<kE, kH, kI, 64, 2, true>,
      k::StageLayout<64, 2, true>::kSmemBytes);
}

void check_common_tensors(
    const torch::Tensor& x,
    const torch::Tensor& w13,
    const torch::Tensor& w13_sf,
    const torch::Tensor& g1_alpha,
    const torch::Tensor& gs1,
    const torch::Tensor& w2,
    const torch::Tensor& w2_sf,
    const torch::Tensor& g2_alpha,
    const torch::Tensor& gs2,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous(),
              "x must be contiguous CUDA bf16");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous(),
              "out must be contiguous CUDA bf16");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kH && out.sizes() == x.sizes(),
              "x and out must have shape [T, 2048]");
  TORCH_CHECK(w13.is_cuda() && w13.dtype() == torch::kUInt8 && w13.is_contiguous() &&
                  w13.sizes() == torch::IntArrayRef({kE, 2 * kI, kH / 2}),
              "w13 must be contiguous uint8 [256, 1024, 1024]");
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kUInt8 && w2.is_contiguous() &&
                  w2.sizes() == torch::IntArrayRef({kE, kH, kI / 2}),
              "w2 must be contiguous uint8 [256, 2048, 256]");
  TORCH_CHECK(w13_sf.is_cuda() && w13_sf.dtype() == torch::kUInt8 && w13_sf.is_contiguous() &&
                  w13_sf.numel() == kE * 2 * kI * (kH / 16),
              "w13_sf size mismatch");
  TORCH_CHECK(w2_sf.is_cuda() && w2_sf.dtype() == torch::kUInt8 && w2_sf.is_contiguous() &&
                  w2_sf.numel() == kE * kH * (kI / 16),
              "w2_sf size mismatch");
  TORCH_CHECK(g1_alpha.is_cuda() && g1_alpha.dtype() == torch::kFloat32 && g1_alpha.numel() == kE,
              "g1_alpha must be fp32 [256]");
  TORCH_CHECK(g2_alpha.is_cuda() && g2_alpha.dtype() == torch::kFloat32 && g2_alpha.numel() == kE,
              "g2_alpha must be fp32 [256]");
  TORCH_CHECK(gs1.is_cuda() && gs1.dtype() == torch::kFloat32 && gs1.numel() == 1,
              "gs1 must be fp32 [1]");
  TORCH_CHECK(gs2.is_cuda() && gs2.dtype() == torch::kFloat32 && gs2.numel() == 1,
              "gs2 must be fp32 [1]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous() &&
                  topk_ids.sizes() == torch::IntArrayRef({x.size(0), kTopK}),
              "topk_ids must be contiguous int32 [T, 8]");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 &&
                  topk_weights.is_contiguous() &&
                  topk_weights.sizes() == torch::IntArrayRef({x.size(0), kTopK}),
              "topk_weights must be contiguous fp32 [T, 8]");
}

void run_decode(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w13_sf,
    torch::Tensor g1_alpha,
    torch::Tensor gs1,
    torch::Tensor w2,
    torch::Tensor w2_sf,
    torch::Tensor g2_alpha,
    torch::Tensor gs2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor ws_i32,
    torch::Tensor ws_f32,
    torch::Tensor ws_bf16,
    torch::Tensor out) {
  check_common_tensors(x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2,
                       topk_ids, topk_weights, out);
  const int T = static_cast<int>(x.size(0));
  TORCH_CHECK(T >= 1 && T <= k::kMaxDecodeT, "decode T must be in [1, 16], got ", T);

  const int TR = T * kTopK;
  const int max_active = (TR < kE) ? TR : kE;
  k::DecodeParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.topk_weights = topk_weights.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w13_sf = w13_sf.data_ptr<uint8_t>();
  p.g1_alpha = g1_alpha.data_ptr<float>();
  p.gs1 = gs1.data_ptr<float>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_sf = w2_sf.data_ptr<uint8_t>();
  p.g2_alpha = g2_alpha.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.T = T;

  int32_t* i32 = ws_i32.data_ptr<int32_t>();
  int off_i = 0;
  p.num_active = i32 + off_i;
  off_i += 1;
  p.active_exp = i32 + off_i;
  off_i += max_active;
  p.exp_count = i32 + off_i;
  off_i += max_active;
  p.exp_toks = i32 + off_i;
  off_i += max_active * k::kMaxDecodeT;
  p.exp_routes = i32 + off_i;
  off_i += max_active * k::kMaxDecodeT;
  p.exp_weights = ws_f32.data_ptr<float>();

  __nv_bfloat16* bf = reinterpret_cast<__nv_bfloat16*>(ws_bf16.data_ptr<at::BFloat16>());
  p.inter = bf;
  p.routed_out = bf + TR * kI;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (T == 1) {
    k::decode_t1_gemm1_swiglu_kernel<kE, kTopK, kH, kI>
        <<<dim3(kI / 8, kTopK), 256, 0, stream>>>(p);
    k::decode_t1_gemm2_kernel<kE, kTopK, kH, kI>
        <<<dim3(kH / 32, kTopK), 256, 0, stream>>>(p);
    k::decode_sum_kernel<kE, kTopK, kH><<<1, 256, 0, stream>>>(p);
  } else {
    k::decode_route_kernel<kE, kTopK><<<1, 256, 0, stream>>>(p);
    k::decode_gemm1_swiglu_kernel<kH, kI>
        <<<dim3(kI / 8, max_active), 256, 0, stream>>>(p);
    k::decode_gemm2_kernel<kH, kI>
        <<<dim3(kH / 32, max_active), 256, 0, stream>>>(p);
    k::decode_sum_kernel<kE, kTopK, kH><<<T, 256, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM, int Stages, bool TwoLimb>
void run_prefill_impl(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w13_sf,
    torch::Tensor g1_alpha,
    torch::Tensor gs1,
    torch::Tensor w2,
    torch::Tensor w2_sf,
    torch::Tensor g2_alpha,
    torch::Tensor gs2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor ws_u8,
    torch::Tensor ws_i32,
    torch::Tensor ws_f32,
    torch::Tensor out) {
  check_common_tensors(x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2,
                       topk_ids, topk_weights, out);
  const int T = static_cast<int>(x.size(0));
  TORCH_CHECK(T >= 1, "prefill T must be >= 1, got ", T);
  const int64_t TR = static_cast<int64_t>(T) * kTopK;
  const int max_m_tiles = kE + static_cast<int>((TR + BM - 1) / BM);
  auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };

  k::PrefillParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.topk_weights = topk_weights.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w13_sf = w13_sf.data_ptr<uint8_t>();
  p.g1_alpha = g1_alpha.data_ptr<float>();
  p.gs1 = gs1.data_ptr<float>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_sf = w2_sf.data_ptr<uint8_t>();
  p.g2_alpha = g2_alpha.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.T = T;
  p.max_m_tiles = max_m_tiles;
  p.a2_headroom = 0.125f;

  uint8_t* u8 = ws_u8.data_ptr<uint8_t>();
  int64_t off_u8 = 0;
  p.xq0 = u8 + off_u8;
  off_u8 += align256(static_cast<int64_t>(T) * (kH / 2));
  p.xsf0 = u8 + off_u8;
  off_u8 += align256(static_cast<int64_t>(T) * (kH / 16));
  p.aq0 = u8 + off_u8;
  off_u8 += align256(TR * (kI / 2));
  p.asf0 = u8 + off_u8;
  off_u8 += align256(TR * (kI / 16));
  if constexpr (TwoLimb) {
    p.xq1 = u8 + off_u8;
    off_u8 += align256(static_cast<int64_t>(T) * (kH / 2));
    p.xsf1 = u8 + off_u8;
    off_u8 += align256(static_cast<int64_t>(T) * (kH / 16));
    p.aq1 = u8 + off_u8;
    off_u8 += align256(TR * (kI / 2));
    p.asf1 = u8 + off_u8;
    off_u8 += align256(TR * (kI / 16));
  }

  int32_t* i32 = ws_i32.data_ptr<int32_t>();
  int64_t off_i32 = 0;
  p.part_cnt = i32 + off_i32;
  off_i32 += k::kRouteChunks * kE;
  p.counts = i32 + off_i32;
  off_i32 += kE;
  p.offsets = i32 + off_i32;
  off_i32 += kE;
  p.slot_tok = i32 + off_i32;
  off_i32 += TR;
  p.tile_desc = i32 + off_i32;
  off_i32 += max_m_tiles;
  p.num_m_tiles = i32 + off_i32;
  off_i32 += 1;

  float* f32 = ws_f32.data_ptr<float>();
  p.slot_weight = f32;
  p.x_inv_gs = f32 + TR;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const uint32_t p1_blocks = static_cast<uint32_t>(k::kRouteChunks + (T + 7) / 8);
  constexpr uint32_t smem_bytes =
      static_cast<uint32_t>(k::StageLayout<BM, Stages, TwoLimb>::kSmemBytes);

  k::prologue_hist_and_quant_kernel<kE, kTopK, kH, TwoLimb>
      <<<p1_blocks, 256, 0, stream>>>(p);
  k::prologue_scan_and_scatter_kernel<kE, kTopK, BM>
      <<<static_cast<uint32_t>(k::kRouteChunks), 256, 0, stream>>>(p);
  k::gemm1_swiglu_quant_kernel<kE, kH, kI, BM, Stages, TwoLimb>
      <<<dim3(max_m_tiles, kI / k::kSeg), k::kThreads, smem_bytes, stream>>>(p);
  k::gemm2_reduce_kernel<kE, kH, kI, BM, Stages, TwoLimb>
      <<<dim3(max_m_tiles, kH / k::kBN), k::kThreads, smem_bytes, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init_kernels, "Configure dynamic shared memory for SM120 ZenMoE kernels");
  m.def("run_decode", &run_decode, "SM120 exact-W4A16 decode MoE (T=1..16)");
  m.def("run_prefill_1l_bm64", &run_prefill_impl<64, 3, false>,
        "SM120 fused NVFP4 1-limb prefill MoE (BM=64)");
  m.def("run_prefill_1l_bm128", &run_prefill_impl<128, 2, false>,
        "SM120 fused NVFP4 1-limb prefill MoE (BM=128)");
  m.def("run_prefill_2l_bm64", &run_prefill_impl<64, 2, true>,
        "SM120 fused NVFP4 ZenMargin 2-limb prefill MoE (BM=64)");
}
