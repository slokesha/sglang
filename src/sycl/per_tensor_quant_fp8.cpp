/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#include <ATen/ATen.h>
#include <ATen/TensorUtils.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e5m2.h>
#include <c10/xpu/XPUStream.h>
#include <cutlass/fast_math.h>

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
// quantize_xe.hpp needs cute/tensor.hpp included first.
// clang-format off
#include <cute/tensor.hpp>
#include <cute/arch/quantize_xe.hpp>
// clang-format on
#define SGL_PER_TENSOR_FP8_HW_CVT 1
#else
#define SGL_PER_TENSOR_FP8_HW_CVT 0
#endif

namespace sgl_per_tensor_fp8 {

constexpr int kSubGroupSize = 16;  // the fcvt atoms are written for SIMD16
constexpr int64_t kMaxWorkGroup = 256;
// Hardware threads assumed when the device does not report EU count or threads per EU.
constexpr int64_t kFallbackHwThreads = 4096;
constexpr float kScaleEps = 1e-8f;

template <typename OutT>
struct Fp8Traits;
template <>
struct Fp8Traits<c10::Float8_e4m3fn> {
  static constexpr float kMax = 448.0f;
  static constexpr bool kIsE5M2 = false;
};
template <>
struct Fp8Traits<c10::Float8_e5m2> {
  static constexpr float kMax = 57344.0f;
  static constexpr bool kIsE5M2 = true;
};

// Rows of `cols` contiguous elements; row r starts at r * stride (elements).
struct RowView {
  int64_t rows;
  int64_t cols;
  int64_t in_stride;
  int64_t out_stride;
};

// A unit is wg_lanes * VEC consecutive elements of one row, one work-group's
// share; each lane owns VEC of them. The grid strides over the units row-major.
struct UnitGrid {
  cutlass::FastDivmod chunks_per_row;
  uint32_t total_units;  // <= INT32_MAX, the range FastDivmod takes
};

inline void
locate_unit(uint32_t unit, const UnitGrid& grid, int64_t elems_per_unit, int64_t lane_offset, int& row, int64_t& col) {
  int chunk;
  grid.chunks_per_row(row, chunk, static_cast<int>(unit));
  col = static_cast<int64_t>(chunk) * elems_per_unit + lane_offset;
}

// Clamp to the fp8 range. NaN passes through and converts to NaN, as in torch
// (fmin/fmax would turn it into +max).
template <typename OutT>
inline float clamp_fp8(float v) {
  constexpr float m = Fp8Traits<OutT>::kMax;
  return v < -m ? -m : (v > m ? m : v);
}

// fp32 (already clamped) -> fp8 bits, round to nearest even (c10).
template <typename OutT>
inline uint8_t fp8_bits(float clamped) {
  return OutT(clamped).x;
}

#if SGL_PER_TENSOR_FP8_HW_CVT
// fcvt rounds fp16 -> fp8 once. Moving fp32 -> fp16 first would round twice and
// can land one fp8 step off, so pre-round to odd at fp16 precision: the fp16
// move is then exact and the fp8 result matches a direct fp32 round. This needs
// fp16 to hold two more significand bits than the fp8 type, true for e4m3/e5m2.
inline float round_to_odd_fp16(float v) {
  // fp16 normal range: its last significand bit is fp32 bit 13.
  const uint32_t bits = sycl::bit_cast<uint32_t>(v);
  const uint32_t sticky = (bits & 0x1FFFu) != 0u ? 0x2000u : 0u;
  return sycl::bit_cast<float>((bits & ~0x1FFFu) | sticky);
}

// Below 2^-14 fp16 is subnormal with a 2^-24 grid; e5m2 subnormals live there.
inline float round_to_odd_fp16_subnormal(float v) {
  const float scaled = sycl::fabs(v) * 0x1p24f;
  const float whole = sycl::trunc(scaled);
  const uint32_t odd = static_cast<uint32_t>(whole) | (scaled != whole ? 1u : 0u);
  return sycl::copysign(static_cast<float>(odd) * 0x1p-24f, v);
}

template <typename OutT>
inline float fcvt_input(float clamped) {
  if constexpr (Fp8Traits<OutT>::kIsE5M2) {
    return sycl::fabs(clamped) < 0x1p-14f ? round_to_odd_fp16_subnormal(clamped) : round_to_odd_fp16(clamped);
  } else {
    // e4m3 sends everything below 2^-14 to zero, so the fp16 move may round
    // there without changing the result.
    return round_to_odd_fp16(clamped);
  }
}

// Four clamped values per lane -> fp8 bits through fcvt (SIMD16 vISA atom).
template <typename OutT>
inline void fcvt4(const float* v, uint8_t* out) {
  using CuteFp8 = std::conditional_t<Fp8Traits<OutT>::kIsE5M2, cutlass::float_e5m2_t, cutlass::float_e4m3_t>;
  using Atom = cute::Xe_Quantize_Optimized<float, CuteFp8>;
  cute::intel::float4 src{
      fcvt_input<OutT>(v[0]), fcvt_input<OutT>(v[1]), fcvt_input<OutT>(v[2]), fcvt_input<OutT>(v[3])};
  cute::intel::uchar4 dst;
  Atom::quantize(&src, &dst, cute::intel::float4{1.0f, 1.0f, 1.0f, 1.0f});
  out[0] = dst[0];
  out[1] = dst[1];
  out[2] = dst[2];
  out[3] = dst[3];
}
#endif

// VEC clamped values -> fp8 bits. On Xe35 groups of four go through fcvt;
// callers run this in converged control flow since the atom ignores lane masks.
template <typename OutT, int VEC>
inline void convert_vec(const float* v, uint8_t* q) {
#if SGL_PER_TENSOR_FP8_HW_CVT
  if constexpr (VEC % 4 == 0) {
#pragma unroll
    for (int j = 0; j < VEC; j += 4) {
      fcvt4<OutT>(v + j, q + j);
    }
    return;
  }
#endif
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
    q[j] = fp8_bits<OutT>(v[j]);
  }
}

// eps is 0 for a static scale (plain 1 / scale, as in sglang's CUDA kernel and
// vLLM) and kScaleEps for a dynamic one, so an all-zero input still yields 0.
template <typename T, typename OutT, int VEC>
class PerTensorQuantFP8Kernel {
 public:
  PerTensorQuantFP8Kernel(const T* input, uint8_t* output, const float* scale, float eps, RowView view, UnitGrid grid)
      : input_(input), output_(output), scale_(scale), eps_(eps), view_(view), grid_(grid) {}

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t elems_per_unit = static_cast<int64_t>(item.get_local_range(0)) * VEC;
    const int64_t lane_offset = static_cast<int64_t>(item.get_local_id(0)) * VEC;
    float inv_scale = 0.0f;
    bool have_scale = false;
    for (uint32_t unit = item.get_group(0); unit < grid_.total_units; unit += item.get_group_range(0)) {
      int row;
      int64_t col;
      locate_unit(unit, grid_, elems_per_unit, lane_offset, row, col);
      // Lanes past the row end (remaining <= 0) load and store nothing but still
      // convert, so the conversion runs in converged control flow.
      const int64_t remaining = view_.cols - col;
      const T* src = input_ + row * view_.in_stride + col;
      uint8_t* dst = output_ + row * view_.out_stride + col;
      aligned_vec<T, VEC> in;
      if (remaining >= VEC) {
        in = *reinterpret_cast<const aligned_vec<T, VEC>*>(src);
      } else {
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          in.val[j] = j < remaining ? src[j] : T(0.0f);
        }
      }
      // Read the scale after the first input load is issued so the two overlap.
      if (!have_scale) {
        inv_scale = 1.0f / (*scale_ + eps_);
        have_scale = true;
      }
      float v[VEC];
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        v[j] = clamp_fp8<OutT>(static_cast<float>(in.val[j]) * inv_scale);
      }
      aligned_vec<uint8_t, VEC> q;
      convert_vec<OutT, VEC>(v, q.val);
      if (remaining >= VEC) {
        *reinterpret_cast<aligned_vec<uint8_t, VEC>*>(dst) = q;
      } else {
        for (int64_t j = 0; j < remaining; ++j) {
          dst[j] = q.val[j];
        }
      }
    }
  }

 private:
  const T* input_;
  uint8_t* output_;
  const float* scale_;
  float eps_;
  RowView view_;
  UnitGrid grid_;
};

template <typename T, typename OutT, int VEC>
class PerTensorAbsMaxKernel {
 public:
  PerTensorAbsMaxKernel(const T* input, float* scale, RowView view, UnitGrid grid)
      : input_(input), scale_(scale), view_(view), grid_(grid) {}

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t elems_per_unit = static_cast<int64_t>(item.get_local_range(0)) * VEC;
    const int64_t lane_offset = static_cast<int64_t>(item.get_local_id(0)) * VEC;
    float max_value = 0.0f;
    for (uint32_t unit = item.get_group(0); unit < grid_.total_units; unit += item.get_group_range(0)) {
      int row;
      int64_t col;
      locate_unit(unit, grid_, elems_per_unit, lane_offset, row, col);
      if (col >= view_.cols) continue;
      const T* src = input_ + row * view_.in_stride + col;
      if (col + VEC <= view_.cols) {
        const auto in = *reinterpret_cast<const aligned_vec<T, VEC>*>(src);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(in.val[j])));
        }
      } else {
        for (int64_t j = 0; col + j < view_.cols; ++j) {
          max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(src[j])));
        }
      }
    }

    max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<>());

    // One lane per work-group raises the global scale.
    if (item.get_local_id(0) == 0) {
      const float local_scale = max_value / Fp8Traits<OutT>::kMax;
      sycl::atomic_ref<
          float,
          sycl::memory_order::acq_rel,
          sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          atomic_scale(*scale_);
      float global_scale = atomic_scale.load();
      while (global_scale < local_scale && !atomic_scale.compare_exchange_strong(global_scale, local_scale)) {
      }
    }
  }

 private:
  const T* input_;
  float* scale_;
  RowView view_;
  UnitGrid grid_;
};

// Number of trailing elements of t that are contiguous in memory.
int64_t contiguous_tail(const at::Tensor& t) {
  int64_t n = 1;
  for (int64_t d = t.dim() - 1; d >= 0 && (t.size(d) == 1 || t.stride(d) == n); --d) {
    n *= t.size(d);
  }
  return n;
}

// Row stride of t read as rows x cols with contiguous rows, or -1 if t has no such view.
int64_t row_stride(const at::Tensor& t, int64_t rows, int64_t cols) {
  const auto strides = at::detail::computeStride(t.sizes(), t.strides(), at::IntArrayRef{rows, cols});
  if (!strides || (cols > 1 && (*strides)[1] != 1)) return -1;
  return rows > 1 ? (*strides)[0] : cols;
}

// Reads in and out (same shape) as rows of contiguous elements with one row
// stride each, e.g. [tokens, heads, head_dim] or [batch, tokens, heads,
// head_dim] views of a fused qkv buffer. False if either has no such view.
bool make_row_view(const at::Tensor& in, const at::Tensor& out, RowView& view) {
  view.cols = std::min(contiguous_tail(in), contiguous_tail(out));
  if (view.cols < in.size(-1)) return false;  // last dim not contiguous
  view.rows = in.numel() / view.cols;
  view.in_stride = row_stride(in, view.rows, view.cols);
  view.out_stride = row_stride(out, view.rows, view.cols);
  return view.in_stride >= 0 && view.out_stride >= 0;
}

// Widest per-lane vector that keeps every row start aligned (at most 32 bytes
// of input per lane) and does not exceed a row.
int pick_vec_size(const void* in, int64_t in_elem_bytes, const void* out, const RowView& view) {
  for (int vec : {16, 8, 4, 2}) {
    if (vec > view.cols) continue;
    const bool aligned = reinterpret_cast<uintptr_t>(in) % (vec * in_elem_bytes) == 0 &&
                         reinterpret_cast<uintptr_t>(out) % vec == 0 &&
                         (view.rows <= 1 || (view.in_stride % vec == 0 && view.out_stride % vec == 0));
    if (aligned) return vec;
  }
  return 1;
}

}  // namespace sgl_per_tensor_fp8

using namespace sgl_per_tensor_fp8;

// output_q = fp8(clamp(input * (1 / scale), +-fp8_max)), one per-tensor scale.
// is_static: output_s holds the scale. Otherwise output_s is overwritten with
// max|input| / fp8_max first, and the reciprocal is taken of (scale + 1e-8) so
// an all-zero input quantizes to zero.
// input may be row-strided: rows of contiguous elements with any row stride,
// e.g. a q view of a fused qkv buffer. Other layouts are copied to contiguous.
// output_q may be row-strided too, with rows that do not overlap. A contiguous
// output_q may hold more elements than input (e.g. rows padded by
// scaled_fp8_quant's num_token_padding); only its first input.numel() are written.
SGL_KERNEL_EXPORT void
sgl_per_tensor_quant_fp8(at::Tensor input, at::Tensor output_q, at::Tensor output_s, bool is_static) {
  CHECK_DEVICE(input);
  CHECK_DEVICE(output_q);
  CHECK_INPUT(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16);
  CHECK_DTYPES(output_q, at::kFloat8_e4m3fn, at::kFloat8_e5m2);
  CHECK_DTYPE(at::kFloat, output_s);
  CHECK_EQ(output_s.numel(), 1);
  TORCH_CHECK(
      output_q.numel() >= input.numel(),
      "output_q must have at least as many elements as input, got ",
      output_q.numel(),
      " vs ",
      input.numel());

  const int64_t num_elements = input.numel();
  if (num_elements == 0) return;

  // Layouts other than row-strided (e.g. last dim not contiguous) are copied.
  const bool same_shape = input.sizes() == output_q.sizes();
  RowView view{};
  if (!input.is_contiguous() && !(same_shape && make_row_view(input, output_q, view))) {
    input = input.contiguous();
  }
  // Both contiguous: one flat row (a larger, padded output_q lands here, since
  // padding changes the shape). Otherwise rows of contiguous elements, equal shapes.
  if (input.is_contiguous() && output_q.is_contiguous()) {
    view = RowView{1, num_elements, num_elements, num_elements};
  } else {
    TORCH_CHECK(
        same_shape,
        "a non-contiguous output_q must have the input's shape, got ",
        output_q.sizes(),
        " vs ",
        input.sizes());
    TORCH_CHECK(make_row_view(input, output_q, view), "output_q must be contiguous or rows of contiguous elements");
    // Rows go to different work-groups, so output rows that share bytes (e.g.
    // expand(), or a row stride below the row size) would race. Overlapping
    // input rows are only read and stay allowed.
    TORCH_CHECK(
        view.out_stride >= view.cols,
        "output_q rows must not overlap, got row stride ",
        view.out_stride,
        " for rows of ",
        view.cols,
        " elements");
  }

  const int vec_size = pick_vec_size(input.data_ptr(), input.element_size(), output_q.data_ptr(), view);
  const int64_t vecs_per_row = (view.cols + vec_size - 1) / vec_size;
  const int64_t wg_lanes =
      std::min<int64_t>(kMaxWorkGroup, (vecs_per_row + kSubGroupSize - 1) / kSubGroupSize * kSubGroupSize);
  const int64_t chunks_per_row = (view.cols + wg_lanes * vec_size - 1) / (wg_lanes * vec_size);
  const int64_t total_units = view.rows * chunks_per_row;
  TORCH_CHECK(total_units <= INT32_MAX, "sgl_per_tensor_quant_fp8: input too large");
  // Grid-stride over units with about two waves of resident work-groups.
  int64_t hw_threads = dpcppGpuEuCount() * dpcppGpuHWThreadsPerEU();
  if (hw_threads <= 0) hw_threads = kFallbackHwThreads;  // device did not report its size
  const int64_t resident_wgs = std::max<int64_t>(1, hw_threads / (wg_lanes / kSubGroupSize));
  const int64_t num_groups = std::min<int64_t>(total_units, 2 * resident_wgs);
  const UnitGrid grid{cutlass::FastDivmod(static_cast<int>(chunks_per_row)), static_cast<uint32_t>(total_units)};
  const float eps = is_static ? 0.0f : kScaleEps;

  auto& queue = dpcppGetCurrentQueue();
  const sycl::range<1> global_range(num_groups * wg_lanes);
  const sycl::range<1> local_range(wg_lanes);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Per-tensor FP8 quant: one scale/mul per input element. Memory-bound.
  const double flops = static_cast<double>(num_elements);
  const double bytes = static_cast<double>(num_elements) * static_cast<double>(input.element_size()) +
                       static_cast<double>(num_elements) * static_cast<double>(output_q.element_size()) +
                       static_cast<double>(output_s.numel()) * static_cast<double>(output_s.element_size());
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE("per_tensor_quant_fp8", profiling_queue, bytes, flops);
#endif

  // The stream queue is in-order, so the quant kernel observes the absmax result
  // without a host sync (keeps the dynamic path XPU-graph capturable).
  auto launch = [&](auto in_tag, auto out_tag, auto vec_tag) {
    using T = decltype(in_tag);
    using OutT = decltype(out_tag);
    constexpr int VEC = decltype(vec_tag)::value;
    const T* in_ptr = static_cast<const T*>(input.data_ptr());
    auto* out_ptr = static_cast<uint8_t*>(output_q.data_ptr());
    if (!is_static) {
      output_s.zero_();  // the absmax pass only raises it
      sycl_kernel_submit(
          global_range,
          local_range,
          queue,
          PerTensorAbsMaxKernel<T, OutT, VEC>(in_ptr, output_s.data_ptr<float>(), view, grid));
    }
    sycl_kernel_submit(
        global_range,
        local_range,
        queue,
        PerTensorQuantFP8Kernel<T, OutT, VEC>(in_ptr, out_ptr, output_s.data_ptr<float>(), eps, view, grid));
  };

  // pick_vec_size returns 16, 8, 4, 2 or 1.
  auto launch_vec = [&](auto in_tag, auto out_tag) {
    SGL_DISPATCH_VEC_SIZE(vec_size, [&] { launch(in_tag, out_tag, std::integral_constant<int, VEC_SIZE>{}); });
  };

  const bool is_e5m2 = output_q.scalar_type() == at::ScalarType::Float8_e5m2;
  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_tensor_quant_fp8", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    if (is_e5m2) {
      launch_vec(sycl_scalar_t{}, c10::Float8_e5m2{});
    } else {
      launch_vec(sycl_scalar_t{}, c10::Float8_e4m3fn{});
    }
  });
}
