// SPDX-License-Identifier: Apache-2.0
// Which E8M0 B-scale tensors the Xe3 MX MoE kernels can read in place.
#pragma once

#include <ATen/ATen.h>

#include <cstdint>

namespace at::native::xpu {

// The E8M0 B scales arrive as a logical [E, N, K/BS] tensor. The MX mainloops
// (the pointer-table runner and the W4A4 collective) read them N-dense,
// [E, K/BS, N] dense per expert. True when s already sits that way, e.g. as
// prepare_moe_b_scales_mn_major stores it, so no per-call transpose is needed:
// element (e, n, k) at e * N * K/BS + n + k * N. A size-1 dimension places
// nothing, so its stride is not checked (for K/BS == 1 the row-major and
// N-dense layouts are the same memory). The one rule for both paths, so they
// cannot disagree on a tensor.
inline bool moe_b_scales_are_mn_major(const at::Tensor& s, int64_t n, int64_t scale_k) {
  return s.dim() == 3 && s.size(1) == n && s.size(2) == scale_k && s.stride(0) == n * scale_k &&
         (n == 1 || s.stride(1) == 1) && (scale_k == 1 || s.stride(2) == n);
}

}  // namespace at::native::xpu
