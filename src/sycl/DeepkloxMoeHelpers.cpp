// Per-call helpers for the deepklox MoE grouped GEMM (python/sgl_kernel/moe.py):
// the A-scale surface packer, per-token FP8 activation quantization, and the
// fused producers of both GEMMs' quantized A operands. Each is one kernel
// launch with no host sync; built from torch ops they cost milliseconds per
// call, and torch's advanced indexing at surface sizes loses the device on CRI.
#include <ATen/ATen.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <limits>
#include <sycl/sycl.hpp>

#include "SYCLHelpers.h"
#include "Utils.h"
#include "cutlass/float8.h"
#include "sgl_kernel_export.h"

#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
// quantize_xe.hpp uses cute::Int and cute::ceil_div without including them.
// clang-format off
#include <cute/tensor.hpp>
#include <cute/arch/quantize_xe.hpp>
// clang-format on
#endif

namespace {

constexpr int kPackWorkGroup = 256;
constexpr int kPackChunk = kPackWorkGroup * 16;  // surface entries per work-group
constexpr int kMaxExperts = 4096;

// deepklox's A-scale surface (deepklox::moe::ScaleABlock), as
// python/sgl_kernel/deepklox_scale_layout.py reads it from the installed
// deepklox: expert e's block is round_up(m_e, row_align) rows x scale_k,
// MN-major with (row j, k) at j + k * rows, its size rounded up to align_elems
// entries.
struct MoeScaleLayout {
  int64_t row_align;
  int64_t align_elems;
  int64_t rows(int64_t m) const {
    return (m + row_align - 1) / row_align * row_align;
  }
  int64_t elems(int64_t m, int64_t scale_k) const {
    return (rows(m) * scale_k + align_elems - 1) / align_elems * align_elems;
  }
  // A surface large enough for any counts summing to total over num_experts
  // (scale_a_max_elems); pre-#847 moe_gemm wants whole 64-row multiples.
  int64_t max_elems(int64_t total, int64_t num_experts, int64_t scale_k) const {
    if (align_elems == 1) return (total + (row_align - 1) * num_experts) / row_align * row_align * scale_k;
    const int64_t n = (total + (row_align - 1) * num_experts) * scale_k + (align_elems - 1) * num_experts;
    return n / align_elems * align_elems;
  }
};

inline MoeScaleLayout scale_layout(int64_t row_align, int64_t align_elems) {
  TORCH_CHECK(
      row_align > 0 && align_elems > 0,
      "row_align and align_elems must be positive, got ",
      row_align,
      " and ",
      align_elems);
  return {row_align, align_elems};
}

// Fills deepklox's dynamic-M A-scale surface (MoeScaleLayout). Padding rows,
// each block's alignment tail and the tail past the last expert are zero.
// Work-groups g < E * slots write expert g / slots's block, slot g % slots
// taking every slots-th chunk of it; the rest zero the tail. The counts are
// device-only, so at decode most groups find their expert empty or their
// slot past its block and leave before touching memory.
template <typename T>
struct PackAScalesKernel {
  PackAScalesKernel(
      const T* src,
      const int32_t* counts,
      T* surface,
      int64_t surface_len,
      int num_experts,
      int scale_k,
      int src_k,
      int64_t slots,
      MoeScaleLayout layout)
      : src_(src),
        counts_(counts),
        surface_(surface),
        surface_len_(surface_len),
        num_experts_(num_experts),
        scale_k_(scale_k),
        src_k_(src_k),
        slots_(slots),
        layout_(layout) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t g = item.get_group(0);
    const bool tail = g >= num_experts_ * slots_;
    const int e = tail ? num_experts_ : static_cast<int>(g / slots_);
    // An expert's work-groups take its chunks slot, slot + slots_, ...; the
    // tail's each zero one chunk.
    const int64_t first = tail ? g - num_experts_ * slots_ : g % slots_;
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    const int64_t count = tail ? 0 : counts_[e];
    const int64_t padded = layout_.rows(count);
    const int64_t block_elems = layout_.elems(count, scale_k_);
    // Uniform per group, so leaving here keeps the collectives below whole.
    if (!tail && first * kPackChunk >= block_elems) return;

    int64_t rows_before = 0, block = 0;
    for (int i = lid; i < e; i += wg) {
      const int64_t c = counts_[i];
      rows_before += c;
      block += layout_.elems(c, scale_k_);
    }
    rows_before = sycl::reduce_over_group(item.get_group(), rows_before, sycl::plus<int64_t>());
    block = sycl::reduce_over_group(item.get_group(), block, sycl::plus<int64_t>());

    if (tail) {
      const int64_t begin = block + first * kPackChunk;
      for (int64_t pos = begin + lid; pos < sycl::min(begin + kPackChunk, surface_len_); pos += wg)
        surface_[pos] = T(0);
      return;
    }
    // Never past the surface, whatever size the caller gave it.
    const int64_t limit = sycl::min(block_elems, surface_len_ - block);
    for (int64_t begin = first * kPackChunk; begin < limit; begin += slots_ * kPackChunk) {
      const int64_t end = sycl::min(begin + kPackChunk, limit);
      // idx runs along rows within one k column, so consecutive work-items
      // store to consecutive bytes.
      for (int64_t idx = begin + lid; idx < end; idx += wg) {
        const int64_t k = idx / padded;
        const int64_t j = idx - k * padded;
        surface_[block + idx] =
            k < scale_k_ && j < count ? src_[(rows_before + j) * src_k_ + (src_k_ == 1 ? 0 : k)] : T(0);
      }
    }
  }

  const T* src_;
  const int32_t* counts_;
  T* surface_;
  int64_t surface_len_;
  int num_experts_;
  int scale_k_;
  int src_k_;
  int64_t slots_;
  MoeScaleLayout layout_;
};

// One work-group per row: FP8 e4m3 values with one power-of-two (E8M0) scale,
// 2^ceil(log2(max|x| / 448)), written as its biased exponent byte.
template <typename scalar_t>
struct QuantFp8PerTokenKernel {
  QuantFp8PerTokenKernel(const scalar_t* x, c10::Float8_e4m3fn* q, uint8_t* scale, int64_t k)
      : x_(x), q_(q), scale_(scale), k_(k) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t row = item.get_group(0);
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    const scalar_t* x = x_ + row * k_;
    float amax = 0.f;
    for (int64_t i = lid; i < k_; i += wg)
      amax = sycl::fmax(amax, sycl::fabs(static_cast<float>(x[i])));
    amax = sycl::reduce_over_group(item.get_group(), amax, sycl::maximum<float>());
    // ceil(log2(v)) from frexp, exactly: v = m * 2^e with m in [0.5, 1).
    const float v = sycl::fmax(amax, 1e-10f) / 448.f;
    int e;
    const float m = sycl::frexp(v, &e);
    const int exponent = (m == 0.5f) ? e - 1 : e;
    const float inv_scale = sycl::ldexp(1.f, -exponent);
    c10::Float8_e4m3fn* q = q_ + row * k_;
    for (int64_t i = lid; i < k_; i += wg)
      q[i] = c10::Float8_e4m3fn(sycl::clamp(static_cast<float>(x[i]) * inv_scale, -448.f, 448.f));
    if (lid == 0) scale_[row] = static_cast<uint8_t>(exponent + 127);
  }

  const scalar_t* x_;
  c10::Float8_e4m3fn* q_;
  uint8_t* scale_;
  int64_t k_;
};

// ---------------------------------------------------------------------------
// Fused A-operand producers. The unfused path builds each GEMM's quantized A
// in three launches (scatter or activation, quantize, pack the scales); these
// do it in one, writing the values and the scales straight into deepklox's
// surface. Work-groups own a chunk of one route's (token, top-k slot) row:
// rows of the expert-grouped operand are the routes' c_map positions, as
// scatter_tokens_to_experts lays them out.

// The kinds moe.py passes as `kind`.
enum class MoeQuantKind : int { kMxfp8 = 0, kFp8Block = 1, kMxfp4 = 2 };

template <MoeQuantKind K>
struct MoeQuantTraits;
template <>
struct MoeQuantTraits<MoeQuantKind::kMxfp8> {
  static constexpr int kGroup = 32;
  static constexpr int kQBytes = 32;
  using scale_t = uint8_t;
};
template <>
struct MoeQuantTraits<MoeQuantKind::kFp8Block> {
  static constexpr int kGroup = 128;
  static constexpr int kQBytes = 128;
  using scale_t = float;
};
template <>
struct MoeQuantTraits<MoeQuantKind::kMxfp4> {
  static constexpr int kGroup = 32;
  static constexpr int kQBytes = 16;
  using scale_t = uint8_t;
};

// quantize_to_e2m1 of per_token_group_quant_fp4.cpp: roundTiesToEven on the
// e2m1 magnitudes.
inline uint8_t moe_e2m1(float val) {
  const uint8_t sign = val < 0.0f ? 1 : 0;
  const float a = sycl::fabs(val);
  const uint8_t code = static_cast<uint8_t>(
      static_cast<int>(a > 0.25f) + static_cast<int>(a >= 0.75f) + static_cast<int>(a > 1.25f) +
      static_cast<int>(a >= 1.75f) + static_cast<int>(a > 2.5f) + static_cast<int>(a >= 3.5f) +
      static_cast<int>(a > 5.0f));
  return (sign << 3) | code;
}

// The e4m3 conversion of per_token_group_quant_8bit v1, which on Xe35 runs
// 16-wide sub-groups and so takes its fused-VISA atom: multiply in fp32, round
// to fp16, then to e4m3. That is not cutlass::float_e4m3_t's single rounding;
// the two differ whenever the scaled value is inexact in fp16, as with any
// FP8-block scale.
// The atom is sub-group-wide inline asm taking one scale for all lanes, which
// holds since every lane of a sub-group quantizes the same group.
inline void moe_to_e4m3(const float* v, float inv, uint8_t* q, int n) {
#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
  using Atom = cute::Xe_Quantize_Optimized<float, cutlass::float_e4m3_t>;
  cute::intel::float4 scales{inv, inv, inv, inv};
  for (int t = 0; t < n; t += 4) {
    cute::intel::float4 src{v[t], t + 1 < n ? v[t + 1] : 0.f, t + 2 < n ? v[t + 2] : 0.f, t + 3 < n ? v[t + 3] : 0.f};
    cute::intel::uchar4 dst;
    Atom::quantize(&src, &dst, scales);
    for (int u = 0; u < 4 && t + u < n; ++u)
      q[t + u] = dst[u];
  }
#else
  for (int t = 0; t < n; ++t)
    q[t] = sycl::bit_cast<uint8_t>(cutlass::float_e4m3_t(sycl::fmin(sycl::fmax(v[t] * inv, -448.f), 448.f)));
#endif
}

// The SYCL element type the activation kernels compute in.
template <typename T>
struct MoeSyclType;
template <>
struct MoeSyclType<at::BFloat16> {
  using type = sycl::ext::oneapi::bfloat16;
};
template <>
struct MoeSyclType<at::Half> {
  using type = sycl::half;
};

// SiLU(gate) * up exactly as fused_experts' activation kernels compute it:
// silu_mul_dpcpp_functor, whose opmath type is the element type itself (so the
// quotient and the product each round to it, with the same sycl::native::exp),
// or silu_and_mul_clamp_elem when limit > 0.
template <typename T>
inline float moe_silu_mul(T gate, T up, float limit) {
  using S = typename MoeSyclType<T>::type;
  const S a = sycl::bit_cast<S>(gate), b = sycl::bit_cast<S>(up);
  if (limit > 0.f) {
    using bf16_t = sycl::ext::oneapi::bfloat16;
    constexpr float kLog2e = 1.442695040888963f;
    const float lim = static_cast<float>(static_cast<bf16_t>(limit));
    const float g = static_cast<float>(
        static_cast<bf16_t>(sycl::fmin(static_cast<float>(static_cast<bf16_t>(static_cast<float>(a))), lim)));
    const float u = static_cast<float>(static_cast<bf16_t>(
        sycl::fmax(-lim, sycl::fmin(static_cast<float>(static_cast<bf16_t>(static_cast<float>(b))), lim))));
    const float sig = sycl::native::recip(1.0f + sycl::native::exp2(-g * kLog2e));
    return static_cast<float>(static_cast<S>(g * sig * u));
  }
  return static_cast<float>(static_cast<S>((S(a)) / (1.0f + sycl::native::exp(S(-a))) * S(b)));
}

// Where route `route` lands: its row of the expert-grouped operand, and that
// row's place in its expert's block of the A-scale surface. False for a route
// with no local expert, which deepklox_moe_route gives c_map -1. Uniform per
// work-group.
struct MoeRouteSlot {
  int64_t row;     // c_map position
  int64_t j;       // row within the expert
  int64_t count;   // the expert's rows
  int64_t padded;  // its block's rows
  int64_t elems;   // its block's elements, alignment tail included
  int64_t block;   // first surface entry of the expert's block
};

// offsets is deepklox_moe_route's [3, E]: the experts' first rows, then their
// blocks' first entries in GEMM1's and in GEMM2's surface (block_slot 1, 2).
inline bool moe_route_slot(
    int64_t route,
    const int32_t* topk_ids,
    const int32_t* c_map,
    const int32_t* counts,
    const int32_t* offsets,
    int num_experts,
    int block_slot,
    int scale_k,
    const MoeScaleLayout& layout,
    MoeRouteSlot& s) {
  const int e = topk_ids[route];
  s.row = c_map[route];
  if (s.row < 0) return false;
  s.count = counts[e];
  s.padded = layout.rows(s.count);
  s.elems = layout.elems(s.count, scale_k);
  s.j = s.row - offsets[e];
  s.block = offsets[block_slot * num_experts + e];
  return true;
}

// The deepklox path's whole routing step in one work-group (below
// kRouteTiledMinRoutes; above it MoeRouteTileKernel does the same): per-expert row
// counts; offsets [3, E] with the rows of the experts before e, then where
// expert e's block starts in GEMM1's surface (scale_k1) and in GEMM2's
// (scale_k2), which differ once blocks are aligned; and c_map,
// each route's row of the expert-grouped operands. It replaces
// prepare_moe_input's three launches and a scan; routes with no local expert
// (negative ids under expert parallelism, or ids past num_experts) get -1.
// Rows within an expert come in atomic order, as prepare_moe_input's do.
// With next_out (the tiled path's pass 2), counts already holds the
// per-expert counts: the kernel only scans them into offsets and writes each
// expert's first row to next_out, leaving c_map to MoeRouteTileKernel<true>.
struct MoeRouteKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  MoeRouteKernel(
      const int32_t* topk_ids,
      int64_t routes,
      int num_experts,
      int64_t scale_k1,
      int64_t scale_k2,
      MoeScaleLayout layout,
      int32_t* counts,
      int32_t* c_map,
      int32_t* offsets,
      int32_t* next_out = nullptr)
      : topk_ids_(topk_ids),
        routes_(routes),
        num_experts_(num_experts),
        scale_k1_(scale_k1),
        scale_k2_(scale_k2),
        layout_(layout),
        counts_(counts),
        c_map_(c_map),
        offsets_(offsets),
        next_out_(next_out) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    next_ = sycl::local_accessor<int32_t, 1>(num_experts_, cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    using local_atomic = sycl::atomic_ref<
        int32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>;
    auto group = item.get_group();
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    // With next_out (pass 2 of the tiled path) the counts are read straight
    // from global memory and the first rows written straight to next_out, so
    // that pass needs no local memory, barrier or copy-out loop.
    const bool counts_given = next_out_ != nullptr;
    if (!counts_given) {
      for (int e = lid; e < num_experts_; e += wg)
        next_[e] = 0;
      sycl::group_barrier(group);
      for (int64_t r = lid; r < routes_; r += wg) {
        const int e = topk_ids_[r];
        if (e >= 0 && e < num_experts_) local_atomic(next_[e]).fetch_add(1);
      }
      sycl::group_barrier(group);
    }
    int32_t rows_carry = 0, block1_carry = 0, block2_carry = 0;
    for (int base = 0; base < num_experts_; base += wg) {
      const int e = base + lid;
      const int32_t count = e < num_experts_ ? (counts_given ? counts_[e] : next_[e]) : 0;
      const int32_t block1 = static_cast<int32_t>(layout_.elems(count, scale_k1_));
      const int32_t block2 = static_cast<int32_t>(layout_.elems(count, scale_k2_));
      const int32_t rows_excl = sycl::exclusive_scan_over_group(group, count, sycl::plus<int32_t>());
      const int32_t block1_excl = sycl::exclusive_scan_over_group(group, block1, sycl::plus<int32_t>());
      const int32_t block2_excl = sycl::exclusive_scan_over_group(group, block2, sycl::plus<int32_t>());
      if (e < num_experts_) {
        const int32_t first = rows_carry + rows_excl;  // the expert's next free row
        offsets_[e] = first;
        offsets_[num_experts_ + e] = block1_carry + block1_excl;
        offsets_[2 * num_experts_ + e] = block2_carry + block2_excl;
        if (counts_given) {
          next_out_[e] = first;
        } else {
          counts_[e] = count;
          next_[e] = first;
        }
      }
      rows_carry += sycl::reduce_over_group(group, count, sycl::plus<int32_t>());
      block1_carry += sycl::reduce_over_group(group, block1, sycl::plus<int32_t>());
      block2_carry += sycl::reduce_over_group(group, block2, sycl::plus<int32_t>());
    }
    if (counts_given) return;  // uniform over the work-group
    sycl::group_barrier(group);
    for (int64_t r = lid; r < routes_; r += wg) {
      const int e = topk_ids_[r];
      c_map_[r] = e >= 0 && e < num_experts_ ? local_atomic(next_[e]).fetch_add(1) : -1;
    }
  }

  const int32_t* topk_ids_;
  int64_t routes_;
  int num_experts_;
  int64_t scale_k1_;
  int64_t scale_k2_;
  MoeScaleLayout layout_;
  int32_t* counts_;
  int32_t* c_map_;
  int32_t* offsets_;
  int32_t* next_out_;
  sycl::local_accessor<int32_t, 1> next_;
};

constexpr int kRouteWorkGroup = 1024;

// From this many routes on, one work-group's two passes over them (two local
// atomics per route on one Xe core) cost more than spreading them over the GPU
// in three launches: MoeRouteTileKernel<false>, MoeRouteKernel over the counts,
// MoeRouteTileKernel<true>. On CRI the tiled launches take ~21 us at any size;
// one work-group takes 17.5 us at 32K routes, 23 at 48K and 111 at 256K
// (32K-token prefill, top-8).
constexpr int64_t kRouteTiledMinRoutes = 49152;
constexpr int kRouteTileItems = 256;
constexpr int kRoutesPerItem = 4;
constexpr int64_t kRoutesPerTile = kRouteTileItems * kRoutesPerItem;

// One tile of kRoutesPerTile routes per work-group, counted per expert in local
// memory. Pass 1 (kAssign false) adds the tile's counts to the global counts
// (zeroed first). Pass 3 (kAssign true) reserves each expert's rows for the
// tile with one global atomic on next (each expert's first free row, from pass
// 2) and gives the tile's routes their rows in local atomic order; routes with
// no local expert get -1, as in MoeRouteKernel.
template <bool kAssign>
struct MoeRouteTileKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  MoeRouteTileKernel(const int32_t* topk_ids, int64_t routes, int num_experts, int32_t* counts_or_next, int32_t* c_map)
      : topk_ids_(topk_ids),
        routes_(routes),
        num_experts_(num_experts),
        counts_or_next_(counts_or_next),
        c_map_(c_map) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    tile_ = sycl::local_accessor<int32_t, 1>(num_experts_, cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    using local_atomic = sycl::atomic_ref<
        int32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>;
    using global_atomic = sycl::atomic_ref<
        int32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>;
    auto group = item.get_group();
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    const int64_t base = static_cast<int64_t>(item.get_group(0)) * kRoutesPerTile;
    for (int e = lid; e < num_experts_; e += wg)
      tile_[e] = 0;
    sycl::group_barrier(group);
    int expert[kRoutesPerItem];
    int32_t rank[kRoutesPerItem];
#pragma unroll
    for (int i = 0; i < kRoutesPerItem; ++i) {
      const int64_t r = base + i * wg + lid;
      const int e = r < routes_ ? topk_ids_[r] : -1;
      expert[i] = e >= 0 && e < num_experts_ ? e : -1;
      rank[i] = expert[i] >= 0 ? local_atomic(tile_[expert[i]]).fetch_add(1) : 0;
    }
    sycl::group_barrier(group);
    for (int e = lid; e < num_experts_; e += wg) {
      const int32_t n = tile_[e];
      if constexpr (kAssign) {
        tile_[e] = n > 0 ? global_atomic(counts_or_next_[e]).fetch_add(n) : 0;
      } else if (n > 0) {
        global_atomic(counts_or_next_[e]).fetch_add(n);
      }
    }
    if constexpr (kAssign) {
      sycl::group_barrier(group);
#pragma unroll
      for (int i = 0; i < kRoutesPerItem; ++i) {
        const int64_t r = base + i * wg + lid;
        if (r < routes_) c_map_[r] = expert[i] >= 0 ? tile_[expert[i]] + rank[i] : -1;
      }
    }
  }

  const int32_t* topk_ids_;
  int64_t routes_;
  int num_experts_;
  int32_t* counts_or_next_;
  int32_t* c_map_;
  sycl::local_accessor<int32_t, 1> tile_;
};

// The expert's last row also zeroes its block's padding rows, which keeps the
// surface equal to the packer's within every block (the tail past the last
// block is left alone: moe_gemm reads only the blocks). Each sub-group zeroes
// the column of the group it quantizes, so the work spreads over every chunk
// rather than piling on the few work-groups that hold last rows.
// The last group's sub-group also zeroes the block's alignment tail.
template <typename scale_t>
inline void moe_zero_padding(int lane, int g, int scale_k, const MoeRouteSlot& s, scale_t* surface) {
  if (s.j != s.count - 1) return;
  scale_t* column = surface + s.block + static_cast<int64_t>(g) * s.padded;
  for (int64_t r = s.count + lane; r < s.padded; r += 16)
    column[r] = scale_t(0);
  if (g != scale_k - 1) return;
  for (int64_t i = s.padded * scale_k + lane; i < s.elems; i += 16)
    surface[s.block + i] = scale_t(0);
}

constexpr int kFusedLanes = 16;        // one sub-group per quantization group
constexpr int kFusedGroupsPerWG = 16;  // sub-groups per work-group
constexpr int kFusedWorkGroup = kFusedLanes * kFusedGroupsPerWG;

// Quantizes one lane's kPer elements of a group whose absmax is amax into
// q (kPer bytes, kPer / 2 for MXFP4) and returns the group's scale, with the
// arithmetic of the standalone quantizers: per_token_group_quant_fp4 for
// MXFP4, per_token_group_quant_8bit v1 (eps 1e-10, range +-448) otherwise.
template <MoeQuantKind K, int kPer>
inline typename MoeQuantTraits<K>::scale_t moe_quant_lane(const float* v, float amax, uint8_t* q) {
  if constexpr (K == MoeQuantKind::kMxfp4) {
    // floor(log2(amax)) from the exponent field, which is exact, minus e2m1's emax of 2.
    const int field = static_cast<int>((sycl::bit_cast<uint32_t>(amax) >> 23) & 0xffu);
    const int floor_log2 = field == 0xff ? 129 : field - 127;
    const int e = sycl::clamp(floor_log2 - 2, -127, 127);
    const float inv = 1.0f / sycl::ldexp(1.0f, e);
#pragma unroll
    for (int t = 0; t < kPer; t += 2)
      q[t / 2] = moe_e2m1(v[t] * inv) | (moe_e2m1(v[t + 1] * inv) << 4);
    return static_cast<uint8_t>(e + 127);
  } else {
    float y_s = amax / 448.f;
    typename MoeQuantTraits<K>::scale_t scale;
    if constexpr (K == MoeQuantKind::kMxfp8) {
      const float exp_s = sycl::ceil(sycl::log2(sycl::fmax(y_s, 1e-10f)));
      y_s = sycl::exp2(exp_s);
      scale = static_cast<uint8_t>(static_cast<int>(exp_s) + 127);
    } else {
      scale = y_s;
    }
    moe_to_e4m3(v, 1.0f / y_s, q, kPer);
    return scale;
  }
}

// GEMM1's A, quantized before the scatter: work-group (token, chunk)
// quantizes kFusedGroupsPerWG groups of the token's row of x once, one 16-lane
// sub-group per group with G / 16 contiguous elements per lane, then stores the
// bytes and scales at each of the token's routes.
template <typename T, MoeQuantKind K>
struct MoeScatterQuantKernel {
  using Tr = MoeQuantTraits<K>;
  static constexpr int kPer = Tr::kGroup / kFusedLanes;
  static constexpr int kLaneBytes = K == MoeQuantKind::kMxfp4 ? kPer / 2 : kPer;

  MoeScatterQuantKernel(
      const T* x,
      int64_t width,
      int topk,
      int64_t chunks,
      const int32_t* topk_ids,
      const int32_t* c_map,
      const int32_t* counts,
      const int32_t* offsets,
      int num_experts,
      MoeScaleLayout layout,
      uint8_t* q,
      typename Tr::scale_t* surface)
      : x_(x),
        width_(width),
        topk_(topk),
        chunks_(chunks),
        topk_ids_(topk_ids),
        c_map_(c_map),
        counts_(counts),
        offsets_(offsets),
        num_experts_(num_experts),
        layout_(layout),
        q_(q),
        surface_(surface) {}

  [[sycl::reqd_sub_group_size(kFusedLanes)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t token = item.get_group(0) / chunks_;
    const int chunk = static_cast<int>(item.get_group(0) % chunks_);
    const int scale_k = static_cast<int>(width_ / Tr::kGroup);
    auto sg = item.get_sub_group();
    const int g = chunk * kFusedGroupsPerWG + static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const bool active = g < scale_k;  // uniform per sub-group

    float v[kPer];
    float amax = 1e-10f;
    if (active) {
      const T* x = x_ + token * width_ + static_cast<int64_t>(g) * Tr::kGroup + lane * kPer;
#pragma unroll
      for (int t = 0; t < kPer; ++t) {
        v[t] = static_cast<float>(x[t]);
        amax = sycl::fmax(amax, sycl::fabs(v[t]));
      }
    }
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    uint8_t lane_q[kLaneBytes];
    typename Tr::scale_t scale{};
    if (active) scale = moe_quant_lane<K, kPer>(v, amax, lane_q);

    for (int k = 0; k < topk_; ++k) {
      MoeRouteSlot s;
      if (!moe_route_slot(
              token * topk_ + k, topk_ids_, c_map_, counts_, offsets_, num_experts_, 1, scale_k, layout_, s))
        continue;
      if (!active) continue;
      moe_zero_padding(lane, g, scale_k, s, surface_);
      uint8_t* dst = q_ + s.row * scale_k * Tr::kQBytes + static_cast<int64_t>(g) * Tr::kQBytes + lane * kLaneBytes;
#pragma unroll
      for (int b = 0; b < kLaneBytes; ++b)
        dst[b] = lane_q[b];
      if (lane == 0) surface_[s.block + static_cast<int64_t>(g) * s.padded + s.j] = scale;
    }
  }

  const T* x_;
  int64_t width_;
  int topk_;
  int64_t chunks_;
  const int32_t* topk_ids_;
  const int32_t* c_map_;
  const int32_t* counts_;
  const int32_t* offsets_;
  int num_experts_;
  MoeScaleLayout layout_;
  uint8_t* q_;
  typename Tr::scale_t* surface_;
};

// GEMM2's A: work-group (route, chunk) quantizes kFusedGroupsPerWG groups of
// SiLU(gate) * up of GEMM1's [gate | up] row at the route's position, one
// 16-lane sub-group per group with G / 16 contiguous elements per lane.
template <typename T, MoeQuantKind K>
struct MoeActQuantKernel {
  using Tr = MoeQuantTraits<K>;
  static constexpr int kPer = Tr::kGroup / kFusedLanes;

  MoeActQuantKernel(
      const T* src,
      int64_t width,
      float limit,
      int64_t chunks,
      const int32_t* topk_ids,
      const int32_t* c_map,
      const int32_t* counts,
      const int32_t* offsets,
      int num_experts,
      MoeScaleLayout layout,
      uint8_t* q,
      typename Tr::scale_t* surface)
      : src_(src),
        width_(width),
        limit_(limit),
        chunks_(chunks),
        topk_ids_(topk_ids),
        c_map_(c_map),
        counts_(counts),
        offsets_(offsets),
        num_experts_(num_experts),
        layout_(layout),
        q_(q),
        surface_(surface) {}

  [[sycl::reqd_sub_group_size(kFusedLanes)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t route = item.get_group(0) / chunks_;
    const int chunk = static_cast<int>(item.get_group(0) % chunks_);
    const int scale_k = static_cast<int>(width_ / Tr::kGroup);
    MoeRouteSlot s;
    if (!moe_route_slot(route, topk_ids_, c_map_, counts_, offsets_, num_experts_, 2, scale_k, layout_, s)) return;

    auto sg = item.get_sub_group();
    const int g = chunk * kFusedGroupsPerWG + static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const bool active = g < scale_k;  // uniform per sub-group
    const int64_t col = static_cast<int64_t>(g) * Tr::kGroup + lane * kPer;
    float v[kPer];
    float amax = 1e-10f;
    if (active) {
      const T* gate = src_ + s.row * 2 * width_ + col;
#pragma unroll
      for (int t = 0; t < kPer; ++t)
        v[t] = moe_silu_mul(gate[t], gate[width_ + t], limit_);
#pragma unroll
      for (int t = 0; t < kPer; ++t)
        amax = sycl::fmax(amax, sycl::fabs(v[t]));
    }
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    if (!active) return;
    moe_zero_padding(lane, g, scale_k, s, surface_);

    constexpr int kLaneBytes = K == MoeQuantKind::kMxfp4 ? kPer / 2 : kPer;
    uint8_t* dst = q_ + s.row * scale_k * Tr::kQBytes + static_cast<int64_t>(g) * Tr::kQBytes + lane * kLaneBytes;
    const typename Tr::scale_t scale = moe_quant_lane<K, kPer>(v, amax, dst);
    if (lane == 0) surface_[s.block + static_cast<int64_t>(g) * s.padded + s.j] = scale;
  }

  const T* src_;
  int64_t width_;
  float limit_;
  int64_t chunks_;
  const int32_t* topk_ids_;
  const int32_t* c_map_;
  const int32_t* counts_;
  const int32_t* offsets_;
  int num_experts_;
  MoeScaleLayout layout_;
  uint8_t* q_;
  typename Tr::scale_t* surface_;
};

// Work-groups per row of `width`: one per kFusedGroupsPerWG quantization groups.
template <MoeQuantKind K>
inline int64_t moe_chunks(int64_t width) {
  const int64_t scale_k = width / MoeQuantTraits<K>::kGroup;
  return (scale_k + kFusedGroupsPerWG - 1) / kFusedGroupsPerWG;
}

// Calls fn.template operator()<T, K>() for the tensor's dtype and the kind.
template <typename Fn>
void dispatch_moe_quant(const torch::Tensor& t, int64_t kind, Fn&& fn) {
  const auto by_kind = [&]<typename T>() {
    switch (static_cast<MoeQuantKind>(kind)) {
      case MoeQuantKind::kMxfp8:
        return fn.template operator()<T, MoeQuantKind::kMxfp8>();
      case MoeQuantKind::kFp8Block:
        return fn.template operator()<T, MoeQuantKind::kFp8Block>();
      case MoeQuantKind::kMxfp4:
        return fn.template operator()<T, MoeQuantKind::kMxfp4>();
    }
    TORCH_CHECK(false, "unknown deepklox MoE quant kind ", kind);
  };
  if (t.scalar_type() == at::kBFloat16) return by_kind.template operator()<at::BFloat16>();
  TORCH_CHECK(t.scalar_type() == at::kHalf, "bf16 or fp16 activations expected, got ", t.scalar_type());
  by_kind.template operator()<at::Half>();
}

// The fused producers' argument checks. Each kernel writes routed row r of
// out_q at r * scale_k * kQBytes bytes and its expert's whole block of the
// surface, which must fit any counts over out_q's rows (moe.py's
// _deepklox_fused_a allocates that bound).
template <MoeQuantKind K>
void check_fused_args(
    const char* op,
    int64_t width,
    const torch::Tensor& topk_ids,
    const torch::Tensor& c_map,
    const torch::Tensor& m_counts,
    const torch::Tensor& offsets,
    const torch::Tensor& out_q,
    const torch::Tensor& surface,
    const MoeScaleLayout& layout) {
  using Tr = MoeQuantTraits<K>;
  TORCH_CHECK(width % Tr::kGroup == 0, op, ": K = ", width, " is not a multiple of the group size ", Tr::kGroup);
  for (const torch::Tensor* t : {&topk_ids, &c_map, &m_counts, &offsets})
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous(), op, ": routing tensors must be contiguous int32");
  TORCH_CHECK(c_map.numel() == topk_ids.numel(), op, ": topk_ids and c_map differ in length");
  const int64_t num_experts = m_counts.numel(), scale_k = width / Tr::kGroup;
  TORCH_CHECK(num_experts <= kMaxExperts, op, ": at most ", kMaxExperts, " experts");
  TORCH_CHECK(offsets.numel() == 3 * num_experts, op, ": offsets must be deepklox_moe_route's [3, num_experts]");
  const int64_t row_bytes = scale_k * Tr::kQBytes;
  TORCH_CHECK(
      out_q.dim() == 2 && out_q.is_contiguous() && out_q.element_size() == 1 && out_q.size(1) == row_bytes,
      op,
      ": out_q must be a contiguous [rows, ",
      row_bytes,
      "] byte tensor, got ",
      out_q.sizes());
  TORCH_CHECK(
      surface.is_contiguous() && surface.element_size() == sizeof(typename Tr::scale_t), op, ": bad surface dtype");
  const int64_t needed = layout.max_elems(out_q.size(0), num_experts, scale_k);
  TORCH_CHECK(surface.numel() >= needed, op, ": surface holds ", surface.numel(), " scales, needs ", needed);
}

}  // namespace

SGL_KERNEL_EXPORT void deepklox_pack_a_scales(
    const torch::Tensor& a_scale,   // [rows, src_k] or [rows]; 1- or 4-byte elements
    const torch::Tensor& m_counts,  // [num_experts] int32, device
    int64_t scale_k,                // stored entries per row in the surface
    int64_t row_align,              // deepklox_a_scale_layout().row_align
    int64_t align_elems,            // its align_elems for the surface's element size
    torch::Tensor& surface)         // [surface_len], same element size as a_scale
{
  const MoeScaleLayout layout = scale_layout(row_align, align_elems);
  TORCH_CHECK(a_scale.is_contiguous() && surface.is_contiguous(), "a_scale and surface must be contiguous");
  TORCH_CHECK(m_counts.scalar_type() == at::kInt && m_counts.dim() == 1 && m_counts.is_contiguous());
  TORCH_CHECK(a_scale.element_size() == surface.element_size(), "a_scale and surface element sizes differ");
  TORCH_CHECK(a_scale.dim() == 1 || a_scale.dim() == 2, "a_scale must be [rows] or [rows, scale_k]");
  const int num_experts = m_counts.numel();
  TORCH_CHECK(num_experts > 0 && num_experts <= kMaxExperts, "num_experts must be in [1, ", kMaxExperts, "]");
  const int src_k = a_scale.dim() == 1 ? 1 : a_scale.size(1);
  TORCH_CHECK(src_k == 1 || src_k == scale_k, "a_scale has ", src_k, " entries per row, the surface ", scale_k);
  const int64_t surface_len = surface.numel();
  if (surface_len == 0) return;

  auto queue = at::xpu::getCurrentXPUStream().queue();
  // No expert has more rows than a_scale, and the tail is no longer than the
  // surface, so these bounds need no count read back from the device.
  const int64_t block_chunks = (layout.elems(a_scale.size(0), scale_k) + kPackChunk - 1) / kPackChunk;
  const int64_t tail_chunks = (surface_len + kPackChunk - 1) / kPackChunk;
  // One expert may own every row, so each needs up to block_chunks chunks; but
  // together they own at most the surface, so cap the work-groups per expert
  // at its share of the surface and let each loop over its expert's chunks.
  // Without the cap, 65536 rows over 288 experts launch ~1M mostly empty groups.
  const int64_t slots = std::min(block_chunks, std::max<int64_t>(1, (tail_chunks + num_experts - 1) / num_experts));
  const int64_t groups = num_experts * slots + tail_chunks;
  sycl::range<1> global(groups * kPackWorkGroup), local(kPackWorkGroup);
  const int32_t* counts = m_counts.data_ptr<int32_t>();
  if (a_scale.element_size() == 1) {
    PackAScalesKernel<uint8_t> kernel(
        static_cast<const uint8_t*>(a_scale.data_ptr()),
        counts,
        static_cast<uint8_t*>(surface.data_ptr()),
        surface_len,
        num_experts,
        scale_k,
        src_k,
        slots,
        layout);
    sycl_kernel_submit(global, local, queue, kernel);
  } else {
    TORCH_CHECK(a_scale.element_size() == 4, "a_scale must have 1- or 4-byte elements");
    PackAScalesKernel<float> kernel(
        static_cast<const float*>(a_scale.data_ptr()),
        counts,
        static_cast<float*>(surface.data_ptr()),
        surface_len,
        num_experts,
        scale_k,
        src_k,
        slots,
        layout);
    sycl_kernel_submit(global, local, queue, kernel);
  }
}

SGL_KERNEL_EXPORT void deepklox_quant_fp8_per_token(
    const torch::Tensor& input,   // [rows, k] bf16 / fp16 / fp32
    torch::Tensor& output_q,      // [rows, k] float8_e4m3fn
    torch::Tensor& output_scale)  // [rows] uint8 E8M0 exponent bytes
{
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous(), "input must be a contiguous [rows, k] tensor");
  TORCH_CHECK(output_q.scalar_type() == at::kFloat8_e4m3fn && output_q.sizes() == input.sizes());
  TORCH_CHECK(output_scale.scalar_type() == at::kByte && output_scale.numel() == input.size(0));
  // The kernel writes both outputs as flat arrays.
  TORCH_CHECK(output_q.is_contiguous() && output_scale.is_contiguous(), "output_q and output_scale must be contiguous");
  const int64_t rows = input.size(0), k = input.size(1);
  if (rows == 0) return;
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const int wg = 256;
  sycl::range<1> global(rows * wg), local(wg);
  AT_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "deepklox_quant_fp8_per_token", [&] {
    QuantFp8PerTokenKernel<scalar_t> kernel(
        input.data_ptr<scalar_t>(), output_q.data_ptr<c10::Float8_e4m3fn>(), output_scale.data_ptr<uint8_t>(), k);
    sycl_kernel_submit(global, local, queue, kernel);
  });
}

SGL_KERNEL_EXPORT void deepklox_moe_route(
    const torch::Tensor& topk_ids,  // [routes] int32
    int64_t scale_k1,               // GEMM1's A-scale entries per row
    int64_t scale_k2,               // GEMM2's
    int64_t row_align,              // deepklox_a_scale_layout().row_align
    int64_t align_elems,            // its align_elems for the scales' element size
    torch::Tensor& m_counts,        // [num_experts] int32, written
    torch::Tensor& c_map,           // [routes] int32, written: route -> grouped row, -1 if dropped
    torch::Tensor& offsets)         // [3, num_experts] int32, written (MoeRouteKernel)
{
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&topk_ids, &m_counts, &c_map, &offsets})
    TORCH_CHECK(
        t->scalar_type() == at::kInt && t->is_contiguous(), "deepklox_moe_route: tensors must be contiguous int32");
  TORCH_CHECK(
      m_counts.numel() > 0 && m_counts.numel() <= kMaxExperts,
      "deepklox_moe_route: num_experts must be in [1, ",
      kMaxExperts,
      "]");
  const int num_experts = m_counts.numel();
  TORCH_CHECK(c_map.numel() == topk_ids.numel(), "deepklox_moe_route: c_map and topk_ids differ in length");
  TORCH_CHECK(offsets.numel() == 3 * num_experts, "deepklox_moe_route: offsets must be [3, num_experts]");
  const MoeScaleLayout layout = scale_layout(row_align, align_elems);
  const int64_t routes = topk_ids.numel();
  // offsets holds block starts as int32 surface entries.
  TORCH_CHECK(
      layout.max_elems(routes, num_experts, std::max(scale_k1, scale_k2)) <= std::numeric_limits<int32_t>::max(),
      "deepklox_moe_route: A-scale surface too large for int32 offsets");
  const int32_t* ids = topk_ids.data_ptr<int32_t>();
  int32_t* counts = m_counts.data_ptr<int32_t>();
  int32_t* rows = c_map.data_ptr<int32_t>();
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const sycl::range<1> one_group(kRouteWorkGroup);
  if (routes < kRouteTiledMinRoutes) {
    MoeRouteKernel kernel(
        ids, routes, num_experts, scale_k1, scale_k2, layout, counts, rows, offsets.data_ptr<int32_t>());
    sycl_kernel_submit(one_group, one_group, queue, kernel);
    return;
  }
  // Prefill-sized: count, scan and assign over every Xe core (MoeRouteTileKernel).
  const sycl::range<1> tiles(((routes + kRoutesPerTile - 1) / kRoutesPerTile) * kRouteTileItems);
  const sycl::range<1> tile(kRouteTileItems);
  torch::Tensor next = torch::empty({num_experts}, m_counts.options());
  m_counts.zero_();
  sycl_kernel_submit(tiles, tile, queue, MoeRouteTileKernel<false>(ids, routes, num_experts, counts, nullptr));
  MoeRouteKernel scan(
      ids,
      routes,
      num_experts,
      scale_k1,
      scale_k2,
      layout,
      counts,
      rows,
      offsets.data_ptr<int32_t>(),
      next.data_ptr<int32_t>());
  sycl_kernel_submit(one_group, one_group, queue, scan);
  sycl_kernel_submit(
      tiles, tile, queue, MoeRouteTileKernel<true>(ids, routes, num_experts, next.data_ptr<int32_t>(), rows));
}

SGL_KERNEL_EXPORT void deepklox_scatter_quant(
    const torch::Tensor& x,         // [tokens, K] bf16 / fp16
    const torch::Tensor& topk_ids,  // [tokens * topk] int32
    const torch::Tensor& c_map,     // [tokens * topk] int32, from deepklox_moe_route
    const torch::Tensor& m_counts,  // [num_experts] int32, from deepklox_moe_route
    const torch::Tensor& offsets,   // [3, num_experts] int32, from deepklox_moe_route
    int64_t kind,                   // 0 mxfp8, 1 fp8_block, 2 mxfp4
    int64_t row_align,              // as given to deepklox_moe_route
    int64_t align_elems,            // likewise
    torch::Tensor& out_q,           // [routed rows, K (or K / 2 for mxfp4)] bytes
    torch::Tensor& surface)         // deepklox A-scale surface
{
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "deepklox_scatter_quant: x must be a contiguous [tokens, K] tensor");
  const int64_t routes = topk_ids.numel(), tokens = x.size(0);
  if (routes == 0) return;
  TORCH_CHECK(tokens > 0 && routes % tokens == 0, "deepklox_scatter_quant: routes are not a multiple of tokens");
  const MoeScaleLayout layout = scale_layout(row_align, align_elems);
  auto queue = at::xpu::getCurrentXPUStream().queue();
  dispatch_moe_quant(x, kind, [&]<typename T, MoeQuantKind K>() {
    check_fused_args<K>(
        "deepklox_scatter_quant", x.size(1), topk_ids, c_map, m_counts, offsets, out_q, surface, layout);
    const int64_t chunks = moe_chunks<K>(x.size(1));
    MoeScatterQuantKernel<T, K> kernel(
        x.data_ptr<T>(),
        x.size(1),
        static_cast<int>(routes / tokens),
        chunks,
        topk_ids.data_ptr<int32_t>(),
        c_map.data_ptr<int32_t>(),
        m_counts.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        static_cast<int>(m_counts.numel()),
        layout,
        static_cast<uint8_t*>(out_q.data_ptr()),
        static_cast<typename MoeQuantTraits<K>::scale_t*>(surface.data_ptr()));
    sycl::range<1> global(tokens * chunks * kFusedWorkGroup), local(kFusedWorkGroup);
    sycl_kernel_submit(global, local, queue, kernel);
  });
}

SGL_KERNEL_EXPORT void deepklox_act_quant(
    const torch::Tensor& h,         // [rows, 2 * I] bf16 / fp16, GEMM1's [gate | up] rows
    const torch::Tensor& topk_ids,  // [routes] int32
    const torch::Tensor& c_map,     // [routes] int32
    const torch::Tensor& m_counts,  // [num_experts] int32
    int64_t kind,                   // 0 mxfp8, 1 fp8_block, 2 mxfp4
    double swiglu_limit,            // <= 0: plain SiLU
    const torch::Tensor& offsets,   // from deepklox_moe_route
    int64_t row_align,              // as given to deepklox_moe_route
    int64_t align_elems,            // likewise
    torch::Tensor& out_q,           // [rows, I (or I / 2 for mxfp4)] bytes
    torch::Tensor& surface)         // deepklox A-scale surface
{
  TORCH_CHECK(
      h.dim() == 2 && h.is_contiguous() && h.size(1) % 2 == 0,
      "deepklox_act_quant: h must be a contiguous [rows, 2 * I] tensor");
  const int64_t routes = topk_ids.numel();
  if (routes == 0) return;
  const MoeScaleLayout layout = scale_layout(row_align, align_elems);
  auto queue = at::xpu::getCurrentXPUStream().queue();
  dispatch_moe_quant(h, kind, [&]<typename T, MoeQuantKind K>() {
    check_fused_args<K>(
        "deepklox_act_quant", h.size(1) / 2, topk_ids, c_map, m_counts, offsets, out_q, surface, layout);
    TORCH_CHECK(out_q.size(0) == h.size(0), "deepklox_act_quant: out_q and h differ in rows");
    const int64_t chunks = moe_chunks<K>(h.size(1) / 2);
    MoeActQuantKernel<T, K> kernel(
        h.data_ptr<T>(),
        h.size(1) / 2,
        static_cast<float>(swiglu_limit),
        chunks,
        topk_ids.data_ptr<int32_t>(),
        c_map.data_ptr<int32_t>(),
        m_counts.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        static_cast<int>(m_counts.numel()),
        layout,
        static_cast<uint8_t*>(out_q.data_ptr()),
        static_cast<typename MoeQuantTraits<K>::scale_t*>(surface.data_ptr()));
    sycl::range<1> global(routes * chunks * kFusedWorkGroup), local(kFusedWorkGroup);
    sycl_kernel_submit(global, local, queue, kernel);
  });
}
