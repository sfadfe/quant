#!/usr/bin/env python3
"""Fused HIP kernels for NestedLinear (decode GEMV/GEMM and prefill dequant), via hipcc + ctypes.

Math (MatGPTQ, r = present bits, offset = (2^(8-r)-1)/2, g(j) = j // 128, permuted column order):
  W[o, j] = scale[o, g] * (q_shift[o, j] - (zero[o, g] - offset)),  q_shift = q_r << (8 - r)
Each stored field (width f, k = 8/f values per byte, byte j of a row holds columns j + i*in/k at
bit f*i) is placed at its fixed master bit position, so OR-ing the present fields gives q_shift.
With C8 = in/8, column a + b*C8 (a < C8, b < 8) sits in: 1-bit field byte a bit b; 2-bit field
byte a + (b%2)*C8 bits 2*(b/2); 4-bit field byte a + (b%4)*C8 bits 4*(b/4).

  gemv: y[t, o] = sum_g scale[o,g] * (sum_{j in g} q_shift[o,j] xp[t,j] - (zero[o,g]-offset) X[t,g]),
        xp = x[..., perm] (fp32), X[t, g] = sum_{j in g} xp[t, j]; fp32 accumulation.
  dequant: packed fields -> fp16 W in permuted (dequant_k) or original (dequant_orig_k) column order,
        bit-identical to NestedLinear.weight_perm() / weight().
Dispatch (linear): T = 1 prep16_k + gemv1m_k over a sibling group (q/k/v, gate/up; group_siblings) or one module;
T = 2..GEMV_MAX_T prep16t_k + gemvt_k; above: dequant_orig_k + F.linear. gemv_k / gemv1_k kept for tests and fallback.

Pointers are taken from the tensors at every call (arena views may move/disappear on demote).
Kernels run on torch's current stream of the tensors' device; all temporaries are allocated by
torch on that stream, so the caching allocator's stream ordering keeps them alive long enough.
The .so is built once per source hash into $NESTED_KERNEL_CACHE (default ~/.cache/nested_kernels).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

HIPCC = os.environ.get("NESTED_HIPCC", "/usr/bin/hipcc")
CACHE = Path(os.environ.get("NESTED_KERNEL_CACHE", str(Path.home() / ".cache" / "nested_kernels")))

# (width, master bit position of the field's LSB) per present field, in _seg_fields order.
MODES: list[tuple[tuple[int, int], ...]] = [
    ((2, 6), (1, 5), (1, 4), (4, 0)),  # 843 @ 8
    ((2, 6), (1, 5), (1, 4)),  # 843 @ 4
    ((2, 6), (1, 5)),  # 843 @ 3
    ((2, 6), (2, 4), (4, 0)),  # 842 @ 8
    ((2, 6), (2, 4)),  # 842 @ 4
    ((2, 6),),  # 842 @ 2
]
# (rows per wave, tokens per block) variants of the GEMV kernel
RT = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (1, 4), (2, 4), (1, 8), (2, 8), (1, 16)]

_SRC_BODY = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));

template <int W> struct NLd { static constexpr int n = W == 0 ? 0 : (W == 1 ? 1 : (W == 2 ? 2 : 4)); };

template <int W>
DEVI void load_field(uint32_t (&L)[4][4], const uint8_t* __restrict__ base, size_t row, int C8, int a0) {
  if constexpr (W != 0) {
    const uint8_t* p = base + row * (size_t)(W * C8) + a0;
#pragma unroll
    for (int m = 0; m < NLd<W>::n; ++m) {
      v4u t = *reinterpret_cast<const v4u*>(p + (size_t)m * C8);
      L[m][0] = t.x; L[m][1] = t.y; L[m][2] = t.z; L[m][3] = t.w;
    }
  }
}

template <int W, int P>
DEVI uint32_t extract(const uint32_t (&L)[4][4], int b, int d) {
  if constexpr (W == 0) return 0u;
  else if constexpr (W == 1) return ((L[0][d] >> b) & 0x01010101u) << P;
  else if constexpr (W == 2) return ((L[b & 1][d] >> (2 * (b >> 1))) & 0x03030303u) << P;
  else return ((L[b & 3][d] >> (4 * (b >> 2))) & 0x0F0F0F0Fu) << P;
}

#define FIELD_TPL int W0, int P0, int W1, int P1, int W2, int P2, int W3, int P3
#define FIELD_ARGS const uint8_t* __restrict__ f0, const uint8_t* __restrict__ f1, \
                   const uint8_t* __restrict__ f2, const uint8_t* __restrict__ f3

#define CODE(Lr, b, d) (extract<W0, P0>(Lr##0, b, d) | extract<W1, P1>(Lr##1, b, d) | \
                        extract<W2, P2>(Lr##2, b, d) | extract<W3, P3>(Lr##3, b, d))

// xp[t, j] = x[t, perm[j]] (fp32), X[t, g] = sum_{j in g} xp[t, j]. grid (G, T), block 128.
__global__ __launch_bounds__(128) void prep_k(const __half* __restrict__ x, const int64_t* __restrict__ perm,
                                              float* __restrict__ xp, float* __restrict__ X, int in, int G) {
  const int g = blockIdx.x, t = blockIdx.y;
  const int j = g * 128 + threadIdx.x;
  float v = __half2float(x[(size_t)t * in + perm[j]]);
  xp[(size_t)t * in + j] = v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  __shared__ float s[4];
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) X[(size_t)t * G + g] = (s[0] + s[1]) + (s[2] + s[3]);
}

// One wave per R rows; lanes stride over 16-byte chunks of the C8 range; TT tokens per block.
template <FIELD_TPL, int R, int TT>
__global__ __launch_bounds__(256) void gemv_k(FIELD_ARGS, const __half* __restrict__ scale,
                                              const __half* __restrict__ zero, float offset,
                                              const float* __restrict__ xp, const float* __restrict__ X,
                                              __half* __restrict__ y, int out, int in, int T) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int t0 = blockIdx.y * TT;
  const int row0 = (blockIdx.x * nw + wave) * R;
  if (row0 >= out) return;
  float part[R][TT];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) part[r][t] = 0.f;
  const float* xt[TT];
#pragma unroll
  for (int t = 0; t < TT; ++t) xt[t] = xp + (size_t)min(t0 + t, T - 1) * in;

  const int nchunk = C8 >> 4;
  for (int ch = lane; ch < nchunk; ch += 32) {
    const int a0 = ch << 4;
    uint32_t La0[R][4][4], La1[R][4][4], La2[R][4][4], La3[R][4][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t o = (size_t)(row0 + r);
      load_field<W0>(La0[r], f0, o, C8, a0);
      load_field<W1>(La1[r], f1, o, C8, a0);
      load_field<W2>(La2[r], f2, o, C8, a0);
      load_field<W3>(La3[r], f3, o, C8, a0);
    }
    const int gb = a0 >> 7;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      float s[R];
#pragma unroll
      for (int r = 0; r < R; ++r) s[r] = __half2float(scale[(size_t)(row0 + r) * G + gb + b * gstep]);
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        const v4f* xq = reinterpret_cast<const v4f*>(xt[t] + a0 + b * C8);
        v4f xv[4] = {xq[0], xq[1], xq[2], xq[3]};
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const uint32_t c = extract<W0, P0>(La0[r], b, d) | extract<W1, P1>(La1[r], b, d) |
                               extract<W2, P2>(La2[r], b, d) | extract<W3, P3>(La3[r], b, d);
            acc = fmaf((float)(c & 0xffu), xv[d].x, acc);
            acc = fmaf((float)((c >> 8) & 0xffu), xv[d].y, acc);
            acc = fmaf((float)((c >> 16) & 0xffu), xv[d].z, acc);
            acc = fmaf((float)(c >> 24), xv[d].w, acc);
          }
          part[r][t] = fmaf(s[r], acc, part[r][t]);
        }
      }
    }
  }
  // zero term: sum_g scale * (zero - offset) * X[t, g]
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t o = (size_t)(row0 + r);
    for (int g = lane; g < G; g += 32) {
      const float sz = __half2float(scale[o * G + g]) * (__half2float(zero[o * G + g]) - offset);
#pragma unroll
      for (int t = 0; t < TT; ++t) part[r][t] = fmaf(-sz, X[(size_t)min(t0 + t, T - 1) * G + g], part[r][t]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      float v = part[r][t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0 && t0 + t < T) y[(size_t)(t0 + t) * out + row0 + r] = __float2half(v);
    }
}

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
DEVI h2 as_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }

// T = 1 GEMV. x[perm] lives in LDS as fp16 (GATHER: gathered in-kernel, else copied from xp16 written by
// prep16_k), X[g] in LDS as fp32. Codes are turned into fp16 (1024 + q) with v_perm, one packed fp16 subtract
// of (1024 + zero) gives q - zero exactly; v_dot2 (fp32 accumulate); + offset * scale * X[g] per group at the
// end. Blocks are persistent over
// rows; each wave does R rows at a time; lanes stride over 16-byte chunks of the C8 range.
template <FIELD_TPL, int R, int GATHER>
__global__ __launch_bounds__(256) void gemv1_k(FIELD_ARGS, const __half* __restrict__ scale,
                                               const __half* __restrict__ zero, float zoff,
                                               const int64_t* __restrict__ perm, const __half* __restrict__ x,
                                               const __half* __restrict__ xp16, const float* __restrict__ Xg,
                                               __half* __restrict__ y, int out, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;                              // in/2 half2
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));  // G floats
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int nchunk = C8 >> 4;
  if constexpr (GATHER) {
    __half* xh = reinterpret_cast<__half*>(xs);
    for (int j = threadIdx.x; j < in; j += blockDim.x) xh[j] = x[perm[j]];
    __syncthreads();
    for (int g = wave; g < G; g += nw) {
      const uint32_t* p = xs + g * 64;
      float v = 0.f;
      for (int i = lane; i < 64; i += 32) { h2 hv = as_h2(p[i]); v += (float)hv.x + (float)hv.y; }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0) Xs[g] = v;
    }
  } else {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();

  for (int row0 = (blockIdx.x * nw + wave) * R; row0 < out; row0 += gridDim.x * nw * R) {
    float part[R];
#pragma unroll
    for (int r = 0; r < R; ++r) part[r] = 0.f;
    for (int ch = lane; ch < nchunk; ch += 32) {
      const int a0 = ch << 4;
      uint32_t La0[R][4][4], La1[R][4][4], La2[R][4][4], La3[R][4][4];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const size_t o = (size_t)(row0 + r);
        load_field<W0>(La0[r], f0, o, C8, a0);
        load_field<W1>(La1[r], f1, o, C8, a0);
        load_field<W2>(La2[r], f2, o, C8, a0);
        load_field<W3>(La3[r], f3, o, C8, a0);
      }
      const int gb = a0 >> 7;
      float s[R][8];
      h2 zz[R][8];  // 1024 + zero in fp16 (exact: zero is an integer < 256)
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const size_t gi = (size_t)(row0 + r) * G + gb + b * gstep;
          s[r][b] = __half2float(scale[gi]);
          const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
          zz[r][b] = (h2){z, z};
        }
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
        const v4u xa = xq[0], xb = xq[1];
        const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const uint32_t c = extract<W0, P0>(La0[r], b, d) | extract<W1, P1>(La1[r], b, d) |
                               extract<W2, P2>(La2[r], b, d) | extract<W3, P3>(La3[r], b, d);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz[r][b],
                                         as_h2(xv[2 * d]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz[r][b],
                                         as_h2(xv[2 * d + 1]), acc, false);
          }
          part[r] = fmaf(s[r][b], acc, part[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t o = (size_t)(row0 + r);
      if (zoff != 0.f)  // + offset * sum_g scale[o,g] * X[g]
        for (int g = lane; g < G; g += 32) part[r] = fmaf(__half2float(scale[o * G + g]) * zoff, Xs[g], part[r]);
      float v = part[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0) y[o] = __float2half(v);
    }
  }
}

// xp16[j] = x[perm[j]] (fp16), X[g] = sum_{j in g} (fp32). grid (G), block 128. T = 1.
__global__ __launch_bounds__(128) void prep16_k(const __half* __restrict__ x, const int64_t* __restrict__ perm,
                                                __half* __restrict__ xp, float* __restrict__ X) {
  const int g = blockIdx.x;
  const int j = g * 128 + threadIdx.x;
  const __half h = x[perm[j]];
  xp[j] = h;
  float v = __half2float(h);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  __shared__ float s[4];
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) X[g] = (s[0] + s[1]) + (s[2] + s[3]);
}

// Up to 3 matrices sharing one input (q/k/v, gate/up): rows [end[m-1], end[m]) of the concatenation belong to
// matrix m. Same math and layout as gemv1_k (GATHER = 0); one launch for the sibling group.
struct MSet {
  const uint8_t* f[3][4];
  const __half* scale[3];
  const __half* zero[3];
  __half* y[3];
  int end[3];
  const __half* res;  // optional residual for matrix 0: y = fp16(fp16(acc) + res) (decode_step.py)
};

template <FIELD_TPL, int R>
__global__ __launch_bounds__(256) void gemv1m_k(MSet ms, float zoff, const __half* __restrict__ xp16,
                                                const float* __restrict__ Xg, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int nchunk = C8 >> 4;
  {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();
  const int total = ms.end[2];
  for (int rr = __builtin_amdgcn_readfirstlane((blockIdx.x * nw + wave) * R); rr < total; rr += gridDim.x * nw * R) {
    const int m = rr < ms.end[0] ? 0 : (rr < ms.end[1] ? 1 : 2);
#define SEL(a) (m == 0 ? (a)[0] : (m == 1 ? (a)[1] : (a)[2]))
    const uint8_t* __restrict__ f0 = SEL(ms.f)[0];
    const uint8_t* __restrict__ f1 = SEL(ms.f)[1];
    const uint8_t* __restrict__ f2 = SEL(ms.f)[2];
    const uint8_t* __restrict__ f3 = SEL(ms.f)[3];
    const __half* __restrict__ scale = SEL(ms.scale);
    const __half* __restrict__ zero = SEL(ms.zero);
    __half* __restrict__ y = SEL(ms.y);
#undef SEL
    const int row0 = rr - (m == 0 ? 0 : (m == 1 ? ms.end[0] : ms.end[1]));
    float part[R];
#pragma unroll
    for (int r = 0; r < R; ++r) part[r] = 0.f;
    for (int ch = lane; ch < nchunk; ch += 32) {
      const int a0 = ch << 4;
      uint32_t La0[R][4][4], La1[R][4][4], La2[R][4][4], La3[R][4][4];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const size_t o = (size_t)(row0 + r);
        load_field<W0>(La0[r], f0, o, C8, a0);
        load_field<W1>(La1[r], f1, o, C8, a0);
        load_field<W2>(La2[r], f2, o, C8, a0);
        load_field<W3>(La3[r], f3, o, C8, a0);
      }
      const int gb = a0 >> 7;
      float s[R][8];
      h2 zz[R][8];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const size_t gi = (size_t)(row0 + r) * G + gb + b * gstep;
          s[r][b] = __half2float(scale[gi]);
          const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
          zz[r][b] = (h2){z, z};
        }
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
        const v4u xa = xq[0], xb = xq[1];
        const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const uint32_t c = extract<W0, P0>(La0[r], b, d) | extract<W1, P1>(La1[r], b, d) |
                               extract<W2, P2>(La2[r], b, d) | extract<W3, P3>(La3[r], b, d);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz[r][b],
                                         as_h2(xv[2 * d]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz[r][b],
                                         as_h2(xv[2 * d + 1]), acc, false);
          }
          part[r] = fmaf(s[r][b], acc, part[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t o = (size_t)(row0 + r);
      if (zoff != 0.f)
        for (int g = lane; g < G; g += 32) part[r] = fmaf(__half2float(scale[o * G + g]) * zoff, Xs[g], part[r]);
      float v = part[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0) {
        __half hv = __float2half(v);
        if (m == 0 && ms.res != nullptr) hv = __float2half(__half2float(hv) + __half2float(ms.res[o]));
        y[o] = hv;
      }
    }
  }
}

// xp16[t, j] = x[t, perm[j]] (fp16), X[t, g] (fp32). grid (G, T), block 128.
__global__ __launch_bounds__(128) void prep16t_k(const __half* __restrict__ x, const int64_t* __restrict__ perm,
                                                 __half* __restrict__ xp, float* __restrict__ X, int in, int G) {
  const int g = blockIdx.x, t = blockIdx.y;
  const int j = g * 128 + threadIdx.x;
  const __half h = x[(size_t)t * in + perm[j]];
  xp[(size_t)t * in + j] = h;
  float v = __half2float(h);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  __shared__ float s[4];
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) X[(size_t)t * G + g] = (s[0] + s[1]) + (s[2] + s[3]);
}

// 2 <= T <= 16 GEMV: TT tokens per block (blockIdx.y), fp16 xp16 read from global (L1/L2 resident), codes turned
// into fp16 (q - zero) once per chunk and reused for all TT tokens with v_dot2; persistent blocks over rows.
template <FIELD_TPL, int TT>
__global__ __launch_bounds__(256) void gemvt_k(FIELD_ARGS, const __half* __restrict__ scale,
                                               const __half* __restrict__ zero, float zoff,
                                               const __half* __restrict__ xp16, const float* __restrict__ Xg,
                                               __half* __restrict__ y, int out, int in, int T) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int nchunk = C8 >> 4;
  const int t0 = blockIdx.y * TT;
  const __half* xt[TT];
#pragma unroll
  for (int t = 0; t < TT; ++t) xt[t] = xp16 + (size_t)min(t0 + t, T - 1) * in;
  for (int row0 = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); row0 < out; row0 += gridDim.x * nw) {
    const size_t o = (size_t)row0;
    float part[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) part[t] = 0.f;
    for (int ch = lane; ch < nchunk; ch += 32) {
      const int a0 = ch << 4;
      uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
      load_field<W0>(La0, f0, o, C8, a0);
      load_field<W1>(La1, f1, o, C8, a0);
      load_field<W2>(La2, f2, o, C8, a0);
      load_field<W3>(La3, f3, o, C8, a0);
      const int gb = a0 >> 7;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const size_t gi = o * G + gb + b * gstep;
        const float s = __half2float(scale[gi]);
        const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
        const h2 zz = (h2){z, z};
        h2 cv[8];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint32_t c = extract<W0, P0>(La0, b, d) | extract<W1, P1>(La1, b, d) |
                             extract<W2, P2>(La2, b, d) | extract<W3, P3>(La3, b, d);
          cv[2 * d] = as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz;
          cv[2 * d + 1] = as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          const v4u* xq = reinterpret_cast<const v4u*>(xt[t] + a0 + b * C8);
          const v4u xa = xq[0], xb = xq[1];
          const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          float acc = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) acc = __builtin_amdgcn_fdot2(cv[k], as_h2(xv[k]), acc, false);
          part[t] = fmaf(s, acc, part[t]);
        }
      }
    }
    if (zoff != 0.f)
      for (int g = lane; g < G; g += 32) {
        const float sz = __half2float(scale[o * G + g]) * zoff;
#pragma unroll
        for (int t = 0; t < TT; ++t) part[t] = fmaf(sz, Xg[(size_t)min(t0 + t, T - 1) * G + g], part[t]);
      }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      float v = part[t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0 && t0 + t < T) y[(size_t)(t0 + t) * out + o] = __float2half(v);
    }
  }
}

// packed fields -> fp16 W[out, in]; ORIG: original column order (scatter through perm), else permuted.
template <FIELD_TPL, int ORIG>
__global__ __launch_bounds__(256) void dequant_k(FIELD_ARGS, const __half* __restrict__ scale,
                                                 const __half* __restrict__ zero, float offset,
                                                 const int64_t* __restrict__ perm, __half* __restrict__ Wt,
                                                 int out, int in) {
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int nchunk = C8 >> 4;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)out * nchunk) return;
  const size_t o = idx / nchunk;
  const int a0 = (int)(idx % nchunk) << 4;
  uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
  load_field<W0>(La0, f0, o, C8, a0);
  load_field<W1>(La1, f1, o, C8, a0);
  load_field<W2>(La2, f2, o, C8, a0);
  load_field<W3>(La3, f3, o, C8, a0);
  const int gb = a0 >> 7;
  __half* wr = Wt + o * (size_t)in;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const float s = __half2float(scale[o * G + gb + b * gstep]);
    const float zz = __half2float(zero[o * G + gb + b * gstep]) - offset;
    __half h[16];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const uint32_t c = extract<W0, P0>(La0, b, d) | extract<W1, P1>(La1, b, d) |
                         extract<W2, P2>(La2, b, d) | extract<W3, P3>(La3, b, d);
#pragma unroll
      for (int n = 0; n < 4; ++n) h[4 * d + n] = __float2half_rn(s * ((float)((c >> (8 * n)) & 0xffu) - zz));
    }
    const int col0 = a0 + b * C8;
    if constexpr (ORIG) {
#pragma unroll
      for (int i = 0; i < 16; ++i) wr[perm[col0 + i]] = h[i];
    } else {
      v4u* dst = reinterpret_cast<v4u*>(wr + col0);
      dst[0] = *reinterpret_cast<v4u*>(&h[0]);
      dst[1] = *reinterpret_cast<v4u*>(&h[8]);
    }
  }
}

// packed fields -> fp16 W[out, in] in original column order: one block per row dequantizes the row (permuted
// order, same math as dequant_k) into LDS, then writes W[o, j] = row[inv[j]] with 16-byte coalesced stores.
template <FIELD_TPL>
__global__ __launch_bounds__(128) void dequant_orig_k(FIELD_ARGS, const __half* __restrict__ scale,
                                                      const __half* __restrict__ zero, float offset,
                                                      const int64_t* __restrict__ inv, __half* __restrict__ Wt,
                                                      int out, int in) {
  extern __shared__ uint32_t lds[];
  __half* wl = reinterpret_cast<__half*>(lds);
  const int C8 = in >> 3;
  const int G = in >> 7;
  const int gstep = C8 >> 7;
  const int nchunk = C8 >> 4;
  const size_t o = blockIdx.x;
  for (int ch = threadIdx.x; ch < nchunk; ch += blockDim.x) {
    const int a0 = ch << 4;
    uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
    load_field<W0>(La0, f0, o, C8, a0);
    load_field<W1>(La1, f1, o, C8, a0);
    load_field<W2>(La2, f2, o, C8, a0);
    load_field<W3>(La3, f3, o, C8, a0);
    const int gb = a0 >> 7;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float s = __half2float(scale[o * G + gb + b * gstep]);
      const float zz = __half2float(zero[o * G + gb + b * gstep]) - offset;
      __half h[16];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const uint32_t c = extract<W0, P0>(La0, b, d) | extract<W1, P1>(La1, b, d) |
                           extract<W2, P2>(La2, b, d) | extract<W3, P3>(La3, b, d);
#pragma unroll
        for (int n = 0; n < 4; ++n) h[4 * d + n] = __float2half_rn(s * ((float)((c >> (8 * n)) & 0xffu) - zz));
      }
      v4u* dst = reinterpret_cast<v4u*>(wl + a0 + b * C8);
      dst[0] = *reinterpret_cast<v4u*>(&h[0]);
      dst[1] = *reinterpret_cast<v4u*>(&h[8]);
    }
  }
  __syncthreads();
  __half* wr = Wt + o * (size_t)in;
  for (int j0 = threadIdx.x * 8; j0 < in; j0 += blockDim.x * 8) {
    __half h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = wl[inv[j0 + i]];
    *reinterpret_cast<v4u*>(wr + j0) = *reinterpret_cast<v4u*>(h);
  }
}

#define FIELD_PASS f0, f1, f2, f3

extern "C" int nk_gemv(int mode, int R, int TT, int nwaves, const void* f0_, const void* f1_, const void* f2_,
                       const void* f3_, const void* scale, const void* zero, float offset, const void* perm,
                       const void* x, void* xp, void* X, void* y, int out, int in, int T, void* stream) {
  const uint8_t *f0 = (const uint8_t*)f0_, *f1 = (const uint8_t*)f1_, *f2 = (const uint8_t*)f2_,
                *f3 = (const uint8_t*)f3_;
  hipStream_t st = (hipStream_t)stream;
  const int G = in / 128;
  hipLaunchKernelGGL(prep_k, dim3(G, T), dim3(128), 0, st, (const __half*)x, (const int64_t*)perm, (float*)xp,
                     (float*)X, in, G);
  int ok = 0;
#define GEMV_CASE(R_, TT_)                                                                                     \
  if (R == R_ && TT == TT_) {                                                                                  \
    dim3 grid((out + R_ * nwaves - 1) / (R_ * nwaves), (T + TT_ - 1) / TT_);                                   \
    ok = 1;                                                                                                    \
    switch (mode) { MODE_SWITCH(GEMV_LAUNCH, R_, TT_) default: ok = 0; }                                        \
  }
#define GEMV_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, R_, TT_)                                                \
  case M:                                                                                                      \
    hipLaunchKernelGGL((gemv_k<W0, P0, W1, P1, W2, P2, W3, P3, R_, TT_>), grid, dim3(32 * nwaves), 0, st,     \
                       FIELD_PASS, (const __half*)scale, (const __half*)zero, offset, (const float*)xp,          \
                       (const float*)X, (__half*)y, out, in, T);                                                \
    break;
  RT_CASES
  if (!ok) return -1;
  return (int)hipGetLastError();
}

extern "C" int nk_gemv1(int mode, int R, int gather, int nwaves, int nblocks, const void* f0_, const void* f1_,
                        const void* f2_, const void* f3_, const void* scale, const void* zero, float offset,
                        const void* perm, const void* x, void* xp16, void* X, void* y, int out, int in,
                        void* stream) {
  const uint8_t *f0 = (const uint8_t*)f0_, *f1 = (const uint8_t*)f1_, *f2 = (const uint8_t*)f2_,
                *f3 = (const uint8_t*)f3_;
  hipStream_t st = (hipStream_t)stream;
  const int G = in / 128;
  if (!gather)
    hipLaunchKernelGGL(prep16_k, dim3(G), dim3(128), 0, st, (const __half*)x, (const int64_t*)perm,
                       (__half*)xp16, (float*)X);
  const size_t lds = (size_t)in * 2 + (size_t)G * 4;
  const int maxb = (out + R * nwaves - 1) / (R * nwaves);
  dim3 grid(nblocks > 0 && nblocks < maxb ? nblocks : maxb);
  const float zoff = offset;  // codes enter v_dot2 as (1024 + q_shift) - (1024 + zero): exact integers in fp16
  int ok = 0;
#define G1_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, R_, GA_)                                                 \
  case M:                                                                                                      \
    hipLaunchKernelGGL((gemv1_k<W0, P0, W1, P1, W2, P2, W3, P3, R_, GA_>), grid, dim3(32 * nwaves), lds, st,  \
                       FIELD_PASS, (const __half*)scale, (const __half*)zero, zoff, (const int64_t*)perm,       \
                       (const __half*)x, (const __half*)xp16, (const float*)X, (__half*)y, out, in);            \
    break;
#define G1_CASE(R_, GA_)                                                                                       \
  if (R == R_ && gather == GA_) {                                                                              \
    ok = 1;                                                                                                    \
    switch (mode) { MODE_SWITCH(G1_LAUNCH, R_, GA_) default: ok = 0; }                                          \
  }
  G1_CASE(1, 0) G1_CASE(2, 0) G1_CASE(1, 1) G1_CASE(2, 1)
  if (!ok) return -1;
  return (int)hipGetLastError();
}

// P (host, uint64): per matrix m < 3: f0, f1, f2, f3, scale, zero, y at P[7m..7m+6]; row counts at P[21..23]
// (0 for unused slots); P[24] residual for matrix 0 or 0. Runs prep16_k once (unless perm is null), then one gemv1m_k over all rows.
extern "C" int nk_gemv1m(int mode, int R, int nwaves, int nblocks, const uint64_t* P, float offset,
                         const void* perm, const void* x, void* xp16, void* X, int in, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  const int G = in / 128;
  MSet ms;
  int acc = 0;
  for (int m = 0; m < 3; ++m) {
    for (int k = 0; k < 4; ++k) ms.f[m][k] = (const uint8_t*)P[7 * m + k];
    ms.scale[m] = (const __half*)P[7 * m + 4];
    ms.zero[m] = (const __half*)P[7 * m + 5];
    ms.y[m] = (__half*)P[7 * m + 6];
    acc += (int)P[21 + m];
    ms.end[m] = acc;
  }
  ms.res = (const __half*)P[24];
  if (perm)  // perm == nullptr: xp16 / X already prepared by the caller (decode_step.py)
    hipLaunchKernelGGL(prep16_k, dim3(G), dim3(128), 0, st, (const __half*)x, (const int64_t*)perm, (__half*)xp16,
                       (float*)X);
  const size_t lds = (size_t)in * 2 + (size_t)G * 4;
  const int maxb = (acc + R * nwaves - 1) / (R * nwaves);
  dim3 grid(nblocks > 0 && nblocks < maxb ? nblocks : maxb);
  int ok = 0;
#define G1M_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, R_, B_)                                                 \
  case M:                                                                                                      \
    hipLaunchKernelGGL((gemv1m_k<W0, P0, W1, P1, W2, P2, W3, P3, R_>), grid, dim3(32 * nwaves), lds, st, ms,   \
                       offset, (const __half*)xp16, (const float*)X, in);                                      \
    break;
#define G1M_CASE(R_)                                                                                           \
  if (R == R_) {                                                                                               \
    ok = 1;                                                                                                    \
    switch (mode) { MODE_SWITCH(G1M_LAUNCH, R_, 0) default: ok = 0; }                                           \
  }
  G1M_CASE(1) G1M_CASE(2)
  if (!ok) return -1;
  return (int)hipGetLastError();
}

extern "C" int nk_gemvt(int mode, int TT, int nwaves, int nblocks, const void* f0_, const void* f1_,
                        const void* f2_, const void* f3_, const void* scale, const void* zero, float offset,
                        const void* perm, const void* x, void* xp16, void* X, void* y, int out, int in, int T,
                        void* stream) {
  const uint8_t *f0 = (const uint8_t*)f0_, *f1 = (const uint8_t*)f1_, *f2 = (const uint8_t*)f2_,
                *f3 = (const uint8_t*)f3_;
  hipStream_t st = (hipStream_t)stream;
  const int G = in / 128;
  hipLaunchKernelGGL(prep16t_k, dim3(G, T), dim3(128), 0, st, (const __half*)x, (const int64_t*)perm,
                     (__half*)xp16, (float*)X, in, G);
  const int maxb = (out + nwaves - 1) / nwaves;
  dim3 grid(nblocks > 0 && nblocks < maxb ? nblocks : maxb, (T + TT - 1) / TT);
  int ok = 0;
#define GT_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, TT_, B_)                                                 \
  case M:                                                                                                      \
    hipLaunchKernelGGL((gemvt_k<W0, P0, W1, P1, W2, P2, W3, P3, TT_>), grid, dim3(32 * nwaves), 0, st,         \
                       FIELD_PASS, (const __half*)scale, (const __half*)zero, offset, (const __half*)xp16,     \
                       (const float*)X, (__half*)y, out, in, T);                                                \
    break;
#define GT_CASE(TT_)                                                                                           \
  if (TT == TT_) {                                                                                             \
    ok = 1;                                                                                                    \
    switch (mode) { MODE_SWITCH(GT_LAUNCH, TT_, 0) default: ok = 0; }                                           \
  }
  GT_CASE(2) GT_CASE(4) GT_CASE(8) GT_CASE(16)
  if (!ok) return -1;
  return (int)hipGetLastError();
}

extern "C" int nk_dequant(int mode, int orig, const void* f0_, const void* f1_, const void* f2_, const void* f3_,
                          const void* scale, const void* zero, float offset, const void* perm, void* Wt, int out,
                          int in, void* stream) {
  const uint8_t *f0 = (const uint8_t*)f0_, *f1 = (const uint8_t*)f1_, *f2 = (const uint8_t*)f2_,
                *f3 = (const uint8_t*)f3_;
  hipStream_t st = (hipStream_t)stream;
  const size_t n = (size_t)out * (in / 128);
  dim3 grid((unsigned)((n + 255) / 256));
  int R_ = 0, TT_ = 0;
  (void)R_; (void)TT_;
#define DQ_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, R_, TT_)                                                  \
  case M:                                                                                                      \
    if (orig)                                                                                                  \
      hipLaunchKernelGGL((dequant_k<W0, P0, W1, P1, W2, P2, W3, P3, 1>), grid, dim3(256), 0, st, FIELD_PASS,    \
                         (const __half*)scale, (const __half*)zero, offset, (const int64_t*)perm, (__half*)Wt,   \
                         out, in);                                                                              \
    else                                                                                                       \
      hipLaunchKernelGGL((dequant_k<W0, P0, W1, P1, W2, P2, W3, P3, 0>), grid, dim3(256), 0, st, FIELD_PASS,    \
                         (const __half*)scale, (const __half*)zero, offset, (const int64_t*)perm, (__half*)Wt,   \
                         out, in);                                                                              \
    break;
  switch (mode) { MODE_SWITCH(DQ_LAUNCH, 0, 0) default: return -1; }
  return (int)hipGetLastError();
}

extern "C" int nk_dequant_orig(int mode, const void* f0_, const void* f1_, const void* f2_, const void* f3_,
                               const void* scale, const void* zero, float offset, const void* inv, void* Wt,
                               int out, int in, void* stream) {
  const uint8_t *f0 = (const uint8_t*)f0_, *f1 = (const uint8_t*)f1_, *f2 = (const uint8_t*)f2_,
                *f3 = (const uint8_t*)f3_;
  hipStream_t st = (hipStream_t)stream;
  const size_t lds = (size_t)in * 2;
#define DQO_LAUNCH(M, W0, P0, W1, P1, W2, P2, W3, P3, R_, TT_)                                                 \
  case M:                                                                                                      \
    hipLaunchKernelGGL((dequant_orig_k<W0, P0, W1, P1, W2, P2, W3, P3>), dim3(out), dim3(128), lds, st,       \
                       FIELD_PASS, (const __half*)scale, (const __half*)zero, offset, (const int64_t*)inv,     \
                       (__half*)Wt, out, in);                                                                   \
    break;
  switch (mode) { MODE_SWITCH(DQO_LAUNCH, 0, 0) default: return -1; }
  return (int)hipGetLastError();
}
"""


def _source() -> str:
    cases = []
    for m, fl in enumerate(MODES):
        fl = list(fl) + [(0, 0)] * (4 - len(fl))
        cases.append(f"X({m}, " + ", ".join(f"{w}, {p}" for w, p in fl) + ", a, b)")
    mode_switch = "#define MODE_SWITCH(X, a, b) " + " ".join(cases)
    rt = "#define RT_CASES " + " ".join(f"GEMV_CASE({r}, {t})" for r, t in RT)
    body = _SRC_BODY.replace('#define FIELD_PASS f0, f1, f2, f3', '#define FIELD_PASS f0, f1, f2, f3\n' + mode_switch + "\n" + rt)
    return body


_lock = threading.Lock()
_lib = None
_err: str | None = None


def _archs() -> list[str]:
    out = set()
    for i in range(torch.cuda.device_count()):
        out.add(torch.cuda.get_device_properties(i).gcnArchName.split(":")[0])
    return sorted(out)


def build(verbose: bool = False) -> Path:
    src = _source()
    archs = _archs()
    flags = ["-O3", "-fPIC", "-shared", "-std=c++17"] + [f"--offload-arch={a}" for a in archs]
    key = hashlib.sha256((src + "\0" + HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
    d = CACHE / key
    so = d / "libnested_kernels.so"
    if so.exists():
        return so
    d.mkdir(parents=True, exist_ok=True)
    (d / "nested_kernels.hip").write_text(src)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
    os.close(fd)
    cmd = [HIPCC, *flags, str(d / "nested_kernels.hip"), "-o", tmp]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode:
        Path(tmp).unlink(missing_ok=True)
        raise RuntimeError(f"hipcc failed ({cp.returncode}): {' '.join(cmd)}\n{cp.stderr[-4000:]}")
    if verbose and cp.stderr:
        print(cp.stderr[-4000:])
    os.replace(tmp, so)  # atomic: concurrent builders race harmlessly
    return so


def lib():
    """Load (building if needed) the kernel library; raises RuntimeError on failure (cached)."""
    global _lib, _err
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is not None:
            return _lib
        if _err is not None:
            raise RuntimeError(_err)
        try:
            so = build()
            L = ctypes.CDLL(str(so))
            vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            L.nk_gemv.restype = i32
            L.nk_gemv.argtypes = [i32, i32, i32, i32] + [vp] * 6 + [f32] + [vp] * 5 + [i32] * 3 + [vp]
            L.nk_gemv1.restype = i32
            L.nk_gemv1.argtypes = [i32] * 5 + [vp] * 6 + [f32] + [vp] * 5 + [i32] * 2 + [vp]
            L.nk_gemv1m.restype = i32
            L.nk_gemv1m.argtypes = [i32] * 4 + [vp, f32] + [vp] * 4 + [i32, vp]
            L.nk_gemvt.restype = i32
            L.nk_gemvt.argtypes = [i32] * 4 + [vp] * 6 + [f32] + [vp] * 5 + [i32] * 3 + [vp]
            L.nk_dequant.restype = i32
            L.nk_dequant.argtypes = [i32, i32] + [vp] * 6 + [f32, vp, vp, i32, i32, vp]
            L.nk_dequant_orig.restype = i32
            L.nk_dequant_orig.argtypes = [i32] + [vp] * 6 + [f32, vp, vp, i32, i32, vp]
            _lib = L
        except Exception as e:  # noqa: BLE001
            _err = f"{type(e).__name__}: {e}"
            raise RuntimeError(_err) from e
    return _lib


def mode_of(seg_fields) -> int:
    """MODES index for NestedLinear._seg_fields (list of [(buffer name, width), ...])."""
    pos, fl = 8, []
    for fields in seg_fields:
        for _name, f in fields:
            pos -= f
            fl.append((f, pos))
    return MODES.index(tuple(fl))


def _meta(nl) -> tuple:
    """(n_present, mode, offset, field buffer names), cached on the module per present-segment count."""
    m = nl.__dict__.get("_nk_meta")
    if m is None or m[0] != nl.n_present:
        names = [name for fields in nl._seg_fields for name, _f in fields]
        m = (nl.n_present, mode_of(nl._seg_fields), (2 ** (8 - nl.bits) - 1) / 2, names)
        object.__setattr__(nl, "_nk_meta", m)
    return m


def field_ptrs(nl, names=None) -> list[int]:
    """Field data pointers taken from the current buffers (arena views / demote) at every call."""
    bufs = nl._buffers
    ps = [bufs[n].data_ptr() for n in (names if names is not None else _meta(nl)[3])]
    return ps + [0] * (4 - len(ps))


_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _stream(dev: torch.device) -> int:
    if _raw_stream is not None:
        return _raw_stream(dev.index if dev.index is not None else torch.cuda.current_device())
    return torch.cuda.current_stream(dev).cuda_stream


def _launch(dev: torch.device, fn, *args) -> int:
    """hipLaunchKernel targets the current HIP device (not the stream's), so switch to dev if needed."""
    cur = torch.cuda.current_device()
    if dev.index is None or dev.index == cur:
        return fn(*args)
    torch.cuda.set_device(dev)
    try:
        return fn(*args)
    finally:
        torch.cuda.set_device(cur)


def gemv(nl, x2: torch.Tensor, R: int = 1, TT: int = 1, nwaves: int = 8) -> torch.Tensor:
    """x2 fp16 [T, in] contiguous -> y fp16 [T, out]."""
    L = lib()
    T, n_in = x2.shape
    dev = x2.device
    G = n_in // 128
    xp = torch.empty((T, n_in), dtype=torch.float32, device=dev)
    X = torch.empty((T, G), dtype=torch.float32, device=dev)
    y = torch.empty((T, nl.out_features), dtype=torch.float16, device=dev)
    f = field_ptrs(nl)
    r = nl.bits
    err = _launch(dev, L.nk_gemv, mode_of(nl._seg_fields), R, TT, nwaves, f[0], f[1], f[2], f[3], nl.scale.data_ptr(),
                    nl.zero.data_ptr(), (2 ** (8 - r) - 1) / 2, nl.perm.data_ptr(), x2.data_ptr(), xp.data_ptr(),
                    X.data_ptr(), y.data_ptr(), nl.out_features, n_in, T, _stream(dev))
    if err:
        raise RuntimeError(f"nk_gemv error {err}")
    return y


def gemv1(nl, x1: torch.Tensor, R: int = 1, gather: int = 0, nwaves: int = 8, nblocks: int = 0) -> torch.Tensor:
    """x1 fp16 [1, in] contiguous -> y fp16 [1, out]."""
    L = _lib or lib()
    n_in = x1.shape[-1]
    dev = x1.device
    G = n_in // 128
    _n, mode, offset, names = _meta(nl)
    if gather:
        xp = X = x1.data_ptr()
    else:  # one scratch allocation: xp16 [in] fp16, then X [G] fp32
        scratch = torch.empty((n_in * 2 + G * 4,), dtype=torch.uint8, device=dev)
        xp = scratch.data_ptr()
        X = xp + n_in * 2
    y = torch.empty((1, nl.out_features), dtype=torch.float16, device=dev)
    f = field_ptrs(nl, names)
    err = _launch(dev, L.nk_gemv1, mode, R, gather, nwaves, nblocks, f[0], f[1], f[2], f[3],
                  nl.scale.data_ptr(), nl.zero.data_ptr(), offset, nl.perm.data_ptr(),
                  x1.data_ptr(), xp, X, y.data_ptr(), nl.out_features, n_in, _stream(dev))
    if err:
        raise RuntimeError(f"nk_gemv1 error {err}")
    return y


class _Group:
    """Sibling NestedLinears fed the same input (q/k/v or gate/up; equal perm, in, widths, device), or one module.

    A T = 1 call on any member computes all members in one prep16 + one gemv1m launch; the other members'
    outputs are held in `cache` keyed on the input tensor object (strong ref, so its storage cannot be
    reused) + its version counter + the member's n_present, and are handed out once each.
    Not copied by copy.deepcopy (a copied module gets its own 1-member group on first use)."""

    __slots__ = ("mods", "cache", "P", "outs")

    def __init__(self, mods):
        self.mods = list(mods)
        self.cache = None  # (x, x._version, {id(member): y}, n_present)
        self.P = (ctypes.c_uint64 * 25)()
        self.outs = [m.out_features for m in self.mods]

    def __deepcopy__(self, memo):
        return None


def group_siblings(mods) -> bool:
    """Attach a _Group to 2-3 NestedLinears that share their input; False (no change) if incompatible."""
    mods = list(mods)
    m0 = mods[0]
    if not 2 <= len(mods) <= 3:
        return False
    for m in mods[1:]:
        if (m.in_features != m0.in_features or m.widths != m0.widths or m.perm.device != m0.perm.device
                or m.scale.dtype != m0.scale.dtype or m.zero.dtype != m0.zero.dtype or not torch.equal(m.perm, m0.perm)):
            return False
    g = _Group(mods)
    for m in mods:
        m.__dict__["_nk_group"] = g
    return True


def _group_gemv1(g: _Group, nl, x: torch.Tensor, x1: torch.Tensor, nb: int):
    """y [1, out] for nl from the group launch (or its cached share); None -> caller uses the single path."""
    c = g.cache
    if c is not None:
        if c[0] is x and c[1] == x._version and c[3] == nl.n_present:
            y = c[2].pop(id(nl), None)
            if y is not None:
                if not c[2]:
                    g.cache = None
                return y
        g.cache = None
    mods = g.mods
    n_p = nl.n_present
    for m in mods:
        if m.n_present != n_p:
            return None
    L = _lib or lib()
    n_in = x1.shape[-1]
    G = n_in // 128
    _n, mode, offset, names = _meta(nl)
    outs = g.outs
    tot = sum(outs)
    buf = torch.empty((tot * 2 + n_in * 2 + G * 4,), dtype=torch.uint8, device=x1.device)
    b0 = buf.data_ptr()
    ys = buf[: tot * 2].view(torch.float16)
    P = g.P
    vals = []
    a = 0
    res = {}
    for m, o in zip(mods, outs):
        vals += field_ptrs(m, names)
        vals += (m.scale.data_ptr(), m.zero.data_ptr(), b0 + a * 2)
        res[id(m)] = ys[a: a + o].view(1, o)
        a += o
    vals += [0] * (21 - len(vals)) + outs + [0] * (3 - len(outs)) + [0]
    P[:] = vals
    dev = x1.device
    err = _launch(dev, L.nk_gemv1m, mode, 1, 8, nb, ctypes.addressof(P), offset, nl.perm.data_ptr(), x1.data_ptr(),
                  b0 + tot * 2, b0 + tot * 2 + n_in * 2, n_in, _stream(dev))
    if err:
        raise RuntimeError(f"nk_gemv1m error {err}")
    y = res.pop(id(nl))
    g.cache = (x, x._version, res, n_p) if res else None
    return y


def gemvt(nl, x2: torch.Tensor, TT: int = 4, nwaves: int = 8, nblocks: int = 0) -> torch.Tensor:
    """x2 fp16 [T, in] contiguous, 2 <= T -> y fp16 [T, out] (fp16 x, v_dot2)."""
    L = _lib or lib()
    T, n_in = x2.shape
    dev = x2.device
    G = n_in // 128
    _n, mode, offset, names = _meta(nl)
    scratch = torch.empty((T * (n_in * 2 + G * 4),), dtype=torch.uint8, device=dev)
    xp = scratch.data_ptr()
    X = xp + T * n_in * 2
    y = torch.empty((T, nl.out_features), dtype=torch.float16, device=dev)
    f = field_ptrs(nl, names)
    err = _launch(dev, L.nk_gemvt, mode, TT, nwaves, nblocks, f[0], f[1], f[2], f[3], nl.scale.data_ptr(),
                  nl.zero.data_ptr(), offset, nl.perm.data_ptr(), x2.data_ptr(), xp, X, y.data_ptr(),
                  nl.out_features, n_in, T, _stream(dev))
    if err:
        raise RuntimeError(f"nk_gemvt error {err}")
    return y


def dequant_orig(nl) -> torch.Tensor:
    """fp16 [out, in] weight in original column order (== weight()), LDS row gather (fast)."""
    L = lib()
    dev = nl.scale.device
    w = torch.empty((nl.out_features, nl.in_features), dtype=torch.float16, device=dev)
    f = field_ptrs(nl)
    r = nl.bits
    err = _launch(dev, L.nk_dequant_orig, mode_of(nl._seg_fields), f[0], f[1], f[2], f[3], nl.scale.data_ptr(),
                  nl.zero.data_ptr(), (2 ** (8 - r) - 1) / 2, nl.inv.data_ptr(), w.data_ptr(),
                  nl.out_features, nl.in_features, _stream(dev))
    if err:
        raise RuntimeError(f"nk_dequant_orig error {err}")
    return w


def dequant(nl, orig: bool = False) -> torch.Tensor:
    """fp16 [out, in] weight; permuted column order (== weight_perm()) or original order (== weight())."""
    L = lib()
    dev = nl.scale.device
    w = torch.empty((nl.out_features, nl.in_features), dtype=torch.float16, device=dev)
    f = field_ptrs(nl)
    r = nl.bits
    err = _launch(dev, L.nk_dequant, mode_of(nl._seg_fields), int(orig), f[0], f[1], f[2], f[3], nl.scale.data_ptr(),
                       nl.zero.data_ptr(), (2 ** (8 - r) - 1) / 2, nl.perm.data_ptr(), w.data_ptr(),
                       nl.out_features, nl.in_features, _stream(dev))
    if err:
        raise RuntimeError(f"nk_dequant error {err}")
    return w


# ---------------------------------------------------------------- dispatch (measured on R9700, results/fused_dev)
GEMV_MAX_T = int(os.environ.get("NESTED_GEMV_MAX_T", "24"))  # T <= this: fused GEMV; above: dequant_orig_k + F.linear
_GEMV_CFG = [(2, (1, 2, 4)), (4, (2, 4, 4)), (1 << 30, (2, 8, 4))]  # gemv_k (round 1, unused by linear): T <= key -> (R, TT, nwaves)
_GEMVT_TT = [(2, 2), (12, 4), (1 << 30, 8)]  # gemvt_k, T <= key -> tokens per block (r2/tgemvt_*.json; full grid)
_NBLK: dict[int, int] = {}
GROUP = os.environ.get("NESTED_GROUP", "1") == "1"  # T = 1 sibling groups (q/k/v, gate/up) in one launch


def supported(nl, x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and nl.scale.dtype == torch.float16
        and nl.zero.dtype == torch.float16
        and nl.in_features % 1024 == 0
        and x.device == nl.scale.device
    )


def linear(nl, x: torch.Tensor) -> torch.Tensor:
    """y = x @ W_orig^T for NestedLinear nl, x fp16 [..., in] on nl's device."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, nl.in_features)
    T = x2.shape[0]
    if T == 0:
        return x.new_empty(*lead, nl.out_features)
    if T <= GEMV_MAX_T:
        x2 = x2.contiguous()
        if T == 1:
            dev = x2.device
            nb = _NBLK.get(dev.index)
            if nb is None:
                nb = _NBLK[dev.index] = 4 * torch.cuda.get_device_properties(dev).multi_processor_count
            g = nl.__dict__.get("_nk_group")
            if g is None:  # single module: 1-member gemv1m (faster than gemv1_k, r2/tpf_843b.log)
                g = nl.__dict__["_nk_group"] = _Group([nl])
            y = _group_gemv1(g, nl, x, x2, nb) if GROUP else None
            if y is None:
                y = gemv1(nl, x2, 1, 0, 8, nb)
        else:
            y = gemvt(nl, x2, next(c for t, c in _GEMVT_TT if T <= t), 8, 0)
    else:
        y = torch.nn.functional.linear(x2, dequant_orig(nl))  # no x gather: faster and less memory (t8.log)
    return y.view(*lead, nl.out_features)
