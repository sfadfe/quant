#!/usr/bin/env python3
"""Real HIP-kernel + HIP-Graph Option B engine for Qwen3-8B (MatGPTQ-843):
  - Attention decode: k,v = 8-bit, q,o = 6-bit (f3 repacked to (2,2), 0 extra VRAM)
  - MLP decode: 4-bit Pass 1 + 1-pass L1-mean Jacobian-gated 4->8-bit delta Pass 2
    - gate/up: fused Pass 2 row-refine reading only f3 (zero cancels out)
    - down: single col-major f3_col [12288, 2048] (replaces row-major f3, 0 extra VRAM),
      per-group compaction (0 global atomics), Split-K=8 coalesced 64B/wave refine
  - Two-Stage Nested lm_head (RTN W8 packed as q4_hi + q4_lo, 0.598 GiB vs 1.16 GiB FP16):
    - Stage 1: 4-bit GEMV with fused block top-4 (128 blocks -> 512 candidates, no z4 write)
    - Stage 2: 4->8 delta on 512 candidates + exact argmax strictly within candidates
  - Full 36-layer decode + final RMSNorm + Two-Stage lm_head captured in a single HIP Graph
    (0 Python loop, 0 allocations, 0 CPU-GPU syncs inside step).
  - Also supports `fixed4_graph` mode (same HIP Graph infrastructure with 4-bit body)
    for apples-to-apples benchmarking alongside existing decode_step fixed4/fixed8 baselines.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import torch

REPO = Path("/home/r97002way/quant")
AW = REPO / "adaptive_weight"
if str(AW) not in sys.path:
    sys.path.insert(0, str(AW))

import nested_kernels as nk  # noqa: E402
from nested_linear import PackField, UnpackField  # noqa: E402

DEFAULT_ALPHA_PATH = AW / "results" / "m1_rms_alpha.json"
VALID_MODES = ("option_b", "fixed4", "fixed8")
ATTN_BUCKET_NSPLIT = {
    False: {"S": 32, "M": 64, "L": 64},
    True:  {"S": 64, "M": 128, "L": 256},
}


def SelectAttnBucket(seq_len: int) -> str:
    """Map sequence length L to attention bucket (Decision K1; boundaries shifted off B1 grid points)."""
    if seq_len <= 10240:
        return "S"
    if seq_len <= 22528:
        return "M"
    return "L"

_HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#define DEVI __device__ __forceinline__

typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
DEVI h2 as_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }
DEVI h2 h2_fma(h2 a, h2 b, h2 c) {
  return __builtin_bit_cast(h2, __hfma2(__builtin_bit_cast(__half2, a),
                                        __builtin_bit_cast(__half2, b),
                                        __builtin_bit_cast(__half2, c)));
}
DEVI _Float16 f16_fma(_Float16 a, _Float16 b, _Float16 c) {
  return (_Float16)__hfma((__half)a, (__half)b, (__half)c);
}
#define M1_LOG2E 1.4426950408889634f

DEVI float wsum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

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

// 1. norm_prep_k (optional residual add b -> hout, RMSNorm, x[perm] + Xg, optional zero scratch) // 1. norm_prep_k (선택적 잔차 합산 b -> hout, RMSNorm, x[perm] + Xg, 선택적 스크래치 초기화)
__global__ __launch_bounds__(128) void m1_norm_prep_k(
    const __half* __restrict__ x, const __half* __restrict__ b, __half* __restrict__ hout,
    const __half* __restrict__ w, float eps, const int64_t* __restrict__ perm,
    __half* __restrict__ xp, float* __restrict__ X, float* __restrict__ zero_f32, int n_zero, int n) {
  __shared__ float red[4];
  __shared__ float sm[4];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5, g = blockIdx.x;
  if (g == 0 && zero_f32 != nullptr && t < n_zero) zero_f32[t] = 0.f;
  const __half2* __restrict__ x2 = reinterpret_cast<const __half2*>(x);
  const __half2* __restrict__ b2 = reinterpret_cast<const __half2*>(b);
  float ss = 0.f;
  for (int j = t; j < (n >> 1); j += 128) {
    float2 f = __half22float2(x2[j]);
    if (b) {
      const float2 c = __half22float2(b2[j]);
      f.x = __half2float(__float2half(f.x + c.x));
      f.y = __half2float(__float2half(f.y + c.y));
    }
    ss = fmaf(f.x, f.x, ss);
    ss = fmaf(f.y, f.y, ss);
  }
  ss = wsum(ss);
  if (lane == 0) red[wv] = ss;
  __syncthreads();
  const float r = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) * (1.0f / (float)n) + eps);
  const int j = g * 128 + t;
  if (b) hout[j] = __float2half(__half2float(x[j]) + __half2float(b[j]));
  const int64_t p = perm ? perm[j] : (int64_t)j;
  __half h = x[p];
  if (b) h = __float2half(__half2float(h) + __half2float(b[p]));
  const __half o = __float2half(__half2float(w[p]) * __half2float(__float2half(__half2float(h) * r)));
  xp[j] = o;
  const float v = wsum(__half2float(o));
  if (lane == 0) sm[wv] = v;
  __syncthreads();
  if (t == 0) X[g] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// prep16_k for o_proj (grid n/128, block 128) // o_proj용 prep16_k (grid n/128, block 128)
__global__ __launch_bounds__(128) void m1_prep16_k(
    const __half* __restrict__ x, const int64_t* __restrict__ perm,
    __half* __restrict__ xp, float* __restrict__ X) {
  const int g = blockIdx.x;
  const int j = g * 128 + threadIdx.x;
  const __half h = x[perm[j]];
  xp[j] = h;
  float v = wsum(__half2float(h));
  __shared__ float s[4];
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) X[g] = (s[0] + s[1]) + (s[2] + s[3]);
}

// 2. Mixed Q(6b) + K(8b) + V(8b) fused GEMV (or all-4b / all-8b)
struct QKVSet {
  const uint8_t* f0[3];
  const uint8_t* f1[3];
  const uint8_t* f2[3];
  const uint8_t* f3[3];  // For Q in 6b mode: f3_hi (W=2, P=2); for K/V in 8b mode: f3 (W=4, P=0)
  const __half* scale[3];
  const __half* zero[3];
  __half* y[3];
  int end[3];
};

// MODE_QKV: 0 = dynamic via d_lmode (0->all-4b, >=1->Q6/K8/V8), 1 = all-4b, 2 = all-8b
// FAST_G32: coalesced 64B wave scale/zero for in=4096 (G=32). Supports optional fused RMSNorm + perm!
template <int MODE_QKV, bool FAST_G32>
__global__ __launch_bounds__(256) void m1_qkv_gemv_k(
    QKVSet qs, const __half* __restrict__ xp16, const float* __restrict__ Xg,
    const __half* __restrict__ norm_w, float eps, const int64_t* __restrict__ perm,
    const uint8_t* __restrict__ d_lmode, int in) {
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
  const uint8_t lmode = (MODE_QKV == 0 && d_lmode != nullptr) ? d_lmode[0] : (uint8_t)2;
  if (norm_w != nullptr) {
    // Fused RMSNorm + perm + group sum directly into LDS (eliminates m1_norm_prep_1 launch!)
    const __half2* __restrict__ x2 = reinterpret_cast<const __half2*>(xp16);
    float ss = 0.f;
    for (int j = threadIdx.x; j < (in >> 1); j += 256) {
      const float2 f = __half22float2(x2[j]);
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
    ss = wsum(ss);
    __shared__ float s_rms[8];
    if (lane == 0) s_rms[wave] = ss;
    __syncthreads();
    const float tot_ss = ((s_rms[0] + s_rms[1]) + (s_rms[2] + s_rms[3]))
                       + ((s_rms[4] + s_rms[5]) + (s_rms[6] + s_rms[7]));
    const float r = rsqrtf(tot_ss * (1.0f / (float)in) + eps);
    for (int g = wave; g < G; g += nw) {
      const int base = g * 128 + lane * 4;
      const int64_t p0 = perm[base + 0], p1 = perm[base + 1], p2 = perm[base + 2], p3 = perm[base + 3];
      const __half o0 = __float2half(__half2float(norm_w[p0]) * __half2float(__float2half(__half2float(xp16[p0]) * r)));
      const __half o1 = __float2half(__half2float(norm_w[p1]) * __half2float(__float2half(__half2float(xp16[p1]) * r)));
      const __half o2 = __float2half(__half2float(norm_w[p2]) * __half2float(__float2half(__half2float(xp16[p2]) * r)));
      const __half o3 = __float2half(__half2float(norm_w[p3]) * __half2float(__float2half(__half2float(xp16[p3]) * r)));
      xs[(base >> 1) + 0] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o0, (_Float16)o1});
      xs[(base >> 1) + 1] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o2, (_Float16)o3});
      const float gs = wsum((__half2float(o0) + __half2float(o1)) + (__half2float(o2) + __half2float(o3)));
      if (lane == 0) Xs[g] = gs;
    }
  } else {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();
  const int total = qs.end[2];
  for (int rr = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); rr < total; rr += gridDim.x * nw) {
    const int m = rr < qs.end[0] ? 0 : (rr < qs.end[1] ? 1 : 2);
    const uint8_t* __restrict__ f0 = m == 0 ? qs.f0[0] : (m == 1 ? qs.f0[1] : qs.f0[2]);
    const uint8_t* __restrict__ f1 = m == 0 ? qs.f1[0] : (m == 1 ? qs.f1[1] : qs.f1[2]);
    const uint8_t* __restrict__ f2 = m == 0 ? qs.f2[0] : (m == 1 ? qs.f2[1] : qs.f2[2]);
    const uint8_t* __restrict__ f3 = m == 0 ? qs.f3[0] : (m == 1 ? qs.f3[1] : qs.f3[2]);
    const __half* __restrict__ scale = m == 0 ? qs.scale[0] : (m == 1 ? qs.scale[1] : qs.scale[2]);
    const __half* __restrict__ zero = m == 0 ? qs.zero[0] : (m == 1 ? qs.zero[1] : qs.zero[2]);
    __half* __restrict__ y = m == 0 ? qs.y[0] : (m == 1 ? qs.y[1] : qs.y[2]);
    const size_t o = (size_t)(rr - (m == 0 ? 0 : (m == 1 ? qs.end[0] : qs.end[1])));

    float part = 0.f;
    float zoff = 0.f;
    if constexpr (MODE_QKV == 1) {
      zoff = 7.5f;
    } else if constexpr (MODE_QKV == 0) {
      zoff = (lmode == 0) ? 7.5f : ((m == 0) ? 1.5f : 0.f);
    }

    if constexpr (FAST_G32) {
      __shared__ float s_sc[8][32];
      __shared__ uint32_t s_zz[8][32];
      const float sc_l = __half2float(scale[o * 32 + lane]);
      const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * 32 + lane]));
      s_sc[wave][lane] = sc_l;
      s_zz[wave][lane] = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});
      const int a0 = lane << 4;
      uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
      load_field<2>(La0, f0, o, C8, a0);
      load_field<1>(La1, f1, o, C8, a0);
      load_field<1>(La2, f2, o, C8, a0);
      if constexpr (MODE_QKV == 0) {
        if (lmode != 0) {
          if (m == 0) load_field<2>(La3, f3, o, C8, a0);
          else load_field<4>(La3, f3, o, C8, a0);
        }
      } else if constexpr (MODE_QKV == 2) {
        load_field<4>(La3, f3, o, C8, a0);
      }
      const int gb = lane >> 3;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
        const v4u xa = xq[0], xb = xq[1];
        const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const h2 zz = as_h2(s_zz[wave][gb + b * 4]);
        float acc = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
          if constexpr (MODE_QKV == 0) {
            if (lmode != 0) {
              c |= (m == 0) ? extract<2, 2>(La3, b, d) : extract<4, 0>(La3, b, d);
            }
          } else if constexpr (MODE_QKV == 2) {
            c |= extract<4, 0>(La3, b, d);
          }
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz,
                                       as_h2(xv[2 * d]), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz,
                                       as_h2(xv[2 * d + 1]), acc, false);
        }
        part = fmaf(s_sc[wave][gb + b * 4], acc, part);
      }
      if (zoff != 0.f) part = fmaf(sc_l * zoff, Xs[lane], part);
    } else {
      for (int ch = lane; ch < nchunk; ch += 32) {
        const int a0 = ch << 4;
        uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
        load_field<2>(La0, f0, o, C8, a0);
        load_field<1>(La1, f1, o, C8, a0);
        load_field<1>(La2, f2, o, C8, a0);
        if constexpr (MODE_QKV == 0) {
          if (lmode != 0) {
            if (m == 0) load_field<2>(La3, f3, o, C8, a0);
            else load_field<4>(La3, f3, o, C8, a0);
          }
        } else if constexpr (MODE_QKV == 2) {
          load_field<4>(La3, f3, o, C8, a0);
        }
        const int gb = a0 >> 7;
        float s[8];
        h2 zz[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const size_t gi = o * G + gb + b * gstep;
          s[b] = __half2float(scale[gi]);
          const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
          zz[b] = (h2){z, z};
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
          const v4u xa = xq[0], xb = xq[1];
          const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
            if constexpr (MODE_QKV == 0) {
              if (lmode != 0) {
                c |= (m == 0) ? extract<2, 2>(La3, b, d) : extract<4, 0>(La3, b, d);
              }
            } else if constexpr (MODE_QKV == 2) {
              c |= extract<4, 0>(La3, b, d);
            }
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz[b],
                                         as_h2(xv[2 * d]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz[b],
                                         as_h2(xv[2 * d + 1]), acc, false);
          }
          part = fmaf(s[b], acc, part);
        }
      }
      if (zoff != 0.f) {
        for (int g = lane; g < G; g += 32) part = fmaf(__half2float(scale[o * G + g]) * zoff, Xs[g], part);
      }
    }
    part = wsum(part);
    if (lane == 0) y[o] = __float2half(part);
  }
}

// Single-matrix GEMV (for o_proj 6b/4b/8b with optional fused perm+Xs, down_proj 4b/8b)
// BITS: 4, 6 (dynamic: d_lmode==0 -> 4b, >=1 -> 6b), 8; FAST_G32: coalesced 64B wave scale/zero for in=4096
template <int BITS, bool FAST_G32>
__global__ __launch_bounds__(256) void m1_gemv1_k(
    const uint8_t* __restrict__ f0, const uint8_t* __restrict__ f1,
    const uint8_t* __restrict__ f2, const uint8_t* __restrict__ f3,
    const __half* __restrict__ scale, const __half* __restrict__ zero,
    const __half* __restrict__ xp16, const float* __restrict__ Xg,
    const int64_t* __restrict__ perm,
    __half* __restrict__ y, const __half* __restrict__ res,
    const uint8_t* __restrict__ d_lmode, int out, int in) {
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
  const uint8_t lmode = (BITS == 6 && d_lmode != nullptr) ? d_lmode[0] : (uint8_t)2;
  if (perm != nullptr) {
    for (int g = wave; g < G; g += nw) {
      const int base = g * 128 + lane * 4;
      const __half h0 = xp16[perm[base + 0]];
      const __half h1 = xp16[perm[base + 1]];
      const __half h2_v = xp16[perm[base + 2]];
      const __half h3 = xp16[perm[base + 3]];
      xs[(base >> 1) + 0] = __builtin_bit_cast(uint32_t, (h2){(_Float16)h0, (_Float16)h1});
      xs[(base >> 1) + 1] = __builtin_bit_cast(uint32_t, (h2){(_Float16)h2_v, (_Float16)h3});
      const float gs = wsum((__half2float(h0) + __half2float(h1)) + (__half2float(h2_v) + __half2float(h3)));
      if (lane == 0) Xs[g] = gs;
    }
  } else {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();
  const float zoff = (BITS == 4) ? 7.5f : ((BITS == 6) ? ((lmode == 0) ? 7.5f : 1.5f) : 0.f);
  for (int row0 = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); row0 < out; row0 += gridDim.x * nw) {
    const size_t o = (size_t)row0;
    float part = 0.f;
    if constexpr (FAST_G32) {
      __shared__ float s_sc[8][32];
      __shared__ uint32_t s_zz[8][32];
      const float sc_l = __half2float(scale[o * 32 + lane]);
      const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * 32 + lane]));
      s_sc[wave][lane] = sc_l;
      s_zz[wave][lane] = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});
      const int a0 = lane << 4;
      uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
      load_field<2>(La0, f0, o, C8, a0);
      load_field<1>(La1, f1, o, C8, a0);
      load_field<1>(La2, f2, o, C8, a0);
      if constexpr (BITS == 6) {
        if (lmode != 0) load_field<2>(La3, f3, o, C8, a0);
      } else if constexpr (BITS == 8) {
        load_field<4>(La3, f3, o, C8, a0);
      }
      const int gb = lane >> 3;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
        const v4u xa = xq[0], xb = xq[1];
        const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const h2 zz = as_h2(s_zz[wave][gb + b * 4]);
        float acc = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
          if constexpr (BITS == 6) {
            if (lmode != 0) c |= extract<2, 2>(La3, b, d);
          } else if constexpr (BITS == 8) {
            c |= extract<4, 0>(La3, b, d);
          }
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz,
                                       as_h2(xv[2 * d]), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz,
                                       as_h2(xv[2 * d + 1]), acc, false);
        }
        part = fmaf(s_sc[wave][gb + b * 4], acc, part);
      }
      if constexpr (BITS != 8) part = fmaf(sc_l * zoff, Xs[lane], part);
    } else {
      for (int ch = lane; ch < nchunk; ch += 32) {
        const int a0 = ch << 4;
        uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
        load_field<2>(La0, f0, o, C8, a0);
        load_field<1>(La1, f1, o, C8, a0);
        load_field<1>(La2, f2, o, C8, a0);
        if constexpr (BITS == 6) {
          if (lmode != 0) load_field<2>(La3, f3, o, C8, a0);
        } else if constexpr (BITS == 8) {
          load_field<4>(La3, f3, o, C8, a0);
        }
        const int gb = a0 >> 7;
        float s[8];
        h2 zz[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const size_t gi = o * G + gb + b * gstep;
          s[b] = __half2float(scale[gi]);
          const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
          zz[b] = (h2){z, z};
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
          const v4u xa = xq[0], xb = xq[1];
          const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
            if constexpr (BITS == 6) {
              if (lmode != 0) c |= extract<2, 2>(La3, b, d);
            } else if constexpr (BITS == 8) {
              c |= extract<4, 0>(La3, b, d);
            }
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz[b],
                                         as_h2(xv[2 * d]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz[b],
                                         as_h2(xv[2 * d + 1]), acc, false);
          }
          part = fmaf(s[b], acc, part);
        }
      }
      if constexpr (BITS != 8) {
        for (int g = lane; g < G; g += 32) part = fmaf(__half2float(scale[o * G + g]) * zoff, Xs[g], part);
      }
    }
    part = wsum(part);
    if (lane == 0) {
      __half hv = __float2half(part);
      if (res != nullptr) hv = __float2half(__half2float(hv) + __half2float(res[o]));
      y[o] = hv;
    }
  }
}

// 3. Fused Q/K RMSNorm + RoPE (from cos_table[*d_pos]) + in-place KV cache write // 3. 융합 Q/K RMSNorm + RoPE (cos_table[*d_pos] 사용) + 제자리 KV 캐시 기록
//    grid (nq + nkv), block 128. // 그리드 (nq + nkv), 블록 128
__global__ __launch_bounds__(128) void m1_qk_norm_rope_kvwrite_k(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v_in,
    const __half* __restrict__ wq, const __half* __restrict__ wk,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const int* __restrict__ d_pos, int pos_off, float eps,
    __half* __restrict__ qo, __half* __restrict__ K_cache, __half* __restrict__ V_cache,
    long sKt, long sKh, long sVt, long sVh, int nq) {
  const int h = blockIdx.x, d = threadIdx.x, lane = d & 31, wv = d >> 5;
  const int pos = *d_pos;
  const int wpos = pos - pos_off;
  const __half* __restrict__ cs = cos_tbl + (size_t)pos * 128;
  const __half* __restrict__ sn = sin_tbl + (size_t)pos * 128;
  const bool isq = h < nq;
  const int kh = h - nq;
  const __half* __restrict__ src = isq ? q + h * 128 : k + kh * 128;
  const __half* __restrict__ w = isq ? wq : wk;
  __half* __restrict__ dst = isq ? (qo + h * 128) : (K_cache + (long)kh * sKh + (long)wpos * sKt);
  if (!isq) {
    V_cache[(long)kh * sVh + (long)wpos * sVt + d] = v_in[kh * 128 + d];
  }
  __shared__ float red[4];
  __shared__ __half m[128];
  const float f = __half2float(src[d]);
  const float vs = wsum(f * f);
  if (lane == 0) red[wv] = vs;
  __syncthreads();
  const float r = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) * (1.0f / 128.0f) + eps);
  const __half mv = __float2half(__half2float(w[d]) * __half2float(__float2half(f * r)));
  m[d] = mv;
  __syncthreads();
  const float rot = d < 64 ? -__half2float(m[d + 64]) : __half2float(m[d - 64]);
  const __half a = __float2half(__half2float(mv) * __half2float(cs[d]));
  const __half bb = __float2half(rot * __half2float(sn[d]));
  dst[d] = __float2half(__half2float(a) + __half2float(bb));
}

// 4. HIP-Graph-safe GQA Flash-Decoding with per-bucket NSPLIT, h2+fdot2+DPP, zero dead Op writes (Decisions K1, K2, K3)
#define ATTN_D 128
#define ATTN_UN 2
#define ATTN_NSPLIT 64
#define ATTN_NSPLIT_KV4 128

DEVI uint32_t as_u32(h2 v) { return __builtin_bit_cast(uint32_t, v); }

// Fast 16-lane half-wave sum reduction using DPP quad_perm for xor 1 & 2 (zero LDS!) + shfl_xor for 4 & 8
DEVI float hwave_sum_dpp(float v) {
  v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xF, 0xF, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, true));
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8);
  return v;
}

template <int GQ, int NSPLIT>
__global__ __launch_bounds__(256) void m1_dattn_split_k(
    const __half* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
    long sKt, long sKh, long sVt, long sVh, const int* __restrict__ d_pos, float qscale,
    float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp) {
  const int L = (*d_pos) + 1;
  int C = (L + NSPLIT - 1) / NSPLIT;
  C = (C + 1) & ~1;
  if (C < 16) C = 16;
  const int s = blockIdx.x, nkv = blockDim.x >> 5, nq = nkv * GQ;
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, dl = lane & 15, par = lane >> 4;
  const int t0 = s * C;
  const int n = (t0 < L) ? min(L - t0, C) : 0;

  if (n == 0) {
    // Decision K2.3: skip dead Op zeroing; reduce_k skips splits >= n_active (and Mp == -INFINITY)
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        Mp[(size_t)s * nq + h * GQ + g] = -INFINITY;
        Lp[(size_t)s * nq + h * GQ + g] = 0.f;
      }
    }
    return;
  }

  h2 qr[GQ][4];
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    const uint4 raw = *(const uint4*)(q + (size_t)(h * GQ + g) * ATTN_D + dl * 8);
    qr[g][0] = as_h2(raw.x);
    qr[g][1] = as_h2(raw.y);
    qr[g][2] = as_h2(raw.z);
    qr[g][3] = as_h2(raw.w);
  }
  float m[GQ], l[GQ], acc[GQ][8];
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[g][k] = 0.f;
  }
  const __half* Kb = K + (long)t0 * sKt + (long)h * sKh + dl * 8;
  const __half* Vb = V + (long)t0 * sVt + (long)h * sVh + dl * 8;
  for (int i0 = par; i0 < n; i0 += 2 * ATTN_UN) {
    uint4 kr[ATTN_UN], vr[ATTN_UN];
#pragma unroll
    for (int u = 0; u < ATTN_UN; ++u) {
      const int i = i0 + 2 * u;
      kr[u] = i < n ? *(const uint4*)(Kb + (long)i * sKt) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < ATTN_UN; ++u) {
      const int i = i0 + 2 * u;
      vr[u] = i < n ? *(const uint4*)(Vb + (long)i * sVt) : make_uint4(0, 0, 0, 0);
    }
    float sc[ATTN_UN][GQ];
#pragma unroll
    for (int u = 0; u < ATTN_UN; ++u) {
      const h2 k0 = as_h2(kr[u].x), k1 = as_h2(kr[u].y), k2 = as_h2(kr[u].z), k3 = as_h2(kr[u].w);
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        float a = 0.f;
        a = __builtin_amdgcn_fdot2(qr[g][0], k0, a, false);
        a = __builtin_amdgcn_fdot2(qr[g][1], k1, a, false);
        a = __builtin_amdgcn_fdot2(qr[g][2], k2, a, false);
        a = __builtin_amdgcn_fdot2(qr[g][3], k3, a, false);
        sc[u][g] = hwave_sum_dpp(a) * qscale;
      }
    }
    float pw[ATTN_UN][GQ];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float mn = m[g];
#pragma unroll
      for (int u = 0; u < ATTN_UN; ++u)
        if (i0 + 2 * u < n) mn = fmaxf(mn, sc[u][g]);
      const float r = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mn);
      m[g] = mn;
      l[g] *= r;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[g][k] *= r;
#pragma unroll
      for (int u = 0; u < ATTN_UN; ++u) {
        const float p = i0 + 2 * u < n ? exp2f(sc[u][g] - mn) : 0.f;
        pw[u][g] = p;
        l[g] += p;
      }
    }
    // Pair V tokens (0,1) for packed h2 fdot2 accumulation (ATTN_UN=2 keeps VGPR <= 96 for high occupancy!)
    h2 vp01[8];
    const uint32_t v0[4] = {vr[0].x, vr[0].y, vr[0].z, vr[0].w};
    const uint32_t v1[4] = {vr[1].x, vr[1].y, vr[1].z, vr[1].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      vp01[2 * k + 0] = as_h2(__builtin_amdgcn_perm(v1[k], v0[k], 0x05040100u));
      vp01[2 * k + 1] = as_h2(__builtin_amdgcn_perm(v1[k], v0[k], 0x07060302u));
    }
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      const h2 p01 = (h2){(_Float16)pw[0][g], (_Float16)pw[1][g]};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc[g][k] = __builtin_amdgcn_fdot2(p01, vp01[k], acc[g][k], false);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    const float mo = __shfl_xor(m[g], 16);
    const float mm = fmaxf(m[g], mo);
    const float ra = m[g] == -INFINITY ? 0.f : exp2f(m[g] - mm);
    const float rb = mo == -INFINITY ? 0.f : exp2f(mo - mm);
    const float lo = __shfl_xor(l[g], 16);
    l[g] = l[g] * ra + lo * rb;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float ao = __shfl_xor(acc[g][k], 16);
      acc[g][k] = fmaf(acc[g][k], ra, ao * rb);
    }
    m[g] = mm;
  }
  if (lane < 16)
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float* o = Op + ((size_t)s * nq + h * GQ + g) * ATTN_D + dl * 8;
      *(float4*)o = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
      *(float4*)(o + 4) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
    }
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      Mp[(size_t)s * nq + h * GQ + g] = m[g];
      Lp[(size_t)s * nq + h * GQ + g] = l[g];
    }
}

template <int NSPLIT>
__global__ __launch_bounds__(256) void m1_dattn_reduce_k(
    const float* __restrict__ Op, const float* __restrict__ Mp, const float* __restrict__ Lp,
    const int* __restrict__ d_pos, int nq, const uint16_t* __restrict__ o_inv, __half* __restrict__ out) {
  // grid = 2 * nq (64 blocks -> 100% of 64 CUs active!), block = 256 (4 split-chunks x 64 dims)
  // Branchless 4x-unrolled accumulation over [0, n_active) + optional pre-permute write via o_inv (Decision K6.2)
  __shared__ float w[NSPLIT];
  __shared__ float inv_den;
  __shared__ float part_o[4][64];
  const int L = (*d_pos) + 1;
  int C = (L + NSPLIT - 1) / NSPLIT;
  C = (C + 1) & ~1;
  if (C < 16) C = 16;
  const int n_active = min(NSPLIT, (L + C - 1) / C);

  const int qh = blockIdx.x >> 1;
  const int half_d = blockIdx.x & 1;
  const int tid = threadIdx.x;
  const int d_loc = tid & 63;
  const int s_grp = tid >> 6;  // 0..3
  const int d = half_d * 64 + d_loc;

  if (tid < 32) {
    float M = -INFINITY;
    for (int s = tid; s < n_active; s += 32) M = fmaxf(M, Mp[(size_t)s * nq + qh]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor(M, off));
    float den = 0.f;
    for (int s = tid; s < n_active; s += 32) {
      const float mp = Mp[(size_t)s * nq + qh];
      const float ws = exp2f(mp - M);
      w[s] = ws;
      den += ws * Lp[(size_t)s * nq + qh];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) den += __shfl_xor(den, off);
    if (tid == 0) inv_den = 1.0f / den;
  }
  __syncthreads();

  const int chunk = (n_active + 3) >> 2;
  const int s0 = s_grp * chunk;
  const int s1 = min(s0 + chunk, n_active);
  const size_t stride_s = (size_t)nq * ATTN_D;
  const float* __restrict__ op_base = Op + ((size_t)qh * ATTN_D + d);
  float num0 = 0.f, num1 = 0.f;
  int s = s0;
  for (; s + 3 < s1; s += 4) {
    const float o0 = op_base[(size_t)s * stride_s];
    const float o1 = op_base[(size_t)(s + 1) * stride_s];
    const float o2 = op_base[(size_t)(s + 2) * stride_s];
    const float o3 = op_base[(size_t)(s + 3) * stride_s];
    num0 = fmaf(w[s],     o0, num0);
    num1 = fmaf(w[s + 1], o1, num1);
    num0 = fmaf(w[s + 2], o2, num0);
    num1 = fmaf(w[s + 3], o3, num1);
  }
  for (; s < s1; ++s) {
    num0 = fmaf(w[s], op_base[(size_t)s * stride_s], num0);
  }
  part_o[s_grp][d_loc] = num0 + num1;
  __syncthreads();
  if (tid < 64) {
    const float sum = (part_o[0][tid] + part_o[1][tid]) + (part_o[2][tid] + part_o[3][tid]);
    const __half hv = __float2half(sum * inv_den);
    const size_t col = (size_t)qh * ATTN_D + half_d * 64 + tid;
    if (o_inv != nullptr) {
      out[o_inv[col]] = hv;
    } else {
      out[col] = hv;
    }
  }
}

// 4b. Phase 2 Fused KV4 On-the-Fly Flash-Decoding (Decisions K1, K2, K3)
//     - RoPE-pair kc layout (0 cross-lane shfl_xor) + h2_fma (v_pk_fma_f16)
//     - Precomputed FMA-matched dk + LDS-cached q (eliminates global kc/k_s/k_c/q re-reads in HAS_KOUT)
//     - Per-bucket NSPLIT + zero dead Op writes
#define ATTN_KV4_UN 2

struct KV4Layer {
  const __half* k0;          // [nkv, 128] fp16 (token 0, post-RoPE)
  const __half* v0;          // [nkv, 128] fp16 (token 0)
  const uint8_t* kc;         // [R, 512] uint8 (tokens 1..n_prompt-1, pre-RoPE 4-bit codes)
  const uint8_t* vc;         // [R, 512] uint8 (tokens 1..n_prompt-1, value 4-bit codes)
  const __half* vmm;         // [R, 2] fp16 (per-token min, max)
  const __half* vsv;         // [R, S] fp16 (value outliers, or nullptr)
  const int16_t* vsp;        // [R, S] int16 (value outlier channels, or nullptr)
  const uint8_t* khead_cnt;  // [R, 8] uint8 (per-token per-head key outlier counts, or nullptr)
  const int32_t* krow_off;   // [R] int32 (per-token CSR offsets into kval/kcol, or nullptr)
  const float* kval;         // [cap] fp32 (precomputed FMA-matched dk or raw pre-RoPE key outlier values)
  const int16_t* kcol;       // [cap] int16 (key outlier channels)
  const float* k_c;          // [1024] fp32 (per-channel key center)
  const float* k_s;          // [1024] fp32 (per-channel key scale)
  const float* lvk;          // [16] fp32 (key nuq4 levels)
  const float* lvv;          // [16] fp32 (value nuq4 levels)
  const __half* ok;          // [1, nkv, max_out, 128] fp16 (output-token post-RoPE K)
  const __half* ov;          // [1, nkv, max_out, 128] fp16 (output-token V)
  long sOt;                  // ok/ov token stride (128)
  long sOh;                  // ok/ov head stride (max_out * 128)
  int n_prompt;              // number of prompt tokens (>= 1)
  int S_vout;                // value outlier slots per token (10 for nuq4-o1p, 0 for o0)
  int flags;                 // bit0: kc_rope_pair, bit1: kval_is_delta
};

DEVI void set_h2_lane8(h2 (&arr)[4], int kk, _Float16 val) {
  const int idx = kk >> 1;
  const bool hi = (kk & 1) != 0;
  if (idx == 0) { if (hi) arr[0].y = val; else arr[0].x = val; }
  else if (idx == 1) { if (hi) arr[1].y = val; else arr[1].x = val; }
  else if (idx == 2) { if (hi) arr[2].y = val; else arr[2].x = val; }
  else { if (hi) arr[3].y = val; else arr[3].x = val; }
}

template <int GQ, bool HAS_KOUT, int VOUT_MODE, int NSPLIT, bool FAST_PACK>
__global__ __launch_bounds__(256, 4) void m1_dattn_kv4_split_k(
    const __half* __restrict__ q, KV4Layer kv,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const int* __restrict__ d_pos, float qscale,
    float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp) {
  const int L = (*d_pos) + 1;
  int C = (L + NSPLIT - 1) / NSPLIT;
  C = (C + 1) & ~1;
  if (C < 16) C = 16;
  const int s = blockIdx.x, nkv = blockDim.x >> 5, nq = nkv * GQ;
  const int tid = threadIdx.x;
  const int h = tid >> 5, lane = tid & 31, dl = lane & 15, par = lane >> 4;
  const int par_base = par << 4;
  const int t0 = s * C;
  const int n = (t0 < L) ? min(L - t0, C) : 0;

  if (n == 0) {
    // Decision K2.3: skip dead Op zeroing
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        Mp[(size_t)s * nq + h * GQ + g] = -INFINITY;
        Lp[(size_t)s * nq + h * GQ + g] = 0.f;
      }
    }
    return;
  }

  __shared__ h2 s_lvk2[256];       // 1024 B
  __shared__ h2 s_lvv2[256];       // 1024 B
  __shared__ __half s_lvk1[16];    //   32 B (only used when !FAST_PACK && HAS_KOUT)
  __shared__ __half s_q[32][128];  // 8192 B (Decision K2.1: LDS-cached Q for HAS_KOUT)

  s_lvk2[tid] = (h2){(_Float16)kv.lvk[tid & 15], (_Float16)kv.lvk[tid >> 4]};
  s_lvv2[tid] = (h2){(_Float16)kv.lvv[tid & 15], (_Float16)kv.lvv[tid >> 4]};
  if constexpr (HAS_KOUT) {
    if constexpr (!FAST_PACK) {
      if (tid < 16) s_lvk1[tid] = __float2half(kv.lvk[tid]);
    }
    // Coalesced load all 32x128 fp16 of q into LDS (256 threads x 16 halves = 4096 halves -> 2 v4u/thread)
    const v4u* __restrict__ qsrc = reinterpret_cast<const v4u*>(q);
    v4u* __restrict__ qdst = reinterpret_cast<v4u*>(&s_q[0][0]);
    qdst[tid] = qsrc[tid];
    qdst[tid + 256] = qsrc[tid + 256];
  }

  const int k_d0 = FAST_PACK ? (dl * 4) : (((dl & 7) << 3) + ((dl >> 3) << 2));
  const int h_base = h * ATTN_D;

  h2 qr_lo[GQ][2], qr_hi[GQ][2];
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    const __half* qp = q + (size_t)(h * GQ + g) * ATTN_D;
    const uint2 r_lo = *(const uint2*)(qp + k_d0);
    const uint2 r_hi = *(const uint2*)(qp + 64 + k_d0);
    qr_lo[g][0] = as_h2(r_lo.x);
    qr_lo[g][1] = as_h2(r_lo.y);
    qr_hi[g][0] = as_h2(r_hi.x);
    qr_hi[g][1] = as_h2(r_hi.y);
  }

  const float4 kc_lo4 = *(const float4*)(kv.k_c + h_base + k_d0);
  const float4 kc_hi4 = *(const float4*)(kv.k_c + h_base + 64 + k_d0);
  const float4 ks_lo4 = *(const float4*)(kv.k_s + h_base + k_d0);
  const float4 ks_hi4 = *(const float4*)(kv.k_s + h_base + 64 + k_d0);
  const h2 kc_lo[2] = {(h2){(_Float16)kc_lo4.x, (_Float16)kc_lo4.y}, (h2){(_Float16)kc_lo4.z, (_Float16)kc_lo4.w}};
  const h2 kc_hi[2] = {(h2){(_Float16)kc_hi4.x, (_Float16)kc_hi4.y}, (h2){(_Float16)kc_hi4.z, (_Float16)kc_hi4.w}};
  const h2 ks_lo[2] = {(h2){(_Float16)ks_lo4.x, (_Float16)ks_lo4.y}, (h2){(_Float16)ks_lo4.z, (_Float16)ks_lo4.w}};
  const h2 ks_hi[2] = {(h2){(_Float16)ks_hi4.x, (_Float16)ks_hi4.y}, (h2){(_Float16)ks_hi4.z, (_Float16)ks_hi4.w}};

  float m[GQ], l[GQ], acc[GQ][8];
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[g][k] = 0.f;
  }

  __syncthreads();

  // Range 1: Token 0 (exact fp16 post-RoPE k0, v0; executed lockstep across wave, applied on par == 0)
  if (t0 == 0) {
    const __half* k0p = kv.k0 + (size_t)h * ATTN_D;
    const __half* v0p = kv.v0 + (size_t)h * ATTN_D;
    const uint2 kr_lo = *(const uint2*)(k0p + k_d0);
    const uint2 kr_hi = *(const uint2*)(k0p + 64 + k_d0);
    const uint4 vr = *(const uint4*)(v0p + dl * 8);
    const h2 kh_lo0 = as_h2(kr_lo.x), kh_lo1 = as_h2(kr_lo.y);
    const h2 kh_hi0 = as_h2(kr_hi.x), kh_hi1 = as_h2(kr_hi.y);
    const __half* vh = (const __half*)&vr;
    float sc0[GQ];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float a = 0.f;
      a = __builtin_amdgcn_fdot2(qr_lo[g][0], kh_lo0, a, false);
      a = __builtin_amdgcn_fdot2(qr_lo[g][1], kh_lo1, a, false);
      a = __builtin_amdgcn_fdot2(qr_hi[g][0], kh_hi0, a, false);
      a = __builtin_amdgcn_fdot2(qr_hi[g][1], kh_hi1, a, false);
      sc0[g] = hwave_sum_dpp(a);
    }
    const bool valid0 = (par == 0);
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      if (valid0) {
        const float scv = sc0[g] * qscale;
        const float mn = fmaxf(m[g], scv);
        const float r_exp = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mn);
        m[g] = mn;
        const float p = exp2f(scv - mn);
        l[g] = l[g] * r_exp + p;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[g][k] = fmaf(p, __half2float(vh[k]), acc[g][k] * r_exp);
      }
    }
  }

  // Range 2: Packed KV4 prompt tokens [p_start, p_end) in 1..n_prompt-1
  const int p_start = t0 > 1 ? t0 : 1;
  const int p_end = (t0 + n) < kv.n_prompt ? (t0 + n) : kv.n_prompt;
  const int kv_stride_c = nkv * (ATTN_D / 2);  // 512 bytes/token for nkv=8
  const uint8_t* __restrict__ kc_h = kv.kc + (size_t)h * 64 + dl * 4;
  const uint8_t* __restrict__ vc_h = kv.vc + (size_t)h * 64 + dl * 4;
  const uint64_t h_mask = (h == 0) ? 0ULL : ((1ULL << (h * 8)) - 1ULL);

  // UN=1 hoisted K+V+outlier-meta loads (124-126 VGPRs <= 128 -> higher RDNA4 CU occupancy with NSPLIT=256)
  for (int t_base = p_start; t_base < p_end; t_base += 2) {
    const int t = t_base + par;
    const bool valid = (t < p_end);
    const int ts = valid ? t : p_start;
    const size_t ru = (size_t)(ts - 1);
    const uint32_t kc_w = *(const uint32_t*)(kc_h + ru * kv_stride_c);
    const uint32_t vw = *(const uint32_t*)(vc_h + ru * kv_stride_c);
    const uint2 cs_w = *(const uint2*)(cos_tbl + (size_t)ts * ATTN_D + k_d0);
    const uint2 sn_w = *(const uint2*)(sin_tbl + (size_t)ts * ATTN_D + k_d0);
    const __half2 mm_w = *reinterpret_cast<const __half2*>(kv.vmm + ru * 2);

    int kcnt = 0;
    int koff = 0;
    if constexpr (HAS_KOUT) {
      const uint64_t hc8 = *(const uint64_t*)(kv.khead_cnt + ru * 8);
      kcnt = (int)((hc8 >> (h * 8)) & 0xFFu);
      uint64_t lo = hc8 & h_mask;
      lo = (lo & 0x00FF00FF00FF00FFULL) + ((lo >> 8) & 0x00FF00FF00FF00FFULL);
      lo = (lo & 0x0000FFFF0000FFFFULL) + ((lo >> 16) & 0x0000FFFF0000FFFFULL);
      koff = kv.krow_off[ru] + (int)((lo + (lo >> 32)) & 0xFFFFULL);
    }

    int vld = -1;
    float vsv_f = 0.f;
    if constexpr (VOUT_MODE == 1) {
      vld = (dl < kv.S_vout) ? ((int)kv.vsp[ru * kv.S_vout + dl] - h_base) : -1;
      vsv_f = (dl < kv.S_vout) ? __half2float(kv.vsv[ru * kv.S_vout + dl]) : 0.f;
    }

    h2 qk_lo0, qk_lo1, qk_hi0, qk_hi1;
    if constexpr (FAST_PACK) {
      qk_lo0 = h2_fma(s_lvk2[kc_w & 0xFFu],          ks_lo[0], kc_lo[0]);
      qk_lo1 = h2_fma(s_lvk2[(kc_w >> 8) & 0xFFu],   ks_lo[1], kc_lo[1]);
      qk_hi0 = h2_fma(s_lvk2[(kc_w >> 16) & 0xFFu],  ks_hi[0], kc_hi[0]);
      qk_hi1 = h2_fma(s_lvk2[kc_w >> 24],            ks_hi[1], kc_hi[1]);
    } else {
      const uint32_t k_peer = __shfl_xor(kc_w, 8);
      const uint32_t klo = (dl < 8) ? (kc_w & 0xFFFFu) : (k_peer >> 16);
      const uint32_t khi = (dl < 8) ? (k_peer & 0xFFFFu) : (kc_w >> 16);
      qk_lo0 = s_lvk2[klo & 0xFFu] * ks_lo[0] + kc_lo[0];
      qk_lo1 = s_lvk2[klo >> 8]    * ks_lo[1] + kc_lo[1];
      qk_hi0 = s_lvk2[khi & 0xFFu] * ks_hi[0] + kc_hi[0];
      qk_hi1 = s_lvk2[khi >> 8]    * ks_hi[1] + kc_hi[1];
    }

    const h2 c0 = as_h2(cs_w.x), c1 = as_h2(cs_w.y);
    const h2 s0 = as_h2(sn_w.x), s1 = as_h2(sn_w.y);
    const h2 kf_lo0 = h2_fma(qk_lo0, c0, -(qk_hi0 * s0));
    const h2 kf_lo1 = h2_fma(qk_lo1, c1, -(qk_hi1 * s1));
    const h2 kf_hi0 = h2_fma(qk_hi0, c0,   qk_lo0 * s0);
    const h2 kf_hi1 = h2_fma(qk_hi1, c1,   qk_lo1 * s1);

    float sc[GQ];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float a = 0.f;
      a = __builtin_amdgcn_fdot2(qr_lo[g][0], kf_lo0, a, false);
      a = __builtin_amdgcn_fdot2(qr_lo[g][1], kf_lo1, a, false);
      a = __builtin_amdgcn_fdot2(qr_hi[g][0], kf_hi0, a, false);
      a = __builtin_amdgcn_fdot2(qr_hi[g][1], kf_hi1, a, false);
      sc[g] = a;
    }

    if constexpr (HAS_KOUT) {
      if (kcnt > 0) {
        for (int j = dl; j < kcnt; j += 16) {
          const int kd = (int)kv.kcol[koff + j] - h_base;
          float dk;
          if constexpr (FAST_PACK) {
            dk = kv.kval[koff + j];
          } else {
            const float kv_val = kv.kval[koff + j];
            const uint8_t b = kv.kc[ru * kv_stride_c + (size_t)h * 64 + (kd >> 1)];
            const int nib = (kd & 1) ? (b >> 4) : (b & 15);
            const _Float16 k_d16 = (_Float16)s_lvk1[nib] * (_Float16)kv.k_s[h_base + kd] + (_Float16)kv.k_c[h_base + kd];
            dk = kv_val - (float)k_d16;
          }
          const int d64 = kd & 63;
          const float cc = __half2float(cos_tbl[(size_t)ts * ATTN_D + d64]);
          const float ss = __half2float(sin_tbl[(size_t)ts * ATTN_D + d64]);
          const bool is_hi = (kd >= 64);
#pragma unroll
          for (int g = 0; g < GQ; ++g) {
            const float q_lo = __half2float(s_q[h * GQ + g][d64]);
            const float q_hi = __half2float(s_q[h * GQ + g][64 + d64]);
            const float q_rot = is_hi ? fmaf(q_hi, cc, -q_lo * ss) : fmaf(q_lo, cc, q_hi * ss);
            sc[g] = fmaf(dk, q_rot, sc[g]);
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < GQ; ++g) sc[g] = hwave_sum_dpp(sc[g]) * qscale;

    const float2 mmf = __half22float2(mm_w);
    const _Float16 vcn1 = (_Float16)((mmf.x + mmf.y) * 0.5f);
    const _Float16 vsc1 = (_Float16)(fmaxf((mmf.y - mmf.x) * 0.5f, 1e-6f));
    const h2 vcn = (h2){vcn1, vcn1}, vsc = (h2){vsc1, vsc1};
    h2 vh[4];
    vh[0] = h2_fma(s_lvv2[vw & 0xFFu],         vsc, vcn);
    vh[1] = h2_fma(s_lvv2[(vw >> 8) & 0xFFu],  vsc, vcn);
    vh[2] = h2_fma(s_lvv2[(vw >> 16) & 0xFFu], vsc, vcn);
    vh[3] = h2_fma(s_lvv2[vw >> 24],           vsc, vcn);

    if constexpr (VOUT_MODE == 1) {
      const uint64_t vb_mask = __ballot((unsigned)vld < (unsigned)ATTN_D);
      uint32_t hm = (uint32_t)((vb_mask >> par_base) & 0xFFFFu);
      while (hm != 0u) {
        const int j = __ffs(hm) - 1;
        hm &= (hm - 1u);
        const int ld = __shfl(vld, par_base + j);
        const _Float16 val = (_Float16)__shfl(vsv_f, par_base + j);
        if ((ld >> 3) == dl) set_h2_lane8(vh, ld & 7, val);
      }
    } else if constexpr (VOUT_MODE == 2) {
      const int16_t* vsp_r = kv.vsp + ru * kv.S_vout;
      const __half* vsv_r = kv.vsv + ru * kv.S_vout;
      for (int j = 0; j < kv.S_vout; ++j) {
        const int ld = (int)vsp_r[j] - h_base;
        if ((unsigned)ld < (unsigned)ATTN_D && (ld >> 3) == dl) {
          set_h2_lane8(vh, ld & 7, (_Float16)vsv_r[j]);
        }
      }
    }

    if (valid) {
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        const float mn = fmaxf(m[g], sc[g]);
        const float r_exp = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mn);
        m[g] = mn;
        const float p = exp2f(sc[g] - mn);
        l[g] = l[g] * r_exp + p;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc[g][2 * k + 0] = fmaf(p, (float)vh[k].x, acc[g][2 * k + 0] * r_exp);
          acc[g][2 * k + 1] = fmaf(p, (float)vh[k].y, acc[g][2 * k + 1] * r_exp);
        }
      }
    }
  }

  // Range 3: Output fp16 tokens [o_start, o_end) stored in ok/ov at index (t - n_prompt)
  const int o_start = t0 > kv.n_prompt ? t0 : kv.n_prompt;
  const int o_end = t0 + n;
  if (o_start < o_end) {
    const __half* Okh = kv.ok + (long)h * kv.sOh;
    const __half* Ovh = kv.ov + (long)h * kv.sOh;
    for (int t_base = o_start; t_base < o_end; t_base += 2) {
      const int t = t_base + par;
      const bool vld = (t < o_end);
      const long oi = (long)(vld ? (t - kv.n_prompt) : (o_start - kv.n_prompt));
      const __half* kp = Okh + oi * kv.sOt;
      const __half* vp_ptr = Ovh + oi * kv.sOt;
      const uint2 kr_lo = *(const uint2*)(kp + k_d0);
      const uint2 kr_hi = *(const uint2*)(kp + 64 + k_d0);
      const uint4 vr = *(const uint4*)(vp_ptr + dl * 8);
      const h2 kh_lo0 = as_h2(kr_lo.x), kh_lo1 = as_h2(kr_lo.y);
      const h2 kh_hi0 = as_h2(kr_hi.x), kh_hi1 = as_h2(kr_hi.y);
      const __half* vh = (const __half*)&vr;
      float sco[GQ];
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        float a = 0.f;
        a = __builtin_amdgcn_fdot2(qr_lo[g][0], kh_lo0, a, false);
        a = __builtin_amdgcn_fdot2(qr_lo[g][1], kh_lo1, a, false);
        a = __builtin_amdgcn_fdot2(qr_hi[g][0], kh_hi0, a, false);
        a = __builtin_amdgcn_fdot2(qr_hi[g][1], kh_hi1, a, false);
        sco[g] = hwave_sum_dpp(a);
      }
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        if (vld) {
          const float scv = sco[g] * qscale;
          const float mn = fmaxf(m[g], scv);
          const float r_exp = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mn);
          m[g] = mn;
          const float p = exp2f(scv - mn);
          l[g] = l[g] * r_exp + p;
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[g][k] = fmaf(p, __half2float(vh[k]), acc[g][k] * r_exp);
        }
      }
    }
  }

  // Cross-half wave merge (par=0 with par=1) -> exact Op/Mp/Lp layout for m1_dattn_reduce_k
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    const float mo = __shfl_xor(m[g], 16);
    const float mm = fmaxf(m[g], mo);
    const float ra = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mm);
    const float rb = (mo == -INFINITY) ? 0.f : exp2f(mo - mm);
    const float lo = __shfl_xor(l[g], 16);
    l[g] = l[g] * ra + lo * rb;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float ao = __shfl_xor(acc[g][k], 16);
      acc[g][k] = fmaf(acc[g][k], ra, ao * rb);
    }
    m[g] = mm;
  }
  if (lane < 16)
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float* o = Op + ((size_t)s * nq + h * GQ + g) * ATTN_D + dl * 8;
      *(float4*)o = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
      *(float4*)(o + 4) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
    }
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      Mp[(size_t)s * nq + h * GQ + g] = m[g];
      Lp[(size_t)s * nq + h * GQ + g] = l[g];
    }
}

// 5. MLP gate + up Pass 1 (4-bit fused) & Pass 2 (4->8 Jacobian-gated fused) // 5. MLP gate + up Pass 1 (4bit 융합) 및 Pass 2 (4->8 Jacobian 게이트 융합)
struct GUSet {
  const uint8_t* f0[2];
  const uint8_t* f1[2];
  const uint8_t* f2[2];
  const uint8_t* f3[2];
  const __half* scale[2];
  const __half* zero[2];
  __half* y[2];
  int out;
};

template <int BITS, bool FAST_G32>
__global__ __launch_bounds__(256) void m1_gu_gemv_k(
    GUSet gs, const __half* __restrict__ xp16, const float* __restrict__ Xg,
    const __half* __restrict__ norm_w, float eps, const int64_t* __restrict__ perm,
    __half* __restrict__ xp_out, float* __restrict__ X_out, int in) {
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
  if (norm_w != nullptr) {
    // Fused RMSNorm + perm + group sum directly into LDS (eliminates m1_norm_prep_2 launch!)
    const __half2* __restrict__ x2 = reinterpret_cast<const __half2*>(xp16);
    float ss = 0.f;
    for (int j = threadIdx.x; j < (in >> 1); j += 256) {
      const float2 f = __half22float2(x2[j]);
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
    ss = wsum(ss);
    __shared__ float s_rms[8];
    if (lane == 0) s_rms[wave] = ss;
    __syncthreads();
    const float tot_ss = ((s_rms[0] + s_rms[1]) + (s_rms[2] + s_rms[3]))
                       + ((s_rms[4] + s_rms[5]) + (s_rms[6] + s_rms[7]));
    const float r = rsqrtf(tot_ss * (1.0f / (float)in) + eps);
    for (int g = wave; g < G; g += nw) {
      const int base = g * 128 + lane * 4;
      const int64_t p0 = perm[base + 0], p1 = perm[base + 1], p2 = perm[base + 2], p3 = perm[base + 3];
      const __half o0 = __float2half(__half2float(norm_w[p0]) * __half2float(__float2half(__half2float(xp16[p0]) * r)));
      const __half o1 = __float2half(__half2float(norm_w[p1]) * __half2float(__float2half(__half2float(xp16[p1]) * r)));
      const __half o2 = __float2half(__half2float(norm_w[p2]) * __half2float(__float2half(__half2float(xp16[p2]) * r)));
      const __half o3 = __float2half(__half2float(norm_w[p3]) * __half2float(__float2half(__half2float(xp16[p3]) * r)));
      xs[(base >> 1) + 0] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o0, (_Float16)o1});
      xs[(base >> 1) + 1] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o2, (_Float16)o3});
      const float gs_v = wsum((__half2float(o0) + __half2float(o1)) + (__half2float(o2) + __half2float(o3)));
      if (lane == 0) Xs[g] = gs_v;
    }
  } else {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();
  // Block 0 persists normed xp_out & X_out for downstream m1_gu_refine_k (8 KB write, ~0.001 ms!)
  if (blockIdx.x == 0 && xp_out != nullptr) {
    v4u* dst = reinterpret_cast<v4u*>(xp_out);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) dst[i] = reinterpret_cast<const v4u*>(xs)[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) X_out[g] = Xs[g];
  }
  const int total = gs.out * 2;
  constexpr float zoff = (BITS == 4) ? 7.5f : 0.f;
  for (int rr = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); rr < total; rr += gridDim.x * nw) {
    const int m = rr >= gs.out ? 1 : 0;
    const size_t o = (size_t)(m ? (rr - gs.out) : rr);
    const uint8_t* __restrict__ f0 = m ? gs.f0[1] : gs.f0[0];
    const uint8_t* __restrict__ f1 = m ? gs.f1[1] : gs.f1[0];
    const uint8_t* __restrict__ f2 = m ? gs.f2[1] : gs.f2[0];
    const uint8_t* __restrict__ f3 = m ? gs.f3[1] : gs.f3[0];
    const __half* __restrict__ scale = m ? gs.scale[1] : gs.scale[0];
    const __half* __restrict__ zero = m ? gs.zero[1] : gs.zero[0];
    __half* __restrict__ y = m ? gs.y[1] : gs.y[0];
    float part = 0.f;
    if constexpr (FAST_G32) {
      __shared__ float s_sc[8][32];
      __shared__ uint32_t s_zz[8][32];
      const float sc_l = __half2float(scale[o * 32 + lane]);
      const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * 32 + lane]));
      s_sc[wave][lane] = sc_l;
      s_zz[wave][lane] = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});
      const int a0 = lane << 4;
      uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
      load_field<2>(La0, f0, o, C8, a0);
      load_field<1>(La1, f1, o, C8, a0);
      load_field<1>(La2, f2, o, C8, a0);
      if constexpr (BITS == 8) load_field<4>(La3, f3, o, C8, a0);
      const int gb = lane >> 3;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
        const v4u xa = xq[0], xb = xq[1];
        const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const h2 zz = as_h2(s_zz[wave][gb + b * 4]);
        float acc = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
          if constexpr (BITS == 8) c |= extract<4, 0>(La3, b, d);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz,
                                       as_h2(xv[2 * d]), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz,
                                       as_h2(xv[2 * d + 1]), acc, false);
        }
        part = fmaf(s_sc[wave][gb + b * 4], acc, part);
      }
      if constexpr (BITS == 4) part = fmaf(sc_l * zoff, Xs[lane], part);
    } else {
      for (int ch = lane; ch < nchunk; ch += 32) {
        const int a0 = ch << 4;
        uint32_t La0[4][4], La1[4][4], La2[4][4], La3[4][4];
        load_field<2>(La0, f0, o, C8, a0);
        load_field<1>(La1, f1, o, C8, a0);
        load_field<1>(La2, f2, o, C8, a0);
        if constexpr (BITS == 8) load_field<4>(La3, f3, o, C8, a0);
        const int gb = a0 >> 7;
        float s[8];
        h2 zz[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const size_t gi = o * G + gb + b * gstep;
          s[b] = __half2float(scale[gi]);
          const _Float16 z = (_Float16)(1024.0f + __half2float(zero[gi]));
          zz[b] = (h2){z, z};
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const v4u* xq = reinterpret_cast<const v4u*>(xs + ((a0 + b * C8) >> 1));
          const v4u xa = xq[0], xb = xq[1];
          const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          float acc = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            uint32_t c = extract<2, 6>(La0, b, d) | extract<1, 5>(La1, b, d) | extract<1, 4>(La2, b, d);
            if constexpr (BITS == 8) c |= extract<4, 0>(La3, b, d);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - zz[b],
                                         as_h2(xv[2 * d]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - zz[b],
                                         as_h2(xv[2 * d + 1]), acc, false);
          }
          part = fmaf(s[b], acc, part);
        }
      }
      if constexpr (BITS == 4) {
        for (int g = lane; g < G; g += 32) part = fmaf(__half2float(scale[o * G + g]) * zoff, Xs[g], part);
      }
    }
    part = wsum(part);
    if (lane == 0) y[o] = __float2half(part);
  }
}

// Decision K4 + K6: Single-buffer contiguous q4_hi GEMV kernels (4b, 6b, 8b) + uint16_t perm16 + LDS s_xraw + norm_w_perm
// Helper: unpack 4 bytes (8 adjacent 4-bit nibbles) from q4_hi + optional 2b/4b f3 into 2 master 4-byte words (p0, p1)
DEVI void unpack_q4hi_8(uint32_t qw, uint32_t& p0, uint32_t& p1) {
  const uint32_t lo_b = (qw & 0x0F0F0F0Fu) << 4;
  const uint32_t hi_b = (qw & 0xF0F0F0F0u);
  p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
}

DEVI void unpack_q6_8(uint32_t qw, uint32_t u2, uint32_t& p0, uint32_t& p1) {
  uint32_t lo_b = (qw & 0x0F0F0F0Fu) << 4;
  uint32_t hi_b = (qw & 0xF0F0F0F0u);
  lo_b |= ((u2 & 0x0003u) << 2) | ((u2 & 0x0030u) << 6) | ((u2 & 0x0300u) << 10) | ((u2 & 0x3000u) << 14);
  hi_b |= (u2 & 0x000Cu) | ((u2 & 0x00C0u) << 4) | ((u2 & 0x0C00u) << 8) | ((u2 & 0xC000u) << 12);
  p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
}

DEVI void unpack_q8_8(uint32_t qw, uint32_t fw, uint32_t& p0, uint32_t& p1) {
  const uint32_t lo_b = ((qw & 0x0F0F0F0Fu) << 4) | (fw & 0x0F0F0F0Fu);
  const uint32_t hi_b = (qw & 0xF0F0F0F0u) | ((fw >> 4) & 0x0F0F0F0Fu);
  p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
}

struct QKVQ4Set {
  const uint8_t* q4[3];     // [out, in/2] contiguous adjacent-nibble top-4b
  const uint8_t* f3[3];     // Q: [out, in/4] adjacent 2b f3_hi; K/V: [out, in/2] adjacent 4b f3_nib
  const __half* scale[3];
  const __half* zero[3];
  __half* y[3];
  int end[3];
};

// MODE_QKV: 0 = dynamic via d_lmode (0->all-4b, >=1->Q6/K8/V8), 1 = all-4b, 2 = all-8b
// Fused RMSNorm + LDS xraw staging + uint16_t perm16 + coalesced norm_w_perm!
template <int MODE_QKV>
__global__ __launch_bounds__(256) void m1_qkv_q4hi_k(
    QKVQ4Set qs, const __half* __restrict__ x_in,
    const __half* __restrict__ norm_w_perm, float eps, const uint16_t* __restrict__ perm16,
    const uint8_t* __restrict__ d_lmode, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;                                       // in/2 half2 (8 KiB for H=4096)
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));    // G floats (128 B)
  __half* xraw = reinterpret_cast<__half*>(Xs + (in >> 7)); // in fp16 (8 KiB) for LDS perm gather!
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = 8;
  const int G = in >> 7;        // 32
  const int row_bytes = in >> 1; // 2048
  const uint8_t lmode = (MODE_QKV == 0 && d_lmode != nullptr) ? d_lmode[0] : (uint8_t)2;

  // Stage x_in into LDS xraw while computing RMSNorm sum-of-squares! (Decision K6.2)
  const v4u* __restrict__ xsrc = reinterpret_cast<const v4u*>(x_in);
  v4u* __restrict__ xrdst = reinterpret_cast<v4u*>(xraw);
  float ss = 0.f;
  for (int i = threadIdx.x; i < (in >> 3); i += 256) {
    const v4u v = xsrc[i];
    xrdst[i] = v;
    const __half2* vh = reinterpret_cast<const __half2*>(&v);
    const float2 f0 = __half22float2(vh[0]);
    const float2 f1 = __half22float2(vh[1]);
    const float2 f2 = __half22float2(vh[2]);
    const float2 f3 = __half22float2(vh[3]);
    ss = fmaf(f0.x, f0.x, ss); ss = fmaf(f0.y, f0.y, ss);
    ss = fmaf(f1.x, f1.x, ss); ss = fmaf(f1.y, f1.y, ss);
    ss = fmaf(f2.x, f2.x, ss); ss = fmaf(f2.y, f2.y, ss);
    ss = fmaf(f3.x, f3.x, ss); ss = fmaf(f3.y, f3.y, ss);
  }
  ss = wsum(ss);
  __shared__ float s_rms[8];
  if (lane == 0) s_rms[wave] = ss;
  __syncthreads();
  const float tot_ss = ((s_rms[0] + s_rms[1]) + (s_rms[2] + s_rms[3]))
                     + ((s_rms[4] + s_rms[5]) + (s_rms[6] + s_rms[7]));
  const float r = rsqrtf(tot_ss * (1.0f / (float)in) + eps);

  // Permute from LDS xraw using coalesced uint16_t perm16 + coalesced norm_w_perm!
  for (int g = wave; g < G; g += nw) {
    const int base = g * 128 + lane * 4;
    const uint2 pv = *reinterpret_cast<const uint2*>(perm16 + base);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&pv);
    const uint2 wv = *reinterpret_cast<const uint2*>(norm_w_perm + base);
    const __half* wn = reinterpret_cast<const __half*>(&wv);
    const __half o0 = __float2half(__half2float(wn[0]) * __half2float(__float2half(__half2float(xraw[p[0]]) * r)));
    const __half o1 = __float2half(__half2float(wn[1]) * __half2float(__float2half(__half2float(xraw[p[1]]) * r)));
    const __half o2 = __float2half(__half2float(wn[2]) * __half2float(__float2half(__half2float(xraw[p[2]]) * r)));
    const __half o3 = __float2half(__half2float(wn[3]) * __half2float(__float2half(__half2float(xraw[p[3]]) * r)));
    xs[(base >> 1) + 0] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o0, (_Float16)o1});
    xs[(base >> 1) + 1] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o2, (_Float16)o3});
    const float gs = wsum((__half2float(o0) + __half2float(o1)) + (__half2float(o2) + __half2float(o3)));
    if (lane == 0) Xs[g] = gs;
  }
  __syncthreads();

  const int total = qs.end[2];
  for (int rr = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); rr < total; rr += gridDim.x * nw) {
    const int m = rr < qs.end[0] ? 0 : (rr < qs.end[1] ? 1 : 2);
    const uint8_t* __restrict__ q4 = m == 0 ? qs.q4[0] : (m == 1 ? qs.q4[1] : qs.q4[2]);
    const uint8_t* __restrict__ f3 = m == 0 ? qs.f3[0] : (m == 1 ? qs.f3[1] : qs.f3[2]);
    const __half* __restrict__ scale = m == 0 ? qs.scale[0] : (m == 1 ? qs.scale[1] : qs.scale[2]);
    const __half* __restrict__ zero = m == 0 ? qs.zero[0] : (m == 1 ? qs.zero[1] : qs.zero[2]);
    __half* __restrict__ y = m == 0 ? qs.y[0] : (m == 1 ? qs.y[1] : qs.y[2]);
    const size_t o = (size_t)(rr - (m == 0 ? 0 : (m == 1 ? qs.end[0] : qs.end[1])));

    // Coalesced 64B wave load of scale & zero into registers -> broadcast via __shfl (0 static LDS, low VGPR!)
    const float sc_l = __half2float(scale[o * 32 + lane]);
    const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * 32 + lane]));
    const uint32_t zz_l = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});

    const uint8_t* __restrict__ rp = q4 + o * row_bytes;
    float part = 0.f;
    float zoff = 0.f;
    if constexpr (MODE_QKV == 1) zoff = 7.5f;
    else if constexpr (MODE_QKV == 0) zoff = (lmode == 0) ? 7.5f : ((m == 0) ? 1.5f : 0.f);

#pragma nounroll
    for (int c = 0; c < 4; ++c) {
      const int byte_off = (c * 32 + lane) * 16;
      const int g = (c * 8) + (lane >> 2);
      const float sc_g = __shfl(sc_l, g);
      const h2 zz = as_h2(__shfl((int)zz_l, g));
      const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      uint32_t fw[4] = {0, 0, 0, 0};
      uint16_t f2w[4] = {0, 0, 0, 0};
      if constexpr (MODE_QKV == 0) {
        if (lmode != 0) {
          if (m == 0) {
            const uint2 f2v = *reinterpret_cast<const uint2*>(f3 + o * (in >> 2) + (byte_off >> 1));
            f2w[0] = (uint16_t)(f2v.x & 0xFFFFu); f2w[1] = (uint16_t)(f2v.x >> 16);
            f2w[2] = (uint16_t)(f2v.y & 0xFFFFu); f2w[3] = (uint16_t)(f2v.y >> 16);
          } else {
            const v4u fv = *reinterpret_cast<const v4u*>(f3 + o * row_bytes + byte_off);
            fw[0] = fv.x; fw[1] = fv.y; fw[2] = fv.z; fw[3] = fv.w;
          }
        }
      } else if constexpr (MODE_QKV == 2) {
        const v4u fv = *reinterpret_cast<const v4u*>(f3 + o * row_bytes + byte_off);
        fw[0] = fv.x; fw[1] = fv.y; fw[2] = fv.z; fw[3] = fv.w;
      }
      const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const v4u xk = xq[k];
        uint32_t p0, p1;
        if constexpr (MODE_QKV == 1) {
          unpack_q4hi_8(qw[k], p0, p1);
        } else if constexpr (MODE_QKV == 2) {
          unpack_q8_8(qw[k], fw[k], p0, p1);
        } else {
          if (lmode == 0) unpack_q4hi_8(qw[k], p0, p1);
          else if (m == 0) unpack_q6_8(qw[k], (uint32_t)f2w[k], p0, p1);
          else unpack_q8_8(qw[k], fw[k], p0, p1);
        }
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - zz,
                                     as_h2(xk.x), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - zz,
                                     as_h2(xk.y), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - zz,
                                     as_h2(xk.z), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - zz,
                                     as_h2(xk.w), acc, false);
      }
      part = fmaf(sc_g, acc, part);
    }
    if (zoff != 0.f) part = fmaf(sc_l * zoff, Xs[lane], part);
    part = wsum(part);
    if (lane == 0) y[o] = __float2half(part);
  }
}

// Single-matrix contiguous q4_hi GEMV (BITS=4 down_proj/o_proj, BITS=6 dynamic o_proj, BITS=8 fixed8)
// Supports G=32 (H=4096, 1 chunk of 32 groups) and G=96 (I=12288, 3 chunks of 32 groups -> 100% coalesced scale/zero!)
// If Xg == nullptr (e.g. o_proj pre-permuted by m1_dattn_reduce_k!), computes Xs directly from coalesced LDS xs!
template <int BITS, int N_BLK32>
__global__ __launch_bounds__(256) void m1_gemv1_q4hi_k(
    const uint8_t* __restrict__ q4_hi, const uint8_t* __restrict__ f3,
    const __half* __restrict__ scale, const __half* __restrict__ zero,
    const __half* __restrict__ xp16, const float* __restrict__ Xg,
    __half* __restrict__ y, const __half* __restrict__ res,
    const uint8_t* __restrict__ d_lmode, int out, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = 8;
  const int G = in >> 7;
  const int row_bytes = in >> 1;
  const uint8_t lmode = (BITS == 6 && d_lmode != nullptr) ? d_lmode[0] : (uint8_t)2;

  {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += 256) reinterpret_cast<v4u*>(xs)[i] = src[i];
    if (Xg != nullptr) {
      for (int g = threadIdx.x; g < G; g += 256) Xs[g] = Xg[g];
    }
  }
  __syncthreads();
  if (Xg == nullptr) {
    // Compute group sums directly from coalesced LDS xs (e.g. o_proj after m1_dattn_reduce_k pre-permute!)
    for (int g = wave; g < G; g += nw) {
      const uint32_t* p = xs + g * 64;
      const h2 a = as_h2(p[lane * 2 + 0]);
      const h2 b = as_h2(p[lane * 2 + 1]);
      const float gs = wsum(((float)a.x + (float)a.y) + ((float)b.x + (float)b.y));
      if (lane == 0) Xs[g] = gs;
    }
    __syncthreads();
  }

  const float zoff = (BITS == 4) ? 7.5f : ((BITS == 6) ? ((lmode == 0) ? 7.5f : 1.5f) : 0.f);

  for (int row0 = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); row0 < out; row0 += gridDim.x * nw) {
    const size_t o = (size_t)row0;
    const uint8_t* __restrict__ rp = q4_hi + o * row_bytes;
    float part = 0.f;

#pragma nounroll
    for (int blk = 0; blk < N_BLK32; ++blk) {
      const int g0 = blk * 32;
      const float sc_l = __half2float(scale[o * G + g0 + lane]);
      const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * G + g0 + lane]));
      const uint32_t zz_l = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});
      const int base_byte = blk * 2048;

#pragma nounroll
      for (int c = 0; c < 4; ++c) {
        const int byte_off = base_byte + (c * 32 + lane) * 16;
        const int gloc = (c * 8) + (lane >> 2);
        const float sc_g = __shfl(sc_l, gloc);
        const h2 zz = as_h2(__shfl((int)zz_l, gloc));
        const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t fw[4] = {0, 0, 0, 0};
        uint16_t f2w[4] = {0, 0, 0, 0};
        if constexpr (BITS == 6) {
          if (lmode != 0) {
            const uint2 f2v = *reinterpret_cast<const uint2*>(f3 + o * (in >> 2) + (byte_off >> 1));
            f2w[0] = (uint16_t)(f2v.x & 0xFFFFu); f2w[1] = (uint16_t)(f2v.x >> 16);
            f2w[2] = (uint16_t)(f2v.y & 0xFFFFu); f2w[3] = (uint16_t)(f2v.y >> 16);
          }
        } else if constexpr (BITS == 8) {
          const v4u fv = *reinterpret_cast<const v4u*>(f3 + o * row_bytes + byte_off);
          fw[0] = fv.x; fw[1] = fv.y; fw[2] = fv.z; fw[3] = fv.w;
        }
        const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const v4u xk = xq[k];
          uint32_t p0, p1;
          if constexpr (BITS == 4) {
            unpack_q4hi_8(qw[k], p0, p1);
          } else if constexpr (BITS == 6) {
            if (lmode == 0) unpack_q4hi_8(qw[k], p0, p1);
            else unpack_q6_8(qw[k], (uint32_t)f2w[k], p0, p1);
          } else {
            unpack_q8_8(qw[k], fw[k], p0, p1);
          }
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - zz,
                                       as_h2(xk.x), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - zz,
                                       as_h2(xk.y), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - zz,
                                       as_h2(xk.z), acc, false);
          acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - zz,
                                       as_h2(xk.w), acc, false);
        }
        part = fmaf(sc_g, acc, part);
      }
      if constexpr (BITS != 8) part = fmaf(sc_l * zoff, Xs[g0 + lane], part);
    }

    part = wsum(part);
    if (lane == 0) {
      __half hv = __float2half(part);
      if (res != nullptr) hv = __float2half(__half2float(hv) + __half2float(res[o]));
      y[o] = hv;
    }
  }
}

struct GUQ4Set {
  const uint8_t* q4[2];
  const uint8_t* f3[2];
  const __half* scale[2];
  const __half* zero[2];
  __half* y[2];
  int out;
};

template <int BITS>
__global__ __launch_bounds__(256) void m1_gu_q4hi_k(
    GUQ4Set gs, const __half* __restrict__ x_in,
    const __half* __restrict__ norm_w_perm, float eps, const uint16_t* __restrict__ perm16,
    __half* __restrict__ xp_out, float* __restrict__ X_out, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));
  __half* xraw = reinterpret_cast<__half*>(Xs + (in >> 7));
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = 8;
  const int G = in >> 7;        // 32
  const int row_bytes = in >> 1; // 2048

  const v4u* __restrict__ xsrc = reinterpret_cast<const v4u*>(x_in);
  v4u* __restrict__ xrdst = reinterpret_cast<v4u*>(xraw);
  float ss = 0.f;
  for (int i = threadIdx.x; i < (in >> 3); i += 256) {
    const v4u v = xsrc[i];
    xrdst[i] = v;
    const __half2* vh = reinterpret_cast<const __half2*>(&v);
    const float2 f0 = __half22float2(vh[0]);
    const float2 f1 = __half22float2(vh[1]);
    const float2 f2 = __half22float2(vh[2]);
    const float2 f3 = __half22float2(vh[3]);
    ss = fmaf(f0.x, f0.x, ss); ss = fmaf(f0.y, f0.y, ss);
    ss = fmaf(f1.x, f1.x, ss); ss = fmaf(f1.y, f1.y, ss);
    ss = fmaf(f2.x, f2.x, ss); ss = fmaf(f2.y, f2.y, ss);
    ss = fmaf(f3.x, f3.x, ss); ss = fmaf(f3.y, f3.y, ss);
  }
  ss = wsum(ss);
  __shared__ float s_rms[8];
  if (lane == 0) s_rms[wave] = ss;
  __syncthreads();
  const float tot_ss = ((s_rms[0] + s_rms[1]) + (s_rms[2] + s_rms[3]))
                     + ((s_rms[4] + s_rms[5]) + (s_rms[6] + s_rms[7]));
  const float r = rsqrtf(tot_ss * (1.0f / (float)in) + eps);

  for (int g = wave; g < G; g += nw) {
    const int base = g * 128 + lane * 4;
    const uint2 pv = *reinterpret_cast<const uint2*>(perm16 + base);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&pv);
    const uint2 wv = *reinterpret_cast<const uint2*>(norm_w_perm + base);
    const __half* wn = reinterpret_cast<const __half*>(&wv);
    const __half o0 = __float2half(__half2float(wn[0]) * __half2float(__float2half(__half2float(xraw[p[0]]) * r)));
    const __half o1 = __float2half(__half2float(wn[1]) * __half2float(__float2half(__half2float(xraw[p[1]]) * r)));
    const __half o2 = __float2half(__half2float(wn[2]) * __half2float(__float2half(__half2float(xraw[p[2]]) * r)));
    const __half o3 = __float2half(__half2float(wn[3]) * __half2float(__float2half(__half2float(xraw[p[3]]) * r)));
    xs[(base >> 1) + 0] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o0, (_Float16)o1});
    xs[(base >> 1) + 1] = __builtin_bit_cast(uint32_t, (h2){(_Float16)o2, (_Float16)o3});
    const float gs_v = wsum((__half2float(o0) + __half2float(o1)) + (__half2float(o2) + __half2float(o3)));
    if (lane == 0) Xs[g] = gs_v;
  }
  __syncthreads();
  if (blockIdx.x == 0 && xp_out != nullptr) {
    v4u* dst = reinterpret_cast<v4u*>(xp_out);
    for (int i = threadIdx.x; i < (in >> 3); i += 256) dst[i] = reinterpret_cast<const v4u*>(xs)[i];
    if (threadIdx.x < G) X_out[threadIdx.x] = Xs[threadIdx.x];
  }

  const int total = gs.out * 2;
  constexpr float zoff = (BITS == 4) ? 7.5f : 0.f;

  for (int rr = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); rr < total; rr += gridDim.x * nw) {
    const int m = rr >= gs.out ? 1 : 0;
    const size_t o = (size_t)(m ? (rr - gs.out) : rr);
    const uint8_t* __restrict__ rp = (m ? gs.q4[1] : gs.q4[0]) + o * row_bytes;
    const uint8_t* __restrict__ f3 = m ? gs.f3[1] : gs.f3[0];
    const __half* __restrict__ scale = m ? gs.scale[1] : gs.scale[0];
    const __half* __restrict__ zero = m ? gs.zero[1] : gs.zero[0];
    __half* __restrict__ y = m ? gs.y[1] : gs.y[0];

    const float sc_l = __half2float(scale[o * 32 + lane]);
    const _Float16 z_l = (_Float16)(1024.0f + __half2float(zero[o * 32 + lane]));
    const uint32_t zz_l = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});

    float part = 0.f;
#pragma nounroll
    for (int c = 0; c < 4; ++c) {
      const int byte_off = (c * 32 + lane) * 16;
      const int g = (c * 8) + (lane >> 2);
      const float sc_g = __shfl(sc_l, g);
      const h2 zz = as_h2(__shfl((int)zz_l, g));
      const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      uint32_t fw[4] = {0, 0, 0, 0};
      if constexpr (BITS == 8) {
        const v4u fv = *reinterpret_cast<const v4u*>(f3 + o * row_bytes + byte_off);
        fw[0] = fv.x; fw[1] = fv.y; fw[2] = fv.z; fw[3] = fv.w;
      }
      const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const v4u xk = xq[k];
        uint32_t p0, p1;
        if constexpr (BITS == 4) unpack_q4hi_8(qw[k], p0, p1);
        else unpack_q8_8(qw[k], fw[k], p0, p1);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - zz,
                                     as_h2(xk.x), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - zz,
                                     as_h2(xk.y), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - zz,
                                     as_h2(xk.z), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - zz,
                                     as_h2(xk.w), acc, false);
      }
      part = fmaf(sc_g, acc, part);
    }
    if constexpr (BITS == 4) part = fmaf(sc_l * zoff, Xs[lane], part);
    part = wsum(part);
    if (lane == 0) y[o] = __float2half(part);
  }
}

// Decision K6.3: Parallel 24-block SwiGLU Jacobian L1-mean score + compaction (replaces 1-block dim3(1) bottleneck!)
#define GU_SCORE_BLOCKS 24

__global__ __launch_bounds__(256) void m1_gu_score_p1_k(
    const __half* __restrict__ g4, const __half* __restrict__ u4, const float* __restrict__ cnorm,
    float* __restrict__ sg_buf, float* __restrict__ su_buf, float* __restrict__ bsum,
    int* __restrict__ d_cnt, const uint8_t* __restrict__ d_lmode, int n_int) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b == 0 && t < 2) d_cnt[t] = 0;
  if (d_lmode != nullptr && d_lmode[0] < 2) {
    if (t == 0) { bsum[b] = 0.f; bsum[GU_SCORE_BLOCKS + b] = 0.f; }
    return;
  }
  const int lane = t & 31;
  const int wv = t >> 5;
  const int base = b * 512 + t * 2;
  float lsg = 0.f, lsu = 0.f;
  if (base + 1 < n_int) {
    const float2 gf2 = __half22float2(*reinterpret_cast<const __half2*>(g4 + base));
    const float2 uf2 = __half22float2(*reinterpret_cast<const __half2*>(u4 + base));
    const float2 cn2 = *reinterpret_cast<const float2*>(cnorm + base);
    const float sig0 = 1.0f / (1.0f + exp2f(-gf2.x * M1_LOG2E));
    const float sig1 = 1.0f / (1.0f + exp2f(-gf2.y * M1_LOG2E));
    const float sg0 = fabsf(sig0 * (1.0f + gf2.x * (1.0f - sig0))) * fabsf(uf2.x) * cn2.x;
    const float su0 = fabsf(gf2.x * sig0) * cn2.x;
    const float sg1 = fabsf(sig1 * (1.0f + gf2.y * (1.0f - sig1))) * fabsf(uf2.y) * cn2.y;
    const float su1 = fabsf(gf2.y * sig1) * cn2.y;
    *reinterpret_cast<float2*>(sg_buf + base) = make_float2(sg0, sg1);
    *reinterpret_cast<float2*>(su_buf + base) = make_float2(su0, su1);
    lsg = sg0 + sg1;
    lsu = su0 + su1;
  }
  lsg = wsum(lsg);
  lsu = wsum(lsu);
  __shared__ float rg[8], ru[8];
  if (lane == 0) { rg[wv] = lsg; ru[wv] = lsu; }
  __syncthreads();
  if (t == 0) {
    bsum[b] = ((rg[0] + rg[1]) + (rg[2] + rg[3])) + ((rg[4] + rg[5]) + (rg[6] + rg[7]));
    bsum[GU_SCORE_BLOCKS + b] = ((ru[0] + ru[1]) + (ru[2] + ru[3])) + ((ru[4] + ru[5]) + (ru[6] + ru[7]));
  }
}

__global__ __launch_bounds__(256) void m1_gu_compact_p2_k(
    const float* __restrict__ sg_buf, const float* __restrict__ su_buf, const float* __restrict__ bsum,
    float alpha_g, float alpha_u, int* __restrict__ idx_g, int* __restrict__ idx_u,
    int* __restrict__ d_cnt, const uint8_t* __restrict__ d_lmode, int n_int) {
  if (d_lmode != nullptr && d_lmode[0] < 2) return;
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  __shared__ float s_tg, s_tu;
  if (wv == 0) {
    float gsum = (lane < GU_SCORE_BLOCKS) ? bsum[lane] : 0.f;
    float usum = (lane < GU_SCORE_BLOCKS) ? bsum[GU_SCORE_BLOCKS + lane] : 0.f;
    gsum = wsum(gsum);
    usum = wsum(usum);
    if (lane == 0) {
      const float inv_n = 1.0f / (float)n_int;
      s_tg = alpha_g * fmaxf(gsum * inv_n, 1e-12f);
      s_tu = alpha_u * fmaxf(usum * inv_n, 1e-12f);
    }
  }
  __syncthreads();
  const float tg = s_tg, tu = s_tu;
  const int base = b * 512 + t * 2;
  uint32_t mg = 0u, mu = 0u;
  if (base + 1 < n_int) {
    const float2 sg2 = *reinterpret_cast<const float2*>(sg_buf + base);
    const float2 su2 = *reinterpret_cast<const float2*>(su_buf + base);
    if (sg2.x >= tg) mg |= 1u;
    if (sg2.y >= tg) mg |= 2u;
    if (su2.x >= tu) mu |= 1u;
    if (su2.y >= tu) mu |= 2u;
  }
  const int cg = __popc(mg), cu = __popc(mu);
  int ig = cg, iu = cu;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int og = __shfl_up(ig, off);
    const int ou = __shfl_up(iu, off);
    if (lane >= off) { ig += og; iu += ou; }
  }
  __shared__ int wg_off[8], wu_off[8], bg_base, bu_base;
  if (lane == 31) { wg_off[wv] = ig; wu_off[wv] = iu; }
  __syncthreads();
  if (t == 0) {
    int ag = 0, au = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int cg_w = wg_off[w], cu_w = wu_off[w];
      wg_off[w] = ag; wu_off[w] = au;
      ag += cg_w; au += cu_w;
    }
    bg_base = (ag > 0) ? atomicAdd(&d_cnt[0], ag) : 0;
    bu_base = (au > 0) ? atomicAdd(&d_cnt[1], au) : 0;
  }
  __syncthreads();
  int og = bg_base + wg_off[wv] + (ig - cg);
  if (mg & 1u) idx_g[og++] = base;
  if (mg & 2u) idx_g[og++] = base + 1;
  int ou = bu_base + wu_off[wv] + (iu - cu);
  if (mu & 1u) idx_u[ou++] = base;
  if (mu & 2u) idx_u[ou++] = base + 1;
}

// Legacy single-block fallback kept for reference compatibility
__global__ __launch_bounds__(1024) void m1_gu_score_compact_k(
    const __half* __restrict__ g4, const __half* __restrict__ u4, const float* __restrict__ cnorm,
    float alpha_g, float alpha_u, int* __restrict__ idx_g, int* __restrict__ idx_u,
    int* __restrict__ d_cnt, const uint8_t* __restrict__ d_lmode, int n_int) {
  const int t = threadIdx.x;
  if (d_lmode != nullptr && d_lmode[0] < 2) {
    if (t == 0) { d_cnt[0] = 0; d_cnt[1] = 0; }
    return;
  }
  const int lane = t & 31;
  const int wv = t >> 5;
  const int n_iter = (n_int + 1023) >> 10;  // 12 for 12288

  float sg_r[16], su_r[16];
  float lsg = 0.f, lsu = 0.f;
  for (int k = 0; k < n_iter; ++k) {
    const int j = k * 1024 + t;
    float sg = 0.f, su = 0.f;
    if (j < n_int) {
      const float gf = __half2float(g4[j]);
      const float uf = __half2float(u4[j]);
      const float cn = cnorm[j];
      const float sig = 1.0f / (1.0f + expf(-gf));
      const float silu_g = gf * sig;
      const float silu_p = sig * (1.0f + gf * (1.0f - sig));
      sg = fabsf(silu_p) * fabsf(uf) * cn;
      su = fabsf(silu_g) * cn;
    }
    sg_r[k] = sg;
    su_r[k] = su;
    lsg += sg;
    lsu += su;
  }

  lsg = wsum(lsg);
  lsu = wsum(lsu);
  __shared__ float r_g[32], r_u[32];
  if (lane == 0) { r_g[wv] = lsg; r_u[wv] = lsu; }
  __syncthreads();
  if (wv == 0) {
    float bg = wsum(r_g[lane]);
    float bu = wsum(r_u[lane]);
    if (lane == 0) { r_g[0] = bg; r_u[0] = bu; }
  }
  __syncthreads();

  const float inv_n = 1.0f / (float)n_int;
  const float tg = alpha_g * fmaxf(r_g[0] * inv_n, 1e-12f);
  const float tu = alpha_u * fmaxf(r_u[0] * inv_n, 1e-12f);

  // 1-pass bitmask compaction: build per-thread masks over all n_iter elements -> single prefix sum (2 barriers!)
  uint32_t mg_bits = 0u, mu_bits = 0u;
  for (int k = 0; k < n_iter; ++k) {
    const int j = k * 1024 + t;
    if (j < n_int) {
      if (sg_r[k] >= tg) mg_bits |= (1u << k);
      if (su_r[k] >= tu) mu_bits |= (1u << k);
    }
  }
  const int cg = __popc(mg_bits);
  const int cu = __popc(mu_bits);
  int ig = cg, iu = cu;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int og = __shfl_up(ig, off);
    const int ou = __shfl_up(iu, off);
    if (lane >= off) { ig += og; iu += ou; }
  }
  __shared__ int wcnt_g[32], wcnt_u[32], woff_g[32], woff_u[32];
  if (lane == 31) { wcnt_g[wv] = ig; wcnt_u[wv] = iu; }
  __syncthreads();
  if (wv == 0) {
    const int wg = wcnt_g[lane], wu = wcnt_u[lane];
    int sg_s = wg, su_s = wu;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int og = __shfl_up(sg_s, off);
      const int ou = __shfl_up(su_s, off);
      if (lane >= off) { sg_s += og; su_s += ou; }
    }
    woff_g[lane] = sg_s - wg;
    woff_u[lane] = su_s - wu;
    if (lane == 31) { d_cnt[0] = sg_s; d_cnt[1] = su_s; }
  }
  __syncthreads();
  int out_g = woff_g[wv] + (ig - cg);
  while (mg_bits != 0u) {
    const int k = __ffs(mg_bits) - 1;
    mg_bits &= (mg_bits - 1u);
    idx_g[out_g++] = k * 1024 + t;
  }
  int out_u = woff_u[wv] + (iu - cu);
  while (mu_bits != 0u) {
    const int k = __ffs(mu_bits) - 1;
    mu_bits &= (mu_bits - 1u);
    idx_u[out_u++] = k * 1024 + t;
  }
}

// Fused gate + up Pass 2 (4->8 delta GEMV reading contiguous 4-bit nibble f3_nib + coalesced scale)
__global__ __launch_bounds__(256) void m1_gu_refine_k(
    const uint8_t* __restrict__ f3_g, const __half* __restrict__ scale_g, __half* __restrict__ yg,
    const uint8_t* __restrict__ f3_u, const __half* __restrict__ scale_u, __half* __restrict__ yu,
    const int* __restrict__ idx_g, const int* __restrict__ idx_u, const int* __restrict__ d_cnt,
    const __half* __restrict__ xp16, const float* __restrict__ Xg, int in) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;
  float* Xs = reinterpret_cast<float*>(lds + (in >> 1));
  __shared__ float s_sc[8][32];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int ng = d_cnt[0];
  const int nu = d_cnt[1];
  const int total = ng + nu;
  if (total == 0) return;

  const int G = in >> 7;
  const int row_bytes = in >> 1;
  const int n_iter = row_bytes >> 9;  // 4 for H=4096 (512B per iter)
  {
    const v4u* src = reinterpret_cast<const v4u*>(xp16);
    for (int i = threadIdx.x; i < (in >> 3); i += blockDim.x) reinterpret_cast<v4u*>(xs)[i] = src[i];
    for (int g = threadIdx.x; g < G; g += blockDim.x) Xs[g] = Xg[g];
  }
  __syncthreads();

  const h2 c1024 = (h2){(_Float16)1024.0f, (_Float16)1024.0f};
  for (int t = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); t < total; t += gridDim.x * nw) {
    const bool is_u = t >= ng;
    const size_t o = (size_t)(is_u ? idx_u[t - ng] : idx_g[t]);
    const uint8_t* __restrict__ rp = (is_u ? f3_u : f3_g) + o * row_bytes;
    const __half* __restrict__ sp = (is_u ? scale_u : scale_g) + o * G;
    __half* __restrict__ y = is_u ? yu : yg;

    // Load all 32 scales in 1 coalesced 64B wave read when G == 32!
    const float sc_l = (G == 32) ? __half2float(sp[lane]) : 0.f;
    if (G == 32) s_sc[wave][lane] = sc_l;

    float part = 0.f;
#pragma unroll
    for (int c = 0; c < n_iter; ++c) {
      const int byte_off = (c * 32 + lane) * 16;
      const int g = (c * 8) + (lane >> 2);
      const float s = (G == 32) ? s_sc[wave][g] : __half2float(sp[g]);
      const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
      const v4u x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
      const uint32_t xv[16] = {
          x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
          x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t w = qw[k];
        const uint32_t lo_b = (w & 0x0F0F0F0Fu);
        const uint32_t hi_b = (w >> 4) & 0x0F0F0F0Fu;
        const uint32_t p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
        const uint32_t p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - c1024,
                                     as_h2(xv[4 * k + 0]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - c1024,
                                     as_h2(xv[4 * k + 1]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - c1024,
                                     as_h2(xv[4 * k + 2]), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - c1024,
                                     as_h2(xv[4 * k + 3]), acc, false);
      }
      part = fmaf(s, acc, part);
    }
    if (G == 32) {
      part = fmaf(-7.5f * sc_l, Xs[lane], part);
    } else {
      for (int g = lane; g < G; g += 32) part = fmaf(-7.5f * __half2float(sp[g]), Xs[g], part);
    }
    part = wsum(part);
    if (lane == 0) {
      y[o] = __float2half(__half2float(y[o]) + part);
    }
  }
}

// 6. Parallel 96-block SiLU(gate)*up + down_proj perm16 prep + zero-sd_buf per-group compaction (Decision K6.1/K6.3)
__global__ __launch_bounds__(128) void m1_silu_down_score_k(
    const __half* __restrict__ gt, const __half* __restrict__ up,
    const uint16_t* __restrict__ perm16, const float* __restrict__ cnorm_perm,
    __half* __restrict__ xp, float* __restrict__ X,
    float* __restrict__ grp_sd_sum,
    const uint8_t* __restrict__ d_lmode) {
  const int g = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  const int jp = g * 128 + t;
  const int p = (int)perm16[jp];
  const float a = __half2float(gt[p]);
  const __half s = __float2half(a / (1.0f + exp2f(-a * M1_LOG2E)));
  const __half h = __float2half(__half2float(s) * __half2float(up[p]));
  xp[jp] = h;
  const float hf = __half2float(h);
  const float vh = wsum(hf);
  __shared__ float sm_h[4];
  if (lane == 0) sm_h[wv] = vh;

  const bool do_ref = (d_lmode == nullptr) || (d_lmode[0] >= 2);
  float vs = 0.f;
  if (do_ref) {
    const float sd = fabsf(hf) * cnorm_perm[jp];
    vs = wsum(sd);
  }
  __shared__ float sm_s[4];
  if (lane == 0) sm_s[wv] = vs;
  __syncthreads();
  if (t == 0) {
    X[g] = (sm_h[0] + sm_h[1]) + (sm_h[2] + sm_h[3]);
    grp_sd_sum[g] = do_ref ? ((sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3])) : 0.f;
  }
}

__global__ __launch_bounds__(128) void m1_down_group_count_k(
    const __half* __restrict__ xp, const float* __restrict__ cnorm_perm,
    const float* __restrict__ grp_sd_sum,
    float alpha_d, uint8_t* __restrict__ grp_offs, uint8_t* __restrict__ grp_cnt,
    const uint8_t* __restrict__ d_lmode, int n_int, int G) {
  const int g = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  if (d_lmode != nullptr && d_lmode[0] < 2) {
    if (t == 0) grp_cnt[g] = 0;
    return;
  }
  float lsum = (t < G) ? grp_sd_sum[t] : 0.f;
  lsum = wsum(lsum);
  __shared__ float sm_tot[4];
  if (lane == 0) sm_tot[wv] = lsum;
  __syncthreads();
  const float total_sd = (sm_tot[0] + sm_tot[1]) + (sm_tot[2] + sm_tot[3]);
  const float thresh = alpha_d * fmaxf(total_sd / (float)n_int, 1e-12f);

  const int jp = g * 128 + t;
  const float sd = fabsf(__half2float(xp[jp])) * cnorm_perm[jp];
  const bool keep = sd >= thresh;
  const uint32_t m = (uint32_t)__ballot(keep);
  __shared__ int woff[4];
  if (lane == 0) woff[wv] = __popc(m);
  __syncthreads();
  if (t == 0) {
    const int c0 = woff[0], c1 = woff[1], c2 = woff[2], c3 = woff[3];
    woff[0] = 0;
    woff[1] = c0;
    woff[2] = c0 + c1;
    woff[3] = c0 + c1 + c2;
    grp_cnt[g] = (uint8_t)(c0 + c1 + c2 + c3);
  }
  __syncthreads();
  if (keep) {
    const int pos = woff[wv] + __popc(m & ((1u << lane) - 1u));
    grp_offs[g * 128 + pos] = (uint8_t)t;
  }
}

// Fast SiLU(gate)*up + perm16 prep for demoted MLP layers / fixed4 (no scoring overhead!)
__global__ __launch_bounds__(128) void m1_silu_prep_u16_k(
    const __half* __restrict__ gt, const __half* __restrict__ up,
    const uint16_t* __restrict__ perm16, __half* __restrict__ xp, float* __restrict__ X) {
  const int g = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  const int jp = g * 128 + t;
  const int p = (int)perm16[jp];
  const float a = __half2float(gt[p]);
  const __half s = __float2half(a / (1.0f + exp2f(-a * M1_LOG2E)));
  const __half h = __float2half(__half2float(s) * __half2float(up[p]));
  xp[jp] = h;
  const float vh = wsum(__half2float(h));
  __shared__ float sm_h[4];
  if (lane == 0) sm_h[wv] = vh;
  __syncthreads();
  if (t == 0) X[g] = (sm_h[0] + sm_h[1]) + (sm_h[2] + sm_h[3]);
}

// 7. down_proj Pass 2: Load-Balanced Split-K=32 (64 blocks = 100% of 64 CUs!), single-pass s_pref, vectorized v_perm+fdot2 inner loop!
#define DOWN_SPLITK 32

__global__ __launch_bounds__(256) void m1_down_col_refine_k(
    const uint8_t* __restrict__ f3_col, const __half* __restrict__ scale_T,
    const __half* __restrict__ xp_down, const uint8_t* __restrict__ grp_offs,
    const uint8_t* __restrict__ grp_cnt, float* __restrict__ partial,
    int* __restrict__ d_n_act, int out, int G_down) {
  const int ntile = blockIdx.x;  // 0..1 (2048 outputs = 1024 bytes/block)
  const int sk = blockIdx.y;     // 0..DOWN_SPLITK-1
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;         // 0..7

  // Decision K5.2: single-pass prefix scan (keep pass-1 inc in register!)
  __shared__ int s_pref[129];
  __shared__ int s_wsum[4];
  int my_gc = 0, my_inc = 0;
  if (t < 128) {
    my_gc = (t < G_down) ? (int)grp_cnt[t] : 0;
    my_inc = my_gc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int ov = __shfl_up(my_inc, off);
      if (lane >= off) my_inc += ov;
    }
    if (lane == 31) s_wsum[wv] = my_inc;
  }
  __syncthreads();
  if (t == 0) {
    const int w0 = s_wsum[0], w1 = s_wsum[1], w2 = s_wsum[2], w3 = s_wsum[3];
    s_wsum[0] = 0;
    s_wsum[1] = w0;
    s_wsum[2] = w0 + w1;
    s_wsum[3] = w0 + w1 + w2;
    s_pref[G_down] = w0 + w1 + w2 + w3;
  }
  __syncthreads();
  if (t < G_down) {
    s_pref[t] = (my_inc - my_gc) + s_wsum[wv];
  }
  __syncthreads();

  const int n_act = s_pref[G_down];
  if (ntile == 0 && sk == 0 && t == 0) d_n_act[0] = n_act;
  if (n_act == 0) return;

  const int o_base = ntile * 2048 + wv * 256 + lane * 8;
  const int byte_off = ntile * 1024 + wv * 128 + lane * 4;
  const int stride_bytes = out >> 1;  // 2048

  const int c0 = (sk * n_act) / DOWN_SPLITK;
  const int c1 = ((sk + 1) * n_act) / DOWN_SPLITK;

  float tot0 = 0.f, tot1 = 0.f, tot2 = 0.f, tot3 = 0.f;
  float tot4 = 0.f, tot5 = 0.f, tot6 = 0.f, tot7 = 0.f;
  const h2 c1024 = (h2){(_Float16)1024.0f, (_Float16)1024.0f};

  if (c0 < c1) {
    int lo = 0, hi = G_down;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_pref[mid + 1] <= c0) lo = mid + 1;
      else hi = mid;
    }

    for (int g = lo; g < G_down && s_pref[g] < c1; ++g) {
      const int g_start = s_pref[g];
      const int g_end = s_pref[g + 1];
      if (g_start == g_end) continue;
      const int loc0 = (c0 > g_start) ? (c0 - g_start) : 0;
      const int loc1 = (c1 < g_end) ? (c1 - g_start) : (g_end - g_start);
      const uint8_t* __restrict__ goff = grp_offs + g * 128 + loc0;
      const int loc_cnt = loc1 - loc0;

      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
      float sum_x = 0.f;
      int i = 0;
      // Decision K5.1: 2-column vectorized v_perm + h2 + fdot2 inner loop!
      for (; i + 1 < loc_cnt; i += 2) {
        const int j0 = g * 128 + (int)goff[i];
        const int j1 = g * 128 + (int)goff[i + 1];
        const _Float16 hx0 = (_Float16)xp_down[j0];
        const _Float16 hx1 = (_Float16)xp_down[j1];
        const h2 x01 = (h2){hx0, hx1};
        sum_x += (float)hx0 + (float)hx1;
        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(f3_col + (size_t)j0 * stride_bytes + byte_off);
        const uint32_t r1 = *reinterpret_cast<const uint32_t*>(f3_col + (size_t)j1 * stride_bytes + byte_off);
        const uint32_t e0 = r0 & 0x0F0F0F0Fu;
        const uint32_t e1 = r1 & 0x0F0F0F0Fu;
        const uint32_t o0 = (r0 >> 4) & 0x0F0F0F0Fu;
        const uint32_t o1 = (r1 >> 4) & 0x0F0F0F0Fu;
        const uint32_t pe02 = __builtin_amdgcn_perm(e1, e0, 0x05010400u);
        const uint32_t pe46 = __builtin_amdgcn_perm(e1, e0, 0x07030602u);
        const uint32_t po13 = __builtin_amdgcn_perm(o1, o0, 0x05010400u);
        const uint32_t po57 = __builtin_amdgcn_perm(o1, o0, 0x07030602u);
        a0 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, pe02, 0x04010400u)) - c1024, x01, a0, false);
        a2 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, pe02, 0x04030402u)) - c1024, x01, a2, false);
        a4 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, pe46, 0x04010400u)) - c1024, x01, a4, false);
        a6 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, pe46, 0x04030402u)) - c1024, x01, a6, false);
        a1 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, po13, 0x04010400u)) - c1024, x01, a1, false);
        a3 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, po13, 0x04030402u)) - c1024, x01, a3, false);
        a5 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, po57, 0x04010400u)) - c1024, x01, a5, false);
        a7 = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, po57, 0x04030402u)) - c1024, x01, a7, false);
      }
      if (i < loc_cnt) {
        const int j0 = g * 128 + (int)goff[i];
        const float x0 = __half2float(xp_down[j0]);
        sum_x += x0;
        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(f3_col + (size_t)j0 * stride_bytes + byte_off);
        a0 = fmaf(x0, (float)(r0 & 0xFu), a0);
        a1 = fmaf(x0, (float)((r0 >> 4) & 0xFu), a1);
        a2 = fmaf(x0, (float)((r0 >> 8) & 0xFu), a2);
        a3 = fmaf(x0, (float)((r0 >> 12) & 0xFu), a3);
        a4 = fmaf(x0, (float)((r0 >> 16) & 0xFu), a4);
        a5 = fmaf(x0, (float)((r0 >> 20) & 0xFu), a5);
        a6 = fmaf(x0, (float)((r0 >> 24) & 0xFu), a6);
        a7 = fmaf(x0, (float)((r0 >> 28) & 0xFu), a7);
      }

      const float sub = -7.5f * sum_x;
      const v4u sraw = *reinterpret_cast<const v4u*>(scale_T + (size_t)g * out + o_base);
      const h2 s01 = as_h2(sraw.x);
      const h2 s23 = as_h2(sraw.y);
      const h2 s45 = as_h2(sraw.z);
      const h2 s67 = as_h2(sraw.w);
      tot0 = fmaf((float)s01.x, a0 + sub, tot0);
      tot1 = fmaf((float)s01.y, a1 + sub, tot1);
      tot2 = fmaf((float)s23.x, a2 + sub, tot2);
      tot3 = fmaf((float)s23.y, a3 + sub, tot3);
      tot4 = fmaf((float)s45.x, a4 + sub, tot4);
      tot5 = fmaf((float)s45.y, a5 + sub, tot5);
      tot6 = fmaf((float)s67.x, a6 + sub, tot6);
      tot7 = fmaf((float)s67.y, a7 + sub, tot7);
    }
  }

  float* dst = partial + (size_t)sk * out + o_base;
  *reinterpret_cast<float4*>(dst) = make_float4(tot0, tot1, tot2, tot3);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(tot4, tot5, tot6, tot7);
}

// Deterministic reduction of Split-K=16 partials + y4 + residual h1 -> x_out
__global__ __launch_bounds__(64) void m1_down_epilogue_k(
    const float* __restrict__ partial, const int* __restrict__ d_n_act,
    const __half* __restrict__ y4, const __half* __restrict__ h1,
    __half* __restrict__ x_out, int out) {
  const int o = blockIdx.x * 64 + threadIdx.x;
  float dy = 0.f;
  if (d_n_act[0] > 0) {
#pragma unroll
    for (int sk = 0; sk < DOWN_SPLITK; ++sk) dy += partial[(size_t)sk * out + o];
  }
  const __half y_ref = __float2half(__half2float(y4[o]) + dy);
  x_out[o] = __float2half(__half2float(y_ref) + __half2float(h1[o]));
}

// 8. Final RMSNorm (no perm, produces xp_lm [H] fp16 + Xg_lm [32] fp32) // 8. 최종 RMSNorm (치환 없음, xp_lm [H] fp16 + Xg_lm [32] fp32 생성)
//    grid (H/128) = 32, block 128. // 그리드 (H/128) = 32, 블록 128
__global__ __launch_bounds__(128) void m1_final_norm_k(
    const __half* __restrict__ x, const __half* __restrict__ w, float eps,
    __half* __restrict__ xo, float* __restrict__ X, int n) {
  __shared__ float red[4];
  __shared__ float sm[4];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5, g = blockIdx.x;
  const __half2* __restrict__ x2 = reinterpret_cast<const __half2*>(x);
  float ss = 0.f;
  for (int j = t; j < (n >> 1); j += 128) {
    float2 f = __half22float2(x2[j]);
    ss = fmaf(f.x, f.x, ss);
    ss = fmaf(f.y, f.y, ss);
  }
  ss = wsum(ss);
  if (lane == 0) red[wv] = ss;
  __syncthreads();
  const float r = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) * (1.0f / (float)n) + eps);
  const int j = g * 128 + t;
  const __half o = __float2half(__half2float(w[j]) * __half2float(__float2half(__half2float(x[j]) * r)));
  xo[j] = o;
  const float v = wsum(__half2float(o));
  if (lane == 0) sm[wv] = v;
  __syncthreads();
  if (t == 0) X[g] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// 9. Two-Stage Nested lm_head (RTN W8 packed as adjacent-nibble q4_hi, q4_lo) // 9. 2단계 중첩 lm_head (인접 니블 q4_hi, q4_lo로 패킹된 RTN W8)
//    q4_hi, q4_lo: [V, H/2] uint8 (low nibble = col 2c, high nibble = col 2c+1) //    q4_hi, q4_lo: [V, H/2] uint8 (하위 니블 = 열 2c, 상위 니블 = 열 2c+1)
//    scale, zero: [V, 32] fp16 // 스케일·제로점 텐서: [V, 32] fp16
//    Stage 1: 128 persistent blocks x 8 waves (256 threads). //    Stage 1: 128 영속 블록 x 8 웨이브 (256 스레드)
//      Each wave maintains its top-4 (val, idx); at block end reduces 8x4 -> block top-4 -> 512 cands! //      각 웨이브가 상위 4개 (val, idx) 유지; 블록 끝에서 8x4 -> 블록 상위 4개 -> 512개 후보로 리덕션
// Decision K7: 256 Stage-1 blocks x top-4 = 1024 candidates (strict superset of old 512, 2x CU parallelism) + coalesced 64B scale/zero!
#define LM_STAGE1_BLOCKS 256
#define LM_TOPK_PER_BLK 4

DEVI void insert_top4(float (&bv)[4], int (&bi)[4], float v, int idx) {
  if (v <= bv[3]) return;
  if (v > bv[0]) {
    bv[3] = bv[2]; bi[3] = bi[2];
    bv[2] = bv[1]; bi[2] = bi[1];
    bv[1] = bv[0]; bi[1] = bi[0];
    bv[0] = v;     bi[0] = idx;
  } else if (v > bv[1]) {
    bv[3] = bv[2]; bi[3] = bi[2];
    bv[2] = bv[1]; bi[2] = bi[1];
    bv[1] = v;     bi[1] = idx;
  } else if (v > bv[2]) {
    bv[3] = bv[2]; bi[3] = bi[2];
    bv[2] = v;     bi[2] = idx;
  } else {
    bv[3] = v;     bi[3] = idx;
  }
}

__global__ __launch_bounds__(256) void m1_lm_stage1_4b_k(
    const uint8_t* __restrict__ q4_hi, const __half* __restrict__ scale, const __half* __restrict__ zero,
    const __half* __restrict__ x, const float* __restrict__ Xg,
    int* __restrict__ cand_idx, float* __restrict__ cand_z4, int V, int H) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;                                    // H/2 = 2048 half2 (8 KB)
  float* Xs = reinterpret_cast<float*>(lds + (H >> 1));  // G = 32 floats
  __shared__ float blk_v[32];  // 8 waves * 4
  __shared__ int blk_i[32];

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nw = 8;
  const int G = H >> 7;         // 32
  const int row_bytes = H >> 1; // 2048
  {
    const v4u* src = reinterpret_cast<const v4u*>(x);
    for (int i = threadIdx.x; i < (H >> 3); i += 256) reinterpret_cast<v4u*>(xs)[i] = src[i];
    if (threadIdx.x < G) Xs[threadIdx.x] = Xg[threadIdx.x];
  }
  __syncthreads();

  float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int bi[4] = {-1, -1, -1, -1};

  for (int row = __builtin_amdgcn_readfirstlane(blockIdx.x * nw + wave); row < V; row += gridDim.x * nw) {
    const uint8_t* rp = q4_hi + (size_t)row * row_bytes;
    const __half* sp = scale + (size_t)row * G;
    const __half* zp = zero + (size_t)row * G;
    // Decision K7: single coalesced 64B wave read of scale & zero -> __shfl broadcast (0 static LDS, low VGPR!)
    const float sc_l = __half2float(sp[lane]);
    const _Float16 z_l = (_Float16)(1024.0f + __half2float(zp[lane]));
    const uint32_t zz_l = __builtin_bit_cast(uint32_t, (h2){z_l, z_l});
    float part = 0.f;

#pragma nounroll
    for (int c = 0; c < 4; ++c) {
      const int byte_off = (c * 32 + lane) * 16;
      const int g = (c * 8) + (lane >> 2);
      const float sc_g = __shfl(sc_l, g);
      const h2 zz = as_h2(__shfl((int)zz_l, g));
      const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const v4u xk = xq[k];
        uint32_t p0, p1;
        unpack_q4hi_8(qw[k], p0, p1);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - zz,
                                     as_h2(xk.x), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - zz,
                                     as_h2(xk.y), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - zz,
                                     as_h2(xk.z), acc, false);
        acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - zz,
                                     as_h2(xk.w), acc, false);
      }
      part = fmaf(sc_g, acc, part);
    }
    part = fmaf(7.5f * sc_l, Xs[lane], part);
    part = wsum(part);
    if (lane == 0) insert_top4(bv, bi, part, row);
  }

  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      blk_v[wave * 4 + k] = bv[k];
      blk_i[wave * 4 + k] = bi[k];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int fi[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 32; ++i) insert_top4(fv, fi, blk_v[i], blk_i[i]);
    for (int k = 0; k < 4; ++k) {
      cand_idx[blockIdx.x * 4 + k] = fi[k];
      cand_z4[blockIdx.x * 4 + k] = fv[k];
    }
  }
}

// Stage 2: refine all 1024 candidates with q4_lo (4->8 delta) + coalesced scale read!
__global__ __launch_bounds__(256) void m1_lm_stage2_refine_k(
    const uint8_t* __restrict__ q4_lo, const __half* __restrict__ scale,
    const __half* __restrict__ x, const float* __restrict__ Xg,
    const int* __restrict__ cand_idx, const float* __restrict__ cand_z4,
    float* __restrict__ cand_z8, int n_cand, int H) {
  extern __shared__ uint32_t lds[];
  uint32_t* xs = lds;
  float* Xs = reinterpret_cast<float*>(lds + (H >> 1));
  __shared__ float s_sc[8][32];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int cid = blockIdx.x * 8 + wave;
  const int G = H >> 7;
  const int row_bytes = H >> 1;
  {
    const v4u* src = reinterpret_cast<const v4u*>(x);
    for (int i = threadIdx.x; i < (H >> 3); i += 256) reinterpret_cast<v4u*>(xs)[i] = src[i];
    if (threadIdx.x < G) Xs[threadIdx.x] = Xg[threadIdx.x];
  }
  __syncthreads();
  if (cid >= n_cand) return;
  const int row = cand_idx[cid];
  if (row < 0) { if (lane == 0) cand_z8[cid] = -1e30f; return; }
  const uint8_t* rp = q4_lo + (size_t)row * row_bytes;
  const __half* sp = scale + (size_t)row * G;
  const float sc_l = __half2float(sp[lane]);
  s_sc[wave][lane] = sc_l;
  const h2 c1024 = (h2){(_Float16)1024.0f, (_Float16)1024.0f};
  float part = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int byte_off = (c * 32 + lane) * 16;
    const int g = (c * 8) + (lane >> 2);
    const float s = s_sc[wave][g];
    const v4u qv = *reinterpret_cast<const v4u*>(rp + byte_off);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    const v4u* xq = reinterpret_cast<const v4u*>(xs + byte_off);
    const v4u x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
    const uint32_t xv[16] = {
        x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
        x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w = qw[k];
      const uint32_t lo_b = (w & 0x0F0F0F0Fu);
      const uint32_t hi_b = (w >> 4) & 0x0F0F0F0Fu;
      const uint32_t p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
      const uint32_t p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
      acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04010400u)) - c1024,
                                   as_h2(xv[4 * k + 0]), acc, false);
      acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p0, 0x04030402u)) - c1024,
                                   as_h2(xv[4 * k + 1]), acc, false);
      acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04010400u)) - c1024,
                                   as_h2(xv[4 * k + 2]), acc, false);
      acc = __builtin_amdgcn_fdot2(as_h2(__builtin_amdgcn_perm(0x64646464u, p1, 0x04030402u)) - c1024,
                                   as_h2(xv[4 * k + 3]), acc, false);
    }
    part = fmaf(s, acc, part);
  }
  part = fmaf(-7.5f * sc_l, Xs[lane], part);
  part = wsum(part);
  if (lane == 0) cand_z8[cid] = cand_z4[cid] + part;
}

// Single-block argmax over 512 candidates + optional embed lookup + pos increment // 512개 후보에 대한 단일 블록 argmax + 선택적 임베딩 조회 + 위치 증가
__global__ __launch_bounds__(256) void m1_lm_argmax_k(
    const int* __restrict__ cand_idx, const float* __restrict__ cand_z8,
    int* __restrict__ out_tok, int n_cand) {
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  float bv = -1e30f;
  int bi = 0;
  for (int i = t; i < n_cand; i += 256) {
    float v = cand_z8[i];
    if (v > bv) { bv = v; bi = cand_idx[i]; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor(bv, off);
    int oi = __shfl_xor(bi, off);
    if (ov > bv) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) { sv[wv] = bv; si[wv] = bi; }
  __syncthreads();
  if (t == 0) {
    float fv = sv[0]; int fi = si[0];
    for (int i = 1; i < 8; ++i) if (sv[i] > fv) { fv = sv[i]; fi = si[i]; }
    out_tok[0] = fi;
  }
}

// Tiny embed gather on GPU (when embed_tokens is on GPU) + pos increment // GPU 상의 소형 임베딩 gather (embed_tokens가 GPU에 있을 때) + 위치 증가
__global__ __launch_bounds__(256) void m1_embed_k(
    const __half* __restrict__ emb_w, const int* __restrict__ tok_id,
    __half* __restrict__ x_out, int H) {
  const int id = tok_id[0];
  const v4u* src = reinterpret_cast<const v4u*>(emb_w + (size_t)id * H);
  v4u* dst = reinterpret_cast<v4u*>(x_out);
  for (int i = threadIdx.x; i < (H >> 3); i += 256) dst[i] = src[i];
}

// C API // C API 진입점
extern "C" {

int m1_norm_prep(const void* x, const void* b, void* hout, const void* w, float eps,
                 const void* perm, void* xp, void* X, void* zero_f32, int n_zero, int n, void* st) {
  hipLaunchKernelGGL(m1_norm_prep_k, dim3(n / 128), dim3(128), 0, (hipStream_t)st,
                     (const __half*)x, (const __half*)b, (__half*)hout, (const __half*)w, eps,
                     (const int64_t*)perm, (__half*)xp, (float*)X, (float*)zero_f32, n_zero, n);
  return (int)hipGetLastError();
}

int m1_prep16(const void* x, const void* perm, void* xp, void* X, int n, void* st) {
  hipLaunchKernelGGL(m1_prep16_k, dim3(n / 128), dim3(128), 0, (hipStream_t)st,
                     (const __half*)x, (const int64_t*)perm, (__half*)xp, (float*)X);
  return (int)hipGetLastError();
}

int m1_qkv_gemv(int mode_qkv, int nb, const uint64_t* p, const void* xp, const void* X,
                const void* norm_w, float eps, const void* perm,
                const void* d_lmode, int in, void* st) {
  QKVSet qs{};
  for (int m = 0; m < 3; ++m) {
    qs.f0[m] = (const uint8_t*)p[m * 7 + 0];
    qs.f1[m] = (const uint8_t*)p[m * 7 + 1];
    qs.f2[m] = (const uint8_t*)p[m * 7 + 2];
    qs.f3[m] = (const uint8_t*)p[m * 7 + 3];
    qs.scale[m] = (const __half*)p[m * 7 + 4];
    qs.zero[m] = (const __half*)p[m * 7 + 5];
    qs.y[m] = (__half*)p[m * 7 + 6];
  }
  qs.end[0] = (int)p[21];
  qs.end[1] = qs.end[0] + (int)p[22];
  qs.end[2] = qs.end[1] + (int)p[23];
  const size_t lds = (size_t)in * 2 + (size_t)(in >> 7) * 4;
  const bool g32 = ((in >> 7) == 32);
  hipStream_t s = (hipStream_t)st;
  if (mode_qkv == 0) {
    if (g32) hipLaunchKernelGGL((m1_qkv_gemv_k<0, true>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
    else     hipLaunchKernelGGL((m1_qkv_gemv_k<0, false>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
  } else if (mode_qkv == 1) {
    if (g32) hipLaunchKernelGGL((m1_qkv_gemv_k<1, true>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
    else     hipLaunchKernelGGL((m1_qkv_gemv_k<1, false>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
  } else {
    if (g32) hipLaunchKernelGGL((m1_qkv_gemv_k<2, true>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
    else     hipLaunchKernelGGL((m1_qkv_gemv_k<2, false>), dim3(nb), dim3(256), lds, s, qs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (const uint8_t*)d_lmode, in);
  }
  return (int)hipGetLastError();
}

int m1_gemv1(int bits, int nb, const void* f0, const void* f1, const void* f2, const void* f3,
             const void* sc, const void* zr, const void* xp, const void* X, const void* perm,
             void* y, const void* res, const void* d_lmode, int out, int in, void* st) {
  const size_t lds = (size_t)in * 2 + (size_t)(in >> 7) * 4;
  const bool g32 = ((in >> 7) == 32);
  hipStream_t s = (hipStream_t)st;
  if (bits == 4) {
    if (g32)
      hipLaunchKernelGGL((m1_gemv1_k<4, true>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
    else
      hipLaunchKernelGGL((m1_gemv1_k<4, false>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
  } else if (bits == 6) {
    if (g32)
      hipLaunchKernelGGL((m1_gemv1_k<6, true>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
    else
      hipLaunchKernelGGL((m1_gemv1_k<6, false>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
  } else {
    if (g32)
      hipLaunchKernelGGL((m1_gemv1_k<8, true>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
    else
      hipLaunchKernelGGL((m1_gemv1_k<8, false>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)f0, (const uint8_t*)f1, (const uint8_t*)f2, (const uint8_t*)f3,
                         (const __half*)sc, (const __half*)zr, (const __half*)xp, (const float*)X,
                         (const int64_t*)perm, (__half*)y, (const __half*)res, (const uint8_t*)d_lmode, out, in);
  }
  return (int)hipGetLastError();
}

int m1_qk_norm_rope_kvwrite(const void* q, const void* k, const void* v_in,
                            const void* wq, const void* wk, const void* cos_tbl, const void* sin_tbl,
                            const void* d_pos, int pos_off, float eps, void* qo, void* K_cache, void* V_cache,
                            long sKt, long sKh, long sVt, long sVh, int nq, int nkv, void* st) {
  hipLaunchKernelGGL(m1_qk_norm_rope_kvwrite_k, dim3(nq + nkv), dim3(128), 0, (hipStream_t)st,
                     (const __half*)q, (const __half*)k, (const __half*)v_in,
                     (const __half*)wq, (const __half*)wk, (const __half*)cos_tbl, (const __half*)sin_tbl,
                     (const int*)d_pos, pos_off, eps, (__half*)qo, (__half*)K_cache, (__half*)V_cache,
                     sKt, sKh, sVt, sVh, nq);
  return (int)hipGetLastError();
}

int m1_qkv_q4hi(int mode_qkv, int nb, const uint64_t* p, const void* x_in,
                const void* norm_w_perm, float eps, const void* perm16,
                const void* d_lmode, int in, void* st) {
  QKVQ4Set qs{};
  for (int m = 0; m < 3; ++m) {
    qs.q4[m]    = (const uint8_t*)p[m * 5 + 0];
    qs.f3[m]    = (const uint8_t*)p[m * 5 + 1];
    qs.scale[m] = (const __half*)p[m * 5 + 2];
    qs.zero[m]  = (const __half*)p[m * 5 + 3];
    qs.y[m]     = (__half*)p[m * 5 + 4];
  }
  qs.end[0] = (int)p[15];
  qs.end[1] = qs.end[0] + (int)p[16];
  qs.end[2] = qs.end[1] + (int)p[17];
  // LDS: xs (in*2) + Xs (G*4) + xraw (in*2) = 16.125 KiB for H=4096
  const size_t lds = (size_t)in * 4 + (size_t)(in >> 7) * 4;
  hipStream_t s = (hipStream_t)st;
  if (mode_qkv == 0)
    hipLaunchKernelGGL((m1_qkv_q4hi_k<0>), dim3(nb), dim3(256), lds, s, qs, (const __half*)x_in,
                       (const __half*)norm_w_perm, eps, (const uint16_t*)perm16, (const uint8_t*)d_lmode, in);
  else if (mode_qkv == 1)
    hipLaunchKernelGGL((m1_qkv_q4hi_k<1>), dim3(nb), dim3(256), lds, s, qs, (const __half*)x_in,
                       (const __half*)norm_w_perm, eps, (const uint16_t*)perm16, (const uint8_t*)d_lmode, in);
  else
    hipLaunchKernelGGL((m1_qkv_q4hi_k<2>), dim3(nb), dim3(256), lds, s, qs, (const __half*)x_in,
                       (const __half*)norm_w_perm, eps, (const uint16_t*)perm16, (const uint8_t*)d_lmode, in);
  return (int)hipGetLastError();
}

int m1_gemv1_q4hi(int bits, int nb, const void* q4_hi, const void* f3,
                  const void* sc, const void* zr, const void* xp, const void* X,
                  void* y, const void* res, const void* d_lmode, int out, int in, void* st) {
  const size_t lds = (size_t)in * 2 + (size_t)(in >> 7) * 4;
  const int nblk32 = (in >> 7) / 32;  // 1 for H=4096, 3 for I=12288
  hipStream_t s = (hipStream_t)st;
  if (bits == 4) {
    if (nblk32 == 1)
      hipLaunchKernelGGL((m1_gemv1_q4hi_k<4, 1>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)q4_hi, (const uint8_t*)f3, (const __half*)sc, (const __half*)zr,
                         (const __half*)xp, (const float*)X, (__half*)y, (const __half*)res,
                         (const uint8_t*)d_lmode, out, in);
    else if (nblk32 == 3)
      hipLaunchKernelGGL((m1_gemv1_q4hi_k<4, 3>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)q4_hi, (const uint8_t*)f3, (const __half*)sc, (const __half*)zr,
                         (const __half*)xp, (const float*)X, (__half*)y, (const __half*)res,
                         (const uint8_t*)d_lmode, out, in);
    else return -1;
  } else if (bits == 6) {
    if (nblk32 == 1)
      hipLaunchKernelGGL((m1_gemv1_q4hi_k<6, 1>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)q4_hi, (const uint8_t*)f3, (const __half*)sc, (const __half*)zr,
                         (const __half*)xp, (const float*)X, (__half*)y, (const __half*)res,
                         (const uint8_t*)d_lmode, out, in);
    else return -1;
  } else {
    if (nblk32 == 1)
      hipLaunchKernelGGL((m1_gemv1_q4hi_k<8, 1>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)q4_hi, (const uint8_t*)f3, (const __half*)sc, (const __half*)zr,
                         (const __half*)xp, (const float*)X, (__half*)y, (const __half*)res,
                         (const uint8_t*)d_lmode, out, in);
    else if (nblk32 == 3)
      hipLaunchKernelGGL((m1_gemv1_q4hi_k<8, 3>), dim3(nb), dim3(256), lds, s,
                         (const uint8_t*)q4_hi, (const uint8_t*)f3, (const __half*)sc, (const __half*)zr,
                         (const __half*)xp, (const float*)X, (__half*)y, (const __half*)res,
                         (const uint8_t*)d_lmode, out, in);
    else return -1;
  }
  return (int)hipGetLastError();
}

int m1_gu_q4hi(int bits, int nb, const uint64_t* p, const void* x_in,
               const void* norm_w_perm, float eps, const void* perm16,
               void* xp_out, void* X_out, int in, void* st) {
  GUQ4Set gs{};
  for (int m = 0; m < 2; ++m) {
    gs.q4[m]    = (const uint8_t*)p[m * 5 + 0];
    gs.f3[m]    = (const uint8_t*)p[m * 5 + 1];
    gs.scale[m] = (const __half*)p[m * 5 + 2];
    gs.zero[m]  = (const __half*)p[m * 5 + 3];
    gs.y[m]     = (__half*)p[m * 5 + 4];
  }
  gs.out = (int)p[10];
  const size_t lds = (size_t)in * 4 + (size_t)(in >> 7) * 4;
  hipStream_t s = (hipStream_t)st;
  if (bits == 4)
    hipLaunchKernelGGL((m1_gu_q4hi_k<4>), dim3(nb), dim3(256), lds, s, gs, (const __half*)x_in,
                       (const __half*)norm_w_perm, eps, (const uint16_t*)perm16,
                       (__half*)xp_out, (float*)X_out, in);
  else
    hipLaunchKernelGGL((m1_gu_q4hi_k<8>), dim3(nb), dim3(256), lds, s, gs, (const __half*)x_in,
                       (const __half*)norm_w_perm, eps, (const uint16_t*)perm16,
                       (__half*)xp_out, (float*)X_out, in);
  return (int)hipGetLastError();
}

int m1_dattn(int gq, int nsplit, const void* q, const void* K, const void* V,
             long sKt, long sKh, long sVt, long sVh, const void* d_pos, int nkv, float qscale,
             void* Op, void* Mp, void* Lp, const void* o_inv, void* out, void* st) {
  if (gq != 4) return -1;
  hipStream_t s = (hipStream_t)st;
  if (nsplit == 32) {
    hipLaunchKernelGGL((m1_dattn_split_k<4, 32>), dim3(32), dim3(32 * nkv), 0, s,
                       (const __half*)q, (const __half*)K, (const __half*)V, sKt, sKh, sVt, sVh,
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);
    hipLaunchKernelGGL((m1_dattn_reduce_k<32>), dim3(2 * nkv * gq), dim3(256), 0, s,
                       (const float*)Op, (const float*)Mp, (const float*)Lp, (const int*)d_pos,
                       nkv * gq, (const uint16_t*)o_inv, (__half*)out);
  } else {
    hipLaunchKernelGGL((m1_dattn_split_k<4, 64>), dim3(64), dim3(32 * nkv), 0, s,
                       (const __half*)q, (const __half*)K, (const __half*)V, sKt, sKh, sVt, sVh,
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);
    hipLaunchKernelGGL((m1_dattn_reduce_k<64>), dim3(2 * nkv * gq), dim3(256), 0, s,
                       (const float*)Op, (const float*)Mp, (const float*)Lp, (const int*)d_pos,
                       nkv * gq, (const uint16_t*)o_inv, (__half*)out);
  }
  return (int)hipGetLastError();
}

int m1_dattn_kv4(int gq, int nsplit, const void* q, const uint64_t* p,
                 const void* cos_tbl, const void* sin_tbl, const void* d_pos,
                 int nkv, float qscale, void* Op, void* Mp, void* Lp, const void* o_inv, void* out, void* st) {
  KV4Layer kv{};
  kv.k0        = (const __half*)p[0];
  kv.v0        = (const __half*)p[1];
  kv.kc        = (const uint8_t*)p[2];
  kv.vc        = (const uint8_t*)p[3];
  kv.vmm       = (const __half*)p[4];
  kv.vsv       = (const __half*)p[5];
  kv.vsp       = (const int16_t*)p[6];
  kv.khead_cnt = (const uint8_t*)p[7];
  kv.krow_off  = (const int32_t*)p[8];
  kv.kval      = (const float*)p[9];
  kv.kcol      = (const int16_t*)p[10];
  kv.k_c       = (const float*)p[11];
  kv.k_s       = (const float*)p[12];
  kv.lvk       = (const float*)p[13];
  kv.lvv       = (const float*)p[14];
  kv.ok        = (const __half*)p[15];
  kv.ov        = (const __half*)p[16];
  kv.sOt       = (long)p[17];
  kv.sOh       = (long)p[18];
  kv.n_prompt  = (int)p[19];
  kv.S_vout    = (int)p[20];
  kv.flags     = (int)p[21];
  if (gq != 4) return -1;
  const bool hk = (kv.khead_cnt != nullptr);
  const int vm = (kv.S_vout <= 0) ? 0 : ((kv.S_vout <= 16) ? 1 : 2);
  const bool fp = (kv.flags == 3) || (!hk && (kv.flags & 1));
  hipStream_t s = (hipStream_t)st;

#define KV4_DISPATCH(NS, FP)                                                                         \
  if (hk && vm == 1)                                                                                 \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, true, 1, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,   \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);               \
  else if (!hk && vm == 0)                                                                           \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, false, 0, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,  \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);               \
  else if (hk && vm == 0)                                                                            \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, true, 0, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,   \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);               \
  else if (!hk && vm == 1)                                                                           \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, false, 1, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,  \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);               \
  else if (hk)                                                                                       \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, true, 2, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,   \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);               \
  else                                                                                               \
    hipLaunchKernelGGL((m1_dattn_kv4_split_k<4, false, 2, NS, FP>), dim3(NS), dim3(32 * nkv), 0, s,  \
                       (const __half*)q, kv, (const __half*)cos_tbl, (const __half*)sin_tbl,         \
                       (const int*)d_pos, qscale, (float*)Op, (float*)Mp, (float*)Lp);

  if (nsplit == 64) {
    if (fp) { KV4_DISPATCH(64, true); }
    else    { KV4_DISPATCH(64, false); }
    hipLaunchKernelGGL((m1_dattn_reduce_k<64>), dim3(2 * nkv * gq), dim3(256), 0, s,
                       (const float*)Op, (const float*)Mp, (const float*)Lp, (const int*)d_pos,
                       nkv * gq, (const uint16_t*)o_inv, (__half*)out);
  } else if (nsplit == 256) {
    if (fp) { KV4_DISPATCH(256, true); }
    else    { KV4_DISPATCH(256, false); }
    hipLaunchKernelGGL((m1_dattn_reduce_k<256>), dim3(2 * nkv * gq), dim3(256), 0, s,
                       (const float*)Op, (const float*)Mp, (const float*)Lp, (const int*)d_pos,
                       nkv * gq, (const uint16_t*)o_inv, (__half*)out);
  } else {
    if (fp) { KV4_DISPATCH(128, true); }
    else    { KV4_DISPATCH(128, false); }
    hipLaunchKernelGGL((m1_dattn_reduce_k<128>), dim3(2 * nkv * gq), dim3(256), 0, s,
                       (const float*)Op, (const float*)Mp, (const float*)Lp, (const int*)d_pos,
                       nkv * gq, (const uint16_t*)o_inv, (__half*)out);
  }
#undef KV4_DISPATCH
  return (int)hipGetLastError();
}

int m1_gu_gemv(int bits, int nb, const uint64_t* p, const void* xp, const void* X,
               const void* norm_w, float eps, const void* perm, void* xp_out, void* X_out, int in, void* st) {
  GUSet gs{};
  for (int m = 0; m < 2; ++m) {
    gs.f0[m] = (const uint8_t*)p[m * 7 + 0];
    gs.f1[m] = (const uint8_t*)p[m * 7 + 1];
    gs.f2[m] = (const uint8_t*)p[m * 7 + 2];
    gs.f3[m] = (const uint8_t*)p[m * 7 + 3];
    gs.scale[m] = (const __half*)p[m * 7 + 4];
    gs.zero[m] = (const __half*)p[m * 7 + 5];
    gs.y[m] = (__half*)p[m * 7 + 6];
  }
  gs.out = (int)p[14];
  const size_t lds = (size_t)in * 2 + (size_t)(in >> 7) * 4;
  const bool g32 = ((in >> 7) == 32);
  hipStream_t s = (hipStream_t)st;
  if (bits == 4) {
    if (g32) hipLaunchKernelGGL((m1_gu_gemv_k<4, true>), dim3(nb), dim3(256), lds, s, gs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (__half*)xp_out, (float*)X_out, in);
    else     hipLaunchKernelGGL((m1_gu_gemv_k<4, false>), dim3(nb), dim3(256), lds, s, gs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (__half*)xp_out, (float*)X_out, in);
  } else {
    if (g32) hipLaunchKernelGGL((m1_gu_gemv_k<8, true>), dim3(nb), dim3(256), lds, s, gs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (__half*)xp_out, (float*)X_out, in);
    else     hipLaunchKernelGGL((m1_gu_gemv_k<8, false>), dim3(nb), dim3(256), lds, s, gs, (const __half*)xp, (const float*)X, (const __half*)norm_w, eps, (const int64_t*)perm, (__half*)xp_out, (float*)X_out, in);
  }
  return (int)hipGetLastError();
}

int m1_gu_gate_and_refine(int nb,
                          const void* f3_g, const void* sc_g, void* yg,
                          const void* f3_u, const void* sc_u, void* yu,
                          const void* cnorm, float alpha_g, float alpha_u,
                          void* sg_buf, void* su_buf, void* bsum,
                          void* d_cnt, void* idx_g, void* idx_u,
                          const void* d_lmode,
                          const void* xp, const void* X, int n_int, int in, void* st) {
  hipStream_t s = (hipStream_t)st;
  hipLaunchKernelGGL(m1_gu_score_p1_k, dim3(GU_SCORE_BLOCKS), dim3(256), 0, s,
                     (const __half*)yg, (const __half*)yu, (const float*)cnorm,
                     (float*)sg_buf, (float*)su_buf, (float*)bsum, (int*)d_cnt,
                     (const uint8_t*)d_lmode, n_int);
  hipLaunchKernelGGL(m1_gu_compact_p2_k, dim3(GU_SCORE_BLOCKS), dim3(256), 0, s,
                     (const float*)sg_buf, (const float*)su_buf, (const float*)bsum,
                     alpha_g, alpha_u, (int*)idx_g, (int*)idx_u, (int*)d_cnt,
                     (const uint8_t*)d_lmode, n_int);
  const size_t lds = (size_t)in * 2 + (size_t)(in >> 7) * 4;
  hipLaunchKernelGGL(m1_gu_refine_k, dim3(nb), dim3(256), lds, s,
                     (const uint8_t*)f3_g, (const __half*)sc_g, (__half*)yg,
                     (const uint8_t*)f3_u, (const __half*)sc_u, (__half*)yu,
                     (const int*)idx_g, (const int*)idx_u, (const int*)d_cnt,
                     (const __half*)xp, (const float*)X, in);
  return (int)hipGetLastError();
}

int m1_silu_down_prep(const void* gt, const void* up, const void* perm16, const void* cnorm_perm,
                      void* xp, void* X, void* grp_sd_sum,
                      float alpha_d, void* grp_offs, void* grp_cnt,
                      const void* d_lmode, int n_int, void* st) {
  hipStream_t s = (hipStream_t)st;
  const int G = n_int / 128;
  hipLaunchKernelGGL(m1_silu_down_score_k, dim3(G), dim3(128), 0, s,
                     (const __half*)gt, (const __half*)up, (const uint16_t*)perm16, (const float*)cnorm_perm,
                     (__half*)xp, (float*)X, (float*)grp_sd_sum,
                     (const uint8_t*)d_lmode);
  hipLaunchKernelGGL(m1_down_group_count_k, dim3(G), dim3(128), 0, s,
                     (const __half*)xp, (const float*)cnorm_perm, (const float*)grp_sd_sum,
                     alpha_d, (uint8_t*)grp_offs, (uint8_t*)grp_cnt,
                     (const uint8_t*)d_lmode, n_int, G);
  return (int)hipGetLastError();
}

int m1_silu_prep_u16(const void* gt, const void* up, const void* perm16,
                     void* xp, void* X, int n_int, void* st) {
  hipStream_t s = (hipStream_t)st;
  hipLaunchKernelGGL(m1_silu_prep_u16_k, dim3(n_int / 128), dim3(128), 0, s,
                     (const __half*)gt, (const __half*)up, (const uint16_t*)perm16,
                     (__half*)xp, (float*)X);
  return (int)hipGetLastError();
}

int m1_down_col_refine_only(const void* f3_col, const void* scale_T, const void* xp_down,
                            const void* grp_offs, const void* grp_cnt, void* partial, void* d_n_act,
                            int out, int n_int, void* st) {
  hipStream_t s = (hipStream_t)st;
  hipLaunchKernelGGL(m1_down_col_refine_k, dim3(out / 2048, DOWN_SPLITK), dim3(256), 0, s,
                     (const uint8_t*)f3_col, (const __half*)scale_T, (const __half*)xp_down,
                     (const uint8_t*)grp_offs, (const uint8_t*)grp_cnt, (float*)partial,
                     (int*)d_n_act, out, n_int / 128);
  return (int)hipGetLastError();
}

int m1_down_epilogue_only(const void* partial, const void* d_n_act,
                          const void* y4, const void* h1, void* x_out, int out, void* st) {
  hipStream_t s = (hipStream_t)st;
  hipLaunchKernelGGL(m1_down_epilogue_k, dim3(out / 64), dim3(64), 0, s,
                     (const float*)partial, (const int*)d_n_act,
                     (const __half*)y4, (const __half*)h1, (__half*)x_out, out);
  return (int)hipGetLastError();
}

int m1_down_col_refine(const void* f3_col, const void* scale_T, const void* xp_down,
                       const void* grp_offs, const void* grp_cnt, void* partial, void* d_n_act,
                       const void* y4, const void* h1, void* x_out, int out, int n_int, void* st) {
  int rc = m1_down_col_refine_only(f3_col, scale_T, xp_down, grp_offs, grp_cnt, partial, d_n_act, out, n_int, st);
  if (rc) return rc;
  return m1_down_epilogue_only(partial, d_n_act, y4, h1, x_out, out, st);
}

int m1_final_norm(const void* x, const void* w, float eps, void* xo, void* X, int n, void* st) {
  hipLaunchKernelGGL(m1_final_norm_k, dim3(n / 128), dim3(128), 0, (hipStream_t)st,
                     (const __half*)x, (const __half*)w, eps, (__half*)xo, (float*)X, n);
  return (int)hipGetLastError();
}

int m1_lm_two_stage(const void* q4_hi, const void* q4_lo, const void* sc, const void* zr,
                    const void* x, const void* Xg,
                    void* cand_idx, void* cand_z4, void* cand_z8, void* out_tok,
                    int V, int H, void* st) {
  hipStream_t s = (hipStream_t)st;
  const size_t lds = (size_t)H * 2 + (size_t)(H >> 7) * 4;
  const int n_cand = LM_STAGE1_BLOCKS * LM_TOPK_PER_BLK;  // 512 // 후보 수 = 512
  hipLaunchKernelGGL(m1_lm_stage1_4b_k, dim3(LM_STAGE1_BLOCKS), dim3(256), lds, s,
                     (const uint8_t*)q4_hi, (const __half*)sc, (const __half*)zr,
                     (const __half*)x, (const float*)Xg, (int*)cand_idx, (float*)cand_z4, V, H);
  hipLaunchKernelGGL(m1_lm_stage2_refine_k, dim3((n_cand + 7) / 8), dim3(256), lds, s,
                     (const uint8_t*)q4_lo, (const __half*)sc, (const __half*)x, (const float*)Xg,
                     (const int*)cand_idx, (const float*)cand_z4, (float*)cand_z8, n_cand, H);
  hipLaunchKernelGGL(m1_lm_argmax_k, dim3(1), dim3(256), 0, s,
                     (const int*)cand_idx, (const float*)cand_z8, (int*)out_tok, n_cand);
  return (int)hipGetLastError();
}

int m1_embed(const void* emb_w, const void* tok_id, void* x_out, int H, void* st) {
  hipLaunchKernelGGL(m1_embed_k, dim3(1), dim3(256), 0, (hipStream_t)st,
                     (const __half*)emb_w, (const int*)tok_id, (__half*)x_out, H);
  return (int)hipGetLastError();
}

}  // extern "C" // extern "C" 블록 끝
"""

_lock = threading.Lock()
_lib = None


def Lib():
    global _lib
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is not None:
            return _lib
        archs = nk.Archs() if torch.cuda.is_available() else ["gfx1201"]
        flags = ["-O3", "-ffp-contract=off", "-fPIC", "-shared", "-std=c++17"] + [
            f"--offload-arch={a}" for a in archs
        ]
        key = hashlib.sha256((_HIP_SRC + "\0" + nk.HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
        d = nk.CACHE / ("m1hip_" + key)
        so = d / "libm1_hip.so"
        if not so.exists():
            d.mkdir(parents=True, exist_ok=True)
            hip_path = d / "m1_hip.hip"
            hip_path.write_text(_HIP_SRC)
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
            os.close(fd)
            cmd = [nk.HIPCC, *flags, str(hip_path), "-o", tmp]
            cp = subprocess.run(cmd, capture_output=True, text=True)
            if cp.returncode:
                Path(tmp).unlink(missing_ok=True)
                raise RuntimeError(f"hipcc failed ({cp.returncode}): {' '.join(cmd)}\n{cp.stderr[-4000:]}")
            os.replace(tmp, so)
        lb = ctypes.CDLL(str(so))
        vp, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
        lb.m1_norm_prep.restype = i32
        lb.m1_norm_prep.argtypes = [vp, vp, vp, vp, f32, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_prep16.restype = i32
        lb.m1_prep16.argtypes = [vp, vp, vp, vp, i32, vp]
        lb.m1_qkv_gemv.restype = i32
        lb.m1_qkv_gemv.argtypes = [i32, i32, vp, vp, vp, vp, f32, vp, vp, i32, vp]
        lb.m1_qkv_q4hi.restype = i32
        lb.m1_qkv_q4hi.argtypes = [i32, i32, vp, vp, vp, f32, vp, vp, i32, vp]
        lb.m1_gemv1.restype = i32
        lb.m1_gemv1.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_gemv1_q4hi.restype = i32
        lb.m1_gemv1_q4hi.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_gu_q4hi.restype = i32
        lb.m1_gu_q4hi.argtypes = [i32, i32, vp, vp, vp, f32, vp, vp, vp, i32, vp]
        lb.m1_qk_norm_rope_kvwrite.restype = i32
        lb.m1_qk_norm_rope_kvwrite.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, i32, f32, vp, vp, vp, i64, i64, i64, i64, i32, i32, vp
        ]
        lb.m1_dattn.restype = i32
        lb.m1_dattn.argtypes = [i32, i32, vp, vp, vp, i64, i64, i64, i64, vp, i32, f32, vp, vp, vp, vp, vp, vp]
        lb.m1_dattn_kv4.restype = i32
        lb.m1_dattn_kv4.argtypes = [i32, i32, vp, vp, vp, vp, vp, i32, f32, vp, vp, vp, vp, vp, vp]
        lb.m1_gu_gemv.restype = i32
        lb.m1_gu_gemv.argtypes = [i32, i32, vp, vp, vp, vp, f32, vp, vp, vp, i32, vp]
        lb.m1_gu_gate_and_refine.restype = i32
        lb.m1_gu_gate_and_refine.argtypes = [
            i32, vp, vp, vp, vp, vp, vp, vp, f32, f32, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, vp
        ]
        lb.m1_silu_down_prep.restype = i32
        lb.m1_silu_down_prep.argtypes = [vp, vp, vp, vp, vp, vp, vp, f32, vp, vp, vp, i32, vp]
        lb.m1_silu_prep_u16.restype = i32
        lb.m1_silu_prep_u16.argtypes = [vp, vp, vp, vp, vp, i32, vp]
        lb.m1_down_col_refine_only.restype = i32
        lb.m1_down_col_refine_only.argtypes = [vp, vp, vp, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_down_epilogue_only.restype = i32
        lb.m1_down_epilogue_only.argtypes = [vp, vp, vp, vp, vp, i32, vp]
        lb.m1_down_col_refine.restype = i32
        lb.m1_down_col_refine.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_final_norm.restype = i32
        lb.m1_final_norm.argtypes = [vp, vp, f32, vp, vp, i32, vp]
        lb.m1_lm_two_stage.restype = i32
        lb.m1_lm_two_stage.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, vp]
        lb.m1_embed.restype = i32
        lb.m1_embed.argtypes = [vp, vp, vp, i32, vp]
        _lib = lb
        return _lib


def Check(rc: int, name: str) -> None:
    if rc:
        raise RuntimeError(f"{name} failed rc={rc}")


def PackTwoStageLmHead(w_fp16: torch.Tensor, gsize: int = 128) -> dict[str, torch.Tensor]:
    """Pack FP16 lm_head [V, H] into Two-Stage Nested RTN W8 (q4_hi + q4_lo, 0.598 GiB)."""
    v, h = w_fp16.shape
    g = h // gsize
    wg = w_fp16.float().view(v, g, gsize)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    sc = ((wmax - wmin) / 255.0).clamp(min=1e-8)
    zr = (-wmin / sc).round().clamp(0.0, 255.0)
    q8 = (wg / sc + zr).round().clamp(0.0, 255.0).to(torch.uint8).view(v, h)
    q_hi = (q8 >> 4) & 0x0F
    q_lo = q8 & 0x0F
    # Adjacent nibble packing: byte c holds (col 2c in low nibble, col 2c+1 in high nibble) // 인접 니블 패킹: 바이트 c는 (하위 니블 열 2c, 상위 니블 열 2c+1) 저장
    q4_hi = (q_hi[:, 0::2] | (q_hi[:, 1::2] << 4)).contiguous()
    q4_lo = (q_lo[:, 0::2] | (q_lo[:, 1::2] << 4)).contiguous()
    return {
        "q4_hi": q4_hi,
        "q4_lo": q4_lo,
        "scale": sc.squeeze(-1).to(torch.float16).contiguous(),
        "zero": zr.squeeze(-1).to(torch.float16).contiguous(),
    }


def RepackSeg2To22(f3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack raw 4-bit seg2_0 [out, in/2] uint8 into (f3_hi, f3_lo) 2-bit fields in NestedLinear layout."""
    q_lo4 = UnpackField(f3, 4)  # [out, in] uint8 in 0..15 // [out, in] 0..15 범위 uint8
    f3_hi = PackField((q_lo4 >> 2) & 0x3, 2)  # [out, in/4] // [out, in/4] 상위 2bit
    f3_lo = PackField(q_lo4 & 0x3, 2)         # [out, in/4] // [out, in/4] 하위 2bit
    return f3_hi, f3_lo


def RepackF3To22(nl) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack 843 NestedLinear's f3 (4-bit field) into (f3_hi, f3_lo) 2-bit fields in exact NestedLinear layout."""
    return RepackSeg2To22(nl._buffers[nl._seg_fields[2][0][0]])


def RepackSeg2ToNib(f3: torch.Tensor) -> torch.Tensor:
    """Repack raw 4-bit seg2_0 [out, in/2] into contiguous adjacent-nibble [out, in/2] uint8."""
    q_lo4 = UnpackField(f3, 4)
    return (q_lo4[:, 0::2] | (q_lo4[:, 1::2] << 4)).contiguous()


def RepackF3ToNib(nl) -> torch.Tensor:
    """Repack 843 NestedLinear's f3 into contiguous adjacent-nibble [out, in/2] uint8 (0 extra VRAM)."""
    return RepackSeg2ToNib(nl._buffers[nl._seg_fields[2][0][0]])


def RepackSeg2ToDownCol(f3: torch.Tensor) -> torch.Tensor:
    """Repack raw down_proj seg2_0 [H, I/2] into col-major contiguous nibble [I, H/2] uint8."""
    q_lo4 = UnpackField(f3, 4)  # [4096, 12288] uint8 (permuted col order) // [4096, 12288] uint8 (치환된 열 순서)
    q_t = q_lo4.transpose(0, 1).contiguous()  # [12288, 4096] // [12288, 4096] 전치
    return (q_t[:, 0::2] | (q_t[:, 1::2] << 4)).contiguous()  # [12288, 2048] uint8 // [12288, 2048] uint8 니블 패킹


def BuildDownMeta4bit(nl) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute decode metadata (scale_T, cnorm_orig, cnorm_perm) using only 4-bit top segments."""
    scale_t = nl.scale.transpose(0, 1).to(torch.float16).contiguous()  # [96, 4096] // [96, 4096] 전치 스케일
    f0 = UnpackField(nl._buffers[nl._seg_fields[0][0][0]], 2)
    f1 = UnpackField(nl._buffers[nl._seg_fields[0][1][0]], 1)
    f2 = UnpackField(nl._buffers[nl._seg_fields[1][0][0]], 1)
    q4_sh = ((f0 << 6) | (f1 << 5) | (f2 << 4)).to(torch.float32)
    sc = nl.scale.float().unsqueeze(-1)
    zr = nl.zero.float().unsqueeze(-1)
    w4_perm = (sc * (q4_sh.view(nl.out_features, -1, 128) - (zr - 7.5))).view(nl.out_features, nl.in_features)
    cnorm_perm = w4_perm.norm(dim=0).to(torch.float32).contiguous()  # [12288] in permuted order // 치환된 순서의 [12288] 열 노름
    cnorm_orig = cnorm_perm.index_select(0, nl.inv).contiguous()     # [12288] in original neuron order // 원래 뉴런 순서의 [12288] 열 노름
    return scale_t, cnorm_orig, cnorm_perm


def BuildDownColF3(nl) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build col-major f3_col [12288, 2048] (permuted col order, 2 adj outputs/byte),
    scale_T [96, 4096], cnorm_orig [12288], cnorm_perm [12288]."""
    f3_col = RepackSeg2ToDownCol(nl._buffers[nl._seg_fields[2][0][0]])
    scale_t, cnorm_orig, cnorm_perm = BuildDownMeta4bit(nl)
    return f3_col, scale_t, cnorm_orig, cnorm_perm


class M1HipGraphDecoder:
    """HIP-Graph-captured T=1 decoder for Qwen3-8B supporting:
      - mode='option_b' : k,v=8b, q,o=6b, MLP 4->8 mean_thresh + Two-Stage lm_head
      - mode='fixed4'   : all 4-bit body + Two-Stage lm_head (apples-to-apples speed floor)
      - mode='fixed8'   : all 8-bit body + Two-Stage lm_head (apples-to-apples speed ceiling)
    """

    def __init__(
        self,
        model,
        alpha_cfg: dict[str, list[float]] | None = None,
        max_seq: int = 34048,
        DropRedundantF3: bool = False,
        InitLowBits: bool = True,
    ) -> None:
        if alpha_cfg is None:
            alpha_cfg = json.loads(DEFAULT_ALPHA_PATH.read_text())
        self.model = model
        self.dev = next(model.parameters()).device
        self.l = len(model.model.layers)
        self.h = model.config.hidden_size
        self.i = model.config.intermediate_size
        self.nq = model.config.num_attention_heads
        self.nkv = model.config.num_key_value_heads
        self.hd = self.h // self.nq
        self.gq = self.nq // self.nkv
        self.v = model.config.vocab_size
        self.max_seq = max_seq
        self.alpha_g = [float(x) for x in alpha_cfg["alpha_g"]]
        self.alpha_u = [float(x) for x in alpha_cfg["alpha_u"]]
        self.alpha_d = [float(x) for x in alpha_cfg["alpha_d"]]
        self.nb = 4 * torch.cuda.get_device_properties(self.dev).multi_processor_count
        self.lb = Lib()

        # Precompute full RoPE cos/sin table [max_seq, 128] fp16 // 전체 RoPE cos/sin 테이블 [max_seq, 128] fp16 사전 계산
        pos_ids = torch.arange(max_seq, device=self.dev, dtype=torch.long).unsqueeze(0)
        dummy_x = torch.empty((1, max_seq, self.h), dtype=torch.float16, device=self.dev)
        with torch.no_grad():
            cos, sin = model.model.rotary_emb(dummy_x, pos_ids)
        self.cos_tbl = cos[0].to(torch.float16).contiguous()  # [max_seq, 128] // [max_seq, 128] cos 테이블
        self.sin_tbl = sin[0].to(torch.float16).contiguous()
        del dummy_x, pos_ids, cos, sin

        # Pack Two-Stage Nested lm_head (0.598 GiB) // 2단계 중첩 lm_head 패킹 (0.598 GiB)
        self.lm = PackTwoStageLmHead(model.lm_head.weight.data, gsize=128)
        if DropRedundantF3 and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
            # Reclaim FP16 lm_head (~1.159 GiB) when running standalone without FP16 reference // FP16 참조 없이 단독 실행 시 FP16 lm_head (~1.159 GiB) 회수
            model.lm_head.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=torch.float16, device=self.dev), requires_grad=False
            )
        self.emb_w = model.model.embed_tokens.weight.data  # [V, H] fp16 (on GPU or CPU) // [V, H] fp16 임베딩 (GPU 또는 CPU)
        self.emb_on_gpu = self.emb_w.is_cuda
        self._has_full_seg2 = bool(InitLowBits and not DropRedundantF3)
        self.use_q4hi = False

        # Prepare per-layer decode views (supports both 8-bit init and 4-bit cold-start init) // 층별 디코드 뷰 준비 (8bit 초기화 및 4bit 콜드 스타트 초기화 모두 지원)
        self.layer_aux: list[dict[str, Any]] = []
        for idx, layer in enumerate(model.model.layers):
            a, mlp = layer.self_attn, layer.mlp
            ln1, ln2 = layer.input_layernorm, layer.post_attention_layernorm
            if InitLowBits and len(a.q_proj._seg_fields) >= 3:
                q_f3_hi, _ = RepackF3To22(a.q_proj)
                o_f3_hi, _ = RepackF3To22(a.o_proj)
                k_seg2 = a.k_proj._buffers[a.k_proj._seg_fields[2][0][0]]
                v_seg2 = a.v_proj._buffers[a.v_proj._seg_fields[2][0][0]]
                g_f3_nib = RepackF3ToNib(mlp.gate_proj)
                u_f3_nib = RepackF3ToNib(mlp.up_proj)
                f3_col, scale_t, cnorm_orig, cnorm_perm = BuildDownColF3(mlp.down_proj)
                if DropRedundantF3:
                    # Reclaim redundant row-major seg2_0 replaced by decode-native views (k/v refs kept in aux) // 디코드 전용 뷰로 대체된 중복 행 우선 seg2_0 회수 (k/v 참조는 aux에 유지)
                    for mod in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                        if len(mod._seg_fields) >= 3:
                            for fname, _ in mod._seg_fields.pop():
                                mod._buffers.pop(fname, None)
                            mod.n_present = len(mod._seg_fields)
            else:
                q_f3_hi = o_f3_hi = k_seg2 = v_seg2 = None
                g_f3_nib = u_f3_nib = f3_col = None
                scale_t, cnorm_orig, cnorm_perm = BuildDownMeta4bit(mlp.down_proj)
            # Decision K6.1/K6.2: uint16_t perm/inv + pre-permuted RMSNorm weights
            q_perm16 = a.q_proj.perm.to(torch.uint16).contiguous()
            o_inv16 = a.o_proj.inv.to(torch.uint16).contiguous()
            g_perm16 = mlp.gate_proj.perm.to(torch.uint16).contiguous()
            d_perm16 = mlp.down_proj.perm.to(torch.uint16).contiguous()
            ln1_w_perm = ln1.weight.data.index_select(0, a.q_proj.perm.long()).contiguous()
            ln2_w_perm = ln2.weight.data.index_select(0, mlp.gate_proj.perm.long()).contiguous()
            self.layer_aux.append({
                "q_f3_hi": q_f3_hi,
                "o_f3_hi": o_f3_hi,
                "k_seg2": k_seg2,
                "v_seg2": v_seg2,
                "gate_f3_nib": g_f3_nib,
                "up_f3_nib": u_f3_nib,
                "down_f3_col": f3_col,
                "down_scale_T": scale_t,
                "cnorm_orig": cnorm_orig,
                "cnorm_perm": cnorm_perm,
                "q_perm16": q_perm16,
                "o_inv16": o_inv16,
                "g_perm16": g_perm16,
                "d_perm16": d_perm16,
                "ln1_w_perm": ln1_w_perm,
                "ln2_w_perm": ln2_w_perm,
            })
        if DropRedundantF3:
            gc.collect()
            torch.cuda.empty_cache()

        # Allocate ALL persistent static scratch buffers once (zero runtime allocation!) // 모든 영속 정적 스크래치 버퍼를 한 번만 할당 (런타임 할당 없음)
        assert (self.i // 128) <= 128, f"G_down={self.i // 128} > 128 unsupported by 1-pass scan"
        d = self.dev
        self.d_pos = torch.zeros((1,), dtype=torch.int32, device=d)
        self.d_tok_in = torch.zeros((1,), dtype=torch.int32, device=d)
        self.d_tok_out = torch.zeros((1,), dtype=torch.int32, device=d)
        # Per-layer dynamic mode table (0=4b-all, 1=attn68+mlp4, 2=full-3axis). // 층별 동적 모드 테이블 (0=전체 4b, 1=attn68+mlp4, 2=전체 3축)
        # Start at 0 when init_low_bits=False so unpromoted layers can never dereference null aux pointers. // init_low_bits=False일 때 미승격 층이 null aux 포인터를 역참조하지 않도록 0으로 시작
        init_mode = 2 if InitLowBits else 0
        self.d_layer_mode = torch.full((self.l,), init_mode, dtype=torch.uint8, device=d)
        self._layer_modes_host: tuple[int, ...] = tuple([init_mode] * self.l)
        self.buf_x0 = torch.empty((self.h,), dtype=torch.float16, device=d)
        self.buf_x1 = torch.empty((self.h,), dtype=torch.float16, device=d)
        self.buf_h1 = torch.empty((self.h,), dtype=torch.float16, device=d)
        self.buf_xp_h = torch.empty((self.h,), dtype=torch.float16, device=d)
        self.buf_xg_h = torch.empty((self.h // 128,), dtype=torch.float32, device=d)
        self.buf_xp_i = torch.empty((self.i,), dtype=torch.float16, device=d)
        self.buf_xg_i = torch.empty((self.i // 128,), dtype=torch.float32, device=d)
        self.buf_yq = torch.empty((self.nq * self.hd,), dtype=torch.float16, device=d)
        self.buf_yk = torch.empty((self.nkv * self.hd,), dtype=torch.float16, device=d)
        self.buf_yv = torch.empty((self.nkv * self.hd,), dtype=torch.float16, device=d)
        self.buf_qo = torch.empty((self.nq * self.hd,), dtype=torch.float16, device=d)
        # Sized for max(NSPLIT)=256 so slot addresses stay immutable across all length buckets (Decision K1)
        self.buf_attn_ws = torch.empty((256 * self.nq * (self.hd + 2),), dtype=torch.float32, device=d)
        self.buf_attn_o = torch.empty((self.nq * self.hd,), dtype=torch.float16, device=d)
        self.buf_o = torch.empty((self.h,), dtype=torch.float16, device=d)
        self.buf_yg = torch.empty((self.i,), dtype=torch.float16, device=d)
        self.buf_yu = torch.empty((self.i,), dtype=torch.float16, device=d)
        self.buf_sd = torch.empty((self.i,), dtype=torch.float32, device=d)
        self.buf_su = torch.empty((self.i,), dtype=torch.float32, device=d)
        self.buf_gu_bsum = torch.empty((48,), dtype=torch.float32, device=d)
        self.buf_grp_sd_sum = torch.empty((self.i // 128,), dtype=torch.float32, device=d)
        self.buf_cnt = torch.zeros((2,), dtype=torch.int32, device=d)
        self.buf_n_act = torch.zeros((1,), dtype=torch.int32, device=d)
        self.buf_idx_g = torch.empty((self.i,), dtype=torch.int32, device=d)
        self.buf_idx_u = torch.empty((self.i,), dtype=torch.int32, device=d)
        self.buf_grp_offs = torch.empty((self.i,), dtype=torch.uint8, device=d)
        self.buf_grp_cnt = torch.empty((self.i // 128,), dtype=torch.uint8, device=d)
        self.buf_y4 = torch.empty((self.h,), dtype=torch.float16, device=d)
        # Disjoint fixed buffers for down_proj Pass 1 (buf_y4) and Pass 2 (buf_down_part, buf_n_act) (Decision K5.3)
        self.buf_down_part = torch.empty((32, self.h), dtype=torch.float32, device=d)
        # Decision K7: 256 Stage-1 blocks x top-4 = 1024 candidates (strict superset of 512)
        self.buf_cand_idx = torch.empty((1024,), dtype=torch.int32, device=d)
        self.buf_cand_z4 = torch.empty((1024,), dtype=torch.float32, device=d)
        self.buf_cand_z8 = torch.empty((1024,), dtype=torch.float32, device=d)

        # Secondary stream for overlapping down_proj Pass 1 & Pass 2 inside HIP Graph capture (Decision K5.3)
        self._aux_stream = torch.cuda.Stream(device=d)

        # Cached graphs keyed by (mode, cache_sig, attn_bucket, mlp_profile_sig, with_lm_head) (Decision K1)
        self._graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._graph_keep: dict[tuple, list[Any]] = {}
        self._active_cache_sig: tuple | None = None
        self._finalizers: dict[tuple, weakref.finalize] = {}

    def ConvertToQ4Hi(self, *, DropInt64Perm: bool = True) -> None:
        """Decision K4 + K6.1: Convert disjoint top-4b bitplanes (seg0_0, seg0_1, seg1_0) sequentially one projection
        at a time into contiguous adjacent-nibble q4_hi (<= +24 MiB startup temp, 0 persistent extra VRAM),
        and replace int64 perm/inv with uint16 perm16/inv16 (~15.9 MiB saved across 36 layers)."""
        if self.use_q4hi:
            return
        if self._has_full_seg2:
            raise ValueError("ConvertToQ4Hi requires InitLowBits=False (managed via UnifiedArena with UseQ4Hi=True)")
        for idx, layer in enumerate(self.model.model.layers):
            a, mlp = layer.self_attn, layer.mlp
            for mod in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                f0 = mod._buffers.get("seg0_0")
                f1 = mod._buffers.get("seg0_1")
                f2 = mod._buffers.get("seg1_0")
                if f0 is not None and f1 is not None and f2 is not None:
                    q4_hi = nk.PackQ4HiFromF012(f0, f1, f2, mod.out_features, mod.in_features)
                    mod.register_buffer("q4_hi", q4_hi, persistent=False)
                    mod._buffers.pop("seg0_0", None)
                    mod._buffers.pop("seg0_1", None)
                    mod._buffers.pop("seg1_0", None)
                    del f0, f1, f2
                if "inv16" not in mod._buffers and mod._buffers.get("inv") is not None and mod._buffers["inv"].numel() > 0:
                    mod.register_buffer("inv16", mod._buffers["inv"].to(torch.uint16).contiguous(), persistent=False)
                if "perm16" not in mod._buffers and mod._buffers.get("perm") is not None and mod._buffers["perm"].numel() > 0:
                    mod.register_buffer("perm16", mod._buffers["perm"].to(torch.uint16).contiguous(), persistent=False)
                if DropInt64Perm:
                    mod.register_buffer("perm", torch.empty((0,), dtype=torch.long, device=self.dev), persistent=False)
                    mod.register_buffer("inv", torch.empty((0,), dtype=torch.long, device=self.dev), persistent=False)
        self.use_q4hi = True
        self.ClearGraphs()
        gc.collect()
        torch.cuda.empty_cache()

    def SetLayerModes(self, modes: list[int]) -> None:
        """Update per-layer decode modes (0=4b-all, 1=attn68+mlp4, 2=full-3axis) without recapturing HIP Graph."""
        assert len(modes) == self.l
        self._layer_modes_host = tuple(int(x) for x in modes)
        self.d_layer_mode.copy_(torch.tensor(modes, dtype=torch.uint8), non_blocking=True)

    def BindLayerAux(self, idx: int, slots: dict[str, torch.Tensor | None], *, ClearGraphsIfMoved: bool = True) -> None:
        """Bind or clear per-layer decode low-bit buffers (e.g. from UnifiedArena). Invalidates graphs only if a
        non-zero pointer address changed."""
        aux = self.layer_aux[idx]
        moved = False
        for k, v in slots.items():
            old = aux.get(k)
            old_p = 0 if old is None else int(old.data_ptr())
            new_p = 0 if v is None else int(v.data_ptr())
            if old_p != new_p and new_p != 0:
                moved = True
            aux[k] = v
        if moved and ClearGraphsIfMoved and self._graphs:
            self.ClearGraphs()

    def PrefillLastTokenLmHead(self, normed_hidden_1d: torch.Tensor) -> int:
        """Compute greedy first token y_0 from the final RMSNormed prefill hidden state [H] using Nested W8 lm_head
        (works even when FP16 lm_head has been reclaimed by Decision 7)."""
        st = torch.cuda.current_stream(self.dev).cuda_stream
        h = normed_hidden_1d.reshape(self.h).to(device=self.dev, dtype=torch.float16).contiguous()
        self.buf_xp_h.copy_(h)
        self.buf_xg_h.copy_(h.float().view(self.h // 128, 128).sum(dim=-1))
        Check(nk.Launch(self.dev, self.lb.m1_lm_two_stage,
                          self.lm["q4_hi"].data_ptr(), self.lm["q4_lo"].data_ptr(),
                          self.lm["scale"].data_ptr(), self.lm["zero"].data_ptr(),
                          self.buf_xp_h.data_ptr(), self.buf_xg_h.data_ptr(),
                          self.buf_cand_idx.data_ptr(), self.buf_cand_z4.data_ptr(),
                          self.buf_cand_z8.data_ptr(), self.d_tok_out.data_ptr(),
                          self.v, self.h, st), "m1_lm_two_stage_prefill")
        return int(self.d_tok_out.item())

    @staticmethod
    def Ptr(t: torch.Tensor | None) -> int:
        return 0 if t is None else int(t.data_ptr())

    @staticmethod
    def CacheSignature(cache) -> tuple:
        return ("fp16",) + tuple(
            (cl.kb.data_ptr(), cl.vb.data_ptr(), int(cl.kb.stride(2)), int(cl.kb.stride(1)),
             int(cl.vb.stride(2)), int(cl.vb.stride(1)))
            for cl in cache.layers
        )

    @staticmethod
    def CacheSignatureKv4(packed_cache) -> tuple:
        return ("kv4", int(packed_cache.n_prompt)) + tuple(
            (pl.kc.data_ptr(), pl.vc.data_ptr(), cl.ok.data_ptr(), cl.ov.data_ptr(), int(pl.n))
            for pl, cl in zip(packed_cache.packed, packed_cache.layers)
        )

    def ClearGraphs(self) -> None:
        """Release all captured HIP Graphs and parameter buffers."""
        self._graphs.clear()
        self._graph_keep.clear()
        self._active_cache_sig = None

    def EvictCacheSig(self, sig: tuple) -> None:
        stale = [k for k in self._graphs if k[1] == sig]
        for k in stale:
            self._graphs.pop(k, None)
            self._graph_keep.pop(k, None)
        if self._active_cache_sig == sig:
            self._active_cache_sig = None
        self._finalizers.pop(sig, None)

    def Fptrs(self, nl) -> tuple[int, int, int, int]:
        # 843: seg0=(f0,f1), seg1=(f2,), seg2=(f3,) // 843: seg0=(f0,f1), seg1=(f2,), seg2=(f3,) 세그먼트 구성
        b = nl._buffers
        return (
            b[nl._seg_fields[0][0][0]].data_ptr(),
            b[nl._seg_fields[0][1][0]].data_ptr(),
            b[nl._seg_fields[1][0][0]].data_ptr(),
            b[nl._seg_fields[2][0][0]].data_ptr() if len(nl._seg_fields) >= 3 else 0,
        )

    def ValidateMode(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
        if mode == "fixed8" and self.use_q4hi:
            raise RuntimeError("mode='fixed8' is not supported after ConvertToQ4Hi()")
        if mode == "fixed8" and not self._has_full_seg2:
            raise RuntimeError("mode='fixed8' requires full NestedLinear seg2_0 (init_low_bits=True, drop_redundant_f3=False)")

    def LaunchStep(
        self,
        cache,
        mode: str,
        WithLmHead: bool,
        st: int,
        *,
        IsKv4: bool = False,
        attn_bucket: str = "M",
        mlp_active: frozenset[int] | None = None,
        stream_obj: torch.cuda.Stream | None = None,
    ) -> list[Any]:
        self.ValidateMode(mode)
        lb = self.lb
        dev = self.dev
        nb = self.nb
        h, i, nq, nkv, hd = self.h, self.i, self.nq, self.nkv, self.hd
        qscale = float(hd ** -0.5) * math.log2(math.e)
        nsplit = ATTN_BUCKET_NSPLIT[IsKv4].get(attn_bucket, 128 if IsKv4 else 64)
        o_ptr = self.buf_attn_ws.data_ptr()
        mp = o_ptr + nsplit * nq * hd * 4
        lp = mp + nsplit * nq * 4

        # Embed input token into buf_x0 (if GPU embed)
        if self.emb_on_gpu:
            Check(nk.Launch(dev, lb.m1_embed, self.emb_w.data_ptr(), self.d_tok_in.data_ptr(),
                              self.buf_x0.data_ptr(), h, st), "m1_embed")

        x_cur = self.buf_x0
        x_nxt = self.buf_x1

        qkv_mode = 0 if mode == "option_b" else (1 if mode == "fixed4" else 2)
        o_bits = 6 if mode == "option_b" else (4 if mode == "fixed4" else 8)
        mlp_bits = 4 if mode in ("option_b", "fixed4") else 8
        lmode_base = self.d_layer_mode.data_ptr()
        kvq = cache.packer.q if IsKv4 else None
        n_prompt = int(cache.n_prompt) if IsKv4 else 0
        use_q4 = self.use_q4hi
        # Sequential Pass 1 -> Pass 2 avoids 64-CU GDDR6/L2 contention (measured -1.1 ms faster than dual-stream)
        use_aux_overlap = False
        st_aux = 0

        # Keep ctypes param arrays & graph events alive across graph capture
        keep_p: list[Any] = []
        for idx, layer in enumerate(self.model.model.layers):
            a, mlp = layer.self_attn, layer.mlp
            aux = self.layer_aux[idx]
            ln1, ln2 = layer.input_layernorm, layer.post_attention_layernorm
            qp, kp, vp_, op = a.q_proj, a.k_proj, a.v_proj, a.o_proj
            gp, up, dp = mlp.gate_proj, mlp.up_proj, mlp.down_proj
            d_lmode_ptr = (lmode_base + idx) if mode == "option_b" else 0
            do_mlp_ref = (mode == "option_b") and (mlp_active is None or idx in mlp_active)

            # 1+2. Fused Input RMSNorm + perm + Q/K/V GEMV
            if use_q4:
                p = (ctypes.c_uint64 * 18)()
                qf3 = self.Ptr(aux["q_f3_hi"]) if mode == "option_b" else 0
                kf3 = self.Ptr(aux["k_seg2"]) if mode == "option_b" else 0
                vf3 = self.Ptr(aux["v_seg2"]) if mode == "option_b" else 0
                p[:] = [
                    qp._buffers["q4_hi"].data_ptr(), qf3, qp.scale.data_ptr(), qp.zero.data_ptr(), self.buf_yq.data_ptr(),
                    kp._buffers["q4_hi"].data_ptr(), kf3, kp.scale.data_ptr(), kp.zero.data_ptr(), self.buf_yk.data_ptr(),
                    vp_._buffers["q4_hi"].data_ptr(), vf3, vp_.scale.data_ptr(), vp_.zero.data_ptr(), self.buf_yv.data_ptr(),
                    qp.out_features, kp.out_features, vp_.out_features,
                ]
                keep_p.append(p)
                Check(nk.Launch(dev, lb.m1_qkv_q4hi, qkv_mode, nb, ctypes.addressof(p),
                                  x_cur.data_ptr(), aux["ln1_w_perm"].data_ptr(), float(ln1.variance_epsilon),
                                  aux["q_perm16"].data_ptr(), d_lmode_ptr, h, st), "m1_qkv_q4hi")
            else:
                p = (ctypes.c_uint64 * 24)()
                qf = self.Fptrs(qp)
                kf = self.Fptrs(kp)
                vf = self.Fptrs(vp_)
                qf3 = self.Ptr(aux["q_f3_hi"]) if mode == "option_b" else qf[3]
                kf3 = self.Ptr(aux["k_seg2"]) if (mode == "option_b" and aux.get("k_seg2") is not None) else kf[3]
                vf3 = self.Ptr(aux["v_seg2"]) if (mode == "option_b" and aux.get("v_seg2") is not None) else vf[3]
                p[:] = [
                    qf[0], qf[1], qf[2], qf3, qp.scale.data_ptr(), qp.zero.data_ptr(), self.buf_yq.data_ptr(),
                    kf[0], kf[1], kf[2], kf3, kp.scale.data_ptr(), kp.zero.data_ptr(), self.buf_yk.data_ptr(),
                    vf[0], vf[1], vf[2], vf3, vp_.scale.data_ptr(), vp_.zero.data_ptr(), self.buf_yv.data_ptr(),
                    qp.out_features, kp.out_features, vp_.out_features,
                ]
                keep_p.append(p)
                Check(nk.Launch(dev, lb.m1_qkv_gemv, qkv_mode, nb, ctypes.addressof(p),
                                  x_cur.data_ptr(), 0, ln1.weight.data_ptr(), float(ln1.variance_epsilon),
                                  qp.perm.data_ptr(), d_lmode_ptr, h, st), "m1_qkv_gemv")

            # 3. Fused Q/K norm + RoPE + KV cache in-place write
            cl = cache.layers[idx]
            # Decision K6.2: when using q4_hi, pre-permute buf_attn_o via o_inv16 right inside m1_dattn_reduce_k!
            o_inv_ptr = aux["o_inv16"].data_ptr() if use_q4 else 0
            if IsKv4:
                pl = cache.packed[idx]
                ok, ov = cl.ok, cl.ov
                s_ot, s_oh = int(ok.stride(2)), int(ok.stride(1))
                assert int(ov.stride(2)) == s_ot and int(ov.stride(1)) == s_oh, "ok/ov stride mismatch"
                assert pl.kval is None or pl.kval.dtype == torch.float32, "m1_dattn_kv4 requires fp32 kval"
                assert kvq.k_c.dtype == torch.float32 and kvq.k_s.dtype == torch.float32 and kvq.k_c.is_cuda, \
                    "m1_dattn_kv4 requires fp32 CUDA k_c/k_s"
                assert kvq.k_levels[idx].dtype == torch.float32 and kvq.v_levels[idx].dtype == torch.float32, \
                    "m1_dattn_kv4 requires fp32 k_levels/v_levels"
                assert nkv == 8, f"m1_dattn_kv4 requires nkv==8 for uint64 khead_cnt, got {nkv}"
                Check(nk.Launch(dev, lb.m1_qk_norm_rope_kvwrite,
                                  self.buf_yq.data_ptr(), self.buf_yk.data_ptr(), self.buf_yv.data_ptr(),
                                  a.q_norm.weight.data_ptr(), a.k_norm.weight.data_ptr(),
                                  self.cos_tbl.data_ptr(), self.sin_tbl.data_ptr(),
                                  self.d_pos.data_ptr(), n_prompt, float(a.q_norm.variance_epsilon),
                                  self.buf_qo.data_ptr(), ok.data_ptr(), ov.data_ptr(),
                                  s_ot, s_oh, s_ot, s_oh, nq, nkv, st), "m1_qk_norm_rope_kvwrite_kv4")

                # 4. Phase 2 Fused KV4 On-the-Fly Flash-Decoding
                pk = (ctypes.c_uint64 * 22)()
                s_vout = int(pl.vsp.shape[1]) if pl.vsp is not None else 0
                kv_flags = (1 if getattr(pl, "kc_rope_pair", False) else 0) | (2 if getattr(pl, "kval_is_delta", False) else 0)
                pk[:] = [
                    pl.k0.data_ptr(), pl.v0.data_ptr(),
                    pl.kc.data_ptr(), pl.vc.data_ptr(), pl.vmm.data_ptr(),
                    self.Ptr(pl.vsv), self.Ptr(pl.vsp),
                    self.Ptr(pl.khead_cnt), self.Ptr(pl.krow_off),
                    self.Ptr(pl.kval), self.Ptr(pl.kcol),
                    kvq.k_c[idx].data_ptr(), kvq.k_s[idx].data_ptr(),
                    kvq.k_levels[idx].data_ptr(), kvq.v_levels[idx].data_ptr(),
                    ok.data_ptr(), ov.data_ptr(),
                    s_ot, s_oh, int(pl.n), s_vout, kv_flags,
                ]
                keep_p.append(pk)
                Check(nk.Launch(dev, lb.m1_dattn_kv4, self.gq, nsplit, self.buf_qo.data_ptr(), ctypes.addressof(pk),
                                  self.cos_tbl.data_ptr(), self.sin_tbl.data_ptr(), self.d_pos.data_ptr(),
                                  nkv, qscale, o_ptr, mp, lp, o_inv_ptr, self.buf_attn_o.data_ptr(), st), "m1_dattn_kv4")
            else:
                kb, vb = cl.kb, cl.vb
                s_kt, s_kh = int(kb.stride(2)), int(kb.stride(1))
                s_vt, s_vh = int(vb.stride(2)), int(vb.stride(1))
                Check(nk.Launch(dev, lb.m1_qk_norm_rope_kvwrite,
                                  self.buf_yq.data_ptr(), self.buf_yk.data_ptr(), self.buf_yv.data_ptr(),
                                  a.q_norm.weight.data_ptr(), a.k_norm.weight.data_ptr(),
                                  self.cos_tbl.data_ptr(), self.sin_tbl.data_ptr(),
                                  self.d_pos.data_ptr(), 0, float(a.q_norm.variance_epsilon),
                                  self.buf_qo.data_ptr(), kb.data_ptr(), vb.data_ptr(),
                                  s_kt, s_kh, s_vt, s_vh, nq, nkv, st), "m1_qk_norm_rope_kvwrite")

                # 4. GQA Flash-Decoding (per-bucket nsplit + optional o_inv pre-permute)
                Check(nk.Launch(dev, lb.m1_dattn, self.gq, nsplit, self.buf_qo.data_ptr(), kb.data_ptr(), vb.data_ptr(),
                                  s_kt, s_kh, s_vt, s_vh, self.d_pos.data_ptr(), nkv, qscale,
                                  o_ptr, mp, lp, o_inv_ptr, self.buf_attn_o.data_ptr(), st), "m1_dattn")

            # 5. o_proj GEMV + residual add h1 = x + o
            if use_q4:
                of3 = self.Ptr(aux["o_f3_hi"]) if mode == "option_b" else 0
                Check(nk.Launch(dev, lb.m1_gemv1_q4hi, o_bits, nb, op._buffers["q4_hi"].data_ptr(), of3,
                                  op.scale.data_ptr(), op.zero.data_ptr(),
                                  self.buf_attn_o.data_ptr(), 0,
                                  self.buf_h1.data_ptr(), x_cur.data_ptr(), d_lmode_ptr, h, h, st), "m1_o_q4hi")
            else:
                of = self.Fptrs(op)
                of3 = self.Ptr(aux["o_f3_hi"]) if mode == "option_b" else of[3]
                Check(nk.Launch(dev, lb.m1_gemv1, o_bits, nb, of[0], of[1], of[2], of3,
                                  op.scale.data_ptr(), op.zero.data_ptr(),
                                  self.buf_attn_o.data_ptr(), 0, op.perm.data_ptr(),
                                  self.buf_h1.data_ptr(), x_cur.data_ptr(), d_lmode_ptr, h, h, st), "m1_o_gemv")

            # 6+7. Fused Post-attn RMSNorm on h1 + perm + gate/up Pass 1 GEMV
            xp_out_p = self.buf_xp_h.data_ptr() if do_mlp_ref else 0
            xg_out_p = self.buf_xg_h.data_ptr() if do_mlp_ref else 0
            if use_q4:
                pg = (ctypes.c_uint64 * 11)()
                pg[:] = [
                    gp._buffers["q4_hi"].data_ptr(), 0, gp.scale.data_ptr(), gp.zero.data_ptr(), self.buf_yg.data_ptr(),
                    up._buffers["q4_hi"].data_ptr(), 0, up.scale.data_ptr(), up.zero.data_ptr(), self.buf_yu.data_ptr(),
                    i,
                ]
                keep_p.append(pg)
                Check(nk.Launch(dev, lb.m1_gu_q4hi, mlp_bits, nb, ctypes.addressof(pg),
                                  self.buf_h1.data_ptr(), aux["ln2_w_perm"].data_ptr(), float(ln2.variance_epsilon),
                                  aux["g_perm16"].data_ptr(), xp_out_p, xg_out_p, h, st), "m1_gu_q4hi")
            else:
                pg = (ctypes.c_uint64 * 15)()
                gf = self.Fptrs(gp)
                uf = self.Fptrs(up)
                pg[:] = [
                    gf[0], gf[1], gf[2], gf[3], gp.scale.data_ptr(), gp.zero.data_ptr(), self.buf_yg.data_ptr(),
                    uf[0], uf[1], uf[2], uf[3], up.scale.data_ptr(), up.zero.data_ptr(), self.buf_yu.data_ptr(),
                    i,
                ]
                keep_p.append(pg)
                Check(nk.Launch(dev, lb.m1_gu_gemv, mlp_bits, nb, ctypes.addressof(pg),
                                  self.buf_h1.data_ptr(), 0, ln2.weight.data_ptr(), float(ln2.variance_epsilon),
                                  gp.perm.data_ptr(), xp_out_p, xg_out_p, h, st), "m1_gu_gemv")

            if do_mlp_ref:
                # 8. Parallel 24-block SwiGLU Jacobian L1-mean gate + fused gate/up 4->8 delta refine
                Check(nk.Launch(dev, lb.m1_gu_gate_and_refine, nb,
                                  self.Ptr(aux["gate_f3_nib"]), gp.scale.data_ptr(), self.buf_yg.data_ptr(),
                                  self.Ptr(aux["up_f3_nib"]), up.scale.data_ptr(), self.buf_yu.data_ptr(),
                                  aux["cnorm_orig"].data_ptr(), self.alpha_g[idx], self.alpha_u[idx],
                                  self.buf_sd.data_ptr(), self.buf_su.data_ptr(), self.buf_gu_bsum.data_ptr(),
                                  self.buf_cnt.data_ptr(), self.buf_idx_g.data_ptr(), self.buf_idx_u.data_ptr(),
                                  d_lmode_ptr,
                                  self.buf_xp_h.data_ptr(), self.buf_xg_h.data_ptr(), i, h, st), "m1_gu_refine")

                # 9. Parallel 96-block SiLU(g)*u + down_proj perm16 prep + zero-sd_buf per-group compaction
                Check(nk.Launch(dev, lb.m1_silu_down_prep,
                                  self.buf_yg.data_ptr(), self.buf_yu.data_ptr(),
                                  aux["d_perm16"].data_ptr(), aux["cnorm_perm"].data_ptr(),
                                  self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(),
                                  self.buf_grp_sd_sum.data_ptr(),
                                  self.alpha_d[idx], self.buf_grp_offs.data_ptr(), self.buf_grp_cnt.data_ptr(),
                                  d_lmode_ptr, i, st), "m1_silu_down_prep")

                # 10. down_proj Pass 1 (4-bit -> buf_y4) + Pass 2 Split-K=16 refine (-> buf_down_part, buf_n_act) + epilogue
                #     Decision K5.3: overlap Pass 1 & Pass 2 on disjoint buffers via HIP Graph fork/join events!
                if use_aux_overlap:
                    ev_fork = torch.cuda.Event()
                    ev_join = torch.cuda.Event()
                    keep_p.append(ev_fork)
                    keep_p.append(ev_join)
                    ev_fork.record(stream_obj)
                    self._aux_stream.wait_event(ev_fork)
                    if use_q4:
                        Check(nk.Launch(dev, lb.m1_gemv1_q4hi, 4, nb, dp._buffers["q4_hi"].data_ptr(), 0,
                                          dp.scale.data_ptr(), dp.zero.data_ptr(),
                                          self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(),
                                          self.buf_y4.data_ptr(), 0, 0, h, i, st), "m1_down_4b_q4hi")
                    else:
                        df = self.Fptrs(dp)
                        Check(nk.Launch(dev, lb.m1_gemv1, 4, nb, df[0], df[1], df[2], 0,
                                          dp.scale.data_ptr(), dp.zero.data_ptr(),
                                          self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(), 0,
                                          self.buf_y4.data_ptr(), 0, 0, h, i, st), "m1_down_4b")
                    Check(nk.Launch(dev, lb.m1_down_col_refine_only,
                                      self.Ptr(aux["down_f3_col"]), aux["down_scale_T"].data_ptr(),
                                      self.buf_xp_i.data_ptr(), self.buf_grp_offs.data_ptr(),
                                      self.buf_grp_cnt.data_ptr(), self.buf_down_part.data_ptr(),
                                      self.buf_n_act.data_ptr(), h, i, st_aux), "m1_down_col_refine_only")
                    ev_join.record(self._aux_stream)
                    stream_obj.wait_event(ev_join)
                    Check(nk.Launch(dev, lb.m1_down_epilogue_only,
                                      self.buf_down_part.data_ptr(), self.buf_n_act.data_ptr(),
                                      self.buf_y4.data_ptr(), self.buf_h1.data_ptr(), x_nxt.data_ptr(),
                                      h, st), "m1_down_epilogue_only")
                else:
                    if use_q4:
                        Check(nk.Launch(dev, lb.m1_gemv1_q4hi, 4, nb, dp._buffers["q4_hi"].data_ptr(), 0,
                                          dp.scale.data_ptr(), dp.zero.data_ptr(),
                                          self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(),
                                          self.buf_y4.data_ptr(), 0, 0, h, i, st), "m1_down_4b_q4hi")
                    else:
                        df = self.Fptrs(dp)
                        Check(nk.Launch(dev, lb.m1_gemv1, 4, nb, df[0], df[1], df[2], 0,
                                          dp.scale.data_ptr(), dp.zero.data_ptr(),
                                          self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(), 0,
                                          self.buf_y4.data_ptr(), 0, 0, h, i, st), "m1_down_4b")
                    Check(nk.Launch(dev, lb.m1_down_col_refine,
                                      self.Ptr(aux["down_f3_col"]), aux["down_scale_T"].data_ptr(),
                                      self.buf_xp_i.data_ptr(), self.buf_grp_offs.data_ptr(),
                                      self.buf_grp_cnt.data_ptr(), self.buf_down_part.data_ptr(),
                                      self.buf_n_act.data_ptr(),
                                      self.buf_y4.data_ptr(), self.buf_h1.data_ptr(), x_nxt.data_ptr(),
                                      h, i, st), "m1_down_col_refine")
            else:
                # Demoted option_b MLP layer (Decision K1: Pass-2 nodes omitted!) OR fixed4 / fixed8 path
                Check(nk.Launch(dev, lb.m1_silu_prep_u16, self.buf_yg.data_ptr(), self.buf_yu.data_ptr(),
                                  aux["d_perm16"].data_ptr(), self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(),
                                  i, st), "m1_silu_prep_u16")
                if use_q4:
                    Check(nk.Launch(dev, lb.m1_gemv1_q4hi, mlp_bits, nb, dp._buffers["q4_hi"].data_ptr(), 0,
                                      dp.scale.data_ptr(), dp.zero.data_ptr(),
                                      self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(),
                                      x_nxt.data_ptr(), self.buf_h1.data_ptr(), 0, h, i, st), "m1_down_q4hi_demoted")
                else:
                    df = self.Fptrs(dp)
                    Check(nk.Launch(dev, lb.m1_gemv1, mlp_bits, nb, df[0], df[1], df[2], df[3],
                                      dp.scale.data_ptr(), dp.zero.data_ptr(),
                                      self.buf_xp_i.data_ptr(), self.buf_xg_i.data_ptr(), 0,
                                      x_nxt.data_ptr(), self.buf_h1.data_ptr(), 0, h, i, st), "m1_down_fixed")

            x_cur, x_nxt = x_nxt, x_cur

        # Final RMSNorm -> buf_xp_h, buf_Xg_h
        fnorm = self.model.model.norm
        Check(nk.Launch(dev, lb.m1_final_norm, x_cur.data_ptr(), fnorm.weight.data_ptr(),
                          float(fnorm.variance_epsilon), self.buf_xp_h.data_ptr(), self.buf_xg_h.data_ptr(),
                          h, st), "m1_final_norm")

        # Two-Stage Nested lm_head -> d_tok_out
        if WithLmHead:
            Check(nk.Launch(dev, lb.m1_lm_two_stage,
                              self.lm["q4_hi"].data_ptr(), self.lm["q4_lo"].data_ptr(),
                              self.lm["scale"].data_ptr(), self.lm["zero"].data_ptr(),
                              self.buf_xp_h.data_ptr(), self.buf_xg_h.data_ptr(),
                              self.buf_cand_idx.data_ptr(), self.buf_cand_z4.data_ptr(),
                              self.buf_cand_z8.data_ptr(), self.d_tok_out.data_ptr(),
                              self.v, h, st), "m1_lm_two_stage")
        return keep_p

    def _ProfileKey(self, mode: str) -> tuple:
        if mode != "option_b":
            return (0, 0, None)
        m_attn = sum(1 for x in self._layer_modes_host if x >= 1)
        m_mlp = sum(1 for x in self._layer_modes_host if x >= 2)
        mlp_active = frozenset(idx for idx, x in enumerate(self._layer_modes_host) if x >= 2) if m_mlp < self.l else None
        return (m_attn, m_mlp, mlp_active)

    def Capture(
        self,
        cache,
        mode: str = "option_b",
        WithLmHead: bool = True,
        *,
        attn_bucket: str = "M",
    ) -> torch.cuda.CUDAGraph:
        sig = self.CacheSignature(cache)
        if self._active_cache_sig is not None and self._active_cache_sig != sig:
            self.ClearGraphs()
        self._active_cache_sig = sig
        if sig not in self._finalizers:
            self._finalizers[sig] = weakref.finalize(cache, self.EvictCacheSig, sig)

        prof_key = self._ProfileKey(mode)
        mlp_active = prof_key[2]
        key = (mode, sig, attn_bucket, prof_key, WithLmHead)
        if key in self._graphs:
            return self._graphs[key]

        saved_k0 = [cl.kb[:, :, 0:1, :].clone() for cl in cache.layers]
        saved_v0 = [cl.vb[:, :, 0:1, :].clone() for cl in cache.layers]
        try:
            self.d_pos.fill_(0)
            self.d_tok_in.fill_(0)
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                keep_warm = self.LaunchStep(
                    cache, mode, WithLmHead, s.cuda_stream,
                    attn_bucket=attn_bucket, mlp_active=mlp_active, stream_obj=s,
                )
            torch.cuda.current_stream(self.dev).wait_stream(s)
            torch.cuda.synchronize(self.dev)
            del keep_warm

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                keep_cap = self.LaunchStep(
                    cache, mode, WithLmHead, s.cuda_stream,
                    attn_bucket=attn_bucket, mlp_active=mlp_active, stream_obj=s,
                )
            torch.cuda.synchronize(self.dev)
            self._graphs[key] = g
            self._graph_keep[key] = keep_cap
            return g
        finally:
            for cl, k0, v0 in zip(cache.layers, saved_k0, saved_v0):
                cl.kb[:, :, 0:1, :].copy_(k0)
                cl.vb[:, :, 0:1, :].copy_(v0)
            torch.cuda.synchronize(self.dev)
            del saved_k0, saved_v0

    def StepToken(
        self,
        cache,
        tok_id: int,
        pos: int,
        mode: str = "option_b",
        WithLmHead: bool = True,
        *,
        attn_bucket: str | None = None,
    ) -> int:
        """Execute one T=1 decode step via HIP Graph and return next greedy token id."""
        self.ValidateMode(mode)
        bkt = attn_bucket if attn_bucket is not None else SelectAttnBucket(pos + 1)
        g = self.Capture(cache, mode=mode, WithLmHead=WithLmHead, attn_bucket=bkt)
        self.d_pos.fill_(pos)
        if self.emb_on_gpu:
            self.d_tok_in.fill_(tok_id)
        else:
            self.buf_x0.copy_(self.emb_w[tok_id], non_blocking=True)
        g.replay()
        if WithLmHead:
            return int(self.d_tok_out.item())
        return 0

    def CaptureKv4(
        self,
        packed_cache,
        mode: str = "option_b",
        WithLmHead: bool = True,
        *,
        attn_bucket: str = "M",
    ) -> torch.cuda.CUDAGraph:
        """Capture a single 36-layer Phase 2 fused KV4 HIP Graph (zero sk/sv, zero expand_layer)."""
        self.ValidateMode(mode)
        packed_cache.PreallocOutputKv(self.nkv, self.hd, torch.float16, self.dev)
        sig = self.CacheSignatureKv4(packed_cache)
        if self._active_cache_sig is not None and self._active_cache_sig != sig:
            self.ClearGraphs()
        self._active_cache_sig = sig
        if sig not in self._finalizers:
            self._finalizers[sig] = weakref.finalize(packed_cache, self.EvictCacheSig, sig)

        prof_key = self._ProfileKey(mode)
        mlp_active = prof_key[2]
        key = (mode, sig, attn_bucket, prof_key, WithLmHead)
        if key in self._graphs:
            return self._graphs[key]

        saved_ok0 = [cl.ok[:, :, 0:1, :].clone() for cl in packed_cache.layers]
        saved_ov0 = [cl.ov[:, :, 0:1, :].clone() for cl in packed_cache.layers]
        try:
            self.d_pos.fill_(int(packed_cache.n_prompt))
            self.d_tok_in.fill_(0)
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                keep_warm = self.LaunchStep(
                    packed_cache, mode, WithLmHead, s.cuda_stream,
                    IsKv4=True, attn_bucket=attn_bucket, mlp_active=mlp_active, stream_obj=s,
                )
            torch.cuda.current_stream(self.dev).wait_stream(s)
            torch.cuda.synchronize(self.dev)
            del keep_warm

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                keep_cap = self.LaunchStep(
                    packed_cache, mode, WithLmHead, s.cuda_stream,
                    IsKv4=True, attn_bucket=attn_bucket, mlp_active=mlp_active, stream_obj=s,
                )
            torch.cuda.synchronize(self.dev)
            self._graphs[key] = g
            self._graph_keep[key] = keep_cap
            return g
        finally:
            for cl, ok0, ov0 in zip(packed_cache.layers, saved_ok0, saved_ov0):
                cl.ok[:, :, 0:1, :].copy_(ok0)
                cl.ov[:, :, 0:1, :].copy_(ov0)
            torch.cuda.synchronize(self.dev)
            del saved_ok0, saved_ov0

    def StepTokenKv4(
        self,
        packed_cache,
        tok_id: int,
        pos: int,
        mode: str = "option_b",
        WithLmHead: bool = True,
        *,
        attn_bucket: str | None = None,
    ) -> int:
        """Phase 2 Fused KV4 decode step via HIP Graph replay (0 sk/sv, 0 expand_layer, 0 Python loop)."""
        self.ValidateMode(mode)
        if pos < packed_cache.n_prompt or pos >= packed_cache.capacity:
            raise RuntimeError(
                f"step_token_kv4 pos={pos} out of bounds [n_prompt={packed_cache.n_prompt}, cap={packed_cache.capacity})"
            )
        bkt = attn_bucket if attn_bucket is not None else SelectAttnBucket(pos + 1)
        g = self.CaptureKv4(packed_cache, mode=mode, WithLmHead=WithLmHead, attn_bucket=bkt)
        self.d_pos.fill_(pos)
        if self.emb_on_gpu:
            self.d_tok_in.fill_(tok_id)
        else:
            self.buf_x0.copy_(self.emb_w[tok_id], non_blocking=True)
        g.replay()
        if WithLmHead:
            return int(self.d_tok_out.item())
        return 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    lb = Lib()
    print(f"Compiled & loaded libm1_hip.so successfully in {time.perf_counter() - t0:.2f}s: {lb}")
