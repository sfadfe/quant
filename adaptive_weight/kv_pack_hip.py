#!/usr/bin/env python3
"""Fused HIP kernels for KVPacker.Pack (Decision K8) with bit-exact FMA-matched dk (Decision K2.1/K3).

Provides:
  - Fused K-pack (single-pass fast path + automatic overflow fallback, 0 GPU->CPU syncs, <=17 MiB temp at 32k):
      * Exact inverse RoPE matching kv_quant_sim.RopeInv
      * RoPE-pair 4-bit code packing: 4 bytes per lane dl=0..15 -> [(d0,d0+1),(d0+2,d0+3),(64+d0,64+d0+1),(64+d0+2,64+d0+3)]
      * Exact per-prompt budget threshold via 3-level GPU radix histogram over positive IEEE-754 float32 clip errors
      * Exact FMA-matched dk = pre - (float)f16_fma(lvk[code], k_s, k_c) matching m1_dattn_kv4_split_k
      * GPU prefix sum for kcnt / krow_off / khead_cnt and direct compaction into kval / kcol
  - Fused V-pack (single-pass, 0 temp VRAM):
      * Exact per-token top-(n_vout+1) / bottom-(n_vout+1) selection in warp+LDS
      * Exact fp16 (vlo, vhi) written to vmm (K2.2 dropped per Decision PR)
      * Coalesced vc, vsv, vsp writes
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

import nested_kernels as nk

_KV_PACK_HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#define DEVI __device__ __forceinline__

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

// Shared exact FP16 FMA dequant helper (must match m1_dattn_kv4_split_k bit-for-bit!)
DEVI _Float16 kv4_f16_fma(_Float16 a, _Float16 b, _Float16 c) {
  return (_Float16)__hfma((__half)a, (__half)b, (__half)c);
}

// Shared exact inverse-RoPE helper (identical / den across pass 1, histogram, count, and scatter fallbacks)
DEVI void kv4_inv_rope(float y0, float y1, float cc, float ss, float& p0, float& p1) {
  const float den = cc * cc + ss * ss;
  p0 = (y0 * cc + y1 * ss) / den;
  p1 = (y1 * cc - y0 * ss) / den;
}

DEVI uint32_t bucketize15(float x, const float* __restrict__ m) {
  int lo = 0, hi = 15;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int mid = (lo + hi) >> 1;
    if (x > m[mid]) lo = mid + 1;
    else hi = mid;
  }
  return (uint32_t)lo;
}

// Pack token 0 (k0, v0) on GPU without extra Python/PyTorch dispatch overhead
__global__ __launch_bounds__(256) void kvp_copy_tok0_k(
    const __half* __restrict__ k_in, const __half* __restrict__ v_in,
    __half* __restrict__ k0, __half* __restrict__ v0,
    long sKh, long sVh) {
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane * 4;
  *(uint2*)(k0 + h * 128 + d0) = *(const uint2*)(k_in + (long)h * sKh + d0);
  *(uint2*)(v0 + h * 128 + d0) = *(const uint2*)(v_in + (long)h * sVh + d0);
}

// Pass 1 K-pack: grid = min(R, 512) persistent blocks (or R blocks), block = 128 (8 heads x 16 dl).
// Writes kc in RoPE-pair 4-byte-per-dl layout, accumulates hist1[1024], and appends positive clip errors
// to candidate buffer while *d_n_cand < max_cand.
template <bool HAS_KOUT, bool PER_PROMPT>
__global__ __launch_bounds__(128) void kvp_k_pass1_k(
    const __half* __restrict__ k_in, long sKh, long sKt,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const float* __restrict__ k_lo, const float* __restrict__ k_hi,
    const float* __restrict__ k_c, const float* __restrict__ k_s,
    const float* __restrict__ lvk, const float* __restrict__ mk,
    uint8_t* __restrict__ kc_out,
    uint32_t* __restrict__ hist1,
    uint32_t* __restrict__ d_n_cand,
    uint32_t* __restrict__ cand_err,
    uint32_t* __restrict__ cand_rc,
    float* __restrict__ cand_dk,
    int R, int max_cand) {
  __shared__ float s_mk[15];
  __shared__ _Float16 s_lvk16[16];
  __shared__ __half s_cos[64];
  __shared__ __half s_sin[64];
  const int tid = threadIdx.x;
  if (tid < 15) s_mk[tid] = mk[tid];
  if (tid < 16) s_lvk16[tid] = (_Float16)lvk[tid];
  __syncthreads();

  const int h = tid >> 4;        // 0..7
  const int dl = tid & 15;       // 0..15
  const int d0 = dl * 4;         // 0, 4, ..., 60
  const int h_base = h * 128;

  // Load per-channel constants for our 8 channels (4 lo + 4 hi) once per block!
  const float4 lo_lo = *(const float4*)(k_lo + h_base + d0);
  const float4 lo_hi = *(const float4*)(k_lo + h_base + 64 + d0);
  const float4 hi_lo = *(const float4*)(k_hi + h_base + d0);
  const float4 hi_hi = *(const float4*)(k_hi + h_base + 64 + d0);
  const float4 c_lo  = *(const float4*)(k_c  + h_base + d0);
  const float4 c_hi  = *(const float4*)(k_c  + h_base + 64 + d0);
  const float4 s_lo  = *(const float4*)(k_s  + h_base + d0);
  const float4 s_hi  = *(const float4*)(k_s  + h_base + 64 + d0);

  const float vlo_a[4] = {lo_lo.x, lo_lo.y, lo_lo.z, lo_lo.w};
  const float vlo_b[4] = {lo_hi.x, lo_hi.y, lo_hi.z, lo_hi.w};
  const float vhi_a[4] = {hi_lo.x, hi_lo.y, hi_lo.z, hi_lo.w};
  const float vhi_b[4] = {hi_hi.x, hi_hi.y, hi_hi.z, hi_hi.w};
  const float vc_a[4]  = {c_lo.x, c_lo.y, c_lo.z, c_lo.w};
  const float vc_b[4]  = {c_hi.x, c_hi.y, c_hi.z, c_hi.w};
  const float vs_a[4]  = {s_lo.x, s_lo.y, s_lo.z, s_lo.w};
  const float vs_b[4]  = {s_hi.x, s_hi.y, s_hi.z, s_hi.w};
  const _Float16 kc16_a[4] = {(_Float16)vc_a[0], (_Float16)vc_a[1], (_Float16)vc_a[2], (_Float16)vc_a[3]};
  const _Float16 kc16_b[4] = {(_Float16)vc_b[0], (_Float16)vc_b[1], (_Float16)vc_b[2], (_Float16)vc_b[3]};
  const _Float16 ks16_a[4] = {(_Float16)vs_a[0], (_Float16)vs_a[1], (_Float16)vs_a[2], (_Float16)vs_a[3]};
  const _Float16 ks16_b[4] = {(_Float16)vs_b[0], (_Float16)vs_b[1], (_Float16)vs_b[2], (_Float16)vs_b[3]};

  for (int r = blockIdx.x; r < R; r += gridDim.x) {
    const int t = r + 1;
    // Load cos/sin [t, 0..63] once per token into LDS
    if (tid < 16) {
      *(uint2*)(s_cos + tid * 4) = *(const uint2*)(cos_tbl + (size_t)t * 128 + tid * 4);
      *(uint2*)(s_sin + tid * 4) = *(const uint2*)(sin_tbl + (size_t)t * 128 + tid * 4);
    }
    __syncthreads();

    const __half* kp = k_in + (long)h * sKh + (long)t * sKt;
    const uint2 raw_a = *(const uint2*)(kp + d0);
    const uint2 raw_b = *(const uint2*)(kp + 64 + d0);
    const __half* ha = (const __half*)&raw_a;
    const __half* hb = (const __half*)&raw_b;

    uint32_t ca[4], cb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y0 = __half2float(ha[i]);
      const float y1 = __half2float(hb[i]);
      const float cc = __half2float(s_cos[d0 + i]);
      const float ss = __half2float(s_sin[d0 + i]);
      float p0, p1;
      kv4_inv_rope(y0, y1, cc, ss, p0, p1);

      const float xn0 = fminf(fmaxf((p0 - vc_a[i]) / vs_a[i], -1.0f), 1.0f);
      const float xn1 = fminf(fmaxf((p1 - vc_b[i]) / vs_b[i], -1.0f), 1.0f);
      const uint32_t code0 = bucketize15(xn0, s_mk);
      const uint32_t code1 = bucketize15(xn1, s_mk);
      ca[i] = code0;
      cb[i] = code1;

      if constexpr (HAS_KOUT) {
        const float e0 = fmaxf(p0 - vhi_a[i], vlo_a[i] - p0);
        if (e0 > 0.0f) {
          const uint32_t eu0 = __float_as_uint(e0);
          if constexpr (PER_PROMPT) atomicAdd(&hist1[eu0 >> 21], 1u);
          const uint32_t pos0 = atomicAdd(d_n_cand, 1u);
          if ((int)pos0 < max_cand) {
            const _Float16 dq0 = kv4_f16_fma(s_lvk16[code0], ks16_a[i], kc16_a[i]);
            cand_err[pos0] = eu0;
            cand_rc[pos0] = ((uint32_t)r << 10) | (uint32_t)(h_base + d0 + i);
            cand_dk[pos0] = p0 - (float)dq0;
          }
        }
        const float e1 = fmaxf(p1 - vhi_b[i], vlo_b[i] - p1);
        if (e1 > 0.0f) {
          const uint32_t eu1 = __float_as_uint(e1);
          if constexpr (PER_PROMPT) atomicAdd(&hist1[eu1 >> 21], 1u);
          const uint32_t pos1 = atomicAdd(d_n_cand, 1u);
          if ((int)pos1 < max_cand) {
            const _Float16 dq1 = kv4_f16_fma(s_lvk16[code1], ks16_b[i], kc16_b[i]);
            cand_err[pos1] = eu1;
            cand_rc[pos1] = ((uint32_t)r << 10) | (uint32_t)(h_base + 64 + d0 + i);
            cand_dk[pos1] = p1 - (float)dq1;
          }
        }
      }
    }

    // Write 4 bytes in RoPE-pair layout: [ (ca0,ca1), (ca2,ca3), (cb0,cb1), (cb2,cb3) ]
    const uint32_t b0 = ca[0] | (ca[1] << 4);
    const uint32_t b1 = ca[2] | (ca[3] << 4);
    const uint32_t b2 = cb[0] | (cb[1] << 4);
    const uint32_t b3 = cb[2] | (cb[3] << 4);
    const uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    *(uint32_t*)(kc_out + (size_t)r * 512 + (size_t)h * 64 + dl * 4) = word;
    __syncthreads();
  }
}

// Single-block scan of descending histogram hist[N-1..0] to locate exact pivot bin containing target-th element.
// If d_target != nullptr, reads *d_target; else uses fixed_target (avoids host->device stack memcpy!).
__global__ __launch_bounds__(64) void kvp_find_pivot_k(
    const uint32_t* __restrict__ hist, int n_bins,
    const uint32_t* __restrict__ d_target, uint32_t fixed_target,
    int32_t* __restrict__ d_piv, uint32_t* __restrict__ d_rem,
    const int32_t* __restrict__ d_prev_piv) {
  if (threadIdx.x != 0) return;
  if (d_prev_piv != nullptr && *d_prev_piv < 0) {
    *d_piv = -1;
    *d_rem = 0u;
    return;
  }
  const uint32_t target = (d_target != nullptr) ? *d_target : fixed_target;
  uint32_t acc = 0u;
  for (int b = n_bins - 1; b >= 0; --b) {
    const uint32_t c = hist[b];
    if (acc + c >= target) {
      *d_piv = b;
      *d_rem = target - acc;
      return;
    }
    acc += c;
  }
  *d_piv = -1;
  *d_rem = 0u;
}

// Combine 3 radix pivots (10b + 10b + 11b = 31b positive float32) into final d_thr_u
__global__ __launch_bounds__(32) void kvp_set_thr_k(
    const int32_t* __restrict__ d_piv1, const int32_t* __restrict__ d_piv2,
    const int32_t* __restrict__ d_piv3, uint32_t* __restrict__ d_thr_u) {
  if (threadIdx.x != 0) return;
  const int32_t p1 = *d_piv1, p2 = *d_piv2, p3 = *d_piv3;
  if (p1 < 0 || p2 < 0 || p3 < 0) {
    *d_thr_u = 0u;
  } else {
    *d_thr_u = ((uint32_t)p1 << 21) | ((uint32_t)p2 << 11) | (uint32_t)p3;
  }
}

// Fast-path radix level 2 & 3 over candidate buffer (only active when *d_n_cand <= max_cand && *d_piv >= 0)
template <int LEVEL>
__global__ __launch_bounds__(256) void kvp_hist_cand_k(
    const uint32_t* __restrict__ cand_err, const uint32_t* __restrict__ d_n_cand,
    int max_cand, const int32_t* __restrict__ d_piv1, const int32_t* __restrict__ d_piv2,
    uint32_t* __restrict__ hist_out) {
  const uint32_t n = *d_n_cand;
  if ((int)n > max_cand) return;
  const int32_t p1 = *d_piv1;
  if (p1 < 0) return;
  int32_t p2 = 0;
  if constexpr (LEVEL == 3) {
    p2 = *d_piv2;
    if (p2 < 0) return;
  }
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint32_t u = cand_err[i];
    if constexpr (LEVEL == 2) {
      if ((int32_t)(u >> 21) == p1) atomicAdd(&hist_out[(u >> 11) & 1023u], 1u);
    } else {
      if ((int32_t)(u >> 21) == p1 && (int32_t)((u >> 11) & 1023u) == p2) atomicAdd(&hist_out[u & 2047u], 1u);
    }
  }
}

// Overflow fallback radix level 2 & 3 directly over k_in (only active when *d_n_cand > max_cand && *d_piv >= 0)
template <int LEVEL>
__global__ __launch_bounds__(128) void kvp_hist_fallback_k(
    const __half* __restrict__ k_in, long sKh, long sKt,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const float* __restrict__ k_lo, const float* __restrict__ k_hi,
    const uint32_t* __restrict__ d_n_cand, int max_cand,
    const int32_t* __restrict__ d_piv1, const int32_t* __restrict__ d_piv2,
    uint32_t* __restrict__ hist_out, int R) {
  if ((int)(*d_n_cand) <= max_cand) return;
  const int32_t p1 = *d_piv1;
  if (p1 < 0) return;
  int32_t p2 = 0;
  if constexpr (LEVEL == 3) {
    p2 = *d_piv2;
    if (p2 < 0) return;
  }
  __shared__ __half s_cos[64];
  __shared__ __half s_sin[64];
  const int tid = threadIdx.x;
  const int h = tid >> 4;
  const int dl = tid & 15;
  const int d0 = dl * 4;
  const int h_base = h * 128;
  const float4 lo_lo = *(const float4*)(k_lo + h_base + d0);
  const float4 lo_hi = *(const float4*)(k_lo + h_base + 64 + d0);
  const float4 hi_lo = *(const float4*)(k_hi + h_base + d0);
  const float4 hi_hi = *(const float4*)(k_hi + h_base + 64 + d0);
  const float vlo_a[4] = {lo_lo.x, lo_lo.y, lo_lo.z, lo_lo.w};
  const float vlo_b[4] = {lo_hi.x, lo_hi.y, lo_hi.z, lo_hi.w};
  const float vhi_a[4] = {hi_lo.x, hi_lo.y, hi_lo.z, hi_lo.w};
  const float vhi_b[4] = {hi_hi.x, hi_hi.y, hi_hi.z, hi_hi.w};

  for (int r = blockIdx.x; r < R; r += gridDim.x) {
    const int t = r + 1;
    if (tid < 16) {
      *(uint2*)(s_cos + tid * 4) = *(const uint2*)(cos_tbl + (size_t)t * 128 + tid * 4);
      *(uint2*)(s_sin + tid * 4) = *(const uint2*)(sin_tbl + (size_t)t * 128 + tid * 4);
    }
    __syncthreads();
    const __half* kp = k_in + (long)h * sKh + (long)t * sKt;
    const uint2 raw_a = *(const uint2*)(kp + d0);
    const uint2 raw_b = *(const uint2*)(kp + 64 + d0);
    const __half* ha = (const __half*)&raw_a;
    const __half* hb = (const __half*)&raw_b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y0 = __half2float(ha[i]);
      const float y1 = __half2float(hb[i]);
      const float cc = __half2float(s_cos[d0 + i]);
      const float ss = __half2float(s_sin[d0 + i]);
      float p0, p1_v;
      kv4_inv_rope(y0, y1, cc, ss, p0, p1_v);
      const float e0 = fmaxf(p0 - vhi_a[i], vlo_a[i] - p0);
      if (e0 > 0.0f) {
        const uint32_t u = __float_as_uint(e0);
        if constexpr (LEVEL == 2) {
          if ((int32_t)(u >> 21) == p1) atomicAdd(&hist_out[(u >> 11) & 1023u], 1u);
        } else {
          if ((int32_t)(u >> 21) == p1 && (int32_t)((u >> 11) & 1023u) == p2) atomicAdd(&hist_out[u & 2047u], 1u);
        }
      }
      const float e1 = fmaxf(p1_v - vhi_b[i], vlo_b[i] - p1_v);
      if (e1 > 0.0f) {
        const uint32_t u = __float_as_uint(e1);
        if constexpr (LEVEL == 2) {
          if ((int32_t)(u >> 21) == p1) atomicAdd(&hist_out[(u >> 11) & 1023u], 1u);
        } else {
          if ((int32_t)(u >> 21) == p1 && (int32_t)((u >> 11) & 1023u) == p2) atomicAdd(&hist_out[u & 2047u], 1u);
        }
      }
    }
    __syncthreads();
  }
}

// Fast-path count khead_cnt[r, h] from candidate buffer (packed 4x uint8 in uint32_t, max 128 per head so never overflows byte!)
__global__ __launch_bounds__(256) void kvp_count_cand_k(
    const uint32_t* __restrict__ cand_err, const uint32_t* __restrict__ cand_rc,
    const uint32_t* __restrict__ d_n_cand, int max_cand,
    const uint32_t* __restrict__ d_thr_u,
    uint32_t* __restrict__ khead_cnt_u32) {
  const uint32_t n = *d_n_cand;
  if ((int)n > max_cand) return;
  const uint32_t thr_u = *d_thr_u;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    if (cand_err[i] > thr_u) {
      const uint32_t rc = cand_rc[i];
      const uint32_t r = rc >> 10;
      const uint32_t h = (rc >> 7) & 7u;
      atomicAdd(&khead_cnt_u32[r * 2 + (h >> 2)], 1u << ((h & 3u) * 8u));
    }
  }
}

// Overflow fallback count khead_cnt directly over k_in
__global__ __launch_bounds__(128) void kvp_count_fallback_k(
    const __half* __restrict__ k_in, long sKh, long sKt,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const float* __restrict__ k_lo, const float* __restrict__ k_hi,
    const uint32_t* __restrict__ d_n_cand, int max_cand,
    const uint32_t* __restrict__ d_thr_u,
    uint8_t* __restrict__ khead_cnt, int R) {
  if ((int)(*d_n_cand) <= max_cand) return;
  const uint32_t thr_u = *d_thr_u;
  __shared__ __half s_cos[64];
  __shared__ __half s_sin[64];
  const int tid = threadIdx.x;
  const int h = tid >> 4;
  const int dl = tid & 15;
  const int d0 = dl * 4;
  const int h_base = h * 128;
  const float4 lo_lo = *(const float4*)(k_lo + h_base + d0);
  const float4 lo_hi = *(const float4*)(k_lo + h_base + 64 + d0);
  const float4 hi_lo = *(const float4*)(k_hi + h_base + d0);
  const float4 hi_hi = *(const float4*)(k_hi + h_base + 64 + d0);
  const float vlo_a[4] = {lo_lo.x, lo_lo.y, lo_lo.z, lo_lo.w};
  const float vlo_b[4] = {lo_hi.x, lo_hi.y, lo_hi.z, lo_hi.w};
  const float vhi_a[4] = {hi_lo.x, hi_lo.y, hi_lo.z, hi_lo.w};
  const float vhi_b[4] = {hi_hi.x, hi_hi.y, hi_hi.z, hi_hi.w};

  for (int r = blockIdx.x; r < R; r += gridDim.x) {
    const int t = r + 1;
    if (tid < 16) {
      *(uint2*)(s_cos + tid * 4) = *(const uint2*)(cos_tbl + (size_t)t * 128 + tid * 4);
      *(uint2*)(s_sin + tid * 4) = *(const uint2*)(sin_tbl + (size_t)t * 128 + tid * 4);
    }
    __syncthreads();
    const __half* kp = k_in + (long)h * sKh + (long)t * sKt;
    const uint2 raw_a = *(const uint2*)(kp + d0);
    const uint2 raw_b = *(const uint2*)(kp + 64 + d0);
    const __half* ha = (const __half*)&raw_a;
    const __half* hb = (const __half*)&raw_b;
    int cnt = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y0 = __half2float(ha[i]);
      const float y1 = __half2float(hb[i]);
      const float cc = __half2float(s_cos[d0 + i]);
      const float ss = __half2float(s_sin[d0 + i]);
      float p0, p1_v;
      kv4_inv_rope(y0, y1, cc, ss, p0, p1_v);
      const float e0 = fmaxf(p0 - vhi_a[i], vlo_a[i] - p0);
      const float e1 = fmaxf(p1_v - vhi_b[i], vlo_b[i] - p1_v);
      if (e0 > 0.0f && __float_as_uint(e0) > thr_u) ++cnt;
      if (e1 > 0.0f && __float_as_uint(e1) > thr_u) ++cnt;
    }
    // Sum cnt across the 16 lanes of head h
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) cnt += __shfl_xor(cnt, off);
    if (dl == 0) khead_cnt[(size_t)r * 8 + h] = (uint8_t)cnt;
    __syncthreads();
  }
}

// 3-stage GPU exclusive prefix sum: khead_cnt[R, 8] -> kcnt[R] (int16) + krow_off[R] (int32)
__global__ __launch_bounds__(256) void kvp_scan_blk_k(
    const uint8_t* __restrict__ khead_cnt, int16_t* __restrict__ kcnt,
    int32_t* __restrict__ krow_off, int32_t* __restrict__ blk_sums, int R) {
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  const int r = blockIdx.x * 256 + t;
  int v = 0;
  if (r < R) {
    const uint64_t hc8 = *(const uint64_t*)(khead_cnt + (size_t)r * 8);
    uint64_t s = (hc8 & 0x00FF00FF00FF00FFULL) + ((hc8 >> 8) & 0x00FF00FF00FF00FFULL);
    s = (s & 0x0000FFFF0000FFFFULL) + ((s >> 16) & 0x0000FFFF0000FFFFULL);
    v = (int)((s + (s >> 32)) & 0xFFFFULL);
    kcnt[r] = (int16_t)v;
  }
  int inc = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int ov = __shfl_up(inc, off);
    if (lane >= off) inc += ov;
  }
  __shared__ int s_wsum[8];
  if (lane == 31) s_wsum[wv] = inc;
  __syncthreads();
  if (wv == 0 && lane < 8) {
    int wv_s = s_wsum[lane];
    int winc = wv_s;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int ov = __shfl_up(winc, off);
      if (lane >= off) winc += ov;
    }
    s_wsum[lane] = winc - wv_s;
    if (lane == 7) blk_sums[blockIdx.x] = winc;
  }
  __syncthreads();
  if (r < R) krow_off[r] = (inc - v) + s_wsum[wv];
}

__global__ __launch_bounds__(256) void kvp_scan_top_k(int32_t* __restrict__ blk_sums, int n_blk) {
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wv = t >> 5;
  int v = (t < n_blk) ? blk_sums[t] : 0;
  int inc = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int ov = __shfl_up(inc, off);
    if (lane >= off) inc += ov;
  }
  __shared__ int s_wsum[8];
  if (lane == 31) s_wsum[wv] = inc;
  __syncthreads();
  if (wv == 0 && lane < 8) {
    int wv_s = s_wsum[lane];
    int winc = wv_s;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int ov = __shfl_up(winc, off);
      if (lane >= off) winc += ov;
    }
    s_wsum[lane] = winc - wv_s;
  }
  __syncthreads();
  if (t < n_blk) blk_sums[t] = (inc - v) + s_wsum[wv];
}

__global__ __launch_bounds__(256) void kvp_scan_add_k(
    int32_t* __restrict__ krow_off, const int32_t* __restrict__ blk_sums, int R) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r < R) krow_off[r] += blk_sums[blockIdx.x];
}

// Fast-path scatter from candidate buffer into kval / kcol ordered by (r, h)
__global__ __launch_bounds__(256) void kvp_scatter_cand_k(
    const uint32_t* __restrict__ cand_err, const uint32_t* __restrict__ cand_rc,
    const float* __restrict__ cand_dk,
    const uint32_t* __restrict__ d_n_cand, int max_cand,
    const uint32_t* __restrict__ d_thr_u,
    const uint8_t* __restrict__ khead_cnt, const int32_t* __restrict__ krow_off,
    uint32_t* __restrict__ head_cur_u32,
    float* __restrict__ kval, int16_t* __restrict__ kcol, int cap) {
  const uint32_t n = *d_n_cand;
  if ((int)n > max_cand) return;
  const uint32_t thr_u = *d_thr_u;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    if (cand_err[i] > thr_u) {
      const uint32_t rc = cand_rc[i];
      const uint32_t r = rc >> 10;
      const uint32_t c = rc & 1023u;
      const uint32_t h = c >> 7;
      const uint64_t hc8 = *(const uint64_t*)(khead_cnt + (size_t)r * 8);
      const uint64_t h_mask = (h == 0u) ? 0ULL : ((1ULL << (h * 8u)) - 1ULL);
      uint64_t lo = hc8 & h_mask;
      lo = (lo & 0x00FF00FF00FF00FFULL) + ((lo >> 8) & 0x00FF00FF00FF00FFULL);
      lo = (lo & 0x0000FFFF0000FFFFULL) + ((lo >> 16) & 0x0000FFFF0000FFFFULL);
      const int h_off = (int)((lo + (lo >> 32)) & 0xFFFFULL);
      const uint32_t shift = (h & 3u) * 8u;
      const uint32_t prev_w = atomicAdd(&head_cur_u32[r * 2 + (h >> 2)], 1u << shift);
      const int loc = (int)((prev_w >> shift) & 0xFFu);
      const int slot = krow_off[r] + h_off + loc;
      if (slot < cap) {
        kval[slot] = cand_dk[i];
        kcol[slot] = (int16_t)c;
      }
    }
  }
}

// Overflow fallback scatter directly over k_in
__global__ __launch_bounds__(128) void kvp_scatter_fallback_k(
    const __half* __restrict__ k_in, long sKh, long sKt,
    const __half* __restrict__ cos_tbl, const __half* __restrict__ sin_tbl,
    const float* __restrict__ k_lo, const float* __restrict__ k_hi,
    const float* __restrict__ k_c, const float* __restrict__ k_s,
    const float* __restrict__ lvk, const float* __restrict__ mk,
    const uint32_t* __restrict__ d_n_cand, int max_cand,
    const uint32_t* __restrict__ d_thr_u,
    const uint8_t* __restrict__ khead_cnt, const int32_t* __restrict__ krow_off,
    uint32_t* __restrict__ head_cur_u32,
    float* __restrict__ kval, int16_t* __restrict__ kcol, int R, int cap) {
  if ((int)(*d_n_cand) <= max_cand) return;
  const uint32_t thr_u = *d_thr_u;
  __shared__ float s_mk[15];
  __shared__ _Float16 s_lvk16[16];
  __shared__ __half s_cos[64];
  __shared__ __half s_sin[64];
  const int tid = threadIdx.x;
  if (tid < 15) s_mk[tid] = mk[tid];
  if (tid < 16) s_lvk16[tid] = (_Float16)lvk[tid];
  __syncthreads();

  const int h = tid >> 4;
  const int dl = tid & 15;
  const int d0 = dl * 4;
  const int h_base = h * 128;
  const float4 lo_lo = *(const float4*)(k_lo + h_base + d0);
  const float4 lo_hi = *(const float4*)(k_lo + h_base + 64 + d0);
  const float4 hi_lo = *(const float4*)(k_hi + h_base + d0);
  const float4 hi_hi = *(const float4*)(k_hi + h_base + 64 + d0);
  const float4 c_lo  = *(const float4*)(k_c  + h_base + d0);
  const float4 c_hi  = *(const float4*)(k_c  + h_base + 64 + d0);
  const float4 s_lo  = *(const float4*)(k_s  + h_base + d0);
  const float4 s_hi  = *(const float4*)(k_s  + h_base + 64 + d0);
  const float vlo_a[4] = {lo_lo.x, lo_lo.y, lo_lo.z, lo_lo.w};
  const float vlo_b[4] = {lo_hi.x, lo_hi.y, lo_hi.z, lo_hi.w};
  const float vhi_a[4] = {hi_lo.x, hi_lo.y, hi_lo.z, hi_lo.w};
  const float vhi_b[4] = {hi_hi.x, hi_hi.y, hi_hi.z, hi_hi.w};
  const float vc_a[4]  = {c_lo.x, c_lo.y, c_lo.z, c_lo.w};
  const float vc_b[4]  = {c_hi.x, c_hi.y, c_hi.z, c_hi.w};
  const float vs_a[4]  = {s_lo.x, s_lo.y, s_lo.z, s_lo.w};
  const float vs_b[4]  = {s_hi.x, s_hi.y, s_hi.z, s_hi.w};
  const _Float16 kc16_a[4] = {(_Float16)vc_a[0], (_Float16)vc_a[1], (_Float16)vc_a[2], (_Float16)vc_a[3]};
  const _Float16 kc16_b[4] = {(_Float16)vc_b[0], (_Float16)vc_b[1], (_Float16)vc_b[2], (_Float16)vc_b[3]};
  const _Float16 ks16_a[4] = {(_Float16)vs_a[0], (_Float16)vs_a[1], (_Float16)vs_a[2], (_Float16)vs_a[3]};
  const _Float16 ks16_b[4] = {(_Float16)vs_b[0], (_Float16)vs_b[1], (_Float16)vs_b[2], (_Float16)vs_b[3]};
  const uint64_t h_mask = (h == 0) ? 0ULL : ((1ULL << (h * 8)) - 1ULL);
  const uint32_t shift = (h & 3) * 8;

  for (int r = blockIdx.x; r < R; r += gridDim.x) {
    const int t = r + 1;
    if (tid < 16) {
      *(uint2*)(s_cos + tid * 4) = *(const uint2*)(cos_tbl + (size_t)t * 128 + tid * 4);
      *(uint2*)(s_sin + tid * 4) = *(const uint2*)(sin_tbl + (size_t)t * 128 + tid * 4);
    }
    __syncthreads();
    const __half* kp = k_in + (long)h * sKh + (long)t * sKt;
    const uint2 raw_a = *(const uint2*)(kp + d0);
    const uint2 raw_b = *(const uint2*)(kp + 64 + d0);
    const __half* ha = (const __half*)&raw_a;
    const __half* hb = (const __half*)&raw_b;
    const uint64_t hc8 = *(const uint64_t*)(khead_cnt + (size_t)r * 8);
    if (((hc8 >> (h * 8)) & 0xFFu) != 0u) {
      uint64_t lo = hc8 & h_mask;
      lo = (lo & 0x00FF00FF00FF00FFULL) + ((lo >> 8) & 0x00FF00FF00FF00FFULL);
      lo = (lo & 0x0000FFFF0000FFFFULL) + ((lo >> 16) & 0x0000FFFF0000FFFFULL);
      const int base_off = krow_off[r] + (int)((lo + (lo >> 32)) & 0xFFFFULL);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float y0 = __half2float(ha[i]);
        const float y1 = __half2float(hb[i]);
        const float cc = __half2float(s_cos[d0 + i]);
        const float ss = __half2float(s_sin[d0 + i]);
        float p0, p1_v;
        kv4_inv_rope(y0, y1, cc, ss, p0, p1_v);
        const float e0 = fmaxf(p0 - vhi_a[i], vlo_a[i] - p0);
        if (e0 > 0.0f && __float_as_uint(e0) > thr_u) {
          const float xn0 = fminf(fmaxf((p0 - vc_a[i]) / vs_a[i], -1.0f), 1.0f);
          const uint32_t code0 = bucketize15(xn0, s_mk);
          const _Float16 dq0 = kv4_f16_fma(s_lvk16[code0], ks16_a[i], kc16_a[i]);
          const uint32_t prev_w = atomicAdd(&head_cur_u32[r * 2 + (h >> 2)], 1u << shift);
          const int slot = base_off + (int)((prev_w >> shift) & 0xFFu);
          if (slot < cap) {
            kval[slot] = p0 - (float)dq0;
            kcol[slot] = (int16_t)(h_base + d0 + i);
          }
        }
        const float e1 = fmaxf(p1_v - vhi_b[i], vlo_b[i] - p1_v);
        if (e1 > 0.0f && __float_as_uint(e1) > thr_u) {
          const float xn1 = fminf(fmaxf((p1_v - vc_b[i]) / vs_b[i], -1.0f), 1.0f);
          const uint32_t code1 = bucketize15(xn1, s_mk);
          const _Float16 dq1 = kv4_f16_fma(s_lvk16[code1], ks16_b[i], kc16_b[i]);
          const uint32_t prev_w = atomicAdd(&head_cur_u32[r * 2 + (h >> 2)], 1u << shift);
          const int slot = base_off + (int)((prev_w >> shift) & 0xFFu);
          if (slot < cap) {
            kval[slot] = p1_v - (float)dq1;
            kcol[slot] = (int16_t)(h_base + 64 + d0 + i);
          }
        }
      }
    }
    __syncthreads();
  }
}

// Deterministic per-(r, h) ascending-kcol sort (eliminates atomic arrival nondeterminism; avg kcnt ~1.3, max 128)
__global__ __launch_bounds__(256) void kvp_sort_kout_k(
    const uint8_t* __restrict__ khead_cnt, const int32_t* __restrict__ krow_off,
    float* __restrict__ kval, int16_t* __restrict__ kcol, int R, int cap) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = R * 8;
  if (idx >= total) return;
  const int r = idx >> 3;
  const int h = idx & 7;
  const uint64_t hc8 = *(const uint64_t*)(khead_cnt + (size_t)r * 8);
  const int kcnt = (int)((hc8 >> (h * 8)) & 0xFFu);
  if (kcnt <= 1) return;
  const uint64_t h_mask = (h == 0) ? 0ULL : ((1ULL << (h * 8)) - 1ULL);
  uint64_t lo = hc8 & h_mask;
  lo = (lo & 0x00FF00FF00FF00FFULL) + ((lo >> 8) & 0x00FF00FF00FF00FFULL);
  lo = (lo & 0x0000FFFF0000FFFFULL) + ((lo >> 16) & 0x0000FFFF0000FFFFULL);
  const int base = krow_off[r] + (int)((lo + (lo >> 32)) & 0xFFFFULL);
  const int n_seg = min(kcnt, cap - base);
  if (n_seg <= 1) return;
  for (int i = 1; i < n_seg; ++i) {
    const int16_t kc = kcol[base + i];
    const float kv = kval[base + i];
    int j = i - 1;
    while (j >= 0 && kcol[base + j] > kc) {
      kcol[base + j + 1] = kcol[base + j];
      kval[base + j + 1] = kval[base + j];
      --j;
    }
    kcol[base + j + 1] = kc;
    kval[base + j + 1] = kv;
  }
}

// Single-pass V-pack: 1 block of 256 threads (8 waves = 8 heads, 32 lanes x 4 dims) per token.
// Exact top-(n_vout+1) / bottom-(n_vout+1), exact fp16 (vlo, vhi) in vmm, coalesced vc/vsv/vsp.
#define VPACK_MAX_K 17

__global__ __launch_bounds__(256) void kvp_v_pack_k(
    const __half* __restrict__ v_in, long sVh, long sVt,
    const float* __restrict__ lvv, const float* __restrict__ mv,
    uint8_t* __restrict__ vc_out, __half* __restrict__ vmm_out,
    __half* __restrict__ vsv_out, int16_t* __restrict__ vsp_out,
    int R, int n_vout) {
  __shared__ float s_mv[15];
  __shared__ float s_lvv[16];
  __shared__ float s_hi_v[8 * VPACK_MAX_K];
  __shared__ int s_hi_i[8 * VPACK_MAX_K];
  __shared__ float s_lo_v[8 * VPACK_MAX_K];
  __shared__ int s_lo_i[8 * VPACK_MAX_K];
  __shared__ float s_top_v[VPACK_MAX_K];
  __shared__ int s_top_i[VPACK_MAX_K];
  __shared__ float s_bot_v[VPACK_MAX_K];
  __shared__ int s_bot_i[VPACK_MAX_K];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..7 == head h
  const int lane = tid & 31;   // 0..31 -> d0 = lane * 4
  const int d0 = lane * 4;
  const int c0 = wave * 128 + d0;
  if (tid < 15) s_mv[tid] = mv[tid];
  if (tid < 16) s_lvv[tid] = lvv[tid];
  __syncthreads();

  const int K = n_vout + 1;
  const int S = 2 * n_vout;

  for (int r = blockIdx.x; r < R; r += gridDim.x) {
    const int t = r + 1;
    const uint2 raw = *(const uint2*)(v_in + (long)wave * sVh + (long)t * sVt + d0);
    const __half* hv = (const __half*)&raw;
    const float x[4] = {__half2float(hv[0]), __half2float(hv[1]), __half2float(hv[2]), __half2float(hv[3])};

    if (n_vout == 0) {
      float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
      float mn = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off));
        mn = fminf(mn, __shfl_xor(mn, off));
      }
      if (lane == 0) { s_hi_v[wave] = mx; s_lo_v[wave] = mn; }
      __syncthreads();
      if (wave == 0 && lane < 8) {
        float bmx = s_hi_v[lane], bmn = s_lo_v[lane];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          bmx = fmaxf(bmx, __shfl_xor(bmx, off));
          bmn = fminf(bmn, __shfl_xor(bmn, off));
        }
        if (lane == 0) { s_top_v[0] = bmx; s_bot_v[0] = bmn; }
      }
      __syncthreads();
    } else {
      // Per-wave top-K and bottom-K
      uint32_t used_hi = 0u, used_lo = 0u;
      for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 1024;
        int bm = -1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (!(used_hi & (1u << m))) {
            const int idx = c0 + m;
            if (x[m] > bv || (x[m] == bv && idx < bi)) { bv = x[m]; bi = idx; bm = m; }
          }
        }
        float wv = bv; int wi = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = __shfl_xor(wv, off);
          int oi = __shfl_xor(wi, off);
          if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (bi == wi && bm >= 0) used_hi |= (1u << bm);
        if (lane == 0) {
          s_hi_v[wave * K + k] = wv;
          s_hi_i[wave * K + k] = wi;
        }
      }
      for (int k = 0; k < K; ++k) {
        float bv = INFINITY;
        int bi = 1024;
        int bm = -1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (!(used_lo & (1u << m))) {
            const int idx = c0 + m;
            if (x[m] < bv || (x[m] == bv && idx < bi)) { bv = x[m]; bi = idx; bm = m; }
          }
        }
        float wv = bv; int wi = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = __shfl_xor(wv, off);
          int oi = __shfl_xor(wi, off);
          if (ov < wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (bi == wi && bm >= 0) used_lo |= (1u << bm);
        if (lane == 0) {
          s_lo_v[wave * K + k] = wv;
          s_lo_i[wave * K + k] = wi;
        }
      }
      __syncthreads();

      // Wave 0 selects global top-K and bottom-K from 8*K wave candidates (8*K <= 136 -> <= 5 per lane)
      if (wave == 0) {
        const int tot = 8 * K;
        uint32_t uhi = 0u, ulo = 0u;
        for (int k = 0; k < K; ++k) {
          float bv = -INFINITY; int bi = 1024; int bp = -1;
          for (int p = 0; lane + p * 32 < tot; ++p) {
            if (!(uhi & (1u << p))) {
              const int pos = lane + p * 32;
              const float v = s_hi_v[pos];
              const int id = s_hi_i[pos];
              if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = p; }
            }
          }
          float wv = bv; int wi = bi;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off);
            int oi = __shfl_xor(wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
          }
          if (bi == wi && bp >= 0) uhi |= (1u << bp);
          if (lane == 0) { s_top_v[k] = wv; s_top_i[k] = wi; }
        }
        for (int k = 0; k < K; ++k) {
          float bv = INFINITY; int bi = 1024; int bp = -1;
          for (int p = 0; lane + p * 32 < tot; ++p) {
            if (!(ulo & (1u << p))) {
              const int pos = lane + p * 32;
              const float v = s_lo_v[pos];
              const int id = s_lo_i[pos];
              if (v < bv || (v == bv && id < bi)) { bv = v; bi = id; bp = p; }
            }
          }
          float wv = bv; int wi = bi;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off);
            int oi = __shfl_xor(wi, off);
            if (ov < wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
          }
          if (bi == wi && bp >= 0) ulo |= (1u << bp);
          if (lane == 0) { s_bot_v[k] = wv; s_bot_i[k] = wi; }
        }
      }
      __syncthreads();
    }

    const float vhi = s_top_v[n_vout];
    const float vlo = s_bot_v[n_vout];
    if (tid == 0) {
      vmm_out[(size_t)r * 2 + 0] = __float2half(vlo);
      vmm_out[(size_t)r * 2 + 1] = __float2half(vhi);
    }
    const float vcn = (vlo + vhi) * 0.5f;
    const float vsc = fmaxf((vhi - vlo) * 0.5f, 1e-6f);

    uint32_t c[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float xn = fminf(fmaxf((x[m] - vcn) / vsc, -1.0f), 1.0f);
      c[m] = bucketize15(xn, s_mv);
    }
    const uint16_t packed2 = (uint16_t)((c[0] | (c[1] << 4)) | ((c[2] | (c[3] << 4)) << 8));
    *(uint16_t*)(vc_out + (size_t)r * 512 + (size_t)wave * 64 + lane * 2) = packed2;

    if (S > 0 && tid < S) {
      const bool is_hi = (tid < n_vout);
      const float val = is_hi ? s_top_v[tid] : s_bot_v[tid - n_vout];
      const int idx = is_hi ? s_top_i[tid] : s_bot_i[tid - n_vout];
      const bool is_out = (val > vhi) || (val < vlo);
      __half out_v;
      if (is_out) {
        out_v = __float2half(val);
      } else {
        const float xn = fminf(fmaxf((val - vcn) / vsc, -1.0f), 1.0f);
        const uint32_t code = bucketize15(xn, s_mv);
        out_v = __float2half(s_lvv[code] * vsc + vcn);
      }
      vsv_out[(size_t)r * S + tid] = out_v;
      vsp_out[(size_t)r * S + tid] = (int16_t)idx;
    }
    __syncthreads();
  }
}

extern "C" {

int kvp_pack_layer(
    const void* k_in, long sKh, long sKt,
    const void* v_in, long sVh, long sVt,
    const void* cos_tbl, const void* sin_tbl,
    const void* k_lo, const void* k_hi, const void* k_c, const void* k_s,
    const void* lvk, const void* mk, const void* lvv, const void* mv,
    void* k0, void* v0, void* kc, void* vc, void* vmm,
    void* vsv, void* vsp,
    void* kcnt, void* krow_off, void* khead_cnt, void* kval, void* kcol,
    void* scratch_u8, int max_cand,
    int R, int cap, int n_vout, int has_kout, int per_prompt, void* st) {
  hipStream_t s = (hipStream_t)st;

  // Token 0 copy
  hipLaunchKernelGGL(kvp_copy_tok0_k, dim3(1), dim3(256), 0, s,
                     (const __half*)k_in, (const __half*)v_in, (__half*)k0, (__half*)v0, sKh, sVh);

  if (R <= 0) return (int)hipGetLastError();

  const int k_blocks = R < 512 ? R : 512;
  const int v_blocks = R < 512 ? R : 512;

  if (!has_kout) {
    hipLaunchKernelGGL((kvp_k_pass1_k<false, false>), dim3(k_blocks), dim3(128), 0, s,
                       (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                       (const float*)k_lo, (const float*)k_hi, (const float*)k_c, (const float*)k_s,
                       (const float*)lvk, (const float*)mk, (uint8_t*)kc,
                       nullptr, nullptr, nullptr, nullptr, nullptr, R, 0);
  } else {
    // Partition scratch_u8 (all 256B aligned):
    //   [0]      hist1[1024]   (4096 B)
    //   [4096]   hist2[1024]   (4096 B)
    //   [8192]   hist3[2048]   (8192 B)
    //   [16384]  meta[16] u32  (256 B): [0]=n_cand, [1]=target, [2]=piv1, [3]=rem1, [4]=piv2, [5]=rem2, [6]=piv3, [7]=rem3, [8]=thr_u
    //   [16640]  blk_sums[256] (1024 B)
    //   [17664]  head_cur[2*R] (align256(R*8))
    //   [cand0]  cand_err[max_cand] (4*max_cand)
    //   [cand1]  cand_rc[max_cand]  (4*max_cand)
    //   [cand2]  cand_dk[max_cand]  (4*max_cand)
    uint8_t* base = (uint8_t*)scratch_u8;
    uint32_t* hist1 = (uint32_t*)(base + 0);
    uint32_t* hist2 = (uint32_t*)(base + 4096);
    uint32_t* hist3 = (uint32_t*)(base + 8192);
    uint32_t* meta  = (uint32_t*)(base + 16384);
    int32_t* blk_sums = (int32_t*)(base + 16640);
    const size_t cur_bytes = ((size_t)R * 8 + 255) & ~(size_t)255;
    uint32_t* head_cur = (uint32_t*)(base + 17664);
    const size_t cand_off = 17664 + cur_bytes;
    const size_t cand_bytes = ((size_t)max_cand * 4 + 255) & ~(size_t)255;
    uint32_t* cand_err = (uint32_t*)(base + cand_off);
    uint32_t* cand_rc  = (uint32_t*)(base + cand_off + cand_bytes);
    float*    cand_dk  = (float*)(base + cand_off + 2 * cand_bytes);

    // Zero hist1+hist2+hist3+meta+blk_sums+head_cur and khead_cnt
    hipMemsetAsync(base, 0, cand_off, s);
    hipMemsetAsync(khead_cnt, 0, (size_t)R * 8, s);

    uint32_t* d_n_cand = &meta[0];
    uint32_t* d_target = &meta[1];
    int32_t*  d_piv1   = (int32_t*)&meta[2];
    uint32_t* d_rem1   = &meta[3];
    int32_t*  d_piv2   = (int32_t*)&meta[4];
    uint32_t* d_rem2   = &meta[5];
    int32_t*  d_piv3   = (int32_t*)&meta[6];
    uint32_t* d_rem3   = &meta[7];
    uint32_t* d_thr_u  = &meta[8];

    if (per_prompt) {
      const uint32_t target_val = (uint32_t)(cap + 1);
      hipLaunchKernelGGL((kvp_k_pass1_k<true, true>), dim3(k_blocks), dim3(128), 0, s,
                         (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                         (const float*)k_lo, (const float*)k_hi, (const float*)k_c, (const float*)k_s,
                         (const float*)lvk, (const float*)mk, (uint8_t*)kc,
                         hist1, d_n_cand, cand_err, cand_rc, cand_dk, R, max_cand);
      hipLaunchKernelGGL(kvp_find_pivot_k, dim3(1), dim3(64), 0, s,
                         hist1, 1024, nullptr, target_val, d_piv1, d_rem1, nullptr);
      hipLaunchKernelGGL((kvp_hist_cand_k<2>), dim3(128), dim3(256), 0, s,
                         cand_err, d_n_cand, max_cand, d_piv1, d_piv2, hist2);
      hipLaunchKernelGGL((kvp_hist_fallback_k<2>), dim3(k_blocks), dim3(128), 0, s,
                         (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                         (const float*)k_lo, (const float*)k_hi, d_n_cand, max_cand, d_piv1, d_piv2, hist2, R);
      hipLaunchKernelGGL(kvp_find_pivot_k, dim3(1), dim3(64), 0, s,
                         hist2, 1024, d_rem1, 0u, d_piv2, d_rem2, d_piv1);
      hipLaunchKernelGGL((kvp_hist_cand_k<3>), dim3(128), dim3(256), 0, s,
                         cand_err, d_n_cand, max_cand, d_piv1, d_piv2, hist3);
      hipLaunchKernelGGL((kvp_hist_fallback_k<3>), dim3(k_blocks), dim3(128), 0, s,
                         (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                         (const float*)k_lo, (const float*)k_hi, d_n_cand, max_cand, d_piv1, d_piv2, hist3, R);
      hipLaunchKernelGGL(kvp_find_pivot_k, dim3(1), dim3(64), 0, s,
                         hist3, 2048, d_rem2, 0u, d_piv3, d_rem3, d_piv2);
      hipLaunchKernelGGL(kvp_set_thr_k, dim3(1), dim3(32), 0, s, d_piv1, d_piv2, d_piv3, d_thr_u);
    } else {
      // Non-per-prompt: thr_u stays 0 (already zeroed by hipMemsetAsync)
      hipLaunchKernelGGL((kvp_k_pass1_k<true, false>), dim3(k_blocks), dim3(128), 0, s,
                         (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                         (const float*)k_lo, (const float*)k_hi, (const float*)k_c, (const float*)k_s,
                         (const float*)lvk, (const float*)mk, (uint8_t*)kc,
                         hist1, d_n_cand, cand_err, cand_rc, cand_dk, R, max_cand);
    }

    // Count khead_cnt
    hipLaunchKernelGGL(kvp_count_cand_k, dim3(128), dim3(256), 0, s,
                       cand_err, cand_rc, d_n_cand, max_cand, d_thr_u, (uint32_t*)khead_cnt);
    hipLaunchKernelGGL(kvp_count_fallback_k, dim3(k_blocks), dim3(128), 0, s,
                       (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                       (const float*)k_lo, (const float*)k_hi, d_n_cand, max_cand, d_thr_u,
                       (uint8_t*)khead_cnt, R);

    // Prefix sum khead_cnt -> kcnt + krow_off (supports R <= 65536)
    const int n_scan_blk = (R + 255) / 256;
    hipLaunchKernelGGL(kvp_scan_blk_k, dim3(n_scan_blk), dim3(256), 0, s,
                       (const uint8_t*)khead_cnt, (int16_t*)kcnt, (int32_t*)krow_off, blk_sums, R);
    if (n_scan_blk > 1) {
      hipLaunchKernelGGL(kvp_scan_top_k, dim3(1), dim3(256), 0, s, blk_sums, n_scan_blk);
      hipLaunchKernelGGL(kvp_scan_add_k, dim3(n_scan_blk), dim3(256), 0, s, (int32_t*)krow_off, blk_sums, R);
    }

    // Scatter into kval / kcol
    hipLaunchKernelGGL(kvp_scatter_cand_k, dim3(128), dim3(256), 0, s,
                       cand_err, cand_rc, cand_dk, d_n_cand, max_cand, d_thr_u,
                       (const uint8_t*)khead_cnt, (const int32_t*)krow_off, head_cur,
                       (float*)kval, (int16_t*)kcol, cap);
    hipLaunchKernelGGL(kvp_scatter_fallback_k, dim3(k_blocks), dim3(128), 0, s,
                       (const __half*)k_in, sKh, sKt, (const __half*)cos_tbl, (const __half*)sin_tbl,
                       (const float*)k_lo, (const float*)k_hi, (const float*)k_c, (const float*)k_s,
                       (const float*)lvk, (const float*)mk, d_n_cand, max_cand, d_thr_u,
                       (const uint8_t*)khead_cnt, (const int32_t*)krow_off, head_cur,
                       (float*)kval, (int16_t*)kcol, R, cap);
    const int sort_blocks = (R * 8 + 255) / 256;
    if (sort_blocks > 0) {
      hipLaunchKernelGGL(kvp_sort_kout_k, dim3(sort_blocks), dim3(256), 0, s,
                         (const uint8_t*)khead_cnt, (const int32_t*)krow_off,
                         (float*)kval, (int16_t*)kcol, R, cap);
    }
  }

  // Single-pass V-pack
  hipLaunchKernelGGL(kvp_v_pack_k, dim3(v_blocks), dim3(256), 0, s,
                     (const __half*)v_in, sVh, sVt, (const float*)lvv, (const float*)mv,
                     (uint8_t*)vc, (__half*)vmm, (__half*)vsv, (int16_t*)vsp, R, n_vout);

  return (int)hipGetLastError();
}

}  // extern "C"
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
        key = hashlib.sha256((_KV_PACK_HIP_SRC + "\0" + nk.HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
        d = nk.CACHE / ("kvpack_" + key)
        so = d / "libkv_pack.so"
        if not so.exists():
            d.mkdir(parents=True, exist_ok=True)
            hip_path = d / "kv_pack.hip"
            hip_path.write_text(_KV_PACK_HIP_SRC)
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
            os.close(fd)
            cmd = [nk.HIPCC, *flags, str(hip_path), "-o", tmp]
            cp = subprocess.run(cmd, capture_output=True, text=True)
            if cp.returncode:
                Path(tmp).unlink(missing_ok=True)
                raise RuntimeError(f"hipcc failed ({cp.returncode}): {' '.join(cmd)}\n{cp.stderr[-4000:]}")
            os.replace(tmp, so)
        lb = ctypes.CDLL(str(so))
        vp, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
        lb.kvp_pack_layer.restype = i32
        lb.kvp_pack_layer.argtypes = [
            vp, i64, i64,
            vp, i64, i64,
            vp, vp,
            vp, vp, vp, vp,
            vp, vp, vp, vp,
            vp, vp, vp, vp, vp,
            vp, vp,
            vp, vp, vp, vp, vp,
            vp, i32,
            i32, i32, i32, i32, i32, vp,
        ]
        _lib = lb
        return _lib


def ScratchBytes(r: int, max_cand: int) -> int:
    cur_bytes = ((r * 8) + 255) & ~255
    cand_bytes = ((max_cand * 4) + 255) & ~255
    return 17664 + cur_bytes + 3 * cand_bytes


def PackLayerHip(
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    k_lo: torch.Tensor,
    k_hi: torch.Tensor,
    k_c: torch.Tensor,
    k_s: torch.Tensor,
    lvk: torch.Tensor,
    mk: torch.Tensor,
    lvv: torch.Tensor,
    mv: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    vmm: torch.Tensor,
    vsv: torch.Tensor | None,
    vsp: torch.Tensor | None,
    kcnt: torch.Tensor | None,
    krow_off: torch.Tensor | None,
    khead_cnt: torch.Tensor | None,
    kval: torch.Tensor | None,
    kcol: torch.Tensor | None,
    scratch: torch.Tensor | None,
    max_cand: int,
    n: int,
    cap: int,
    n_vout: int,
    has_kout: bool,
    per_prompt: bool,
) -> None:
    lb = Lib()
    dev = k.device
    st = nk.Stream(dev)
    ptr = lambda t: 0 if t is None else int(t.data_ptr())
    rc = nk.Launch(
        dev,
        lb.kvp_pack_layer,
        k.data_ptr(), int(k.stride(1)), int(k.stride(2)),
        v.data_ptr(), int(v.stride(1)), int(v.stride(2)),
        cos_tbl.data_ptr(), sin_tbl.data_ptr(),
        k_lo.data_ptr(), k_hi.data_ptr(), k_c.data_ptr(), k_s.data_ptr(),
        lvk.data_ptr(), mk.data_ptr(), lvv.data_ptr(), mv.data_ptr(),
        k0.data_ptr(), v0.data_ptr(), kc.data_ptr(), vc.data_ptr(), vmm.data_ptr(),
        ptr(vsv), ptr(vsp),
        ptr(kcnt), ptr(krow_off), ptr(khead_cnt), ptr(kval), ptr(kcol),
        ptr(scratch), int(max_cand),
        int(n - 1), int(cap), int(n_vout), int(bool(has_kout)), int(bool(per_prompt)), st,
    )
    if rc:
        raise RuntimeError(f"kvp_pack_layer failed rc={rc}")
