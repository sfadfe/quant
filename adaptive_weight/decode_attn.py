#!/usr/bin/env python3
"""Single-query (decode, T=1) GQA attention in HIP that reads K/V through their strides.

Split-K ("flash decoding"): one block per C-token chunk, one wave per KV head; each wave
computes scores for its GQ query heads (fp32, log2 domain) and, in one pass over K and V with an
online softmax, (max m, sum l, sum_t p_t V_t) in fp32; a second kernel merges the splits. K/V rows are read once per KV head,
directly from the cache layout (DynamicCache [1, h, L, d] contiguous, or ArenaCache's
token-outermost strided views), so no copy and no repeat_kv.

Hooked through transformers' public AttentionInterface / AttentionMaskInterface registry under
the name "nested_sdpa" (mask = sdpa_mask). Everything that is not batch-1 fp16 T=1 without a mask
(prefill, padding, other dtypes/head dims, NESTED_KERNEL=prefusion, NESTED_ATTN=sdpa) goes to
transformers' sdpa_attention_forward unchanged.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

import nested_kernels as nk

NAME = "nested_sdpa"
ENABLED = os.environ.get("NESTED_ATTN", "fused") == "fused"  # Module global; may be reassigned at runtime // 모듈 전역 변수; 런타임에 재할당될 수 있음
  
_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#define D 128
#ifndef UN
#define UN 4
#endif

// Block = one token chunk, wave h = KV head h (all heads of a token are adjacent in the arena layout); // 블록 = 토큰 청크 1개, 웨이브 h = KV 헤드 h (토큰의 모든 헤드는 arena 레이아웃에서 인접)
// in a wave, lanes 0-15 take even and 16-31 odd tokens, 8 dims (16 B) per lane. One pass over the chunk // 웨이브에서 레인 0-15는 짝수 토큰, 16-31은 홀수 토큰을 담당(레인당 8차원, 16 B); 청크를 한 번 순회하며
// with an online softmax (K and V rows of UN token pairs in flight); the two half-waves merge at the end. // 온라인 softmax 수행(UN개 토큰 쌍의 K/V 행 처리); 끝에서 두 반웨이브를 병합함
template <int GQ>
__global__ __launch_bounds__(512) void dattn_split_k(const __half* __restrict__ q, const __half* __restrict__ K,
    const __half* __restrict__ V, long sKt, long sKh, long sVt, long sVh, int L, int C, float qscale,
    float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp) {
  const int s = blockIdx.x, nkv = blockDim.x >> 5, nq = nkv * GQ;
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, dl = lane & 15, par = lane >> 4;
  const int t0 = s * C;
  const int n = min(L, t0 + C) - t0;
  float qr[GQ][8];
#pragma unroll
  for (int g = 0; g < GQ; ++g) {
    uint4 raw = *(const uint4*)(q + (size_t)(h * GQ + g) * D + dl * 8);
    const __half* hv = (const __half*)&raw;
#pragma unroll
    for (int k = 0; k < 8; ++k) qr[g][k] = __half2float(hv[k]) * qscale;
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
  for (int i0 = par; i0 < n; i0 += 2 * UN) {
    uint4 kr[UN], vr[UN];
#pragma unroll
    for (int u = 0; u < UN; ++u) {
      const int i = i0 + 2 * u;
      kr[u] = i < n ? *(const uint4*)(Kb + (long)i * sKt) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < UN; ++u) {
      const int i = i0 + 2 * u;
      vr[u] = i < n ? *(const uint4*)(Vb + (long)i * sVt) : make_uint4(0, 0, 0, 0);
    }
    float sc[UN][GQ];
#pragma unroll
    for (int u = 0; u < UN; ++u) {
      const __half* hv = (const __half*)&kr[u];
      float kf[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) kf[k] = __half2float(hv[k]);
#pragma unroll
      for (int g = 0; g < GQ; ++g) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += qr[g][k] * kf[k];
        sc[u][g] = a;
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
#pragma unroll
      for (int u = 0; u < UN; ++u)
#pragma unroll
        for (int g = 0; g < GQ; ++g) sc[u][g] += __shfl_xor(sc[u][g], off);
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float mn = m[g];
#pragma unroll
      for (int u = 0; u < UN; ++u)
        if (i0 + 2 * u < n) mn = fmaxf(mn, sc[u][g]);
      const float r = exp2f(m[g] - mn);  // m = -inf on the first batch: r = 0, acc/l are 0 anyway // 첫 배치에서는 m = -inf이므로 r = 0이고 acc/l도 어차피 0임
      m[g] = mn;
      l[g] *= r;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[g][k] *= r;
#pragma unroll
      for (int u = 0; u < UN; ++u) {
        const float p = i0 + 2 * u < n ? exp2f(sc[u][g] - mn) : 0.f;
        l[g] += p;
        const __half* hv = (const __half*)&vr[u];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[g][k] += p * __half2float(hv[k]);
      }
    }
  }
  // Merge the even/odd half-waves (lane ^ 16); a half with no tokens has m = -inf, l = acc = 0 // 짝수/홀수 반웨이브 병합(lane ^ 16); 토큰이 없는 반쪽은 m = -inf, l = acc = 0임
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
      acc[g][k] = acc[g][k] * ra + ao * rb;
    }
    m[g] = mm;
  }
  if (lane < 16)
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
      float* o = Op + ((size_t)s * nq + h * GQ + g) * D + dl * 8;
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

__global__ __launch_bounds__(128) void dattn_reduce_k(const float* __restrict__ Op, const float* __restrict__ Mp,
    const float* __restrict__ Lp, int nsplit, int nq, __half* __restrict__ out) {
  extern __shared__ float w[];  // [nsplit] merge weights, then [nsplit] scratch // [nsplit] 병합 가중치, 이어서 [nsplit] 스크래치
  __shared__ float stat[2];
  const int qh = blockIdx.x, d = threadIdx.x;
  if (d < 32) {
    float M = -INFINITY;
    for (int s = d; s < nsplit; s += 32) M = fmaxf(M, Mp[(size_t)s * nq + qh]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor(M, off));
    float den = 0.f;
    for (int s = d; s < nsplit; s += 32) {
      const float ws = exp2f(Mp[(size_t)s * nq + qh] - M);
      w[s] = ws;
      den += ws * Lp[(size_t)s * nq + qh];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) den += __shfl_xor(den, off);
    if (d == 0) stat[0] = den;
  }
  __syncthreads();
  float num[4] = {0.f, 0.f, 0.f, 0.f};
  int s = 0;
  for (; s + 4 <= nsplit; s += 4)
#pragma unroll
    for (int u = 0; u < 4; ++u) num[u] += w[s + u] * Op[((size_t)(s + u) * nq + qh) * D + d];
  for (; s < nsplit; ++s) num[0] += w[s] * Op[((size_t)s * nq + qh) * D + d];
  out[(size_t)qh * D + d] = __float2half(((num[0] + num[1]) + (num[2] + num[3])) / stat[0]);
}

extern "C" int da_decode(int gq, const void* q, const void* K, const void* V, long sKt, long sKh, long sVt,
                         long sVh, int L, int C, int nkv, float qscale, void* Op, void* Mp, void* Lp, void* out,
                         void* stream) {
  hipStream_t st = (hipStream_t)stream;
  const int nsplit = (L + C - 1) / C;
  if (C < 1 || nkv < 1 || nkv > 16) return -2;
  switch (gq) {
#define GQ_CASE(G_)                                                                                              \
  case G_:                                                                                                       \
    hipLaunchKernelGGL((dattn_split_k<G_>), dim3(nsplit), dim3(32 * nkv), 0, st, (const __half*)q, (const __half*)K,         \
                       (const __half*)V, sKt, sKh, sVt, sVh, L, C, qscale, (float*)Op, (float*)Mp, (float*)Lp);  \
    break;
    GQ_CASE(1) GQ_CASE(2) GQ_CASE(4) GQ_CASE(8)
    default: return -1;
  }
  hipLaunchKernelGGL(dattn_reduce_k, dim3(nkv * gq), dim3(D), (size_t)nsplit * 4, st, (const float*)Op, (const float*)Mp,
                     (const float*)Lp, nsplit, nkv * gq, (__half*)out);
  return (int)hipGetLastError();
}
"""

_lock = threading.Lock()
_lib = None
_err: str | None = None


def Lib():
    global _lib, _err
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is not None:
            return _lib
        if _err is not None:
            raise RuntimeError(_err)
        try:
            flags = ["-O3", "-fPIC", "-shared", "-std=c++17"] + [f"--offload-arch={a}" for a in nk.Archs()]
            key = hashlib.sha256((_SRC + "\0" + nk.HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
            d = nk.CACHE / ("dattn_" + key)
            so = d / "libdecode_attn.so"
            if not so.exists():
                d.mkdir(parents=True, exist_ok=True)
                (d / "decode_attn.hip").write_text(_SRC)
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
                os.close(fd)
                cmd = [nk.HIPCC, *flags, str(d / "decode_attn.hip"), "-o", tmp]
                cp = subprocess.run(cmd, capture_output=True, text=True)
                if cp.returncode:
                    Path(tmp).unlink(missing_ok=True)
                    raise RuntimeError(f"hipcc failed ({cp.returncode}): {' '.join(cmd)}\n{cp.stderr[-4000:]}")
                os.replace(tmp, so)
            lb = ctypes.CDLL(str(so))
            vp, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
            lb.da_decode.restype = i32
            lb.da_decode.argtypes = [i32, vp, vp, vp, i64, i64, i64, i64, i32, i32, i32, f32, vp, vp, vp, vp, vp]
            _lib = lb
        except Exception as e:  # noqa: BLE001
            _err = f"{type(e).__name__}: {e}"
            raise RuntimeError(_err) from e
    return _lib


CHUNK_SPLITS = int(os.environ.get("NESTED_ATTN_SPLITS", "64"))
CHUNK_MAX = int(os.environ.get("NESTED_ATTN_CMAX", "1024"))


def ChunkFor(l: int) -> int:
    """Tokens per block (all KV heads): ~CHUNK_SPLITS blocks, 32..CHUNK_MAX, multiple of 16."""
    c = (l + CHUNK_SPLITS - 1) // CHUNK_SPLITS
    return min(CHUNK_MAX, max(32, (c + 15) // 16 * 16))


def Supported(query, key, value, attention_mask, kw) -> bool:
    if not ENABLED or attention_mask is not None or kw.get("output_attentions") or kw.get("sliding_window"):
        return False
    b, nq, t, d = query.shape
    if b != 1 or t != 1 or d != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
        return False
    if query.dtype != torch.float16 or key.dtype != torch.float16 or value.dtype != torch.float16:
        return False
    nkv = key.shape[1]
    if nq % nkv or nq // nkv not in (1, 2, 4, 8) or nkv > 16 or value.shape[1] != nkv or key.shape[2] != value.shape[2]:
        return False
    if key.device != query.device or value.device != query.device:
        return False
    for x in (key, value):
        if x.stride(-1) != 1 or x.stride(1) % 8 or x.stride(2) % 8 or x.data_ptr() % 16:
            return False
    return key.shape[2] > 0


def Decode(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float) -> torch.Tensor:
    """query [1, nq, 1, 128], key/value [1, nkv, L, 128] (any strides with stride(-1)==1) -> [1, 1, nq, 128]."""
    lb = Lib()
    _, nq, _, d = query.shape
    nkv, l = key.shape[1], key.shape[2]
    q = query.contiguous()
    c = ChunkFor(l)
    ns = (l + c - 1) // c
    dev = query.device
    ws = torch.empty((ns * nq * (d + 2),), dtype=torch.float32, device=dev)
    out = torch.empty((1, 1, nq, d), dtype=torch.float16, device=dev)
    op = ws.data_ptr()
    mp = op + ns * nq * d * 4
    lp = mp + ns * nq * 4
    rc = nk.Launch(dev, lb.da_decode, nq // nkv, q.data_ptr(), key.data_ptr(), value.data_ptr(),
                    key.stride(2), key.stride(1), value.stride(2), value.stride(1), l, c, nkv,
                    float(scaling) * math.log2(math.e), op, mp, lp, out.data_ptr(), nk.Stream(dev))
    if rc:
        raise RuntimeError(f"da_decode failed rc={rc}")
    return out


def AttentionForward(module, query, key, value, attention_mask, dropout: float = 0.0, scaling=None,
                      is_causal=None, **kwargs):
    import nested_linear

    if (nested_linear.KERNEL == "fused" and not dropout and Supported(query, key, value, attention_mask, kwargs)):
        s = scaling if scaling is not None else query.shape[-1] ** -0.5
        return Decode(query, key, value, s), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                  is_causal=is_causal, **kwargs)


def Install(model) -> bool:
    """Register NAME and switch the model to it; returns False (model untouched) if the kernel cannot load."""
    try:
        Lib()
    except RuntimeError:
        return False
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(NAME, AttentionForward)
    AttentionMaskInterface.register(NAME, sdpa_mask)
    try:
        model.set_attn_implementation(NAME)
    except Exception:  # noqa: BLE001
        model.config._attn_implementation = NAME
    return model.config._attn_implementation == NAME
