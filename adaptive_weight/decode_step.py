"""T = 1 decoder-layer step for nested Qwen3 models (batch 1, fp16): fewer, fused launches per layer.

Per layer: norm_prep (RMSNorm + x[perm] + group sums, one block) -> q/k/v gemv1m (no prep16) -> q/k RMSNorm + rotary
(one launch) -> stock cache.update + attention interface -> o_proj (stock nested path) -> add + norm_prep -> gate/up
gemv1m -> SiLU(gate)*up + x[perm] prep -> down gemv1m with the residual add in its epilogue.
Element math follows HF's op-by-op fp16 rounding (fp32 compute, fp16 round after every HF op); reductions are fp32 in
a different order (ulp-level). Installed per layer instance by install(model); NESTED_STEP=0 disables; anything that is
not batch-1 fp16 T=1 on the fused grouped path goes to the stock forward.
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

ENABLED = os.environ.get("NESTED_STEP", "1") == "1"  # Module global; may be reassigned at runtime // 모듈 전역 변수; 런타임에 재할당될 수 있음

_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

// h = x (+ b, fp16 add; hout[j] written by the block owning j); out = fp16(w * fp16(h * rsqrt(mean(h^2) + eps))); // h = x (+ b, fp16 덧셈; j를 소유한 블록이 hout[j] 기록); out = fp16(w * fp16(h * rsqrt(mean(h^2) + eps)))
// xp[j] = out[perm[j]], X[g] = sum_{j in group g} xp[j] (prep16_k order). grid (n / 128), block 128; every block // xp[j] = out[perm[j]], X[g] = 그룹 g 내 xp[j] 합 (prep16_k 순서); grid (n / 128), block 128
// computes the same sum of squares (same order -> same r). // 모든 블록이 동일한 순서로 제곱합을 계산하여 동일한 r을 얻음
__global__ __launch_bounds__(128) void norm_prep_k(const __half* __restrict__ x, const __half* __restrict__ b,
                                                   __half* __restrict__ hout, const __half* __restrict__ w, float eps,
                                                   const int64_t* __restrict__ perm, __half* __restrict__ xp,
                                                   float* __restrict__ X, int n) {
  __shared__ float red[4];
  __shared__ float sm[4];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5, g = blockIdx.x;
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
  const int64_t p = perm[j];
  __half h = x[p];
  if (b) h = __float2half(__half2float(h) + __half2float(b[p]));
  const __half o = __float2half(__half2float(w[p]) * __half2float(__float2half(__half2float(h) * r)));
  xp[j] = o;
  const float v = wsum(__half2float(o));
  if (lane == 0) sm[wv] = v;
  __syncthreads();
  if (t == 0) X[g] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// xp[j] = fp16(fp16(silu(g[p])) * u[p]), p = perm[j]; X[g] as prep16_k. grid (in / 128), block 128. // xp[j] = fp16(fp16(silu(g[p])) * u[p]), p = perm[j]; X[g]는 prep16_k와 동일; grid (in / 128), block 128
__global__ __launch_bounds__(128) void silu_prep_k(const __half* __restrict__ gt, const __half* __restrict__ up,
                                                   const int64_t* __restrict__ perm, __half* __restrict__ xp,
                                                   float* __restrict__ X) {
  const int g = blockIdx.x;
  const int j = g * 128 + threadIdx.x;
  const int64_t p = perm[j];
  const float a = __half2float(gt[p]);
  const __half s = __float2half(a / (1.0f + expf(-a)));
  const __half h = __float2half(__half2float(s) * __half2float(up[p]));
  xp[j] = h;
  const float v = wsum(__half2float(h));
  __shared__ float sm[4];
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) X[g] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// Per head (q heads then k heads; head_dim 128): m = fp16(w * fp16(x * rsqrt(mean(x^2) + eps))); // 헤드별 (q 헤드 다음 k 헤드; head_dim 128): m = fp16(w * fp16(x * rsqrt(mean(x^2) + eps)))
// out = fp16(fp16(m * cos) + fp16(rotate_half(m) * sin)). grid (nq + nk), block 128. // RoPE 회전 적용 출력; 그리드 (nq + nk), 블록 128
__global__ __launch_bounds__(128) void qk_norm_rope_k(const __half* __restrict__ q, const __half* __restrict__ k,
                                                      const __half* __restrict__ wq, const __half* __restrict__ wk,
                                                      const __half* __restrict__ cs, const __half* __restrict__ sn,
                                                      float eps, __half* __restrict__ qo, __half* __restrict__ ko,
                                                      int nq) {
  const int h = blockIdx.x, d = threadIdx.x, lane = d & 31, wv = d >> 5;
  const bool isq = h < nq;
  const __half* __restrict__ src = isq ? q + h * 128 : k + (h - nq) * 128;
  const __half* __restrict__ w = isq ? wq : wk;
  __half* __restrict__ dst = isq ? qo + h * 128 : ko + (h - nq) * 128;
  __shared__ float red[4];
  __shared__ __half m[128];
  const float f = __half2float(src[d]);
  const float v = wsum(f * f);
  if (lane == 0) red[wv] = v;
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

extern "C" int ds_norm_prep(const void* x, const void* b, void* hout, const void* w, float eps, const void* perm,
                            void* xp, void* X, int n, void* stream) {
  hipLaunchKernelGGL(norm_prep_k, dim3(n / 128), dim3(128), 0, (hipStream_t)stream, (const __half*)x,
                     (const __half*)b, (__half*)hout, (const __half*)w, eps, (const int64_t*)perm, (__half*)xp,
                     (float*)X, n);
  return (int)hipGetLastError();
}

extern "C" int ds_silu_prep(const void* g, const void* u, const void* perm, void* xp, void* X, int n, void* stream) {
  hipLaunchKernelGGL(silu_prep_k, dim3(n / 128), dim3(128), 0, (hipStream_t)stream, (const __half*)g,
                     (const __half*)u, (const int64_t*)perm, (__half*)xp, (float*)X);
  return (int)hipGetLastError();
}

extern "C" int ds_qk_norm_rope(const void* q, const void* k, const void* wq, const void* wk, const void* cs,
                               const void* sn, float eps, void* qo, void* ko, int nq, int nkv, void* stream) {
  hipLaunchKernelGGL(qk_norm_rope_k, dim3(nq + nkv), dim3(128), 0, (hipStream_t)stream, (const __half*)q,
                     (const __half*)k, (const __half*)wq, (const __half*)wk, (const __half*)cs, (const __half*)sn,
                     eps, (__half*)qo, (__half*)ko, nq);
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
            flags = ["-O3", "-ffp-contract=off", "-fPIC", "-shared", "-std=c++17"] + [f"--offload-arch={a}" for a in nk.Archs()]
            key = hashlib.sha256((_SRC + "\0" + nk.HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
            d = nk.CACHE / ("dstep_" + key)
            so = d / "libdecode_step.so"
            if not so.exists():
                d.mkdir(parents=True, exist_ok=True)
                (d / "decode_step.hip").write_text(_SRC)
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
                os.close(fd)
                cmd = [nk.HIPCC, *flags, str(d / "decode_step.hip"), "-o", tmp]
                cp = subprocess.run(cmd, capture_output=True, text=True)
                if cp.returncode:
                    Path(tmp).unlink(missing_ok=True)
                    raise RuntimeError(f"hipcc failed ({cp.returncode}): {' '.join(cmd)}\n{cp.stderr[-4000:]}")
                os.replace(tmp, so)
            lb = ctypes.CDLL(str(so))
            vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            lb.ds_norm_prep.restype = i32
            lb.ds_norm_prep.argtypes = [vp, vp, vp, vp, f32, vp, vp, vp, i32, vp]
            lb.ds_silu_prep.restype = i32
            lb.ds_silu_prep.argtypes = [vp, vp, vp, vp, vp, i32, vp]
            lb.ds_qk_norm_rope.restype = i32
            lb.ds_qk_norm_rope.argtypes = [vp, vp, vp, vp, vp, vp, f32, vp, vp, i32, i32, vp]
            _lib = lb
        except Exception as e:  # noqa: BLE001
            _err = f"{type(e).__name__}: {e}"
            raise RuntimeError(_err) from e
    return _lib


def Check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed rc={rc}")


def Gemv1mPrepped(g, xp_ptr: int, x_ptr: int, n_in: int, dev: torch.device, resid: int = 0):
    """All members of group g from an already prepared xp16 / X (no prep16 launch) -> list of y [1, out] or None.
    resid: optional fp16 residual pointer added to member 0's output (HF residual + y rounding)."""
    mods = g.mods
    n_p = mods[0].n_present
    for m in mods:
        if m.n_present != n_p:
            return None
    l = nk._lib or nk.Lib()
    _n, mode, offset, names = nk.Meta(mods[0])
    outs = g.outs
    tot = sum(outs)
    ys = torch.empty((tot,), dtype=torch.float16, device=dev)
    b0 = ys.data_ptr()
    vals, res, a = [], [], 0
    for m, o in zip(mods, outs):
        vals += nk.FieldPtrs(m, names)
        vals += (m.scale.data_ptr(), m.zero.data_ptr(), b0 + a * 2)
        res.append(ys[a: a + o].view(1, o))
        a += o
    vals += [0] * (21 - len(vals)) + outs + [0] * (3 - len(outs)) + [resid]
    p = g.p
    p[:] = vals
    nb = nk._NBLK.get(dev.index)
    if nb is None:
        nb = nk._NBLK[dev.index] = 4 * torch.cuda.get_device_properties(dev).multi_processor_count
    Check(nk.Launch(dev, l.nk_gemv1m, mode, 1, 8, nb, ctypes.addressof(p), offset, 0, 0, xp_ptr, x_ptr, n_in,
                      nk.Stream(dev)), "nk_gemv1m(prepped)")
    return res


def Groups(layer):
    a, mlp = layer.self_attn, layer.mlp
    gq = a.q_proj.__dict__.get("_nk_group")
    gg = mlp.gate_proj.__dict__.get("_nk_group")
    gd = mlp.down_proj.__dict__.get("_nk_group")
    if gd is None:
        gd = mlp.down_proj.__dict__["_nk_group"] = nk._Group([mlp.down_proj])
    if (gq is None or gq.mods != [a.q_proj, a.k_proj, a.v_proj] or gg is None
            or gg.mods != [mlp.gate_proj, mlp.up_proj] or gd.mods != [mlp.down_proj]):
        return None
    return gq, gg, gd


def PrepBuf(n: int, dev):
    g = n // 128
    buf = torch.empty((n * 2 + g * 4,), dtype=torch.uint8, device=dev)
    p = buf.data_ptr()
    return buf, p, p + n * 2


def Step(layer, x, position_embeddings, past_key_values, attention_mask, kwargs):
    """Fast T=1 forward of one Qwen3DecoderLayer; None -> caller runs the stock forward (nothing launched yet)."""
    import nested_linear

    if not (ENABLED and nk.GROUP and nested_linear.KERNEL == "fused") or layer.training:
        return None
    if (x.dim() != 3 or x.shape[0] != 1 or x.shape[1] != 1 or x.dtype != torch.float16 or not x.is_cuda
            or not x.is_contiguous() or position_embeddings is None):
        return None
    gs = Groups(layer)
    if gs is None:
        return None
    gq, gg, gd = gs
    a, mlp = layer.self_attn, layer.mlp
    qp, kp, vp_ = a.q_proj, a.k_proj, a.v_proj
    n = x.shape[-1]
    dev = x.device
    cos, sin = position_embeddings
    hd = a.head_dim
    nq, nkv = qp.out_features // hd, kp.out_features // hd
    n_int = mlp.down_proj.in_features
    ln1, ln2 = layer.input_layernorm, layer.post_attention_layernorm
    if (hd != 128 or n % 1024 or n_int % 1024 or cos.numel() != hd or sin.numel() != hd or cos.dtype != torch.float16
            or sin.dtype != torch.float16 or not cos.is_contiguous() or not sin.is_contiguous()
            or qp.in_features != n or mlp.gate_proj.in_features != n or ln1.weight.dtype != torch.float16
            or ln2.weight.dtype != torch.float16 or a.q_norm.weight.dtype != torch.float16
            or not nk.Supported(qp, x) or not nk.Supported(mlp.gate_proj, x) or not nk.Supported(mlp.down_proj, x)
            or not {m.n_present for m in (qp, kp, vp_, mlp.gate_proj, mlp.up_proj, mlp.down_proj)} == {qp.n_present}):
        return None
    ls = _lib or Lib()
    st = nk.Stream(dev)

    # Attention block // 어텐션 블록
    buf1, xp, x_prep = PrepBuf(n, dev)
    Check(nk.Launch(dev, ls.ds_norm_prep, x.data_ptr(), 0, 0, ln1.weight.data_ptr(), ln1.variance_epsilon,
                      qp.perm.data_ptr(), xp, x_prep, n, st), "ds_norm_prep")
    yq, yk, yv = Gemv1mPrepped(gq, xp, x_prep, n, dev)
    qk = torch.empty(((nq + nkv) * hd,), dtype=torch.float16, device=dev)
    Check(nk.Launch(dev, ls.ds_qk_norm_rope, yq.data_ptr(), yk.data_ptr(), a.q_norm.weight.data_ptr(),
                      a.k_norm.weight.data_ptr(), cos.data_ptr(), sin.data_ptr(), a.q_norm.variance_epsilon,
                      qk.data_ptr(), qk.data_ptr() + nq * hd * 2, nq, nkv, st), "ds_qk_norm_rope")
    query = qk[: nq * hd].view(1, nq, 1, hd)
    key = qk[nq * hd:].view(1, nkv, 1, hd)
    value = yv.view(1, 1, nkv, hd).transpose(1, 2)
    if past_key_values is not None:
        key, value = past_key_values.update(key, value, a.layer_idx)
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward

    attn_if = ALL_ATTENTION_FUNCTIONS.get_interface(a.config._attn_implementation, eager_attention_forward)
    o, _w = attn_if(a, query, key, value, attention_mask, dropout=0.0, scaling=a.scaling,
                    sliding_window=a.sliding_window, **kwargs)
    o = a.o_proj(o.reshape(1, 1, -1).contiguous())

    # MLP block // MLP 블록
    h1 = torch.empty_like(x)
    buf2, xp, x_prep = PrepBuf(n, dev)
    Check(nk.Launch(dev, ls.ds_norm_prep, x.data_ptr(), o.data_ptr(), h1.data_ptr(), ln2.weight.data_ptr(),
                      ln2.variance_epsilon, mlp.gate_proj.perm.data_ptr(), xp, x_prep, n, st), "ds_norm_prep")
    yg, yu = Gemv1mPrepped(gg, xp, x_prep, n, dev)
    buf3, xp, x_prep = PrepBuf(n_int, dev)
    Check(nk.Launch(dev, ls.ds_silu_prep, yg.data_ptr(), yu.data_ptr(), mlp.down_proj.perm.data_ptr(), xp, x_prep, n_int,
                      st), "ds_silu_prep")
    (yd,) = Gemv1mPrepped(gd, xp, x_prep, n_int, dev, h1.data_ptr())  # + residual h1 in the epilogue // 에필로그에서 잔차 h1 합산
    return yd.view(1, 1, n)


def Install(model) -> bool:
    """Wrap every decoder layer's forward (instance attribute); False (model untouched) if the kernels cannot load."""
    try:
        Lib()
        nk.Lib()
    except RuntimeError:
        return False
    for layer in model.model.layers:
        stock = layer.forward

        def Fwd(hidden_states, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                position_embeddings=None, _layer=layer, _stock=stock, **kwargs):
            y = Step(_layer, hidden_states, position_embeddings, past_key_values, attention_mask, kwargs)
            if y is not None:
                return y
            return _stock(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                          past_key_values=past_key_values, use_cache=use_cache,
                          position_embeddings=position_embeddings, **kwargs)

        layer.forward = Fwd
    return True
