#!/usr/bin/env python3
"""Packed 4-bit storage of the prompt KV (step 1: correct values and real memory; speed is not a goal).

Same quantization as kv_quant_sim.KVQuantizer (same object, same levels / thresholds / per-prompt key budget), but
the quantized prompt KV is kept as codes instead of being written back as fp16. Specs: 4-bit only (nuq4-o1p primary,
nuq4-o1, u4-..., ...-o0). Per layer (C = kv_heads*head_dim = 1024 channels, tokens 1..n-1; token 0 stored apart):

  kc    uint8  [n-1, C/2]   key codes, pre-RoPE domain, two 4-bit codes per byte (low nibble = even channel)
  kcnt  int16  [n-1]        key outliers per token (CSR counts)
  kval  fp32   [cap]        key outlier values, pre-RoPE float32 exactly as the simulation keeps them (row-major)
  kcol  int16  [cap]        key outlier channel
        cap = per-prompt budget floor((n-1)*C*pct/100) for ...-o<pct>p (known at request start), else the count
  vc    uint8  [n-1, C/2]   value codes
  vmm   fp16   [n-1, 2]     per-token min / max of the non-outliers (exact: they are elements of the fp16 input)
  vsv   fp16   [n-1, S]     per-token value outliers, S = 2*round(C*pct/200) fixed slots (top and bottom S/2 of the
  vsp   int16  [n-1, S]     token): value written = the simulation's output there, so a tie slot (not an outlier)
                            rewrites the dense value and the count per token is fixed
  k0/v0 fp16   [H, D]       token 0, exact (post-RoPE key as cached)

Why fp32 key outliers: the simulation keeps a key outlier at the float32 value of the inverse rotation of the cached
fp16 keys (kv_quant_sim.rope_inv), which is in general not an fp16 number, then rotates forward and rounds to fp16.
fp16 storage of that value changes some re-rotated keys (k_out_dtype=torch.float16 measures by how much). The exact
value needs 4 B (the two fp16 post-RoPE inputs of the rotation pair would also need 4 B).

Write path (PackHooks): during the prefill the cache keeps only ONE layer's fp16 K/V, in a shared scratch buffer
[1, H, cap_tokens, D] (same shape/strides as kv_prealloc.PreallocCache's per-layer buffers); a forward hook on
decoder layer i packs layer i right after it returns; layer i+1 overwrites the scratch.
Read path (decode): per layer per step, the packed prompt KV is expanded into the same scratch (exactly the float32
ops of KVQuantizer.quantize_cache_, chunk by chunk), the fp16 output-token KV of that layer is appended, and the
view [:, :, :len] goes to the unchanged attention path. Output tokens stay fp16 (per-layer buffers).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from kv_quant_sim import CHUNK, KVQuantizer, RopeFwd, RopeInv, ValueThresholds


def Mids(lv: torch.Tensor) -> torch.Tensor:
    return (lv[1:] + lv[:-1]) * 0.5  # Same midpoint formula as kv_quant_sim.snap // kv_quant_sim.snap과 동일한 중간값 계산


def Pack4(code: torch.Tensor) -> torch.Tensor:
    return ((code[:, 1::2] << 4) | code[:, 0::2]).to(torch.uint8)


def Unpack4(p: torch.Tensor) -> torch.Tensor:
    return torch.stack((p & 15, p >> 4), dim=-1).view(p.shape[0], p.shape[1] * 2).long()


def Unpack4RopePair(p: torch.Tensor, h: int = 8) -> torch.Tensor:
    """Unpack RoPE-pair 4-byte-per-dl layout [R, H*64] -> channel-order codes [R, H*128] long."""
    r = p.shape[0]
    # [R, H, 16, 4]: bytes 0,1 = low-64 pairs, bytes 2,3 = high-64 pairs
    v = p.view(r, h, 16, 4)
    lo = v[..., :2].reshape(r, h, 32)
    hi = v[..., 2:].reshape(r, h, 32)
    packed_std = torch.cat((lo, hi), dim=-1).reshape(r, h * 64)
    return Unpack4(packed_std)


@dataclass
class PackedLayer:
    n: int
    k0: torch.Tensor
    v0: torch.Tensor
    kc: torch.Tensor
    vc: torch.Tensor
    vmm: torch.Tensor
    vsv: torch.Tensor | None
    vsp: torch.Tensor | None
    kcnt: torch.Tensor | None
    krow_off: torch.Tensor | None
    khead_cnt: torch.Tensor | None
    kval: torch.Tensor | None
    kcol: torch.Tensor | None
    koff: list[int] = field(default_factory=list)  # Key outlier offset at each chunk start (host metadata) // 각 청크 시작 시점의 키 이상치 오프셋 (호스트 메타데이터)
    nnz: int = 0
    cap: int = 0
    kc_rope_pair: bool = False
    kval_is_delta: bool = False

    def Nbytes(self) -> dict[str, int]:
        def B(t):
            return 0 if t is None else t.numel() * t.element_size()

        return {"k_codes": B(self.kc), "v_codes": B(self.vc), "v_minmax": B(self.vmm), "v_out": B(self.vsv) + B(self.vsp),
                "k_out": B(self.kval) + B(self.kcol), "k_cnt": B(self.kcnt), "k_off": B(self.krow_off) + B(self.khead_cnt),
                "tok0": B(self.k0) + B(self.v0)}


class KVPacker:
    def __init__(
        self,
        q: KVQuantizer,
        k_out_dtype: torch.dtype = torch.float32,
        chunk: int = CHUNK,
        *,
        use_hip: bool = True,
        cos_tbl: torch.Tensor | None = None,
        sin_tbl: torch.Tensor | None = None,
    ) -> None:
        if q.bits != 4:
            raise ValueError(f"kv_packed: 4-bit specs only, got {q.spec}")
        self.q, self.chunk, self.k_out_dtype = q, chunk, k_out_dtype
        self.c, self.h, self.d = q.dims, q.kv_heads, q.head_dim
        self.mk = [Mids(lv).contiguous() for lv in q.k_levels]
        self.mv = [Mids(lv).contiguous() for lv in q.v_levels]
        self.n_vout = int(round(self.c * q.pct / 200.0)) if q.pct > 0 else 0
        self.use_hip = bool(use_hip)
        self._cos_tbl = cos_tbl
        self._sin_tbl = sin_tbl
        self._hip_mod = None
        if self.use_hip:
            try:
                import kv_pack_hip as _kph
                _kph.Lib()
                self._hip_mod = _kph
            except Exception:
                self._hip_mod = None

    def _EnsureCosSinTbl(self, n: int, dtype: torch.dtype, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cos_tbl is not None and self._cos_tbl.shape[0] >= n and self._cos_tbl.device == dev and self._cos_tbl.dtype == dtype:
            return self._cos_tbl, self._sin_tbl
        cos, sin = self.q.rope.CosSin(0, n, dtype, dev)
        self._cos_tbl = cos.to(dtype).contiguous()
        self._sin_tbl = sin.to(dtype).contiguous()
        return self._cos_tbl, self._sin_tbl

    def _CanUseHip(self, k: torch.Tensor, v_in: torch.Tensor, n: int) -> bool:
        return (
            self.use_hip
            and self._hip_mod is not None
            and k.is_cuda
            and k.dtype == torch.float16
            and v_in.dtype == torch.float16
            and self.k_out_dtype == torch.float32
            and self.h == 8
            and self.d == 128
            and self.n_vout <= 16
            and (self.q.pct == 0 or self.q.per_prompt)
            and (n - 1) <= 65536
        )

    def Budget(self, n: int) -> int | None:
        if not self.q.per_prompt:
            return None
        return int(math.floor((n - 1) * self.c * self.q.pct / 100.0 + 1e-6))  # Same budget threshold as KVQuantizer._k_budget_thr // KVQuantizer._k_budget_thr과 동일한 예산 임계값

    def BytesPerToken(self, n: int) -> float:
        """Stored bytes per prompt token, one layer, for a full per-prompt budget (o<pct>p) without token 0."""
        kb = 4 if self.k_out_dtype == torch.float32 else 2
        k_out = self.c * self.q.pct / 100.0 * (kb + 2) if self.q.pct > 0 else 0.0
        # vsv (fp16, 2B) + vsp (int16, 2B) across S = 2 * n_vout slots = 8 * n_vout bytes/token; // S = 2 * n_vout 슬롯에 걸친 vsv(fp16, 2B) + vsp(int16, 2B) = 토큰당 8 * n_vout 바이트
        # kcnt (int16, 2B) + krow_off (int32, 4B) + khead_cnt (uint8[H], H B) when key outliers are active. // 키 이상치 활성 시 kcnt(int16, 2B) + krow_off(int32, 4B) + khead_cnt(uint8[H], H B) 포함
        return 2 * self.c / 2 + 4 + 8 * self.n_vout + ((6 + self.h) if self.q.pct > 0 else 0) + k_out

    @torch.inference_mode()
    def Pack(self, li: int, k: torch.Tensor, v_in: torch.Tensor, n: int, *, alloc_fn=None) -> PackedLayer:
        """K/V [1, H, >=n, D] fp16 (K post-RoPE as cached) -> PackedLayer of tokens 0..n-1.
        If alloc_fn(shape, dtype, device) is provided (e.g. UnifiedArena dynamic pool), all persistent
        PackedLayer buffers are sliced from that pool instead of calling torch.empty."""
        q, chunk_sz, h, d = self.q, self.c, self.h, self.d
        dev = k.device
        r = n - 1

        def Alloc(shape, dtype):
            if alloc_fn is not None:
                return alloc_fn(shape, dtype, dev)
            return torch.empty(shape, dtype=dtype, device=dev)

        k0 = Alloc((h, d), k.dtype)
        v0 = Alloc((h, d), v_in.dtype)
        pl = PackedLayer(n=n, k0=k0, v0=v0,
                         kc=Alloc((r, chunk_sz // 2), torch.uint8),
                         vc=Alloc((r, chunk_sz // 2), torch.uint8),
                         vmm=Alloc((r, 2), k.dtype),
                         vsv=None, vsp=None, kcnt=None, krow_off=None, khead_cnt=None, kval=None, kcol=None)
        n_steps = 2 * self.n_vout
        if n_steps:
            pl.vsv = Alloc((r, n_steps), v_in.dtype)
            pl.vsp = Alloc((r, n_steps), torch.int16)
        has_kout = q.pct > 0
        cap = self.Budget(n)

        # Fast fused HIP Pack path (Decision K8: 0 host syncs, <=17 MiB temp, RoPE-pair kc, FMA-matched dk)
        if self._CanUseHip(k, v_in, n):
            if has_kout:
                pl.kcnt = Alloc((r,), torch.int16)
                pl.krow_off = Alloc((r,), torch.int32)
                pl.khead_cnt = Alloc((r, h), torch.uint8)
                pl.kval = Alloc((cap,), self.k_out_dtype)
                pl.kcol = Alloc((cap,), torch.int16)
            pl.cap = int(cap) if (has_kout and cap is not None) else 0
            pl.kc_rope_pair = True
            pl.kval_is_delta = bool(has_kout)
            cos_tbl, sin_tbl = self._EnsureCosSinTbl(n, k.dtype, dev)
            kph = self._hip_mod
            if has_kout and r > 0:
                # Bound candidate buffer <= ~16 MiB (4x budget at 32k; overflow falls back automatically on GPU)
                max_cand = min(r * chunk_sz, max(int(cap) * 4, 65536))
                scratch = torch.empty((kph.ScratchBytes(r, max_cand),), dtype=torch.uint8, device=dev)
            else:
                max_cand = 0
                scratch = None
            kph.PackLayerHip(
                k=k, v=v_in, cos_tbl=cos_tbl, sin_tbl=sin_tbl,
                k_lo=q.k_lo[li], k_hi=q.k_hi[li], k_c=q.k_c[li], k_s=q.k_s[li],
                lvk=q.k_levels[li], mk=self.mk[li], lvv=q.v_levels[li], mv=self.mv[li],
                k0=pl.k0, v0=pl.v0, kc=pl.kc, vc=pl.vc, vmm=pl.vmm,
                vsv=pl.vsv, vsp=pl.vsp,
                kcnt=pl.kcnt, krow_off=pl.krow_off, khead_cnt=pl.khead_cnt,
                kval=pl.kval, kcol=pl.kcol,
                scratch=scratch, max_cand=max_cand,
                n=n, cap=pl.cap, n_vout=self.n_vout,
                has_kout=has_kout, per_prompt=q.per_prompt,
            )
            del scratch
            return pl

        k0.copy_(k[0, :, 0, :])
        v0.copy_(v_in[0, :, 0, :])
        thr = None
        if has_kout:
            pl.kcnt = Alloc((r,), torch.int16)
            pl.krow_off = Alloc((r,), torch.int32)
            pl.khead_cnt = Alloc((r, h), torch.uint8)
            if q.per_prompt:
                thr = q.KBudgetThr(k, 0, li, n, self.chunk)
                pl.kval = Alloc((cap,), self.k_out_dtype)
                pl.kcol = Alloc((cap,), torch.int16)
        lo, hi, c, s = q.k_lo[li], q.k_hi[li], q.k_c[li], q.k_s[li]
        lvk, lvv, mk, mv = q.k_levels[li], q.v_levels[li], self.mk[li], self.mv[li]
        vals, cols = [], []
        off = 0
        for a in range(1, n, self.chunk):
            e = min(n, a + self.chunk)
            t = e - a
            cos, sin = q.rope.CosSin(a, e, k.dtype, k.device)
            xk = k[0, :, a:e, :].float().permute(1, 0, 2)
            pre = RopeInv(xk, cos, sin).reshape(t, chunk_sz)
            del xk
            xn = ((pre - c) / s).clamp_(-1.0, 1.0)
            pl.kc[a - 1 : e - 1].copy_(Pack4(torch.bucketize(xn, mk)))
            del xn
            pl.koff.append(off)
            if has_kout:
                om = (torch.maximum(pre - hi, lo - pre) > thr) if thr is not None else ((pre < lo) | (pre > hi))
                hc = om.view(t, h, d).sum(2)
                pl.khead_cnt[a - 1 : e - 1].copy_(hc.to(torch.uint8))
                pl.kcnt[a - 1 : e - 1].copy_(hc.sum(1))
                del hc
                v = pre[om]
                cl = om.nonzero()[:, 1]
                m = int(v.numel())
                if q.per_prompt:
                    if off + m > cap:
                        raise RuntimeError(f"layer {li}: {off + m} key outliers > budget {cap}")
                    pl.kval[off : off + m].copy_(v)
                    pl.kcol[off : off + m].copy_(cl)
                else:
                    vals.append(v.to(self.k_out_dtype))
                    cols.append(cl.to(torch.int16))
                off += m
                del om, v, cl
            del pre
            # Values // Value 텐서 처리
            xv = v_in[0, :, a:e, :].float().permute(1, 0, 2).reshape(t, chunk_sz)
            vlo, vhi, vom = ValueThresholds(xv, q.pct)
            vcn = (vlo + vhi) * 0.5
            vsc = ((vhi - vlo) * 0.5).clamp_min(1e-6)
            code = torch.bucketize(((xv - vcn) / vsc).clamp_(-1.0, 1.0), mv)
            pl.vc[a - 1 : e - 1].copy_(Pack4(code))
            pl.vmm[a - 1 : e - 1, 0:1].copy_(vlo)
            pl.vmm[a - 1 : e - 1, 1:2].copy_(vhi)
            if n_steps:
                dq = lvv[code] * vsc + vcn
                fin = torch.where(vom, xv, dq).to(v_in.dtype)
                idx = torch.cat((xv.topk(self.n_vout, dim=-1, largest=True).indices,
                                 xv.topk(self.n_vout, dim=-1, largest=False).indices), dim=1)
                pl.vsv[a - 1 : e - 1].copy_(fin.gather(1, idx))
                pl.vsp[a - 1 : e - 1].copy_(idx)
                del dq, fin, idx
            del xv, code, vom
        pl.koff.append(off)
        pl.nnz = off
        if has_kout and r > 0:
            cs = pl.kcnt.to(torch.int32).cumsum(0)
            pl.krow_off[0] = 0
            if r > 1:
                pl.krow_off[1:].copy_(cs[:-1])
            del cs
        if has_kout and not q.per_prompt:
            kv_tmp = torch.cat(vals) if vals else torch.empty((0,), dtype=self.k_out_dtype, device=dev)
            kc_tmp = torch.cat(cols) if cols else torch.empty((0,), dtype=torch.int16, device=dev)
            if alloc_fn is not None:
                pl.kval = Alloc(tuple(kv_tmp.shape), self.k_out_dtype)
                pl.kcol = Alloc(tuple(kc_tmp.shape), torch.int16)
                if kv_tmp.numel():
                    pl.kval.copy_(kv_tmp)
                    pl.kcol.copy_(kc_tmp)
                del kv_tmp, kc_tmp
            else:
                pl.kval, pl.kcol = kv_tmp, kc_tmp
        pl.cap = int(pl.kval.numel()) if pl.kval is not None else 0
        return pl

    @torch.inference_mode()
    def Expand(self, li: int, pl: PackedLayer, ko: torch.Tensor, vo: torch.Tensor) -> None:
        """Write the fp16 prompt K/V of tokens 0..n-1 into Ko/Vo [1, H, >=n, D] (the simulation's values)."""
        q, chunk_sz, h, d = self.q, self.c, self.h, self.d
        n = pl.n
        ko[0, :, 0, :].copy_(pl.k0)
        vo[0, :, 0, :].copy_(pl.v0)
        c, s = q.k_c[li], q.k_s[li]
        lvk, lvv = q.k_levels[li], q.v_levels[li]
        for j, a in enumerate(range(1, n, self.chunk)):
            e = min(n, a + self.chunk)
            t = e - a
            cos, sin = q.rope.CosSin(a, e, ko.dtype, ko.device)
            kc_slice = pl.kc[a - 1 : e - 1]
            codes = Unpack4RopePair(kc_slice, h) if pl.kc_rope_pair else Unpack4(kc_slice)
            qk = lvk[codes] * s + c
            if pl.kcnt is not None:
                if pl.koff:
                    o0, o1 = pl.koff[j], pl.koff[j + 1]
                else:
                    o0 = int(pl.krow_off[a - 1].item())
                    o1 = int(pl.krow_off[e - 1].item()) if e < n else int((pl.krow_off[n - 2] + pl.kcnt[n - 2]).item())
                if o1 > o0:
                    rows = torch.repeat_interleave(torch.arange(t, device=ko.device), pl.kcnt[a - 1 : e - 1].long(),
                                                   output_size=o1 - o0)
                    cols = pl.kcol[o0:o1].long()
                    if pl.kval_is_delta:
                        base_f16 = (lvk[codes[rows, cols]].half().double() * s[cols].half().double() + c[cols].half().double()).half().float()
                        qk[rows, cols] = base_f16 + pl.kval[o0:o1].float()
                    else:
                        qk[rows, cols] = pl.kval[o0:o1].float()
                    del rows, cols
            del codes
            post = RopeFwd(qk.view(t, h, d), cos, sin).to(ko.dtype)
            ko[0, :, a:e, :].copy_(post.permute(1, 0, 2))
            del qk, post
            mm = pl.vmm[a - 1 : e - 1].float()
            vlo, vhi = mm[:, 0:1], mm[:, 1:2]
            vcn = (vlo + vhi) * 0.5
            vsc = ((vhi - vlo) * 0.5).clamp_min(1e-6)
            out = (lvv[Unpack4(pl.vc[a - 1 : e - 1])] * vsc + vcn).to(vo.dtype)
            if pl.vsv is not None:
                out.scatter_(1, pl.vsp[a - 1 : e - 1].long(), pl.vsv[a - 1 : e - 1])
            vo[0, :, a:e, :].copy_(out.view(t, h, d).permute(1, 0, 2))
            del out, mm


# Cache // 캐시


class _PackedCacheLayer(CacheLayerMixin):
    is_sliding = False
    is_croppable = False

    def __init__(self, owner: "PackedKVCache", idx: int) -> None:
        super().__init__()
        self.owner, self.idx = owner, idx
        self.length = 0
        self.ok: torch.Tensor | None = None  # fp16 output-token K/V [1, H, cap - n, D] // 출력 토큰용 fp16 K/V [1, H, cap - n, D]
        self.ov: torch.Tensor | None = None
        self.n_out = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        o = self.owner
        b, h, t, d = key_states.shape
        if b != 1:
            raise ValueError("PackedKVCache: batch 1 only")
        o.EnsureScratch(key_states)
        if o.phase == "prefill":
            if self.length != 0:
                raise RuntimeError(f"layer {self.idx}: second prefill update (chunked prefill not supported)")
            o.sk[:, :, :t].copy_(key_states)
            o.sv[:, :, :t].copy_(value_states)
            self.length = t
            o.n_prompt = t
            self.keys, self.values = o.sk[:, :, :t], o.sv[:, :, :t]
            return self.keys, self.values
        pl = o.packed[self.idx]
        n = pl.n
        if self.ok is None:
            if o.pool_alloc is not None:
                self.ok = o.pool_alloc((1, h, o.capacity - n, d), key_states.dtype, key_states.device)
                self.ov = o.pool_alloc((1, h, o.capacity - n, d), key_states.dtype, key_states.device)
            else:
                self.ok = torch.empty((1, h, o.capacity - n, d), dtype=key_states.dtype, device=key_states.device)
                self.ov = torch.empty_like(self.ok)
        m0, m1 = self.n_out, self.n_out + t
        if n + m1 > o.capacity:
            raise RuntimeError(f"PackedKVCache capacity {o.capacity} exceeded")
        self.ok[:, :, m0:m1].copy_(key_states)
        self.ov[:, :, m0:m1].copy_(value_states)
        self.n_out = m1
        o.ExpandLayer(self.idx)
        o.sk[:, :, n : n + m1].copy_(self.ok[:, :, :m1])
        o.sv[:, :, n : n + m1].copy_(self.ov[:, :, :m1])
        self.length = n + m1
        self.keys, self.values = o.sk[:, :, : self.length], o.sv[:, :, : self.length]
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        raise RuntimeError("PackedKVCache: one cache per request")


class PackedKVCache(Cache):
    """Prompt KV packed per layer (KVPacker), one shared fp16 scratch for the layer being computed, fp16 output KV."""

    def __init__(
        self,
        n_layers: int,
        capacity_tokens: int,
        packer: KVPacker,
        *,
        pool_alloc=None,
        scratch_alloc=None,
    ) -> None:
        super().__init__(layers=[_PackedCacheLayer(self, i) for i in range(n_layers)])
        self.capacity, self.packer = capacity_tokens, packer
        self.pool_alloc = pool_alloc
        self.scratch_alloc = scratch_alloc
        self.phase = "prefill"
        self.sk: torch.Tensor | None = None
        self.sv: torch.Tensor | None = None
        self.packed: list[PackedLayer | None] = [None] * n_layers
        self.n_prompt = 0
        self.pack_s: list[float] = []
        self.expand_hook = None  # Optional callable(layer_idx, fn) for diagnostics // 진단용 선택적 callable(layer_idx, fn)

    def EnsureScratch(self, key_states: torch.Tensor) -> None:
        if self.sk is None:
            _b, h, _t, d = key_states.shape
            alloc = self.scratch_alloc if self.scratch_alloc is not None else self.pool_alloc
            if alloc is not None:
                self.sk = alloc((1, h, self.capacity, d), key_states.dtype, key_states.device)
                self.sv = alloc((1, h, self.capacity, d), key_states.dtype, key_states.device)
            else:
                self.sk = torch.empty((1, h, self.capacity, d), dtype=key_states.dtype, device=key_states.device)
                self.sv = torch.empty_like(self.sk)

    def ReleaseScratch(self) -> None:
        """Drop prefill sk/sv scratch after end_prefill() (Phase 2 fused KV4 decode needs 0 sk/sv)."""
        self.sk = None
        self.sv = None
        for l in self.layers:
            l.keys = None
            l.values = None

    def PreallocOutputKv(self, nkv: int, hd: int, dtype: torch.dtype, dev) -> None:
        """Pre-allocate fp16 output-token K/V slots [1, nkv, capacity - n_prompt, hd] for all layers
        so Phase 2 HIP-Graph capture binds fixed addresses."""
        n_out_cap = max(1, self.capacity - self.n_prompt)
        for l in self.layers:
            if l.ok is None:
                if self.pool_alloc is not None:
                    l.ok = self.pool_alloc((1, nkv, n_out_cap, hd), dtype, dev)
                    l.ov = self.pool_alloc((1, nkv, n_out_cap, hd), dtype, dev)
                else:
                    l.ok = torch.empty((1, nkv, n_out_cap, hd), dtype=dtype, device=dev)
                    l.ov = torch.empty_like(l.ok)

    def PackLayer(self, i: int) -> PackedLayer:
        if self.phase != "prefill" or self.layers[i].length != self.n_prompt or self.packed[i] is not None:
            raise RuntimeError(f"pack_layer({i}) out of order")
        pl = self.packer.Pack(i, self.sk, self.sv, self.n_prompt, alloc_fn=self.pool_alloc)
        self.packed[i] = pl
        return pl

    def EndPrefill(self) -> None:
        bad = [i for i, p in enumerate(self.packed) if p is None]
        if bad:
            raise RuntimeError(f"layers not packed after prefill: {bad}")
        self.phase = "decode"

    def ExpandLayer(self, i: int) -> None:
        if self.expand_hook is not None:
            self.expand_hook(i, lambda: self.packer.Expand(i, self.packed[i], self.sk, self.sv))
        else:
            self.packer.Expand(i, self.packed[i], self.sk, self.sv)

    def StoredBytes(self) -> dict[str, int]:
        tot: dict[str, int] = {}
        for p in self.packed:
            if p is None:
                continue
            for k, v in p.Nbytes().items():
                tot[k] = tot.get(k, 0) + v
        tot["total"] = sum(tot.values())
        return tot

    def ScratchBytes(self) -> int:
        return 0 if self.sk is None else 2 * self.sk.numel() * self.sk.element_size()

    def OutBytes(self) -> int:
        return sum(0 if l.ok is None else 2 * l.ok.numel() * l.ok.element_size() for l in self.layers)


class PackHooks:
    """Forward hook on every decoder layer: while cache.phase == 'prefill', pack that layer right after it returns.
    Register after prefill_stream.LayerHooks so that a stream layer is demoted before it is packed.
    timing: synchronize around each pack (host wall, s). mem_diag: reset peak stats around each pack and record the
    temporary (peak during pack - alloc after pack); destroys the prefill peak, so diagnostics only."""

    def __init__(self, model, Timing: bool = True, MemDiag: bool = False) -> None:
        self.cache: PackedKVCache | None = None
        self.timing, self.mem_diag = Timing, MemDiag
        self.rec: dict[str, list] = {}
        self.hs = [layer.register_forward_hook(self.Post(i)) for i, layer in enumerate(model.model.layers)]

    def Start(self, cache: PackedKVCache) -> None:
        self.cache = cache
        self.rec = {"pack_s": [], "max_before": [], "max_after": [], "a_before": [], "a_after": [], "temp": []}

    def Stop(self) -> dict[str, list]:
        self.cache = None
        return self.rec

    def Post(self, i: int):
        def F(_mod, _args, _out):
            c = self.cache
            if c is None or c.phase != "prefill":
                return None
            cu = torch.cuda
            dev = c.sk.device
            if self.timing or self.mem_diag:
                cu.synchronize(dev)
            self.rec["a_before"].append(cu.memory_allocated(dev))
            self.rec["max_before"].append(cu.max_memory_allocated(dev))
            if self.mem_diag:
                cu.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            c.PackLayer(i)
            if self.timing or self.mem_diag:
                cu.synchronize(dev)
            self.rec["pack_s"].append(time.perf_counter() - t0)
            self.rec["a_after"].append(cu.memory_allocated(dev))
            self.rec["max_after"].append(cu.max_memory_allocated(dev))
            if self.mem_diag:
                self.rec["temp"].append(cu.max_memory_allocated(dev) - cu.memory_allocated(dev))
            return None

        return F

    def Remove(self) -> None:
        for h in self.hs:
            h.remove()
