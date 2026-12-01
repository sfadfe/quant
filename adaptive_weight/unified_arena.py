#!/usr/bin/env python3
"""Unified 3-region static/live arena for the Layer+Bit+Channel allocator (Decisions 5, 7-11).

Regions:
  1. Fixed Base (~5.245 GiB): top-4b weights, scales/zeros/perms, embeddings, norms, Nested W8 lm_head, decode metadata.
  2. Fixed Decode Scratch (~36 MiB): M1HipGraphDecoder working buffers + resident KV4 quantizer.
  3. Shared Dynamic Pool:
     - Low-end (grows upward): KV cache (either fp16 ArenaFp16Cache views OR fixed-budget PackedKVCache tensors
       kc/vc/vmm/vsv/vsp/kcnt/kval/kcol/k0/v0 + Phase 1 sk/sv + ok/ov — zero per-layer torch.empty outside pool).
     - High-end (grows downward in reverse demote order):
         * Tier 2b: Attention low-bits (12 MiB/layer: q_f3_hi 4 MiB, o_f3_hi 4 MiB, k_seg2 2 MiB, v_seg2 2 MiB)
         * Tier 2a: MLP low-4b (72 MiB/layer: gate_f3_nib 24 MiB, up_f3_nib 24 MiB, down_f3_col 24 MiB)

Two backing modes share the exact same API:
  - mode='static': one contiguous uint8 tensor for Region 3 (exact on-device static layout, fixed slot addresses ->
                   zero HIP-Graph recaptures across all budget/length transitions, zero external fragmentation).
  - mode='live'  : PyTorch-compatible live-budget mode where Region 3 uses 1 contiguous KV slab per request +
                   1 contiguous Attn slab + 1 contiguous MLP slab shrunk to (m_attn_pre, m_mlp_pre) during HF prefill
                   so PyTorch's HF prefill activations stay strictly within live alloc <= budget_gib (e.g. 9 GiB @ 32k).
"""
from __future__ import annotations

import gc
from typing import Any

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from kv_packed import KVPacker, PackedKVCache
import nested_kernels as nk
from m1_hip_engine import (
    M1HipGraphDecoder,
    RepackSeg2To22,
    RepackSeg2ToDownCol,
    RepackSeg2ToNib,
)

ALIGN = 256
N_LAYERS = 36


def Align(x: int, a: int = ALIGN) -> int:
    return (int(x) + a - 1) // a * a


def Nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n * torch.empty((), dtype=dtype).element_size()


class _ArenaFp16Layer(CacheLayerMixin):
    is_sliding = False
    is_croppable = True

    def __init__(self, kb: torch.Tensor, vb: torch.Tensor) -> None:
        super().__init__()
        self.kb = kb  # [1, nkv, capacity, hd] fp16 view into arena // arena 내부 [1, nkv, capacity, hd] fp16 뷰
        self.vb = vb
        self.capacity = int(kb.shape[2])
        self.length = 0
        self.dtype = kb.dtype
        self.device = kb.device
        self.is_initialized = True

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        n = int(key_states.shape[2])
        t0, t1 = self.length, self.length + n
        if t1 > self.capacity:
            raise RuntimeError(f"ArenaFp16Cache capacity {self.capacity} exceeded by {t1}")
        self.kb[:, :, t0:t1, :].copy_(key_states)
        self.vb[:, :, t0:t1, :].copy_(value_states)
        self.length = t1
        self.keys = self.kb[:, :, :t1, :]
        self.values = self.vb[:, :, :t1, :]
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return self.capacity

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.length + max_length
        self.length = max(0, min(self.length, int(max_length)))
        self.keys = self.kb[:, :, : self.length, :] if self.length > 0 else None
        self.values = self.vb[:, :, : self.length, :] if self.length > 0 else None

    def reset(self) -> None:
        self.length = 0
        self.keys = self.values = None


class ArenaFp16Cache(Cache):
    """PreallocCache-compatible fp16 KV cache backed directly by UnifiedArena low-end pool views."""

    def __init__(self, n_layers: int, nkv: int, capacity: int, hd: int, dtype: torch.dtype, dev, alloc_fn) -> None:
        layers = []
        for _ in range(n_layers):
            kb = alloc_fn((1, nkv, capacity, hd), dtype, dev)
            vb = alloc_fn((1, nkv, capacity, hd), dtype, dev)
            layers.append(_ArenaFp16Layer(kb, vb))
        super().__init__(layers=layers)
        self.capacity = capacity


class UnifiedArena:
    """3-region arena coordinating KV low-end bump allocation with Tier 2b (Attn) and Tier 2a (MLP) weight slots."""

    def __init__(
        self,
        model,
        keep_order: list[int],
        *,
        device: torch.device | str,
        mode: str = "live",
        pool_bytes: int | None = None,
    ) -> None:
        if mode not in ("static", "live"):
            raise ValueError(f"UnifiedArena mode must be 'static' or 'live', got {mode!r}")
        self.dev = torch.device(device)
        self.mode = mode
        cfg = model.config
        self.l = int(cfg.num_hidden_layers)
        self.h = int(cfg.hidden_size)
        self.i = int(cfg.intermediate_size)
        self.nkv = int(cfg.num_key_value_heads)
        self.hd = int(getattr(cfg, "head_dim", None) or self.h // cfg.num_attention_heads)
        assert sorted(keep_order) == list(range(self.l)), "keep_order must be a permutation of 0..L-1"
        self.keep_order = list(keep_order)
        self.rank_of = {li: r for r, li in enumerate(self.keep_order)}

        # Per-layer exact shapes for Tier 2b (Attn: 12 MiB/L) and Tier 2a (MLP: 72 MiB/L) // Tier 2b(Attn: 12 MiB/층) 및 Tier 2a(MLP: 72 MiB/층)의 정확한 층별 shape
        self.attn_specs = [
            ("q_f3_hi", (self.h, self.h // 4)),
            ("o_f3_hi", (self.h, self.h // 4)),
            ("k_seg2", (self.nkv * self.hd, self.h // 2)),
            ("v_seg2", (self.nkv * self.hd, self.h // 2)),
        ]
        self.mlp_specs = [
            ("gate_f3_nib", (self.i, self.h // 2)),
            ("up_f3_nib", (self.i, self.h // 2)),
            ("down_f3_col", (self.i, self.h // 2)),
        ]
        self.attn_slot_bytes = sum(Align(s[0] * s[1]) for _, s in self.attn_specs)
        self.mlp_slot_bytes = sum(Align(s[0] * s[1]) for _, s in self.mlp_specs)

        # Track which layers have valid repacked bytes resident // 유효한 재패킹 바이트가 상주 중인 층 추적
        self.resident_attn: set[int] = set()
        self.resident_mlp: set[int] = set()
        self.m_attn = 0
        self.m_mlp = 0

        # Low-end KV bump state + temporary prefill KV4 sk/sv scratch // 하위 주소 KV 범프 상태 + 임시 프리필 KV4 sk/sv 스크래치
        self.low_ptr = 0
        self._kv_reserved_bytes = 0
        self.kv_slab: torch.Tensor | None = None
        self.kv_slab_bytes = 0
        self.kv_scratch_slab: torch.Tensor | None = None
        self.kv_scratch_bytes = 0
        self.kv_scratch_ptr = 0
        self.scratch_floor = 0

        # Static mode: allocate single unified Region 3 uint8 buffer once // 정적 모드: 단일 통합 Region 3 uint8 버퍼를 한 번만 할당
        self.pool: torch.Tensor | None = None
        self.pool_bytes = 0
        self.attn_offsets: dict[int, int] = {}
        self.mlp_offsets: dict[int, int] = {}
        # Live mode: separate contiguous slabs for Attn and MLP // 라이브 모드: Attn과 MLP를 위한 별도의 연속 슬랩 사용
        self._live_attn_buf: torch.Tensor | None = None
        self._live_attn_cap = 0
        self._live_mlp_buf: torch.Tensor | None = None
        self._live_mlp_cap = 0

        if mode == "static":
            if pool_bytes is None:
                raise ValueError("static mode requires explicit pool_bytes")
            self.pool_bytes = Align(pool_bytes, 4096)
            total_weights = self.l * (self.attn_slot_bytes + self.mlp_slot_bytes)
            if self.pool_bytes < total_weights:
                raise ValueError(f"static pool_bytes {self.pool_bytes} < full weight slots {total_weights}")
            self.pool = torch.empty(self.pool_bytes, dtype=torch.uint8, device=self.dev)
            # Lay out Tier 2b Attn slots at the very top (rank 0 highest -> rank L-1 lowest) // 최상단에 Tier 2b Attn 슬롯 배치 (rank 0 최상위 -> rank L-1 최하위)
            cur = self.pool_bytes
            for li in self.keep_order:
                cur -= self.attn_slot_bytes
                self.attn_offsets[li] = cur
            # Lay out Tier 2a MLP slots immediately below Attn (rank 0 highest -> rank L-1 lowest) // Attn 바로 아래에 Tier 2a MLP 슬롯 배치 (rank 0 최상위 -> rank L-1 최하위)
            for li in self.keep_order:
                cur -= self.mlp_slot_bytes
                self.mlp_offsets[li] = cur
            self.weight_floor = self.pool_bytes
            self.scratch_floor = self.pool_bytes
        else:
            self.weight_floor = 0
            self.scratch_floor = 0

    # Low-end KV region // 하위 주소 KV 영역

    def BeginKvRegion(self, need_bytes: int) -> None:
        """Prepare low-end KV bump allocator for one request."""
        need = Align(need_bytes, 4096)
        self.low_ptr = 0
        self._kv_reserved_bytes = need
        if self.mode == "static":
            if need > self.weight_floor:
                raise torch.OutOfMemoryError(
                    f"UnifiedArena(static): KV need {need} B > weight_floor {self.weight_floor} B "
                    f"(m_attn={self.m_attn}, m_mlp={self.m_mlp})"
                )
        else:
            if self.kv_slab is None or self.kv_slab_bytes < need or self.kv_slab_bytes > need * 2:
                self.kv_slab = None
                self.kv_slab_bytes = 0
                self.kv_slab = torch.empty(need, dtype=torch.uint8, device=self.dev)
                self.kv_slab_bytes = need

    def ResetKv(self, *, ReleaseSlab: bool = False) -> None:
        """Reset KV bump pointer at request end; optionally free live KV slab."""
        self.low_ptr = 0
        self._kv_reserved_bytes = 0
        self.ReleaseKvScratch()
        if self.mode == "live" and ReleaseSlab:
            self.kv_slab = None
            self.kv_slab_bytes = 0

    def BeginKvScratch(self, need_bytes: int) -> None:
        """Allocate temporary prefill-only sk/sv scratch (freed right after end_prefill in Phase 2)."""
        need = Align(need_bytes, 4096)
        if self.mode == "static":
            kv_floor = max(self.low_ptr, self._kv_reserved_bytes)
            if self.weight_floor - need < kv_floor:
                raise torch.OutOfMemoryError(
                    f"UnifiedArena(static): KV ({kv_floor} B) + scratch ({need} B) > weight_floor {self.weight_floor} B"
                )
            self.scratch_floor = self.weight_floor - need
            self.kv_scratch_ptr = self.scratch_floor
            self.kv_scratch_bytes = need
        else:
            self.kv_scratch_slab = torch.empty(need, dtype=torch.uint8, device=self.dev)
            self.kv_scratch_bytes = need
            self.kv_scratch_ptr = 0

    def AllocKvScratch(self, shape: tuple[int, ...], dtype: torch.dtype, dev=None) -> torch.Tensor:
        nb = Nbytes(shape, dtype)
        off = Align(self.kv_scratch_ptr, ALIGN)
        end = off + nb
        if self.mode == "static":
            if end > self.weight_floor:
                raise torch.OutOfMemoryError(f"UnifiedArena(static): KV scratch overflow {end} > {self.weight_floor}")
            buf = self.pool
        else:
            if self.kv_scratch_slab is None or end > self.kv_scratch_bytes:
                raise torch.OutOfMemoryError(f"UnifiedArena(live): KV scratch overflow {end} > {self.kv_scratch_bytes}")
            buf = self.kv_scratch_slab
        self.kv_scratch_ptr = end
        return buf[off:end].view(dtype).view(shape)

    def ReleaseKvScratch(self) -> None:
        """Immediately reclaim prefill-only sk/sv scratch (128 MiB @ 32k) before decode weight promotion."""
        self.kv_scratch_slab = None
        self.kv_scratch_bytes = 0
        self.kv_scratch_ptr = 0
        self.scratch_floor = self.weight_floor

    def AllocLow(self, shape: tuple[int, ...], dtype: torch.dtype, dev=None) -> torch.Tensor:
        """Bump-allocate a 256B-aligned tensor view from the low-end KV region."""
        nb = Nbytes(shape, dtype)
        off = Align(self.low_ptr, ALIGN)
        end = off + nb
        if self.mode == "static":
            limit = min(self.weight_floor, self.scratch_floor)
            if end > limit:
                raise torch.OutOfMemoryError(
                    f"UnifiedArena(static): low_ptr {end} B would overlap floor {limit} B"
                )
            buf = self.pool
        else:
            if self.kv_slab is None or end > self.kv_slab_bytes:
                raise torch.OutOfMemoryError(
                    f"UnifiedArena(live): KV alloc {end} B exceeds kv_slab {self.kv_slab_bytes} B"
                )
            buf = self.kv_slab
        self.low_ptr = end
        return buf[off:end].view(dtype).view(shape)

    def EstimateFp16KvBytes(self, capacity: int) -> int:
        # 2 * L tensors of [1, nkv, capacity, hd] fp16, each 256B aligned // 2 * L개의 [1, nkv, capacity, hd] fp16 텐서, 각각 256B 정렬
        one = Align(self.nkv * capacity * self.hd * 2, ALIGN)
        return self.l * 2 * one + 4096

    def EstimateKv4Bytes(
        self, capacity: int, n_prompt: int, packer: KVPacker, *, IncludeScratch: bool = False
    ) -> int:
        """Exact upper bound (with 256B per-tensor alignment slack) for ArenaPackedKVCache."""
        r = max(1, n_prompt - 1)
        c, h, d = packer.c, packer.h, packer.d
        s = 2 * packer.n_vout
        cap_k = packer.Budget(n_prompt) if packer.q.per_prompt else int(r * c * packer.q.pct / 100.0 * 1.5)
        k_esz = 4 if packer.k_out_dtype == torch.float32 else 2
        per_layer = (
            Align(h * d * 2) * 2                     # k0, v0 // k0, v0 버퍼
            + Align(r * (c // 2)) * 2                # kc, vc // kc, vc 버퍼
            + Align(r * 2 * 2)                       # vmm // vmm 버퍼
            + (Align(r * s * 2) * 2 if s else 0)     # vsv, vsp // vsv, vsp 버퍼
            + (
                Align(r * 2) + Align(r * 4) + Align(r * h) + Align(cap_k * k_esz) + Align(cap_k * 2)
                if packer.q.pct > 0 else 0
            )
            + Align(h * max(1, capacity - n_prompt) * d * 2) * 2  # ok, ov // 출력 토큰용 ok, ov 버퍼
        )
        sk_sv = (Align(h * capacity * d * 2) * 2) if IncludeScratch else 0
        return self.l * per_layer + sk_sv + 65536

    def MakeFp16Cache(self, capacity: int, dtype: torch.dtype = torch.float16) -> ArenaFp16Cache:
        self.BeginKvRegion(self.EstimateFp16KvBytes(capacity))
        return ArenaFp16Cache(self.l, self.nkv, capacity, self.hd, dtype, self.dev, self.AllocLow)

    def MakePackedKv4Cache(
        self, capacity: int, n_prompt: int, packer: KVPacker, *, SeparateScratch: bool = True
    ) -> PackedKVCache:
        if SeparateScratch:
            self.BeginKvRegion(self.EstimateKv4Bytes(capacity, n_prompt, packer, IncludeScratch=False))
            sk_sv = Align(packer.h * capacity * packer.d * 2) * 2 + 4096
            self.BeginKvScratch(sk_sv)
            return PackedKVCache(
                self.l, capacity, packer, pool_alloc=self.AllocLow, scratch_alloc=self.AllocKvScratch
            )
        self.BeginKvRegion(self.EstimateKv4Bytes(capacity, n_prompt, packer, IncludeScratch=True))
        return PackedKVCache(self.l, capacity, packer, pool_alloc=self.AllocLow)

    # High-end weight slots // 상위 주소 가중치 슬롯

    def SliceSpecs(self, buf: torch.Tensor, base_off: int, specs: list[tuple[str, tuple[int, int]]]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        off = base_off
        for name, shp in specs:
            nb = shp[0] * shp[1]
            out[name] = buf[off : off + nb].view(shp)
            off += Align(nb)
        return out

    def RepackAttnInto(
        self,
        li: int,
        host: dict,
        dst: dict[str, torch.Tensor],
        stage: torch.Tensor | None = None,
        *,
        UseQ4Hi: bool = False,
    ) -> None:
        pfx = f"model.layers.{li}.self_attn"
        # Reuse staging buffer if provided (<= 24 MiB) + fused HIP repack (0 temp buffers, 1x BW)
        q_h = host[(f"{pfx}.q_proj", "seg2_0")]
        q_raw = stage[: q_h.numel()].view(q_h.shape) if (stage is not None and stage.numel() >= q_h.numel()) else torch.empty(q_h.shape, dtype=torch.uint8, device=self.dev)
        q_raw.copy_(q_h, non_blocking=True)
        if UseQ4Hi:
            nk.RepackSeg2To22HiAdjInto(q_raw, dst["q_f3_hi"], self.h, self.h)
        else:
            nk.RepackSeg2To22HiInto(q_raw, dst["q_f3_hi"], self.h, self.h)

        o_h = host[(f"{pfx}.o_proj", "seg2_0")]
        o_raw = stage[: o_h.numel()].view(o_h.shape) if (stage is not None and stage.numel() >= o_h.numel()) else torch.empty(o_h.shape, dtype=torch.uint8, device=self.dev)
        o_raw.copy_(o_h, non_blocking=True)
        if UseQ4Hi:
            nk.RepackSeg2To22HiAdjInto(o_raw, dst["o_f3_hi"], self.h, self.h)
        else:
            nk.RepackSeg2To22HiInto(o_raw, dst["o_f3_hi"], self.h, self.h)

        k_h = host[(f"{pfx}.k_proj", "seg2_0")]
        v_h = host[(f"{pfx}.v_proj", "seg2_0")]
        if UseQ4Hi:
            k_raw = stage[: k_h.numel()].view(k_h.shape) if (stage is not None and stage.numel() >= k_h.numel()) else torch.empty(k_h.shape, dtype=torch.uint8, device=self.dev)
            k_raw.copy_(k_h, non_blocking=True)
            nk.RepackSeg2ToNibInto(k_raw, dst["k_seg2"], self.nkv * self.hd, self.h)
            v_raw = stage[: v_h.numel()].view(v_h.shape) if (stage is not None and stage.numel() >= v_h.numel()) else torch.empty(v_h.shape, dtype=torch.uint8, device=self.dev)
            v_raw.copy_(v_h, non_blocking=True)
            nk.RepackSeg2ToNibInto(v_raw, dst["v_seg2"], self.nkv * self.hd, self.h)
        else:
            dst["k_seg2"].copy_(k_h, non_blocking=True)
            dst["v_seg2"].copy_(v_h, non_blocking=True)

    def RepackMlpInto(self, li: int, host: dict, dst: dict[str, torch.Tensor], stage: torch.Tensor | None = None) -> None:
        pfx = f"model.layers.{li}.mlp"
        g_h = host[(f"{pfx}.gate_proj", "seg2_0")]
        g_raw = stage[: g_h.numel()].view(g_h.shape) if (stage is not None and stage.numel() >= g_h.numel()) else torch.empty(g_h.shape, dtype=torch.uint8, device=self.dev)
        g_raw.copy_(g_h, non_blocking=True)
        nk.RepackSeg2ToNibInto(g_raw, dst["gate_f3_nib"], self.i, self.h)

        u_h = host[(f"{pfx}.up_proj", "seg2_0")]
        u_raw = stage[: u_h.numel()].view(u_h.shape) if (stage is not None and stage.numel() >= u_h.numel()) else torch.empty(u_h.shape, dtype=torch.uint8, device=self.dev)
        u_raw.copy_(u_h, non_blocking=True)
        nk.RepackSeg2ToNibInto(u_raw, dst["up_f3_nib"], self.i, self.h)

        d_h = host[(f"{pfx}.down_proj", "seg2_0")]
        d_raw = stage[: d_h.numel()].view(d_h.shape) if (stage is not None and stage.numel() >= d_h.numel()) else torch.empty(d_h.shape, dtype=torch.uint8, device=self.dev)
        d_raw.copy_(d_h, non_blocking=True)
        nk.RepackSeg2ToDownColInto(d_raw, dst["down_f3_col"], self.h, self.i)

    def StaticFloorFor(self, m_attn: int, m_mlp: int) -> int:
        if m_mlp > 0:
            return self.mlp_offsets[self.keep_order[m_mlp - 1]]
        if m_attn > 0:
            return self.attn_offsets[self.keep_order[m_attn - 1]]
        return self.pool_bytes

    def SetResidency(
        self,
        m_attn: int,
        m_mlp: int,
        host: dict,
        engine: M1HipGraphDecoder,
    ) -> dict[str, int]:
        """Adjust resident Tier 2b (Attn) and Tier 2a (MLP) low-bit layers to (m_attn, m_mlp).
        In static mode, slot addresses are immutable so HIP Graph capture stays valid across transitions.
        In live mode, Attn and MLP slabs are sized exactly to (m_attn, m_mlp) so PyTorch live alloc <= budget."""
        m_attn = max(0, min(self.l, int(m_attn)))
        m_mlp = max(0, min(m_attn, int(m_mlp)))
        want_attn = set(self.keep_order[:m_attn])
        want_mlp = set(self.keep_order[:m_mlp])
        n_prom_attn = n_prom_mlp = 0

        # Safety-first ordering (Decision 11): downgrade d_layer_mode BEFORE releasing/moving any demoted slots // 안전 우선 순서 (결정 11): 강등된 슬롯을 해제/이동하기 전에 d_layer_mode 먼저 하향
        safe_attn = self.resident_attn & want_attn
        safe_mlp = self.resident_mlp & want_mlp
        engine.SetLayerModes([2 if i in safe_mlp else (1 if i in safe_attn else 0) for i in range(self.l)])

        if self.mode == "static":
            new_floor = self.StaticFloorFor(m_attn, m_mlp)
            if self.low_ptr > new_floor:
                raise torch.OutOfMemoryError(
                    f"UnifiedArena(static): KV low_ptr {self.low_ptr} B > target weight_floor {new_floor} B"
                )
            # Evicted layers simply drop from resident sets; fixed slot views stay bound (safe via d_layer_mode) // 축출된 층은 상주 집합에서만 제거; 고정 슬롯 뷰는 바인딩 유지 (d_layer_mode로 안전 보장)
            self.resident_attn &= want_attn
            self.resident_mlp &= want_mlp
            self.weight_floor = new_floor
            if self.kv_scratch_bytes == 0:
                self.scratch_floor = new_floor

            need_repack = any(li not in self.resident_attn for li in self.keep_order[:m_attn]) or any(
                li not in self.resident_mlp for li in self.keep_order[:m_mlp]
            )
            stage = torch.empty((self.i * (self.h // 2),), dtype=torch.uint8, device=self.dev) if need_repack else None
            use_q4hi = bool(getattr(engine, "use_q4hi", False))
            try:
                for li in self.keep_order[:m_attn]:
                    slots = self.SliceSpecs(self.pool, self.attn_offsets[li], self.attn_specs)
                    if li not in self.resident_attn:
                        self.RepackAttnInto(li, host, slots, stage=stage, UseQ4Hi=use_q4hi)
                        self.resident_attn.add(li)
                        n_prom_attn += 1
                    engine.BindLayerAux(li, slots, ClearGraphsIfMoved=True)
                for li in self.keep_order[:m_mlp]:
                    slots = self.SliceSpecs(self.pool, self.mlp_offsets[li], self.mlp_specs)
                    if li not in self.resident_mlp:
                        self.RepackMlpInto(li, host, slots, stage=stage)
                        self.resident_mlp.add(li)
                        n_prom_mlp += 1
                    engine.BindLayerAux(li, slots, ClearGraphsIfMoved=True)
            finally:
                del stage
        else:
            # Live mode: resize Attn and MLP contiguous slabs to exact target count // 라이브 모드: Attn 및 MLP 연속 슬랩을 정확한 목표 개수로 크기 조정
            if m_attn != self._live_attn_cap:
                old_buf = self._live_attn_buf
                old_cap = self._live_attn_cap
                new_buf = torch.empty(m_attn * self.attn_slot_bytes, dtype=torch.uint8, device=self.dev) if m_attn > 0 else None
                keep_n = min(old_cap, m_attn)
                if old_buf is not None and new_buf is not None and keep_n > 0:
                    new_buf[: keep_n * self.attn_slot_bytes].copy_(old_buf[: keep_n * self.attn_slot_bytes])
                # Clear old bindings before releasing old_buf so VRAM is freed immediately // old_buf 해제 전에 기존 바인딩을 지워 VRAM이 즉시 반환되도록 함
                for li in range(self.l):
                    engine.BindLayerAux(li, {k: None for k, _ in self.attn_specs}, ClearGraphsIfMoved=False)
                self._live_attn_buf = new_buf
                self._live_attn_cap = m_attn
                del old_buf
                self.resident_attn &= set(self.keep_order[:keep_n])
                engine.ClearGraphs()

            if m_mlp != self._live_mlp_cap:
                old_buf = self._live_mlp_buf
                old_cap = self._live_mlp_cap
                new_buf = torch.empty(m_mlp * self.mlp_slot_bytes, dtype=torch.uint8, device=self.dev) if m_mlp > 0 else None
                keep_n = min(old_cap, m_mlp)
                if old_buf is not None and new_buf is not None and keep_n > 0:
                    new_buf[: keep_n * self.mlp_slot_bytes].copy_(old_buf[: keep_n * self.mlp_slot_bytes])
                for li in range(self.l):
                    engine.BindLayerAux(li, {k: None for k, _ in self.mlp_specs}, ClearGraphsIfMoved=False)
                self._live_mlp_buf = new_buf
                self._live_mlp_cap = m_mlp
                del old_buf
                self.resident_mlp &= set(self.keep_order[:keep_n])
                engine.ClearGraphs()

            need_repack = any(self.keep_order[r] not in self.resident_attn for r in range(m_attn)) or any(
                self.keep_order[r] not in self.resident_mlp for r in range(m_mlp)
            )
            stage = torch.empty((self.i * (self.h // 2),), dtype=torch.uint8, device=self.dev) if need_repack else None
            use_q4hi = bool(getattr(engine, "use_q4hi", False))
            try:
                for r in range(m_attn):
                    li = self.keep_order[r]
                    slots = self.SliceSpecs(self._live_attn_buf, r * self.attn_slot_bytes, self.attn_specs)
                    if li not in self.resident_attn:
                        self.RepackAttnInto(li, host, slots, stage=stage, UseQ4Hi=use_q4hi)
                        self.resident_attn.add(li)
                        n_prom_attn += 1
                    engine.BindLayerAux(li, slots, ClearGraphsIfMoved=True)

                for r in range(m_mlp):
                    li = self.keep_order[r]
                    slots = self.SliceSpecs(self._live_mlp_buf, r * self.mlp_slot_bytes, self.mlp_specs)
                    if li not in self.resident_mlp:
                        self.RepackMlpInto(li, host, slots, stage=stage)
                        self.resident_mlp.add(li)
                        n_prom_mlp += 1
                    engine.BindLayerAux(li, slots, ClearGraphsIfMoved=True)
            finally:
                del stage

        self.m_attn = m_attn
        self.m_mlp = m_mlp
        modes = [2 if i in want_mlp else (1 if i in want_attn else 0) for i in range(self.l)]
        engine.SetLayerModes(modes)
        return {"m_attn": m_attn, "m_mlp": m_mlp, "promoted_attn": n_prom_attn, "promoted_mlp": n_prom_mlp}

    def Info(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "m_attn": self.m_attn,
            "m_mlp": self.m_mlp,
            "low_ptr": self.low_ptr,
            "pool_bytes": self.pool_bytes if self.mode == "static" else (
                self.kv_slab_bytes
                + self._live_attn_cap * self.attn_slot_bytes
                + self._live_mlp_cap * self.mlp_slot_bytes
            ),
            "weight_floor": self.weight_floor,
        }
