#!/usr/bin/env python3
"""One fixed GPU arena for the KV cache and the demotable NestedLinear segments.

Layout by address (one uint8 tensor, allocated once):

  [ KV region, grows upward | phase-1 segments in phase-1 demote order | phase-2 segments ... ]

Phase p frees, in every module of a layer, the segment that is (p+1)-th from the
bottom of the segments present at build time (8->4 frees the 4-bit low segment,
then 4->3 / 4->2 frees the middle one). The top segment, scale/zero/perm,
embeddings, norms and lm_head stay ordinary tensors outside the arena.

The demotable segment buffers of each NestedLinear are replaced by views into
the arena (data copied in). Demoting the next layer in arena order drops those
views and moves the KV boundary past that layer's bytes; nothing is freed to
the torch allocator. Demotion must follow arena order exactly.

KV is stored token-outermost: [capacity, n_layers, 2, kv_heads, head_dim] (fp16),
so growth appends along one axis into one contiguous region. ArenaCache writes
new tokens in place and returns strided per-layer K/V views [1, heads, L, dim].
"""

from __future__ import annotations

import gc
from typing import Any

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from nested_linear import DemoteLayer, LayerModules

ALIGN = 4096


def Align(x: int, a: int = ALIGN) -> int:
    return (int(x) + a - 1) // a * a


class WeightArena:
    def __init__(
        self,
        model,
        n_layers: int,
        phases: list[tuple[list[int], int]],
        *,
        device: torch.device | str,
        headroom_bytes: int,
        total_bytes: int | None = None,
        kv_dtype: torch.dtype = torch.float16,
        log=print,
    ) -> None:
        """phases: [(demote_order, to_bits), ...] in the order they will run."""
        cfg = model.config
        self.n_layers = int(n_layers)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.kv_dtype = kv_dtype
        esz = torch.empty((), dtype=kv_dtype).element_size()
        self.tok_bytes = self.n_layers * 2 * self.kv_heads * self.head_dim * esz

        # Plan segment offsets (relative to segment base) // 세그먼트 오프셋 계획 (세그먼트 기준 주소 상대값)
        plan: list[tuple[Any, str, torch.Tensor, int]] = []
        blocks: list[dict[str, Any]] = []
        off = 0
        for p, (order, to_bits) in enumerate(phases):
            if sorted(order) != list(range(self.n_layers)):
                raise ValueError(f"phase {p}: order is not a permutation of {self.n_layers} layers")
            for l in order:
                start = off
                for m in LayerModules(model, l):
                    si = m.n_present - 1 - p
                    if si < 1:
                        raise ValueError(f"layer {l}: phase {p} would free the top segment (n_present={m.n_present})")
                    for name, _f in m._seg_fields[si]:
                        t = getattr(m, name)
                        if t.dtype != torch.uint8 or not t.is_contiguous():
                            raise ValueError(f"layer {l} {name}: expected contiguous uint8")
                        off = Align(off)
                        plan.append((m, name, t, off))
                        off += t.numel()
                off = Align(off)
                blocks.append({"phase": p, "layer": int(l), "to": int(to_bits), "start": start, "end": off})
        seg_bytes = off
        if total_bytes is None:
            kv0 = Align(headroom_bytes)
        else:
            kv0 = (int(total_bytes) - seg_bytes) // ALIGN * ALIGN
            if kv0 < 0:
                raise ValueError(f"arena total {total_bytes} B < demotable segments {seg_bytes} B")

        # Allocate once, copy segments in, swap buffers for views // 한 번에 할당 후 세그먼트를 복사하고 뷰용 버퍼 교체
        self.buf = torch.empty(kv0 + seg_bytes, dtype=torch.uint8, device=device)
        self.base = self.buf.data_ptr()
        if self.base % 256:
            raise RuntimeError(f"arena base {self.base:#x} not 256-byte aligned")
        in_arena = set()
        self.seg_slots: dict[tuple[int, str], tuple[int, tuple[int, ...]]] = {}  # (id(module), buffer) -> (offset, shape); promote_prev // (id(모듈), 버퍼) -> (오프셋, 형상); promote_prev용
        t = v = None
        for m, name, t, o in plan:
            self.seg_slots[(id(m), name)] = (kv0 + o, tuple(t.shape))
            v = self.buf[kv0 + o : kv0 + o + t.numel()].view(t.shape)
            v.copy_(t)
            m._buffers[name] = v
            in_arena.add((id(m), name))
        del plan, t, v
        # Compact: copied-out segments shared allocator blocks with kept buffers (top segments, scale/zero/perm), so those blocks could not be released. // 압축: 복사해 나간 세그먼트가 유지된 버퍼(상위 세그먼트, scale/zero/perm)와 allocator 블록을 공유해 해제할 수 없었음.
        # Round-trip the kept NestedLinear buffers through host memory, then empty_cache. // 유지할 NestedLinear 버퍼를 호스트 메모리를 거쳐 왕복 복사한 뒤 empty_cache 호출.
        kept = [
            (m, name)
            for m in model.modules()
            if hasattr(m, "_seg_fields")
            for name in list(m._buffers)
            if (id(m), name) not in in_arena and m._buffers[name] is not None
        ]
        torch.cuda.synchronize(device)
        for m, name in kept:
            m._buffers[name] = m._buffers[name].cpu()
        gc.collect()
        torch.cuda.empty_cache()
        for m, name in kept:
            m._buffers[name] = m._buffers[name].to(device)
        torch.cuda.synchronize(device)
        for b in blocks:
            b["start"] += kv0
            b["end"] += kv0
        self.blocks = blocks
        self.next_block = 0
        self.boundary = kv0  # KV region = buf[:boundary] // KV 영역 = buf[:boundary]
        self.kv0_bytes = kv0
        self.SegBytes = seg_bytes
        self.total_bytes = kv0 + seg_bytes
        self._kv_cap = -1
        self._kv: torch.Tensor | None = None
        log(
            f"[arena] total={self.total_bytes / 2**30:.3f} GiB segs={seg_bytes / 2**30:.3f} GiB "
            f"kv0={kv0 / 2**30:.3f} GiB tok_bytes={self.tok_bytes} cap0={self.CapacityTokens} "
            f"cap_max={self.total_bytes // self.tok_bytes} blocks={len(blocks)}"
        )

    # State // 상태 관리
    @property
    def CapacityTokens(self) -> int:
        return self.boundary // self.tok_bytes

    def RemainingBlocks(self) -> list[dict[str, Any]]:
        return self.blocks[self.next_block :]

    def RemainingInPhase(self, phase: int) -> int:
        return sum(1 for b in self.RemainingBlocks() if b["phase"] == phase)

    def Info(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "seg_bytes": self.SegBytes,
            "kv0_bytes": self.kv0_bytes,
            "tok_bytes": self.tok_bytes,
            "kv_layout": [None, self.n_layers, 2, self.kv_heads, self.head_dim],
            "kv_dtype": str(self.kv_dtype),
            "cap0_tokens": self.kv0_bytes // self.tok_bytes,
            "cap_max_tokens": self.total_bytes // self.tok_bytes,
            "n_blocks": len(self.blocks),
            "align": ALIGN,
        }

    def KvView(self, need_tokens: int) -> torch.Tensor:
        cap = self.CapacityTokens
        if need_tokens > cap:
            raise torch.OutOfMemoryError(
                f"arena KV capacity {cap} tokens < {need_tokens} needed (boundary {self.boundary} B)"
            )
        if cap != self._kv_cap:
            self._kv = (
                self.buf[: cap * self.tok_bytes]
                .view(self.kv_dtype)
                .view(cap, self.n_layers, 2, self.kv_heads, self.head_dim)
            )
            self._kv_cap = cap
        return self._kv

    # Demote // 강등 처리
    def PlanK(self, need_tokens: int, k_min: int, k_max: int) -> int:
        """Blocks of the current phase needed so capacity >= need, clamped to [k_min, k_max]."""
        rem = self.RemainingBlocks()
        if not rem:
            return 0
        phase = rem[0]["phase"]
        same = [b for b in rem if b["phase"] == phase]
        need_b = need_tokens * self.tok_bytes
        j = len(same)
        for i, b in enumerate(same):
            if b["end"] >= need_b:
                j = i + 1
                break
        return max(1, min(len(same), max(k_min, min(k_max, j))))

    def DemoteNext(self, model, k: int) -> dict[str, Any]:
        """Demote the next k layers in arena order; move the KV boundary past their bytes."""
        layers, steps, freed = [], set(), 0
        for _ in range(k):
            if self.next_block >= len(self.blocks):
                break
            b = self.blocks[self.next_block]
            if b["start"] != self.boundary:
                raise RuntimeError(f"arena not contiguous: block start {b['start']} != boundary {self.boundary}")
            mods = LayerModules(model, b["layer"])
            for m in mods:
                for name, _f in m._seg_fields[-1]:
                    rel = getattr(m, name).data_ptr() - self.base
                    if not (b["start"] <= rel < b["end"]):
                        raise RuntimeError(
                            f"layer {b['layer']} {name}: segment at +{rel} not in block [{b['start']}, {b['end']})"
                        )
            frm = mods[0].Bits
            freed += DemoteLayer(model, b["layer"], b["to"])
            steps.add(f"{frm}to{b['to']}")
            layers.append(b["layer"])
            self.boundary = b["end"]
            self.next_block += 1
        return {"layers": layers, "step": "+".join(sorted(steps)), "freed": freed,
                "phase": self.blocks[self.next_block - 1]["phase"] if layers else None}

    def PromotePrev(
        self,
        model,
        k: int,
        host,
        *,
        kv_tokens_in_use: int | None = None,
        cache=None,
        NonBlocking: bool = False,
    ) -> dict[str, Any]:
        """Mirror of demote_next: restore the last k demoted layers (reverse arena order) by copying
        their segments from `host` ((module name, buffer name) -> uint8 tensor, taken before demotion)
        back into the same arena bytes, and move the KV boundary back to each block's start.
        KV tokens in use = max(kv_tokens_in_use, longest layer of `cache`); one of them is required.
        Raises if that KV would overlap a restored block (call at request start, after the cache reset)."""
        from nested_linear import Fields, ModuleNames

        if kv_tokens_in_use is None and cache is None:
            raise ValueError("promote_prev needs kv_tokens_in_use or cache (KV in use must not overlap the weights)")
        used = int(kv_tokens_in_use or 0)
        if cache is not None:
            used = max([used] + [int(layer.get_seq_length()) for layer in cache.layers])
        last = max(self.next_block - int(k), 0)
        if k > 0 and last < self.next_block and used * self.tok_bytes > self.blocks[last]["start"]:
            raise RuntimeError(
                f"KV in use {used} tokens ({used * self.tok_bytes} B) would overlap restored blocks from "
                f"+{self.blocks[last]['start']}; reset the KV cache before promoting (nothing changed)"
            )
        layers, steps, restored = [], set(), 0
        for _ in range(k):
            if self.next_block <= 0:
                break
            b = self.blocks[self.next_block - 1]
            if b["end"] != self.boundary:
                raise RuntimeError(f"arena not contiguous: block end {b['end']} != boundary {self.boundary}")
            if used * self.tok_bytes > b["start"]:
                raise RuntimeError(
                    f"layer {b['layer']}: KV in use {used} tokens ({used * self.tok_bytes} B) overlaps block "
                    f"[{b['start']}, {b['end']}); reset the KV cache before promoting"
                )
            jobs = []
            for mn, m in zip(ModuleNames(b["layer"]), LayerModules(model, b["layer"])):
                si = m.n_present
                if m.Bits != b["to"] or si >= len(m.widths):
                    raise RuntimeError(f"layer {b['layer']} {mn}: at {m.Bits} bits, block expects {b['to']}")
                src, into = {}, {}
                for fi in range(len(Fields(m.widths[si]))):
                    name = f"seg{si}_{fi}"
                    slot = self.seg_slots.get((id(m), name))
                    if slot is None:
                        raise RuntimeError(f"layer {b['layer']} {mn}.{name}: no arena slot recorded")
                    off, shape = slot
                    n = 1
                    for s in shape:
                        n *= s
                    if not (b["start"] <= off and off + n <= b["end"]):
                        raise RuntimeError(f"layer {b['layer']} {mn}.{name}: slot +{off} not in block [{b['start']}, {b['end']})")
                    if (mn, name) not in host:
                        raise KeyError(f"layer {b['layer']}: host copy has no {(mn, name)}")
                    src[name] = host[(mn, name)]
                    into[name] = self.buf[off : off + n].view(shape)
                jobs.append((m, src, into))
            frm = b["to"]
            for m, src, into in jobs:
                restored += m.Promote(src, into=into, NonBlocking=NonBlocking)
            to = {m.Bits for m, _s, _i in jobs}
            if len(to) != 1:
                raise RuntimeError(f"layer {b['layer']}: mixed bits {to} after promote")
            to = to.pop()
            steps.add(f"{frm}to{to}")
            layers.append(b["layer"])
            self.boundary = b["start"]
            self.next_block -= 1
        return {"layers": layers, "step": "+".join(sorted(steps)), "restored": restored, "kv_tokens_in_use": used,
                "phase": self.blocks[self.next_block]["phase"] if layers else None}

    def MakeCache(self) -> "ArenaCache":
        return ArenaCache(self)


class _ArenaLayer(CacheLayerMixin):
    is_sliding = False
    is_croppable = False

    def __init__(self, arena: WeightArena, idx: int) -> None:
        super().__init__()
        self.arena = arena
        self.idx = idx
        self.length = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        b, h, n, d = key_states.shape
        if b != 1:
            raise ValueError("ArenaCache supports batch size 1 only")
        if key_states.dtype != self.arena.kv_dtype:
            raise ValueError(f"key dtype {key_states.dtype} != arena kv dtype {self.arena.kv_dtype}")
        t0, t1 = self.length, self.length + n
        kv = self.arena.KvView(t1)
        kv[t0:t1, self.idx, 0].copy_(key_states[0].transpose(0, 1))
        kv[t0:t1, self.idx, 1].copy_(value_states[0].transpose(0, 1))
        self.length = t1
        self.keys = kv[:t1, self.idx, 0].permute(1, 0, 2).unsqueeze(0)
        self.values = kv[:t1, self.idx, 1].permute(1, 0, 2).unsqueeze(0)
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.length = 0
        self.keys = self.values = None
        self.is_initialized = False


class ArenaCache(Cache):
    """transformers Cache whose K/V live in the WeightArena KV region (batch 1)."""

    def __init__(self, arena: WeightArena) -> None:
        super().__init__(layers=[_ArenaLayer(arena, i) for i in range(arena.n_layers)])
        self.arena = arena
