#!/usr/bin/env python3
"""Request-start state transition (progress.md decision 3): set which layers are 4-bit.

Layers that must go down are demoted (8 -> 4, frees the low segment); layers that must
go back up are promoted from a host-RAM copy of the low segments taken while the model
was all 8-bit (take_host_copy). Only 8 <-> 4 is supported.

With a WeightArena, the set of 4-bit layers must always be a prefix of the arena's
phase-0 order (demote_next / promote_prev move the KV boundary). task_order() gives
the single layer demotion order (also used by bit_selector); the named configs P2, G4, P9,
P13, P17, P20, A26, T28 are prefixes of it.
"""

from __future__ import annotations

import time
import weakref
from typing import Any

import torch

from nested_linear import (
    DemoteLayer,
    LayerBits,
    NestedModules,
    PromoteLayer,
)

N_LAYERS = 36
HOST_ALIGN = 4096

# Named configs (results/_queue/step24.sh); G4 = layers 8, 17, 30, 33 // 명명된 설정 (results/_queue/step24.sh); G4 = 층 8, 17, 30, 33
NAMED_BITS: dict[str, str] = {
    "P2": "888888888888888884888888888888488888",
    "G4": "".join("4" if l in (8, 17, 30, 33) else "8" for l in range(N_LAYERS)),
    "P9": "888848884888888884888888848844448488",
    "P13": "888844844888888884488884848844448488",
    "P17": "888844844848488884488844448844448488",
    "P20": "888844844444488884488844448844448448",
    "A26": "884844844444448884484844444444444448",
    "T28": "884844844444448484444844444444444448",
}
CHAIN = ("P2", "G4", "P9", "P13", "P17", "P20", "A26", "T28")
# Task order (progress.md 11/25 12:02): G4, then KL order inside A26, then ALT4 and layer 2; T28 adds 15, 19. // 작업 순서 (progress.md 11/25 12:02): G4, 이어서 A26 내부 KL 순서, ALT4 및 층 2; T28은 15, 19 추가
DOC_ORDER = (30, 17, 8, 33, 25, 29, 28, 31, 4, 18, 23, 5, 7, 12, 22, 10, 24, 9, 11, 34, 13, 26, 27, 32, 20, 2, 15, 19)
KL_TAIL = (21, 14, 6, 35, 16)  # Demotable layers after T28, in KL order (bit_selector reports drift from calibration) // T28 이후 강등 가능한 층, KL 순서 (bit_selector가 calibration 대비 편차 보고)
NEVER = (0, 1, 3)  # Never demoted; last in the arena order // 강등 제외; arena 순서의 마지막


def TaskOrder(n_layers: int = N_LAYERS) -> tuple[list[int], dict[str, int]]:
    """36-layer arena demote order DOC_ORDER + KL_TAIL + NEVER, where P2 c G4 c P9 c P13 c P17 c P20 c A26 c T28
    are prefixes, and the prefix length of each name."""
    order = list(DOC_ORDER + KL_TAIL + NEVER)
    if sorted(order) != list(range(n_layers)):
        raise ValueError(f"task order is not a permutation of {n_layers} layers")
    prefix: dict[str, int] = {}
    for name in CHAIN:
        s = NAMED_BITS[name]
        if len(s) != n_layers:
            raise ValueError(f"{name}: {len(s)} digits != {n_layers} layers")
        four = {i for i, c in enumerate(s) if c == "4"}
        if set(order[: len(four)]) != four:
            raise ValueError(f"{name}: 4-bit layers {sorted(four)} are not a prefix of the task order")
        prefix[name] = len(four)
    return order, prefix


def ParseBits(target, n_layers: int = N_LAYERS) -> list[int]:
    """list of ints | 'bits:<digits>' | '<digits>' | a NAMED_BITS key | 'fixed8' / 'fixed4'."""
    if isinstance(target, str):
        s = target.strip()
        if s in NAMED_BITS:
            s = NAMED_BITS[s]
        elif s.startswith("fixed"):
            s = s[len("fixed"):] * n_layers
        elif s.startswith("bits:"):
            s = s[len("bits:"):]
        if len(s) != n_layers or not s.isdigit():
            raise ValueError(f"{target!r}: expected {n_layers} digits")
        bits = [int(c) for c in s]
    else:
        bits = [int(b) for b in target]
    if len(bits) != n_layers:
        raise ValueError(f"target has {len(bits)} entries, expected {n_layers}")
    return bits


def BitsStr(bits: list[int]) -> str:
    return "bits:" + "".join(str(b) for b in bits)


# Host copy // 호스트 복사본


def RcOk(cr, rc) -> bool:
    succ = getattr(getattr(cr, "cudaError", None), "success", 0)
    if rc == succ:
        return True
    try:
        return int(rc) == 0
    except Exception:  # noqa: BLE001
        return False


def Unregister(ptr: int, buf: torch.Tensor) -> None:  # buf kept alive until unregistered // 등록 해제 전까지 buf 생존 유지
    try:
        torch.cuda.cudart().cudaHostUnregister(ptr)
    except Exception:  # noqa: BLE001
        pass


class HostSegments(dict):
    """(module name, buffer name) -> uint8 CPU tensor (views into one host buffer).

    memory: 'registered' (pageable buffer + cudaHostRegister, exact size), 'pinned'
    (torch pinned allocator; may round the reservation up to a power of two) or 'pageable'."""

    def __init__(self) -> None:
        super().__init__()
        self.buf: torch.Tensor | None = None
        self.memory = "none"
        self.nbytes = 0
        self.to_bits = None
        self._fin = None

    @property
    def IsPinned(self) -> bool:
        return self.memory in ("registered", "pinned")

    def Info(self) -> dict[str, Any]:
        return {"memory": self.memory, "nbytes": self.nbytes, "n_tensors": len(self), "to_bits": self.to_bits,
                "IsPinned": bool(self.buf is not None and self.buf.is_pinned())}

    def Close(self) -> None:
        """Drop the copies (unregister the host buffer if registered). Synchronize before if copies may be in flight."""
        self.clear()
        if self._fin is not None:
            self._fin()
            self._fin = None
        self.buf = None


def TakeHostCopy(model, *, to_bits: int = 4, Pin: bool = True, log=print) -> HostSegments:
    """Copy to host RAM, for every NestedLinear, the segment(s) that demotion 8 -> to_bits frees,
    keyed (module name, buffer name). Every module must still be at 8 bits (take it before any
    demotion; layers already demoted are not reloaded from the checkpoint). Works for plain
    buffers and arena views alike. pin: try cudaHostRegister, then the pinned allocator, then pageable."""
    mods = NestedModules(model)
    items: list[tuple[str, str, torch.Tensor]] = []
    for mn, m in mods:
        if m.n_present != len(m.widths):
            raise RuntimeError(f"{mn}: at {m.Bits} bits; take the host copy before any demotion")
        acc, n_keep = 0, 0
        for w in m.widths:
            if acc == to_bits:
                break
            acc += w
            n_keep += 1
        if acc != to_bits:
            raise ValueError(f"{mn}: to_bits={to_bits} is not a nested state of {m.widths}")
        for si in range(n_keep, len(m.widths)):
            for name, _f in m._seg_fields[si]:
                items.append((mn, name, getattr(m, name)))
    offs, off = [], 0
    for _mn, _name, t in items:
        offs.append(off)
        off = (off + t.numel() + HOST_ALIGN - 1) // HOST_ALIGN * HOST_ALIGN
    total = off

    hs = HostSegments()
    hs.to_bits = to_bits
    buf = None
    if Pin and torch.cuda.is_available():
        try:
            b = torch.empty(total + HOST_ALIGN, dtype=torch.uint8)
            b = b[(-b.data_ptr()) % HOST_ALIGN :][:total]  # Page-aligned start // 페이지 정렬된 시작 주소
            cr = torch.cuda.cudart()
            ptr = b.data_ptr()
            if RcOk(cr, cr.cudaHostRegister(ptr, total, 0)):
                buf, hs.memory = b, "registered"
                hs._fin = weakref.finalize(hs, Unregister, ptr, b)
                hs._fin.atexit = False
            else:
                del b
        except Exception as e:  # noqa: BLE001
            log(f"[host_copy] cudaHostRegister failed: {e}")
        if buf is None:
            try:
                buf, hs.memory = torch.empty(total, dtype=torch.uint8, pin_memory=True), "pinned"
            except Exception as e:  # noqa: BLE001
                log(f"[host_copy] pinned allocation of {total / 2**30:.2f} GiB failed: {e}; using pageable memory")
    if buf is None:
        buf, hs.memory = torch.empty(total, dtype=torch.uint8), "pageable"
    for (mn, name, t), o in zip(items, offs):
        h = buf[o : o + t.numel()].view(t.shape)
        h.copy_(t)  # D2H, synchronous // 동기식 D2H 복사
        hs[(mn, name)] = h
    hs.buf = buf
    hs.nbytes = sum(t.numel() for _mn, _n, t in items)
    log(f"[host_copy] {len(items)} tensors {hs.nbytes / 2**30:.3f} GiB ({hs.memory}, buffer {total / 2**30:.3f} GiB)")
    return hs


# Transition // 전환


def ArenaOrder(arena) -> list[int]:
    blocks = [b for b in arena.blocks if b["phase"] == 0]
    if any(b["to"] != 4 for b in blocks):
        raise NotImplementedError("arena phase 0 must be 8 -> 4")
    if arena.next_block > len(blocks):
        raise NotImplementedError("arena is past phase 0 (3/2-bit states)")
    return [b["layer"] for b in blocks]


def ApplyState(
    model,
    target_bits,
    *,
    arena=None,
    host=None,
    cache=None,
    kv_tokens_in_use: int | None = None,
    NonBlocking: bool | None = None,
) -> dict[str, Any]:
    """Bring the model to `target_bits` (36 entries of 8 or 4, or a 'bits:' string / NAMED_BITS key).
    Demotes first, then promotes (from `host`, see take_host_copy). With `arena`, both the current
    and the target 4-bit sets must be prefixes of the arena's phase-0 order; promotion then copies
    back into the arena and needs `cache` or `kv_tokens_in_use` (KV in use must not overlap).
    non_blocking: async H2D copies (default: when the host copy is pinned)."""
    n = int(getattr(getattr(model, "config", None), "num_hidden_layers", N_LAYERS))
    target = ParseBits(target_bits, n)
    cur = LayerBits(model, n)
    for name, bits in (("target", target), ("current", cur)):
        bad = sorted({b for b in bits if b not in (8, 4)})
        if bad:
            raise NotImplementedError(f"{name} state has {bad}-bit layers; only 8 <-> 4 is supported")
    down = [l for l in range(n) if cur[l] == 8 and target[l] == 4]
    up = [l for l in range(n) if cur[l] == 4 and target[l] == 8]
    if up and host is None:
        raise ValueError(f"layers {up} need promotion but no host copy was given")
    if NonBlocking is None:
        NonBlocking = bool(getattr(host, "IsPinned", False))
    if host is not None and getattr(host, "to_bits", 4) != 4:
        raise NotImplementedError(f"host copy is for 8 -> {host.to_bits}; only 8 <-> 4 is supported")

    dev = None
    for _n, m in NestedModules(model):
        dev = m.scale.device
        break
    on_cuda = dev is not None and dev.type == "cuda"
    if on_cuda:
        torch.cuda.synchronize(dev)
        a0, r0 = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
    t0 = time.perf_counter()

    demoted: list[int] = []
    promoted: list[int] = []
    bytes_down = bytes_up = 0
    if arena is not None:
        order = ArenaOrder(arena)
        four_cur = {l for l in range(n) if cur[l] == 4}
        four_tgt = {l for l in range(n) if target[l] == 4}
        j_cur = arena.next_block
        if set(order[:j_cur]) != four_cur:
            raise ValueError(
                f"current 4-bit layers {sorted(four_cur)} are not the arena prefix of {j_cur}: {order[:j_cur]}"
            )
        j = len(four_tgt)
        if set(order[:j]) != four_tgt:
            extra = sorted(four_tgt - set(order[:j]))
            raise ValueError(
                f"target 4-bit layers are not a prefix of the arena order {order}: "
                f"{extra} lie beyond position {j} (prefix of {j}: {order[:j]})"
            )
        if j > j_cur:
            r = arena.DemoteNext(model, j - j_cur)
            demoted, bytes_down = r["layers"], int(r["freed"])
        elif j < j_cur:
            r = arena.PromotePrev(model, j_cur - j, host, kv_tokens_in_use=kv_tokens_in_use, cache=cache,
                                   NonBlocking=NonBlocking)
            promoted, bytes_up = r["layers"], int(r["restored"])
    else:
        for l in down:
            bytes_down += DemoteLayer(model, l, 4)
            demoted.append(l)
        for l in up:
            bytes_up += PromoteLayer(model, l, 8, host, NonBlocking=NonBlocking)
            promoted.append(l)

    if on_cuda:
        torch.cuda.synchronize(dev)
    sec = time.perf_counter() - t0
    got = LayerBits(model, n)
    if got != target:
        raise RuntimeError(f"state mismatch after transition: {BitsStr(got)} != {BitsStr(target)}")
    out: dict[str, Any] = {
        "from": BitsStr(cur),
        "to": BitsStr(target),
        "demoted": demoted,
        "promoted": promoted,
        "bytes_down": bytes_down,
        "bytes_up": bytes_up,
        "seconds": sec,
        "non_blocking": NonBlocking,
    }
    if on_cuda:
        out.update({
            "mem_alloc_before": a0, "mem_alloc_after": torch.cuda.memory_allocated(dev),
            "mem_rsvd_before": r0, "mem_rsvd_after": torch.cuda.memory_reserved(dev),
        })
    if arena is not None:
        out.update({"arena_boundary": arena.boundary, "arena_capacity_tokens": arena.CapacityTokens})
    return out
