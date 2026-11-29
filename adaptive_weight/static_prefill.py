#!/usr/bin/env python3
"""Static prefill: the large transient tensors of a long batch-1 fp16 prefill live at fixed offsets in ONE buffer.

Memory allocator half of the allocator (progress.md "할당기 설계 근거 (결정 5)"). KV and demotable segments already sit in
arena.py; this file places the length-proportional transients of prefill: layer input/output hidden states, attention
temporaries (q/k/v projections, q/k RMSNorm, RoPE, o_proj output) and MLP intermediates (dequantized weights, chunk or
full intermediates, MLP output), plus the fp32 RMSNorm scratch and the dequantized projection weights.

Same math as the stock path, op by op (stock = HF Qwen3DecoderLayer + NestedLinear fused path, T > GEMV_MAX_T:
nk.dequant_orig + F.linear; MLP = prefill_mlp.chunked when it engages, else stock Qwen3MLP), with outputs given by out= /
in place:
  RMSNorm  h32 = x.to(fp32) -> scratch; pow_(2); mean(-1, out=var); var.add_(eps).rsqrt_(); mul(x, var, out=scratch);
           o16.copy_(scratch) (== stock (h32 * r).to(fp16); mul(x, var, out=o16) is not bit-equal on ROCm);
           mul(w, o16, out=o16).
           q_norm / k_norm write back into the q / k projection output (in place).
  linear   nk_dequant_orig into a weight slot (same kernel call as nk.dequant_orig), torch.mm(x, w.t(), out=y)
           (F.linear on 2-D input without bias == mm(x, w.t())).
  RoPE     in place on q / k: r[..., :h] = -q[..., h:], r[..., h:] = q[..., :h] (== rotate_half), r *= sin, q *= cos,
           q += r (== (q*cos) + (rotate_half(q)*sin)); q keeps the stock memory layout [1, T, heads, dim].
  residual x.add_(o) and x.add_(mlp) in place: the hidden state stays in one slot X for the whole prefill (the
           embedding is written there by index_select(out=), == F.embedding).
Not placed (stay on the PyTorch allocator, measured by static_arena_check.py): the SDPA output [1, heads, T, dim]
(no out= variant) and HF's transpose(1, 2).contiguous() of it when it is not already [1, T, heads, dim], SDPA's
logsumexp / workspaces, the cos/sin tables of Qwen3RotaryEmbedding, the KV cache (its own region), logits, generate
bookkeeping. var buffers ([T, heads] fp32) are placed.

Offsets: derived at run time from shapes by one rule for every layer (layers repeat): layer_blocks() lists each block
of one layer with its size and lifetime in per-layer steps; make_plan places them at the lowest non-overlapping
offset in greedy-by-size order, else in the best of up to SEARCH seeded random orders (stops at the lower bound = max
live bytes); X lives across the whole layer. Plans are cached per T. The final model.norm uses
the offsets of the layer's input-norm blocks (free after the last layer). Offsets and sizes are multiples of ALIGN.

Buffer: a separate uint8 tensor allocated once (install(max_tokens=...) / reserve(), or lazily at the first eligible
prefill; grows by re-allocation when a longer prompt needs more), or a caller-provided uint8 CUDA tensor (buf=, e.g. a
slice of WeightArena.buf; then never re-allocated, longer prompts fall back to stock). ArenaLayout describes the
intended single-arena layout with two more regions given only as sizes (KV for max output tokens, transition buffer).

Switch: install(model) wraps model.model.embed_tokens / every decoder layer / model.model.norm (instance attributes,
installed after decode_step / prefill_mlp). Engaged only when ENABLED (NESTED_STATIC_PREFILL=1, default 0; module
global, may be reassigned), input_ids batch 1 with T >= MIN_T (NESTED_STATIC_MIN_T, default 2048), fp16 weights,
nested fused kernels, SiLU MLP, and every layer check passes; otherwise the previous forward runs untouched. A layer
runs static only if its input is the X slot, so after any fallback the rest of that forward is stock.
Caveats: the layer input is overwritten in place (do not use with output_hidden_states=True or forward hooks that keep
layer inputs/outputs); returned hidden states (last_hidden_state) are views of the buffer, valid until the next
static prefill.

  python static_prefill.py plan [--tokens 4070 8166 16360 24552 32745]     # CPU only: per-T buffer sizes
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

ENABLED = os.environ.get("NESTED_STATIC_PREFILL", "0") == "1"  # module global; may be reassigned at runtime
MIN_T = int(os.environ.get("NESTED_STATIC_MIN_T", "2048"))  # prompt tokens; must stay > nested_kernels.GEMV_MAX_T
ALIGN = 4096  # block offsets / sizes (caching allocator gives >= 512; GEMM operands keep their alignment)
MIB = 2**20
SEARCH = 4000  # random placement orders tried per new T when greedy by size is above the lower bound


def _al(n: int) -> int:
    return (int(n) + ALIGN - 1) // ALIGN * ALIGN


# ---------------------------------------------------------------- layout / plan (CPU)


@dataclass
class ArenaLayout:
    """One-arena layout by address: [transient | KV for max output tokens | transition buffer]. Sizes only; the KV and
    transition sizes come from another calculation (no logic here)."""

    transient_bytes: int
    kv_out_bytes: int = 0  # KV for the max output tokens
    transition_bytes: int = 0  # one layer's 8-bit segment (restore path)

    def regions(self) -> dict[str, tuple[int, int]]:
        o, r = 0, {}
        for k in ("transient", "kv_out", "transition"):
            n = _al(getattr(self, f"{k}_bytes"))
            r[k] = (o, n)
            o += n
        return r

    @property
    def total_bytes(self) -> int:
        return sum(n for _, n in self.regions().values())


def dims_of_config(cfg) -> dict[str, int]:
    hd = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
    H, I = int(cfg.hidden_size), int(cfg.intermediate_size)
    nq, nkv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    return {"H": H, "I": I, "nq": nq, "nkv": nkv, "hd": hd,
            "wq": nq * hd * H * 2, "wk": nkv * hd * H * 2, "wv": nkv * hd * H * 2, "wo": H * nq * hd * 2,
            "wg": I * H * 2, "wu": I * H * 2, "wd": H * I * 2}


def mlp_mode(mlp, rows: int, check_runtime: bool = True) -> tuple[str, int]:
    """("chunked", n) when prefill_mlp.chunked would run for this mlp and rows, else ("stock", 0).
    check_runtime=False: shape rule only (CPU planning; assumes prefill_mlp installed and fused kernels)."""
    import prefill_mlp

    if check_runtime:
        f = mlp.__dict__.get("forward")
        if f is None or getattr(f, "__module__", None) != "prefill_mlp":
            return "stock", 0
    if prefill_mlp.CHUNK <= 0:
        return "stock", 0
    n = -(-rows // prefill_mlp.CHUNK)
    silu = type(mlp.act_fn) in prefill_mlp._SILU
    if prefill_mlp.peak_chunked(mlp, rows, n, silu) + prefill_mlp.MARGIN > prefill_mlp.peak_stock(mlp, rows):
        return "stock", 0
    if check_runtime:
        import nested_linear

        if nested_linear.KERNEL != "fused" or (nested_linear._NK or nested_linear.fused_kernels()) is None:
            return "stock", 0
    return "chunked", n


def layer_blocks(d: dict[str, int], T: int, mode: str, n_chunks: int) -> list[tuple[str, int, int, int]]:
    """(name, bytes, alloc step, free step) of one static layer; steps are the op order of _layer_static."""
    H, I, nq, nkv, hd = d["H"], d["I"], d["nq"], d["nkv"], d["hd"]
    U, Uq, Uk = T * H * 2, T * nq * hd * 2, T * nkv * hd * 2
    END = 20
    B = [
        ("X", U, 0, END),  # hidden state, whole prefill
        ("S1", T * H * 4, 0, 1), ("VAR1", T * 4, 0, 1), ("N1", U, 0, 4),  # input RMSNorm
        ("WQ", d["wq"], 1, 2), ("Q", Uq, 1, 10),
        ("WK", d["wk"], 2, 3), ("K", Uk, 2, 10),  # alive through SDPA (read directly when there is no cache)
        ("WV", d["wv"], 3, 4), ("V", Uk, 3, 10),
        ("SQ", T * nq * hd * 4, 4, 5), ("VARQ", T * nq * 4, 4, 5),  # q_norm (in place on Q)
        ("SK", T * nkv * hd * 4, 5, 6), ("VARK", T * nkv * 4, 5, 6),  # k_norm (in place on K)
        ("RQ", Uq, 6, 7), ("RK", Uk, 7, 8),  # RoPE rotate_half scratch; 8 cache.update, 9 SDPA
        ("WO", d["wo"], 10, 11), ("O", U, 10, 12),  # 11 x += O
        ("S2", T * H * 4, 12, 13), ("VAR2", T * 4, 12, 13),  # post-attention RMSNorm
    ]
    if mode == "chunked":
        import prefill_mlp

        b = prefill_mlp.bounds(T, n_chunks)
        crow = max(b[i + 1] - b[i] for i in range(n_chunks))
        B += [("N2", U, 12, 15), ("WG", d["wg"], 13, 15), ("WU", d["wu"], 13, 15), ("WD", d["wd"], 13, 15),
              ("M", U, 13, 16), ("GC", crow * I * 2, 14, 15), ("UC", crow * I * 2, 14, 15)]  # 15 x += M
    else:
        B += [("N2", U, 12, 15), ("WG", d["wg"], 13, 14), ("G", T * I * 2, 13, 17),
              ("WU", d["wu"], 14, 15), ("UU", T * I * 2, 14, 16),
              ("WD", d["wd"], 16, 17), ("M", U, 16, 18)]  # 17 x += M
    return [(k, _al(s), a, f) for k, s, a, f in B]


@dataclass
class Plan:
    T: int
    mode: str
    n_chunks: int
    total: int
    lower_bound: int
    off: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> (offset, bytes)

    def info(self) -> dict[str, Any]:
        return {"T": self.T, "mlp_mode": self.mode, "n_chunks": self.n_chunks, "bytes": self.total,
                "mib": round(self.total / MIB, 2), "lower_bound_mib": round(self.lower_bound / MIB, 2),
                "blocks_mib": {k: [round(o / MIB, 2), round(s / MIB, 2)] for k, (o, s) in self.off.items()}}


def _place(B, order) -> tuple[int, dict[str, int]]:
    """Blocks in `order`, each at the lowest offset free of lifetime-overlapping placed blocks (first gap)."""
    placed, off, top = [], {}, 0
    for i in order:
        k, s, a, f = B[i]
        x = 0
        for o, e in sorted((o, e) for o, e, pa, pf in placed if pa < f and pf > a):
            if o - x >= s:
                break
            x = max(x, e)
        off[k] = x
        placed.append((x, x + s, a, f))
        top = max(top, x + s)
    return top, off


def make_plan(d: dict[str, int], T: int, mode: str, n_chunks: int) -> Plan:
    """Greedy by size first; if above the lower bound, up to SEARCH seeded random placement orders (stop at the bound,
    keep the smallest). ~0.1 s per new T on CPU; cached per T by the runtime."""
    import random

    B = layer_blocks(d, T, mode, n_chunks)
    ev = sorted([(f, 0, -s) for _, s, _, f in B] + [(a, 1, s) for _, s, a, _ in B])  # frees before allocs at t
    lb = cur = 0
    for _, _, ds in ev:
        cur += ds
        lb = max(lb, cur)
    idx = list(range(len(B)))
    best = _place(B, sorted(idx, key=lambda i: (-B[i][1], B[i][2])))
    rng = random.Random(0)
    for _ in range(SEARCH):
        if best[0] <= lb:
            break
        c = _place(B, rng.sample(idx, len(idx)))
        if c[0] < best[0]:
            best = c
    top, off = best
    return Plan(T, mode, n_chunks, int(top), int(lb), {k: (off[k], s) for k, s, _, _ in B})


def uncovered_estimate(d: dict[str, int], T: int) -> dict[str, int]:
    """Bytes the static path still takes from the PyTorch allocator during prefill (expected, not measured)."""
    nq, hd = d["nq"], d["hd"]
    return {"sdpa_out": T * nq * hd * 2, "sdpa_contiguous_copy_if_not_BTHD": T * nq * hd * 2,
            "sdpa_logsumexp": T * nq * 4, "cos_sin_fp16": 2 * T * hd * 2,
            "rotary_fp32_temps_before_layers": T * (hd // 2) * 4 + 3 * T * hd * 4}


# ---------------------------------------------------------------- runtime


class _State:
    def __init__(self, model, buf: torch.Tensor | None) -> None:
        self.dims = dims_of_config(model.config)
        self.buf = buf
        self.own = buf is None
        self.plans: dict[tuple[int, str, int], Plan] = {}
        self.plan: Plan | None = None  # active plan of the current static prefill
        self.x_ptr = 0
        self.stats = {"prefills": 0, "static_layers": 0, "fallback_layers": 0, "last_static_layers": 0,
                      "last_fallback": None, "reallocs": 0}

    def plan_for(self, T: int, mode: str, n: int) -> Plan:
        k = (T, mode, n)
        p = self.plans.get(k)
        if p is None:
            p = self.plans[k] = make_plan(self.dims, T, mode, n)
        return p

    def ensure(self, need: int, dev) -> bool:
        if self.buf is not None and self.buf.numel() >= need:
            return True
        if not self.own:
            return False
        if self.buf is not None:
            self.stats["reallocs"] += 1
        self.buf = None
        self.buf = torch.empty(need, dtype=torch.uint8, device=dev)
        return True

    def view(self, name: str, shape, dtype=torch.float16) -> torch.Tensor:
        o, s = self.plan.off[name]
        n = 1
        for x in shape:
            n *= int(x)
        nb = n * dtype.itemsize
        if nb > s:
            raise RuntimeError(f"static_prefill: block {name} {nb} B > planned {s} B")
        return self.buf[o: o + nb].view(dtype).view(*shape)


def _dequant_into(nl, w: torch.Tensor) -> torch.Tensor:
    """nested_kernels.dequant_orig with a caller-given fp16 [out, in] output (same kernel call, same bits)."""
    import nested_kernels as nk

    L = nk.lib()
    dev = nl.scale.device
    f = nk.field_ptrs(nl)
    r = nl.bits
    err = nk._launch(dev, L.nk_dequant_orig, nk.mode_of(nl._seg_fields), f[0], f[1], f[2], f[3], nl.scale.data_ptr(),
                     nl.zero.data_ptr(), (2 ** (8 - r) - 1) / 2, nl.inv.data_ptr(), w.data_ptr(),
                     nl.out_features, nl.in_features, nk._stream(dev))
    if err:
        raise RuntimeError(f"nk_dequant_orig error {err}")
    return w


def _linear_into(nl, x2: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _dequant_into(nl, w)
    torch.mm(x2, w.t(), out=y)  # == F.linear(x2, w) for 2-D x2 without bias
    return y


def _rms_into(x, weight, eps, s32, var, out):
    """Qwen3RMSNorm.forward(x) -> out (fp16, may be x itself); s32 fp32 like x, var fp32 [..., 1]."""
    s32.copy_(x)  # hidden_states.to(torch.float32)
    s32.pow_(2)
    torch.mean(s32, -1, keepdim=True, out=var)
    var.add_(eps).rsqrt_()
    # h32 * r into the fp32 scratch, then .to(fp16) by copy_. Not mul(x, var, out=fp16 out): on ROCm that mixed-dtype
    # store differs from (h32 * r).to(fp16) by 1 fp16 ulp on some elements (static_diag.py, 2026-11-25).
    torch.mul(x, var, out=s32)
    out.copy_(s32)
    torch.mul(weight, out, out=out)
    return out


def _rope_(q, cos, sin, r):
    """In place q = (q * cos) + (rotate_half(q) * sin); r: scratch shaped like q."""
    h = q.shape[-1] // 2
    torch.neg(q[..., h:], out=r[..., :h])
    r[..., h:].copy_(q[..., :h])
    r.mul_(sin)
    q.mul_(cos)
    q.add_(r)


def _checks(layer, x, position_embeddings, st: _State) -> str | None:
    """None if the static layer can run; else the reason."""
    import nested_kernels as nk
    import nested_linear

    p = st.plan
    if p is None or not ENABLED:
        return "inactive"
    if layer.training or torch.is_grad_enabled():
        return "training / grad enabled"
    if x.dim() != 3 or x.shape[0] != 1 or x.shape[1] != p.T or x.data_ptr() != st.x_ptr or not x.is_contiguous():
        return "input not the X slot"
    if x.dtype != torch.float16 or position_embeddings is None:
        return "dtype/position_embeddings"
    if nested_linear.KERNEL != "fused" or (nested_linear._NK or nested_linear.fused_kernels()) is None:
        return "kernel"
    if p.T <= nk.GEMV_MAX_T:
        return "T <= GEMV_MAX_T"
    a, mlp = layer.self_attn, layer.mlp
    if "forward" in a.__dict__ or "forward" in layer.input_layernorm.__dict__ or "forward" in layer.post_attention_layernorm.__dict__:
        return "foreign forward wrapper"
    f = mlp.__dict__.get("forward")
    if f is not None and getattr(f, "__module__", None) != "prefill_mlp":
        return "foreign mlp wrapper"
    import prefill_mlp

    if type(mlp.act_fn) not in prefill_mlp._SILU:
        return "act not SiLU"
    d = st.dims
    mods = (a.q_proj, a.k_proj, a.v_proj, a.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    for m in mods:
        if not isinstance(m, nested_linear.NestedLinear) or not nk.supported(m, x):
            return "projection not nested/supported"
    if a.head_dim != d["hd"] or getattr(a, "sliding_window", None) is not None:
        return "attention shape"
    for nm in (layer.input_layernorm, layer.post_attention_layernorm, a.q_norm, a.k_norm):
        if nm.weight.dtype != torch.float16:
            return "norm weight dtype"
    mode, n = mlp_mode(mlp, p.T)
    if (mode, n) != (p.mode, p.n_chunks):
        return "mlp mode differs from plan"
    cos, sin = position_embeddings
    if cos.dtype != torch.float16 or sin.dtype != torch.float16 or cos.shape[-2] != p.T:
        return "cos/sin"
    return None


def _layer_static(layer, x, attention_mask, position_ids, past_key_values, use_cache, position_embeddings, kwargs,
                  st: _State) -> torch.Tensor:
    p, v, d = st.plan, st.view, st.dims
    T, H, I, nq, nkv, hd = p.T, d["H"], d["I"], d["nq"], d["nkv"], d["hd"]
    f32 = torch.float32
    a, mlp = layer.self_attn, layer.mlp
    ln1, ln2 = layer.input_layernorm, layer.post_attention_layernorm

    # attention block
    n1 = _rms_into(x, ln1.weight, ln1.variance_epsilon, v("S1", (1, T, H), f32), v("VAR1", (1, T, 1), f32),
                   v("N1", (1, T, H)))
    n1 = n1.view(T, H)
    q = _linear_into(a.q_proj, n1, v("WQ", (nq * hd, H)), v("Q", (T, nq * hd)))
    k = _linear_into(a.k_proj, n1, v("WK", (nkv * hd, H)), v("K", (T, nkv * hd)))
    vv = _linear_into(a.v_proj, n1, v("WV", (nkv * hd, H)), v("V", (T, nkv * hd)))
    q4, k4 = q.view(1, T, nq, hd), k.view(1, T, nkv, hd)
    _rms_into(q4, a.q_norm.weight, a.q_norm.variance_epsilon, v("SQ", (1, T, nq, hd), f32),
              v("VARQ", (1, T, nq, 1), f32), q4)
    _rms_into(k4, a.k_norm.weight, a.k_norm.variance_epsilon, v("SK", (1, T, nkv, hd), f32),
              v("VARK", (1, T, nkv, 1), f32), k4)
    cos, sin = position_embeddings
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    query, key = q4.transpose(1, 2), k4.transpose(1, 2)
    _rope_(query, cos, sin, v("RQ", (1, T, nq, hd)).transpose(1, 2))
    _rope_(key, cos, sin, v("RK", (1, T, nkv, hd)).transpose(1, 2))
    value = vv.view(1, T, nkv, hd).transpose(1, 2)
    if past_key_values is not None:
        key, value = past_key_values.update(key, value, a.layer_idx)
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward

    attn_if = ALL_ATTENTION_FUNCTIONS.get_interface(a.config._attn_implementation, eager_attention_forward)
    o, _w = attn_if(a, query, key, value, attention_mask, dropout=0.0, scaling=a.scaling,
                    sliding_window=a.sliding_window, position_ids=position_ids, use_cache=use_cache, **kwargs)
    del query, key, value, _w
    o2 = o.reshape(T, -1).contiguous()  # stock: reshape(*input_shape, -1).contiguous()
    del o
    O = _linear_into(a.o_proj, o2, v("WO", (H, nq * hd)), v("O", (T, H)))
    del o2
    x.add_(O.view(1, T, H))  # residual + attn

    # MLP block
    n2 = _rms_into(x, ln2.weight, ln2.variance_epsilon, v("S2", (1, T, H), f32), v("VAR2", (1, T, 1), f32),
                   v("N2", (1, T, H)))
    n2 = n2.view(T, H)
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    M = v("M", (T, H))
    if p.mode == "chunked":  # prefill_mlp.chunked, buffers placed
        import prefill_mlp

        wg = _dequant_into(gate, v("WG", (I, H)))
        wu = _dequant_into(up, v("WU", (I, H)))
        wd = _dequant_into(down, v("WD", (H, I)))
        wgt, wut, wdt = wg.t(), wu.t(), wd.t()
        b = prefill_mlp.bounds(T, p.n_chunks)
        o_gc, _ = p.off["GC"]
        o_uc, _ = p.off["UC"]
        for i in range(p.n_chunks):
            s, e = b[i], b[i + 1]
            r = e - s
            g = st.buf[o_gc: o_gc + r * I * 2].view(torch.float16).view(r, I)
            u = st.buf[o_uc: o_uc + r * I * 2].view(torch.float16).view(r, I)
            xc = n2[s:e]
            torch.mm(xc, wgt, out=g)
            torch.mm(xc, wut, out=u)
            F.silu(g, inplace=True)
            g.mul_(u)
            torch.mm(g, wdt, out=M[s:e])
    else:  # stock Qwen3MLP: down(act(gate(x)) * up(x)); one dequantized weight at a time
        G = _linear_into(gate, n2, v("WG", (I, H)), v("G", (T, I)))
        F.silu(G, inplace=True)
        Uu = _linear_into(up, n2, v("WU", (I, H)), v("UU", (T, I)))
        G.mul_(Uu)
        _linear_into(down, G, v("WD", (H, I)), M)
    x.add_(M.view(1, T, H))  # residual + mlp
    return x


def reserve(model, T: int) -> Plan | None:
    """Allocate (or grow) the buffer for a prompt of T tokens now; None if not installed."""
    st = getattr(model, "_static_prefill", None)
    if st is None:
        return None
    mode, n = mlp_mode(model.model.layers[0].mlp, T)
    p = st.plan_for(T, mode, n)
    dev = model.model.embed_tokens.weight.device
    return p if st.ensure(p.total, dev) else None


def install(model, max_tokens: int | None = None, buf: torch.Tensor | None = None) -> bool:
    """Wrap embed_tokens, every decoder layer and model.norm (instance attributes). Call after decode_step /
    prefill_mlp installs. max_tokens: allocate the buffer now for that prompt length. buf: caller-owned uint8 CUDA
    tensor used instead of an own allocation. The path runs only while ENABLED is true."""
    if getattr(model, "_static_prefill", None) is not None:
        return True
    try:
        import nested_kernels as nk

        nk.lib()
    except RuntimeError:
        return False
    if buf is not None and (buf.dtype != torch.uint8 or not buf.is_cuda or not buf.is_contiguous()
                            or buf.data_ptr() % 512):
        raise ValueError("static_prefill: buf must be a contiguous uint8 CUDA tensor aligned to 512 B")
    st = _State(model, buf)
    model._static_prefill = st
    inner = model.model
    emb = inner.embed_tokens
    emb_stock = emb.forward

    def emb_fwd(input_ids, _emb=emb, _stock=emb_stock, _st=st):
        _st.plan = None
        _st.x_ptr = 0
        if (ENABLED and not torch.is_grad_enabled() and isinstance(input_ids, torch.Tensor) and input_ids.dim() == 2
                and input_ids.shape[0] == 1
                and input_ids.shape[1] >= MIN_T and _emb.weight.is_cuda and _emb.weight.dtype == torch.float16
                and _emb.max_norm is None):
            T = int(input_ids.shape[1])
            mode, n = mlp_mode(model.model.layers[0].mlp, T)
            p = _st.plan_for(T, mode, n)
            if _st.ensure(p.total, _emb.weight.device):
                _st.plan = p
                X = _st.view("X", (T, _st.dims["H"]))
                torch.index_select(_emb.weight, 0, input_ids.reshape(-1), out=X)  # == F.embedding
                _st.x_ptr = X.data_ptr()
                _st.stats["prefills"] += 1
                _st.stats["last_static_layers"] = 0
                _st.stats["last_fallback"] = None
                return X.view(1, T, _st.dims["H"])
            _st.stats["last_fallback"] = "buffer too small (caller-owned buf)"
        return _stock(input_ids)

    emb.forward = emb_fwd

    for layer in inner.layers:
        stock = layer.forward

        def fwd(hidden_states, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                position_embeddings=None, _layer=layer, _stock=stock, _st=st, **kwargs):
            if _st.plan is not None:
                why = _checks(_layer, hidden_states, position_embeddings, _st)
                if why is None:
                    y = _layer_static(_layer, hidden_states, attention_mask, position_ids, past_key_values, use_cache,
                                      position_embeddings, kwargs, _st)
                    _st.stats["static_layers"] += 1
                    _st.stats["last_static_layers"] += 1
                    return y
                if hidden_states.data_ptr() == _st.x_ptr:  # first fallback of this prefill
                    _st.stats["fallback_layers"] += 1
                    _st.stats["last_fallback"] = f"layer {_layer.self_attn.layer_idx}: {why}"
                    _st.plan = None  # rest of this forward is stock
            return _stock(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                          past_key_values=past_key_values, use_cache=use_cache,
                          position_embeddings=position_embeddings, **kwargs)

        layer.forward = fwd

    norm = inner.norm
    norm_stock = norm.forward

    def norm_fwd(hidden_states, _norm=norm, _stock=norm_stock, _st=st):
        p = _st.plan
        if (p is not None and ENABLED and hidden_states.data_ptr() == _st.x_ptr and hidden_states.dim() == 3
                and hidden_states.shape[1] == p.T and _norm.weight.dtype == torch.float16):
            T, H = p.T, _st.dims["H"]
            y = _rms_into(hidden_states, _norm.weight, _norm.variance_epsilon, _st.view("S1", (1, T, H), torch.float32),
                          _st.view("VAR1", (1, T, 1), torch.float32), _st.view("N1", (1, T, H)))
            _st.plan = None
            return y
        _st.plan = None
        return _stock(hidden_states)

    norm.forward = norm_fwd
    if max_tokens:
        reserve(model, int(max_tokens))
    return True


def stats(model) -> dict[str, Any]:
    st = getattr(model, "_static_prefill", None)
    if st is None:
        return {"installed": False}
    return {"installed": True, "enabled": ENABLED, "min_t": MIN_T,
            "buffer_bytes": int(st.buf.numel()) if st.buf is not None else 0, "own_buffer": st.own, **st.stats}


# ---------------------------------------------------------------- CLI (CPU)


def _cpu_dims() -> tuple[dict[str, int], Any]:
    from nested_longctx_eval import BF16_DIR

    c = json.loads((BF16_DIR / "config.json").read_text())
    cfg = SimpleNamespace(**c)
    d = dims_of_config(cfg)
    from transformers.activations import ACT2FN

    lin = lambda i, o: SimpleNamespace(in_features=i, out_features=o)  # noqa: E731
    mlp = SimpleNamespace(gate_proj=lin(d["H"], d["I"]), up_proj=lin(d["H"], d["I"]), down_proj=lin(d["I"], d["H"]),
                          act_fn=ACT2FN[c["hidden_act"]])
    return d, mlp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan", help="CPU: buffer size per prompt length (Qwen3-8B dims, prefill_mlp shape rule)")
    pp.add_argument("--tokens", type=int, nargs="+", default=[4070, 8166, 16360, 24552, 32745])
    pp.add_argument("--json", action="store_true")
    args = ap.parse_args()
    d, mlp = _cpu_dims()
    rows = []
    for T in args.tokens:
        mode, n = mlp_mode(mlp, T, check_runtime=False)
        p = make_plan(d, T, mode, n)
        u = uncovered_estimate(d, T)
        rows.append({**p.info(), "uncovered_est_mib": {k: round(x / MIB, 2) for k, x in u.items()}})
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print("| T | mlp | buffer MiB | LB MiB | X MiB | sdpa out MiB | (+ contiguous copy) | cos/sin MiB |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            u = r["uncovered_est_mib"]
            print(f"| {r['T']} | {r['mlp_mode']}{'/' + str(r['n_chunks']) if r['n_chunks'] else ''} | {r['mib']} | "
                  f"{r['lower_bound_mib']} | {r['blocks_mib']['X'][1]} | {u['sdpa_out']} | "
                  f"{u['sdpa_contiguous_copy_if_not_BTHD']} | {u['cos_sin_fp16']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
