"""Fake 8-bit activation quantization (A8) of every NestedLinear matmul input during prefill.

Per-token dynamic symmetric int8: s = max|x| over the last dim / 127, xq = clamp(round(x / s), -127, 127) * s,
computed in fp32 (row chunks of QROWS), cast back to x's dtype; s = 0 rows stay 0. Applied only when the call
has more than one token (prefill); T == 1 decode (decode_step / decode_attn kernels, o_proj at T = 1) is untouched.

Covered call paths (installed by install(model); nothing in existing files is edited):
  - NestedLinear.forward (class-level patch): fused nk.linear and forward_prefusion both start there; covers q/k/v/o
    always and gate/up/down whenever prefill_mlp's chunked path does not engage.
  - prefill_mlp.chunked (module attribute replaced): copy of the original with the chunk input xc quantized once per
    chunk (shared by gate and up; per-token quant is row-wise, so per-chunk == whole) and the SiLU*up product h
    quantized before mm(down). Engage logic and op order unchanged.
State (module globals): MODE "off" | "quant" | "measure" (measure: compute error stats, feed the original x),
SCOPE set of proj names to quantize. MODE "off" runs exactly the original code path.
Verification: verify_begin() wraps F.linear / torch.mm / torch.matmul / torch.addmm and checks that each T > 1
matmul input is a tensor this module produced (by storage pointer, entry consumed on use).
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

import nested_linear
import prefill_mlp as pm

PROJ_SHORT = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o",
              "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down"}
ALL7 = ("q", "k", "v", "o", "gate", "up", "down")
VARIANTS = {"a8_all": frozenset(ALL7), "a8_nodown": frozenset(ALL7) - {"down"}}
STAT_GROUP = {"q": "qkv", "o": "o", "gate": "gate/up", "down": "down"}  # k, v share q's input; up shares gate's

MODE = "off"
SCOPE: frozenset = frozenset()
QROWS = 4096  # rows per fp32 temporary

_LABEL: dict[int, tuple[int, str]] = {}  # id(NestedLinear) -> (layer, short proj)
_ORIG_FORWARD = None
_ORIG_CHUNKED = None
STATS: dict[tuple[int, str], list[float]] = defaultdict(lambda: [0.0, 0.0])  # (layer, group) -> [sum err^2, sum x^2]
N_QUANT: dict[tuple[int, str], int] = defaultdict(int)  # quantize calls per (layer, proj) (k/v/up included)


def set_mode(mode: str, variant: str | None = None) -> None:
    global MODE, SCOPE
    if mode not in ("off", "quant", "measure"):
        raise ValueError(mode)
    MODE = mode
    SCOPE = VARIANTS[variant] if variant else frozenset()


def quant8(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    out = torch.empty_like(x2)
    for s in range(0, x2.shape[0], QROWS):
        xf = x2[s:s + QROWS].float()
        sc = xf.abs().amax(dim=-1, keepdim=True).div_(127.0)
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        out[s:s + QROWS] = xf.div_(sc).round_().clamp_(-127, 127).mul_(sc).to(x.dtype)
        del xf, sc
    return out.view(x.shape)


def _err_stats(x: torch.Tensor, xq: torch.Tensor) -> tuple[float, float]:
    n = x.shape[-1]
    x2, q2 = x.reshape(-1, n), xq.reshape(-1, n)
    e = s = 0.0
    for i in range(0, x2.shape[0], QROWS):
        xf = x2[i:i + QROWS].float()
        e += (q2[i:i + QROWS].float() - xf).pow_(2).sum().item()
        s += xf.pow_(2).sum().item()
    return e, s


def _maybe(x: torch.Tensor, layer: int, proj: str, uses: tuple[str, ...] | None = None) -> torch.Tensor:
    """x quantized (MODE quant, proj in SCOPE, > 1 token), else x. `uses`: projs consuming this tensor (verify)."""
    if MODE == "off" or proj not in SCOPE or x.numel() // x.shape[-1] <= 1:
        return x
    xq = quant8(x)
    for p in (uses or (proj,)):
        N_QUANT[(layer, p)] += 1
    if proj in STAT_GROUP and MODE == "measure":
        e, s = _err_stats(x, xq)
        st = STATS[(layer, STAT_GROUP[proj])]
        st[0] += e
        st[1] += s
    if MODE == "measure":
        return x
    if _VERIFY is not None:
        _VERIFY["pending"][xq.untyped_storage().data_ptr()] = [xq, layer, list(uses or (proj,))]
    return xq


def _forward(self, x):
    lab = _LABEL.get(id(self))
    if lab is not None and MODE != "off":
        x = _maybe(x, lab[0], lab[1])
    return _ORIG_FORWARD(self, x)


def _chunked(mlp, x: torch.Tensor):
    """prefill_mlp.chunked with A8 on the chunk inputs (identical to the original when MODE == 'off')."""
    if MODE == "off":
        return _ORIG_CHUNKED(mlp, x)
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    if pm.CHUNK <= 0 or not isinstance(gate, nested_linear.NestedLinear):
        return None
    rows = x.numel() // gate.in_features
    n = -(-rows // pm.CHUNK)
    silu = type(mlp.act_fn) in pm._SILU
    if nested_linear.KERNEL != "fused" or pm.peak_chunked(mlp, rows, n, silu) + pm.MARGIN > pm.peak_stock(mlp, rows):
        return None
    if (nested_linear._NK or nested_linear.fused_kernels()) is None:
        return None
    if not (isinstance(up, nested_linear.NestedLinear) and isinstance(down, nested_linear.NestedLinear)):
        return None
    if not (pm.nk.supported(gate, x) and pm.nk.supported(up, x) and pm.nk.supported(down, x)):
        return None
    L = _LABEL[id(gate)][0]
    x2 = x.reshape(rows, gate.in_features)
    wg = pm.nk.dequant_orig(gate)
    wu = pm.nk.dequant_orig(up)
    wd = pm.nk.dequant_orig(down)
    out = x.new_empty(rows, down.out_features)
    wdt = wd.t()
    b = pm.bounds(rows, n)
    for i in range(n):
        s, e = b[i], b[i + 1]
        xc = x2[s:e]
        xc = _maybe(xc, L, "gate", ("gate", "up")) if "gate" in SCOPE else xc  # gate and up share SCOPE membership
        g = F.linear(xc, wg)
        u = F.linear(xc, wu)
        del xc
        if silu:
            h = F.silu(g, inplace=True)
        else:
            h = mlp.act_fn(g)
        del g
        h.mul_(u)
        del u
        h = _maybe(h, L, "down")
        torch.mm(h, wdt, out=out[s:e])
        del h
    del wg, wu, wd, wdt
    return out.view(*x.shape[:-1], down.out_features)


def install(model) -> int:
    """Label the model's NestedLinears and patch the two call paths (idempotent). Returns #labelled modules."""
    global _ORIG_FORWARD, _ORIG_CHUNKED
    if VARIANTS["a8_all"] - {"up", "k", "v"} != set(STAT_GROUP):
        raise RuntimeError("stat groups out of sync")
    _LABEL.clear()
    for name, m in model.named_modules():
        if isinstance(m, nested_linear.NestedLinear):
            parts = name.split(".")  # model.layers.{L}.{self_attn|mlp}.{proj}
            _LABEL[id(m)] = (int(parts[2]), PROJ_SHORT[".".join(parts[3:])])
    if _ORIG_FORWARD is None:
        _ORIG_FORWARD = nested_linear.NestedLinear.forward
        nested_linear.NestedLinear.forward = _forward
    if _ORIG_CHUNKED is None:
        _ORIG_CHUNKED = pm.chunked
        pm.chunked = _chunked  # prefill_mlp.install's wrappers look `chunked` up in the module at call time
    return len(_LABEL)


def reset_counts() -> None:
    STATS.clear()
    N_QUANT.clear()


# ---------------------------------------------------------------- verification
_VERIFY: dict | None = None
_MM_ORIG: dict[str, object] = {}


def _rows(t: torch.Tensor) -> int:
    return t.numel() // t.shape[-1] if t.dim() else 0


def _check(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    V = _VERIFY
    if _rows(a) <= 1:
        V["t1"] += 1
        return
    ent = V["pending"].get(a.untyped_storage().data_ptr())
    if ent is not None and ent[0].untyped_storage().data_ptr() == a.untyped_storage().data_ptr():
        layer, p = ent[1], ent[2].pop(0)
        V["consumed"][(layer, p)] += 1
        if not ent[2]:
            del V["pending"][a.untyped_storage().data_ptr()]
        return
    wshape = tuple(b.shape)
    V["unquant"][(name, wshape)] += 1


def _wrap(name: str, orig):
    def f(a, b, *args, **kw):
        _check(name, a, b)
        return orig(a, b, *args, **kw)
    return f


def _wrap_addmm(orig):
    def f(inp, a, b, *args, **kw):
        _check("addmm", a, b)
        return orig(inp, a, b, *args, **kw)
    return f


def verify_begin() -> None:
    global _VERIFY
    _VERIFY = {"pending": {}, "consumed": defaultdict(int), "unquant": defaultdict(int), "t1": 0}
    _MM_ORIG.update({"linear": F.linear, "mm": torch.mm, "matmul": torch.matmul, "addmm": torch.addmm})
    F.linear = _wrap("linear", _MM_ORIG["linear"])
    torch.mm = _wrap("mm", _MM_ORIG["mm"])
    torch.matmul = _wrap("matmul", _MM_ORIG["matmul"])
    torch.addmm = _wrap_addmm(_MM_ORIG["addmm"])


def verify_end() -> dict:
    global _VERIFY
    F.linear = _MM_ORIG["linear"]
    torch.mm = _MM_ORIG["mm"]
    torch.matmul = _MM_ORIG["matmul"]
    torch.addmm = _MM_ORIG["addmm"]
    V = _VERIFY
    _VERIFY = None
    return {"consumed": dict(V["consumed"]), "unquant": {f"{k[0]}{list(k[1])}": v for k, v in V["unquant"].items()},
            "pending_left": len(V["pending"]), "t1_matmuls": V["t1"]}
