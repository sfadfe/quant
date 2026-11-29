"""Chunked MLP for long prefills of nested Qwen3 models: intermediates O(CHUNK) instead of O(T).

Stock Qwen3MLP.forward holds gate/up/act outputs [T, 12288] for all prompt tokens at once (~0.098 MiB per token,
fp16). Here gate/up/down are dequantized once (nested_kernels.dequant_orig), then the rows are split into
n = ceil(rows/CHUNK) chunks whose boundaries are multiples of TILE rows, tiles spread near-equally (the last chunk has
ceil(tiles/n) tiles and holds the partial tile); each runs F.linear(gate), F.linear(up), act_fn(g) (in place for SiLU) * u (mul_),
mm(down) straight into a preallocated output slice. Same op order and GEMM kernels as stock (bit-equal outputs).
Engaged only when the estimated chunked peak (peak_chunked) is at least MARGIN below the stock one (peak_stock), from
module shapes; MARGIN covers the allocator's block rounding (measured up to ~26 MiB above the estimate near the engage
point, results/fused_dev/r24/grid_rows_m0.json).
CHUNK 1024: on this ROCm stack every kernel longer than ~1.1 ms is followed by ~0.27 ms of GPU idle; 1024-row GEMMs
(~0.75 ms) stay under it, 2048-row ones do not (results/fused_dev/r23). Chunks below ~640 rows pick another GEMM
kernel (not bit-equal); the engage rule needs ~5900+ rows for Qwen3-8B, so n >= 6 and chunks stay >= 768 rows.
TILE 128: chunk time steps up at every 128 rows (896 -> 912 rows: +10%; a 900-row chunk costs as much as 1024),
so 128-row-aligned boundaries waste no partial tiles (results/fused_dev/r24/mb_chunk.json).
Installed per mlp instance by install(model); NESTED_MLP_CHUNK=0 disables; anything that is not a long fp16 fused-path
input goes to the stock forward.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from transformers.activations import SiLUActivation

import nested_kernels as nk

CHUNK = int(os.environ.get("NESTED_MLP_CHUNK", "1024"))  # max rows per chunk; 0 disables; module global, may be reassigned
_SILU = (torch.nn.SiLU, SiLUActivation)
MARGIN = 32 * 2**20  # bytes; engage only if peak_chunked + MARGIN <= peak_stock
TILE = 128  # chunk boundaries at multiples of TILE rows


def bounds(rows: int, n: int) -> list[int]:
    """n + 1 chunk boundaries: multiples of TILE (last = rows), chunk i gets floor((i+1)t/n) - floor(it/n) tiles."""
    t = -(-rows // TILE)
    return [min(rows, (i * t // n) * TILE) for i in range(n + 1)]


def peak_stock(mlp, rows: int) -> int:
    """Bytes the stock forward holds at its peak (beyond x): W = one dequantized weight, I = one [rows, inter]."""
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    es = 2  # fp16 (the fused path requires it)
    i_b = rows * gate.out_features * es
    return max(gate.out_features * gate.in_features * es + i_b,  # gate GEMM
               2 * i_b + up.out_features * up.in_features * es,  # up GEMM, act(g) alive
               3 * i_b,  # act(g) * u
               i_b + down.out_features * down.in_features * es + rows * down.out_features * es)  # down GEMM


def peak_chunked(mlp, rows: int, n: int, silu: bool) -> int:
    """Bytes chunked() holds at its peak (beyond x): 3 dequantized weights + output + 2 (SiLU) or 3 chunk intermediates."""
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    es = 2
    w_b = (gate.out_features * gate.in_features + up.out_features * up.in_features
           + down.out_features * down.in_features) * es
    b = bounds(rows, n)
    ic_b = max(b[i + 1] - b[i] for i in range(n)) * gate.out_features * es
    return w_b + rows * down.out_features * es + (2 if silu else 3) * ic_b


def chunked(mlp, x: torch.Tensor):
    """Chunked MLP output, or None when the stock forward should run."""
    import nested_linear

    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    if CHUNK <= 0 or not isinstance(gate, nested_linear.NestedLinear):
        return None
    rows = x.numel() // gate.in_features
    n = -(-rows // CHUNK)  # chunks of near-equal tile counts (all <= CHUNK rounded up to TILE); no small remainder
    silu = type(mlp.act_fn) in _SILU
    if nested_linear.KERNEL != "fused" or peak_chunked(mlp, rows, n, silu) + MARGIN > peak_stock(mlp, rows):
        return None
    if (nested_linear._NK or nested_linear.fused_kernels()) is None:
        return None
    if not (isinstance(up, nested_linear.NestedLinear) and isinstance(down, nested_linear.NestedLinear)):
        return None
    if not (nk.supported(gate, x) and nk.supported(up, x) and nk.supported(down, x)):
        return None
    x2 = x.reshape(rows, gate.in_features)
    wg = nk.dequant_orig(gate)
    wu = nk.dequant_orig(up)
    wd = nk.dequant_orig(down)
    out = x.new_empty(rows, down.out_features)
    wdt = wd.t()
    b = bounds(rows, n)
    for i in range(n):
        s, e = b[i], b[i + 1]
        xc = x2[s:e]
        g = F.linear(xc, wg)
        u = F.linear(xc, wu)
        if silu:
            h = F.silu(g, inplace=True)  # in place: same kernel and values as act_fn(g)
        else:
            h = mlp.act_fn(g)
        del g
        h.mul_(u)  # == act_fn(g) * u elementwise
        del u
        torch.mm(h, wdt, out=out[s:e])  # straight into the row slice (contiguous), no temp + copy
        del h
    del wg, wu, wd, wdt
    return out.view(*x.shape[:-1], down.out_features)


def install(model) -> bool:
    """Wrap every decoder layer's mlp.forward (instance attribute); False (model untouched) if the kernels cannot load."""
    try:
        nk.lib()
    except RuntimeError:
        return False
    for layer in model.model.layers:
        mlp = layer.mlp
        stock = mlp.forward

        def fwd(x, _mlp=mlp, _stock=stock):
            y = chunked(_mlp, x)
            return y if y is not None else _stock(x)

        mlp.forward = fwd
    return True
