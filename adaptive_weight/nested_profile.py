#!/usr/bin/env python3
"""Per-stage time breakdown of NestedLinear.forward (pre-fusion baseline). Measurement only.

Builds NestedLinear from layer-0 data.pt of each of the 7 projections (843 for bits 8/4/3,
842 for bits 2). For token counts 1 and 2048, each stage is timed with
torch.cuda.synchronize() before and after (perf_counter), median of --reps after --warmup:

  unpack_field (per field), code combine ((q << f) | v), code shift (<< 8-r),
  dequantize (whole MatGPTQ call + its sub-steps), perm index_select, F.linear,
  full forward (one sync pair), forward issue time (CPU, no trailing sync),
  plain F.linear with a pre-materialized fp16 weight (orig column order).

Also: 252-module pipelined forward (7 shapes x 36, no sync between modules), and
intermediate dtypes / bytes of the dequant math.

  python nested_profile.py --device cuda:0 --out-dir results/prof_<stamp>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nested_linear import (  # noqa: E402
    MASTER_BITS,
    PROJS,
    SEG_WIDTHS,
    NestedLinear,
    get_dequantize,
    unpack_field,
)

QUANT = Path("/home/r97002way/quant/quantized")
CONFIGS = [(8, "843"), (4, "843"), (3, "843"), (2, "842")]
N_LAYERS = 36


def timed(fn, dev, warmup: int, reps: int) -> tuple[float, object]:
    """Median ms of fn() with sync before/after each call."""
    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), out


def issue_ms(fn, dev, warmup: int, reps: int) -> float:
    """Median CPU time to issue fn() (sync before, none after the clock stops)."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    torch.cuda.synchronize(dev)
    return statistics.median(ts)


def profile_module(nl: NestedLinear, x: torch.Tensor, dev, warmup: int, reps: int) -> dict:
    T = lambda fn: timed(fn, dev, warmup, reps)  # noqa: E731
    r = nl.bits
    res: dict = {"bits": r, "out": nl.out_features, "in": nl.in_features, "stages": {}}
    st = res["stages"]

    # --- unpack per field
    fields = [(name, f) for fs in nl._seg_fields for name, f in fs]
    unpacked = []
    unpack_rows = []
    for name, f in fields:
        buf = getattr(nl, name)
        ms, v = T(lambda buf=buf, f=f: unpack_field(buf, f))
        unpack_rows.append({"field": name, "width": f, "packed_bytes": buf.numel(), "ms": ms})
        unpacked.append((v, f))
    res["unpack_fields"] = unpack_rows
    st["unpack_total"] = sum(u["ms"] for u in unpack_rows)

    # --- combine (shift/or), given unpacked fields
    def combine():
        q = None
        for v, f in unpacked:
            q = v if q is None else (q << f) | v
        return q

    st["combine"], q = T(combine)
    res["n_combine_steps"] = len(unpacked) - 1
    st["code_full"], _ = T(nl.code)  # unpack + combine as in code()

    # --- code shift to master units
    st["code_shift"], qs = T(lambda: q << (MASTER_BITS - r))

    # --- dequantize (MatGPTQ) whole + sub-steps
    G = nl.scale.shape[1]
    deq = get_dequantize()
    q3 = qs.view(nl.out_features, G, -1)
    s3 = nl.scale.view(nl.out_features, G, 1)
    z3 = nl.zero.view(nl.out_features, G, 1)
    st["dequant"], w = T(lambda: deq(q3, s3, z3, MASTER_BITS, r))
    sh = MASTER_BITS - r
    off = (2 ** sh - 1) / 2
    st["dq_rshift"], a = T(lambda: q3 >> sh)
    st["dq_lshift"], b = T(lambda: a << sh)
    st["dq_zero_minus_off"], zz = T(lambda: z3 - off)
    st["dq_q_minus_zz"], c = T(lambda: b - zz)
    st["dq_scale_mul"], d = T(lambda: s3 * c)
    res["dtypes"] = {
        "code": str(q.dtype),
        "code_shifted": str(qs.dtype),
        "slice_shift": str(b.dtype),
        "scale": str(nl.scale.dtype),
        "zero": str(nl.zero.dtype),
        "zero_minus_offset": str(zz.dtype),
        "q_minus_zz": str(c.dtype),
        "dequant_out": str(w.dtype),
        "x": str(x.dtype),
    }
    res["intermediate_bytes"] = {
        "code_u8": q.numel() * q.element_size(),
        "w_fp16": w.numel() * w.element_size(),
        "q_minus_zz": c.numel() * c.element_size(),
    }
    del a, b, c, d, zz
    w = w.view(nl.out_features, nl.in_features)

    st["weight_perm"], _ = T(nl.weight_perm)
    if w.dtype != x.dtype:
        st["cast"], w = T(lambda: w.to(x.dtype))

    # --- perm + linear, same branch as forward()
    tokens = x.numel() // nl.in_features
    if tokens <= nl.out_features:
        res["perm_path"] = "x.index_select(-1, perm)"
        st["index_select"], xp = T(lambda: x.index_select(-1, nl.perm))
        st["linear"], _ = T(lambda: F.linear(xp, w))
        del xp
    else:
        res["perm_path"] = "w.index_select(1, inv)"
        st["index_select"], wo = T(lambda: w.index_select(1, nl.inv))
        st["linear"], _ = T(lambda: F.linear(x, wo))
        del wo

    st["forward"], y = T(lambda: nl(x))
    st["forward_issue"] = issue_ms(lambda: nl(x), dev, warmup, reps)

    # --- lower bound: pre-materialized fp16 weight in original column order
    w_orig = nl.weight().to(x.dtype).contiguous()
    st["plain_linear_fp16"], y_ref = T(lambda: F.linear(x, w_orig))
    res["max_abs_diff_vs_plain"] = float((y.float() - y_ref.float()).abs().max())
    del w_orig, y, y_ref, w, q, qs
    torch.cuda.empty_cache()
    return res


def pipelined_252(mods: list[NestedLinear], xs: list[torch.Tensor], dev, reps: int, plain=None) -> float:
    """ms for 36 x (7 module forwards) issued back to back, one sync at the end."""
    def run():
        for _ in range(N_LAYERS):
            for i, m in enumerate(mods):
                if plain is None:
                    m(xs[i])
                else:
                    F.linear(xs[i], plain[i])

    return timed(run, dev, 2, reps)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 2048])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--pipe-reps", type=int, default=5)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    get_dequantize()
    torch.manual_seed(0)

    # sync overhead (empty sync pair)
    sync_ms = timed(lambda: None, dev, 5, 200)[0]
    print(f"[prof] device={torch.cuda.get_device_name(dev)} sync_pair_ms={sync_ms:.4f}", flush=True)

    results: dict = {
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "layer": args.layer,
        "warmup": args.warmup,
        "reps": args.reps,
        "sync_pair_ms": sync_ms,
        "modules": [],
        "pipelined_252": [],
    }
    out_path = args.out_dir / f"profile_{str(dev).replace(':', '')}.json"

    data_cache: dict[str, dict[str, dict]] = {}
    for bits, tag in CONFIGS:
        ck = QUANT / f"Qwen3-8B-MatGPTQ-{tag}"
        if tag not in data_cache:
            data_cache = {tag: {}}
            for p in PROJS:
                name = f"model.layers.{args.layer}.{p}"
                data_cache[tag][p] = torch.load(ck / name / "data.pt", map_location="cpu", weights_only=True)
        mods = [NestedLinear.from_data(data_cache[tag][p], SEG_WIDTHS[tag], bits, dev) for p in PROJS]
        torch.cuda.synchronize(dev)
        for ntok in args.tokens:
            xs = [torch.randn(1, ntok, m.in_features, device=dev, dtype=torch.float16) for m in mods]
            for p, m, x in zip(PROJS, mods, xs):
                r = profile_module(m, x, dev, args.warmup, args.reps)
                r.update({"proj": p, "tag": tag, "tokens": ntok})
                results["modules"].append(r)
                s = r["stages"]
                print(
                    f"[prof] {tag} b{bits} tok={ntok} {p:16s} unpack={s['unpack_total']:.3f} comb={s['combine']:.3f} "
                    f"shift={s['code_shift']:.3f} deq={s['dequant']:.3f} idx={s['index_select']:.3f} "
                    f"lin={s['linear']:.3f} fwd={s['forward']:.3f} issue={s['forward_issue']:.3f} "
                    f"plain={s['plain_linear_fp16']:.3f} ms diff={r['max_abs_diff_vs_plain']:.3g}",
                    flush=True,
                )
            pipe = pipelined_252(mods, xs, dev, args.pipe_reps)
            plain_w = [m.weight().contiguous() for m in mods]
            pipe_plain = pipelined_252(mods, xs, dev, args.pipe_reps, plain=plain_w)
            del plain_w
            torch.cuda.empty_cache()
            results["pipelined_252"].append(
                {"tag": tag, "bits": bits, "tokens": ntok, "nested_ms": pipe, "plain_fp16_ms": pipe_plain}
            )
            print(f"[prof] {tag} b{bits} tok={ntok} pipelined 252 modules: nested={pipe:.1f} ms plain_fp16={pipe_plain:.1f} ms", flush=True)
            del xs
            out_path.write_text(json.dumps(results, indent=2) + "\n")
        del mods
        torch.cuda.empty_cache()

    # extra context: lm_head-sized GEMV and peak
    x1 = torch.randn(1, 1, 4096, device=dev, dtype=torch.float16)
    lm = torch.randn(151936, 4096, device=dev, dtype=torch.float16)
    results["lm_head_1tok_ms"] = timed(lambda: F.linear(x1, lm), dev, 5, args.reps)[0]
    del lm
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[prof] lm_head 1 tok = {results['lm_head_1tok_ms']:.3f} ms; wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
