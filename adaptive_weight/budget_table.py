"""VRAM budget table (CPU only): per budget B and prompt length L, minimum number of layers at 4 bit
(k, in demote_order) that fits, KV bf16 vs simulated nuq4 KV, and static vs adaptive weighted KL.

Memory model (from measured fixed8/fixed4 peaks, prompt ~L + 64 new tokens):
  alloc(L, k)    = a8(L) - k * (a8(L) - a4(L)) / 36
  reserved(L, k) = r8(L) - k * (r8(L) - r4(L)) / 36
  KV4: both minus (147456 - kv4_bytes) * (L + 64) bytes, plus the KV-quant temporary.
Modes: alloc <= B, reserved <= B, reserved + outside_pytorch <= B.
KL model: 0.94 * cumulative per-layer 8->4 KL over demote_order + KV4 KL(L) (log2-L interpolation).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adaptive_weight"))
from kv_quant_sim import bytes_per_token, fp16_bytes_per_token  # noqa: E402

GIB = 2 ** 30
F_TS = ROOT / "results/20261123T130000Z_timesplit/records.jsonl"
F_KVQ = ROOT / "results/20261123T123852Z_kvq_kl/results.json"
F_CAP = ROOT / "results/20261123T130000Z_memcap/summary.md"
F_RANK = ROOT / "results/20261123T120441Z_layer_rank128/summary.json"
N_LAYERS, NEW_TOK, ADDITIVITY = 36, 64, 0.94
BUDGETS = [9, 10, 12]
L_MEAS = [4096, 8192, 16384, 24576, 32768]
L_INTERP = [12288, 20480, 28672]
MODES = ["alloc", "reserved", "process"]
KVS = ["bf16", "kv4o1", "kv4o2"]
DISTS = {  # assumptions
    "uniform": [0.2] * 5,
    "short-heavy": [0.35, 0.30, 0.20, 0.10, 0.05],
    "long-heavy": [0.05, 0.10, 0.20, 0.30, 0.35],
}
CONV_NATS, CONV_PTS = (54, 70), (33, 59)  # rough, per unit KL
CONV_PER_LEN = None  # {L: nats per unit KL}, set by --conv-per-len
MARK_3BIT = False  # --mark-3bit: cells where 36 layers at 4 bit do not fit read '3bit 필요'
MAX_NEW = None  # --max-new: output tokens reserved (None = measured 64-token model)
OUT_RESERVE = "sum"  # --out-reserve: sum = output KV preallocated before prefill, max = taken after prefill
ACT_MIB_PER_TOK = 0.058  # prefill activation per prompt token (progress.md "설계에 쓰는 수치")
KV4 = "kv4o1"  # --kv4-outlier: KV4 size used by adaptive / cheapest / static (Table B)
TRANSITION = None  # --transition-peak: None | "lowseg" | "code8"


def conv_at(L):
    xs = sorted(CONV_PER_LEN)
    return lin(math.log2(L), [math.log2(x) for x in xs], [CONV_PER_LEN[x] for x in xs])


def load_inputs(move_last=None):
    src = {}
    # 1. peak memory, @64 new tokens, median over runs
    runs = {}
    for line in open(F_TS):
        r = json.loads(line)
        if r["max_new"] == NEW_TOK and r["ok"]:
            runs.setdefault((r["config"], r["ctx"]), []).append((r["peak_alloc_gib"], r["peak_rsvd_gib"]))
    mem = {k: (statistics.median(a for a, _ in v), statistics.median(b for _, b in v)) for k, v in runs.items()}
    src["peak memory"] = str(F_TS)
    # 3. KV bytes and quant temporary, KV4 KL by length
    kvq = json.load(open(F_KVQ))
    kv_bytes = {"bf16": fp16_bytes_per_token(), "kv4o1": bytes_per_token("nuq4-o1"), "kv4o2": bytes_per_token("nuq4-o2")}
    assert abs(kv_bytes["kv4o1"] - kvq["meta"]["bytes_per_token"]["nuq4-o1"]) < 1e-6
    src["KV bytes/token"] = f"{ROOT / 'adaptive_weight/kv_quant_sim.py'}:bytes_per_token (o1 cross-checked vs {F_KVQ} meta.bytes_per_token)"
    recs = kvq["records"]
    tmp = {}
    for r in recs:
        if r["config"] == "w0+nuq4-o1":
            tmp.setdefault(r["ctx"], []).append(r["q"]["peak_extra_mib"])
    tmp_mib = {c: max(v) for c, v in tmp.items()}
    src["KV-quant temporary MiB"] = f"{F_KVQ} records[config=w0+nuq4-o1].q.peak_extra_mib (max per ctx)"

    def mean_kl(cfg):
        out = {}
        for r in recs:
            if r["config"] == cfg:
                out.setdefault(r["ctx"], []).append(r["kl"])
        return {c: sum(v) / len(v) for c, v in sorted(out.items())}

    kv_kl = mean_kl("w0+nuq4-o1")
    src["KV4 KL by length"] = f"{F_KVQ} records[config=w0+nuq4-o1].kl (mean over docs)"
    w_meas = {k: mean_kl(f"w{k}") for k in range(6, 37, 6)}
    src["measured weight-only KL"] = f"{F_KVQ} records[config=wK].kl (mean over docs)"
    # 4. outside PyTorch (median over fixed* cases, at KFD peak)
    vals = []
    for line in open(F_CAP):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 12 and cells[1].startswith("fixed"):
            m = re.match(r"([\d.]+) /", cells[12])
            if m:
                vals.append(float(m.group(1)))
    outside = round(statistics.median(vals), 2)
    src["outside PyTorch GiB"] = f"{F_CAP} column 'outside PyTorch ... at KFD peak', median of fixed* cases {vals} -> {outside}"
    # 5. per-layer KL
    rank = json.load(open(F_RANK))
    per = {d["layer"]: d["kl"] for d in rank["per_layer"]}
    order = rank["demote_order"]
    if move_last:
        order = [li for li in order if li not in move_last] + list(move_last)
    cum_raw = [0.0]
    for li in order:
        cum_raw.append(cum_raw[-1] + per[li])
    src["per-layer KL / demote_order"] = f"{F_RANK} per_layer[].kl, demote_order"
    return dict(mem=mem, kv_bytes=kv_bytes, tmp_mib=tmp_mib, kv_kl=kv_kl, w_meas=w_meas, outside=outside,
                cum_raw=cum_raw, order=order, src=src)


def lin(x, xs, ys):
    if len(xs) == 1:
        return ys[0]
    i = 0
    while i < len(xs) - 2 and x > xs[i + 1]:
        i += 1
    t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ys[i] + t * (ys[i + 1] - ys[i])


def base_mem(inp, L):
    """(a8, a4, g8, g4) at L; g = reserved - alloc; interpolated for unmeasured L."""
    m = inp["mem"]
    if (("fixed8", L) in m):
        a8, r8 = m[("fixed8", L)]
        a4, r4 = m[("fixed4", L)]
        return a8, a4, r8 - a8, r4 - a4
    f = lambda cfg, j: lin(L, L_MEAS, [m[(cfg, l)][1] - m[(cfg, l)][0] if j == 2 else m[(cfg, l)][0] for l in L_MEAS])
    return f("fixed8", 0), f("fixed4", 0), f("fixed8", 2), f("fixed4", 2)


def need(inp, L, k, kv, mode, terms=True):
    """terms=False: measured 64-token model only (validation against real caps)."""
    a8, a4, g8, g4 = base_mem(inp, L)
    alloc = a8 - k * (a8 - a4) / N_LAYERS
    rsvd = alloc + g8 + k * (g4 - g8) / N_LAYERS
    if kv != "bf16":
        tmp = inp["tmp_mib"][min(inp["tmp_mib"])] if L <= 2048 else max(inp["tmp_mib"].values())
        d = -(inp["kv_bytes"]["bf16"] - inp["kv_bytes"][kv]) * (L + NEW_TOK) / GIB + tmp / 1024
        alloc, rsvd = alloc + d, rsvd + d
    if terms and MAX_NEW is not None:
        # here alloc = weights + activation(L) + KV(L + 64) [+ temp]; swap the 64-token output KV for MAX_NEW
        kvb = inp["kv_bytes"][kv]
        if OUT_RESERVE == "sum":
            d = kvb * (MAX_NEW - NEW_TOK) / GIB
        else:
            d = -kvb * NEW_TOK / GIB + max(0.0, kvb * MAX_NEW / GIB - ACT_MIB_PER_TOK * L / 1024)
        alloc, rsvd = alloc + d, rsvd + d
    return {"alloc": alloc, "reserved": rsvd, "process": rsvd + inp["outside"]}[mode]


def trans_gib(inp, L):
    """--transition-peak: transient extra of restoring one layer 4->8 (one layer's low 4-bit segment, x2 for code8)."""
    if TRANSITION is None:
        return 0.0
    a8, a4, _, _ = base_mem(inp, L)
    return (a8 - a4) / N_LAYERS * (2 if TRANSITION == "code8" else 1)


def ada_min_k(inp, L, kv, mode, B):
    """min k for a per-request choice: k < 36 must fit B - trans_gib; k = 36 (no 8-bit layer) fits B."""
    t = trans_gib(inp, L)
    k = min_k(inp, L, kv, mode, B - t)
    if k is None and t and need(inp, L, N_LAYERS, kv, mode) <= B:
        k = N_LAYERS
    return k


def kl(inp, L, k, kv):
    w = ADDITIVITY * inp["cum_raw"][k]
    if kv == "bf16":
        return w
    xs = sorted(inp["kv_kl"])
    return w + lin(math.log2(L), [math.log2(x) for x in xs], [inp["kv_kl"][x] for x in xs])


def min_k(inp, L, kv, mode, B):
    return next((k for k in range(N_LAYERS + 1) if need(inp, L, k, kv, mode) <= B), None)


def plan_cfgs(inp, L, mode, B):
    """adaptive (design rule) and cheapest (min KL over KV bf16/KV4) at L; None if infeasible."""
    if need(inp, L, 0, "bf16", mode) <= B - trans_gib(inp, L):
        ada = ("bf16", 0)
    else:
        k = ada_min_k(inp, L, KV4, mode, B)
        ada = None if k is None else (KV4, k)
    opts = [(kl(inp, L, k, kv), kv, k) for kv in ("bf16", KV4) if (k := ada_min_k(inp, L, kv, mode, B)) is not None]
    chp = min(opts)[1:] if opts else None
    return ada, chp


def table_b(inp, mode, B):
    rows = []
    for name, w in DISTS.items():
        feas = [(L, p) for L, p in zip(L_MEAS, w) if plan_cfgs(inp, L, mode, B)[0] is not None]
        restricted = len(feas) < len(L_MEAS)
        if not feas:
            rows.append(dict(dist=name, restricted=True, feasible_L=[], note="no feasible length"))
            continue
        tot = sum(p for _, p in feas)
        Lmax = max(L for L, _ in feas)
        st_opts = [(kl(inp, Lmax, k, kv), kv, k) for kv in ("bf16", KV4)
                   if (k := min_k(inp, Lmax, kv, mode, B)) is not None]
        _, skv, sk = min(st_opts)
        ws = wa = wc = wn = 0.0
        per_L = []
        for L, p in feas:
            ada, chp = plan_cfgs(inp, L, mode, B)
            s, a, c = kl(inp, L, sk, skv), kl(inp, L, *ada[::-1]), kl(inp, L, *chp[::-1])
            ws, wa, wc = ws + p / tot * s, wa + p / tot * a, wc + p / tot * c
            if CONV_PER_LEN:
                wn += p / tot * (s - a) * conv_at(L)
            per_L.append(dict(L=L, p=p / tot, adaptive=ada, cheapest=chp, kl_static=s, kl_adaptive=a, kl_cheapest=c))
        d = ws - wa
        rows.append(dict(dist=name, restricted=restricted, feasible_L=[L for L, _ in feas], static=(skv, sk),
                         kl_static=ws, kl_adaptive=wa, kl_cheapest=wc, diff=d,
                         nats=[wn] if CONV_PER_LEN else [d * c for c in CONV_NATS], points=[d * c for c in CONV_PTS], per_L=per_L))
    return rows


def validate(inp):
    out = []
    for cfg, L, exp in [("fixed4", 16384, True), ("fixed4", 24576, False), ("fixed4", 32768, False),
                        ("fixed8", 16384, False), ("fixed8", 24576, False)]:
        r = need(inp, L, 36 if cfg == "fixed4" else 0, "bf16", "reserved", terms=False)
        out.append(dict(case=f"{cfg}@{L}", reserved=r, fits=r <= 12, expect_fit=exp, ok=(r <= 12) == exp))
    r = inp["mem"][("fixed3", 32768)][1]
    out.append(dict(case="fixed3@32768 (timesplit fixed3, direct)", reserved=r, fits=r <= 12, expect_fit=False, ok=r > 12))
    return out


def validate_cap(inp, cap_md):
    """Cases and expectations (OK / OOM) read from the memcap summary table rows; skipped cases listed."""
    out, skipped = [], []
    for line in open(cap_md):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 5 or "@" not in cells[1] or cells[3] not in ("OK", "OOM"):
            continue
        case, res = cells[1], cells[3]
        m = re.fullmatch(r"fixed(\d)@(\d+)", case)
        if not m:
            skipped.append(f"{case}: not a fixedN case (path-dependent bits, not in the k model)")
            continue
        b, L = int(m.group(1)), int(m.group(2))
        if b in (8, 4):
            r = need(inp, L, 36 if b == 4 else 0, "bf16", "reserved", terms=False)
            label = case
        elif (f"fixed{b}", L) in inp["mem"]:
            r = inp["mem"][(f"fixed{b}", L)][1]
            label = f"{case} (timesplit fixed{b}, direct)"
        else:
            skipped.append(f"{case}: no fixed{b} timesplit record at {L}")
            continue
        exp = res == "OK"
        out.append(dict(case=label, reserved=r, fits=r <= 12, expect_fit=exp, ok=(r <= 12) == exp))
    return out, skipped


def fmt_cfg(c):
    return ("3bit 필요" if MARK_3BIT else "infeasible") if c is None else f"{'bf16' if c[0] == 'bf16' else 'kv4'} k={c[1]}"


def main():
    global F_TS, F_CAP, CONV_PER_LEN, MARK_3BIT, MAX_NEW, OUT_RESERVE, KV4, TRANSITION
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ts", default=None, help=f"timesplit records.jsonl for peaks (default {F_TS})")
    ap.add_argument("--cap", default=None, help=f"memcap summary.md for outside-PyTorch (default {F_CAP})")
    ap.add_argument("--validate-from-cap", action="store_true",
                    help="validation cases and expected OK/OOM from the --cap summary rows instead of the fixed list")
    ap.add_argument("--conv-per-len", default=None,
                    help='nats per unit KL by length, e.g. "4096:20,8192:67"; log2-L interpolated; replaces the CONV_NATS range')
    ap.add_argument("--order-move-last", default=None, help="comma list of layers moved to the end of demote_order")
    ap.add_argument("--mark-3bit", action="store_true", help="write '3bit 필요' where 36 layers at 4 bit do not fit")
    ap.add_argument("--max-new", type=int, default=None,
                    help="reserve output KV for N new tokens (chosen KV format) instead of the measured 64-token model")
    ap.add_argument("--out-reserve", choices=["sum", "max"], default="sum",
                    help="with --max-new: sum = output KV preallocated before prefill (PreallocCache); "
                         f"max = taken after prefill, max(prefill activation {ACT_MIB_PER_TOK} MiB/prompt token, output KV)")
    ap.add_argument("--kv4-outlier", choices=["o1", "o2"], default="o1",
                    help="KV4 bytes/token (nuq4 1%% or 2%% outliers) for adaptive / cheapest / static (Table B)")
    ap.add_argument("--transition-peak", nargs="?", const="lowseg", choices=["lowseg", "code8"], default=None,
                    help="per-request choices with k < 36 must fit B minus the transient of restoring one layer 4->8: "
                         "lowseg (default) = one layer's packed low 4-bit segment, code8 = 2x (full uint8 code buffer)")
    args = ap.parse_args()
    MAX_NEW, OUT_RESERVE, KV4, TRANSITION = args.max_new, args.out_reserve, f"kv4{args.kv4_outlier}", args.transition_peak
    if args.conv_per_len:
        CONV_PER_LEN = {int(a): float(b) for a, b in (x.split(":") for x in args.conv_per_len.split(","))}
    MARK_3BIT = args.mark_3bit
    move_last = [int(x) for x in args.order_move_last.split(",")] if args.order_move_last else None
    F_TS = Path(args.ts) if args.ts else F_TS
    F_CAP = Path(args.cap) if args.cap else F_CAP
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_budget_table"
    out.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(move_last)
    md = ["# VRAM budget table: min layers at 4 bit, static vs adaptive", "", "## Assumptions", ""]
    a8 = {L: base_mem(inp, L) for L in L_MEAS}
    sav = [(a8[L][0] - a8[L][1]) / N_LAYERS for L in L_MEAS]
    sw = []  # switch lines; empty with no new flag (output unchanged)
    if MAX_NEW is not None:
        sw.append(f"- Output reserve (--max-new {MAX_NEW} --out-reserve {OUT_RESERVE}): the measured 64-token output KV is replaced by KV for {MAX_NEW} output tokens at the chosen KV format's bytes/token. "
                  + ("sum: required = measured peak - KV(L + 64) + KV(L + N) (output KV preallocated before prefill and added to the prefill peak, as PreallocCache does)."
                     if OUT_RESERVE == "sum" else
                     f"max: required = weights + KV(L) + max(prefill activation, KV(N)) + KV-quant temporary = measured peak - KV(L + 64) + KV(L) + max(0, KV(N) - act(L)); act(L) = {ACT_MIB_PER_TOK} MiB x L (progress.md '설계에 쓰는 수치'; output KV taken after prefill).")
                  + " Applied to Tables A and B; validation keeps the measured 64-token model.")
    if KV4 != "kv4o1":
        sw.append(f"- KV4 for adaptive / cheapest / static (Table B): nuq4 2% outliers, {inp['kv_bytes'][KV4]:.2f} B/token (--kv4-outlier o2). KV4 KL and KV-quant temporary still from the nuq4-o1 measurements. Table A lists both sizes.")
    if TRANSITION:
        tg = [trans_gib(inp, L) for L in L_MEAS]
        sw.append(f"- Transition peak (--transition-peak {TRANSITION}): t(L) = {'2 x ' if TRANSITION == 'code8' else ''}(fixed8 - fixed4 alloc)/36 = {min(tg):.4f}-{max(tg):.4f} GiB over L. "
                  + ("Restoring 4->8 re-adds one layer's packed low 4-bit segment (nested_linear.py keeps top and low segments as separate packed buffers); t = one staging copy of it. "
                     if TRANSITION == "lowseg" else "t = a full uint8 [out, in] 8-bit code buffer of one layer (as NestedLinear.from_data builds it) held while the 4-bit segment is resident. ")
                  + "Rule: every per-request choice (adaptive and cheapest) with k < 36 must fit B - t(L); k = 36 and static configs use B. Table A not affected.")
    md += [
        f"- Peak memory: measured fixed8/fixed4 alloc and reserved, prompt ~L + {NEW_TOK} new tokens, exclusive GPU (median per config/L).",
        f"- k layers at 4 bit: alloc = fixed8 alloc - k * (fixed8 - fixed4 alloc)/36 (per-layer saving {min(sav):.4f}-{max(sav):.4f} GiB); reserved interpolated linearly in k between fixed8 and fixed4 reserved.",
        f"- 12k/20k/28k rows (*): alloc and (reserved - alloc) interpolated linearly in L.",
        f"- KV bytes/token: bf16 {inp['kv_bytes']['bf16']}, nuq4 1% outliers {inp['kv_bytes']['kv4o1']:.2f}, nuq4 2% outliers {inp['kv_bytes']['kv4o2']:.2f} (kv_quant_sim.bytes_per_token). KV4 saving = (bf16 - kv4) * (L + 64) bytes.",
        f"- KV-quant temporary: {inp['tmp_mib']} MiB per measured ctx; {min(inp['tmp_mib'].values())} MiB at L <= 2048, {max(inp['tmp_mib'].values())} MiB otherwise.",
        f"- Outside PyTorch (HIP runtime): {inp['outside']} GiB (process mode only).",
        "- Modes: alloc = peak alloc <= B; reserved = peak reserved <= B (hard cap via set_per_process_memory_fraction); process = reserved + outside <= B.",
        f"- Weight KL: {ADDITIVITY} * cumulative per-layer 8->4 KL of the first k layers in demote_order"
        + (f" with layers {move_last} moved to the end: {inp['order']}." if move_last else "."),
        f"- KV4 KL (nuq4-o1): {', '.join(f'{c}: {v:.5f}' for c, v in inp['kv_kl'].items())}, linear in log2(L); same KL assumed for the 2%-outlier size case (only memory differs). Weight and KV KL add.",
        "- Length distributions over {4k, 8k, 16k, 24k, 32k} are assumptions: " + "; ".join(f"{n} {w}" for n, w in DISTS.items()) + ".",
        (f"- Task-metric conversions are rough: VT answer log-prob per length {CONV_PER_LEN} nats per unit KL (log2-L interpolated, applied per L before weighting); VT score {CONV_PTS[0]}-{CONV_PTS[1]} points per unit KL (계수 불안정)."
         if CONV_PER_LEN else f"- Task-metric conversions are rough: VT answer log-prob {CONV_NATS[0]}-{CONV_NATS[1]} nats per unit KL; VT score {CONV_PTS[0]}-{CONV_PTS[1]} points per unit KL."),
        *sw,
        "", "## Sources", ""] + [f"- {k}: {v}" for k, v in inp["src"].items()]

    md += ["", "## Validation (reserved mode, B = 12 GiB, vs real 12 GiB cap)", "", "| case | predicted reserved GiB | fits | expected | result |", "|---|---:|---|---|---|"]
    if args.validate_from_cap:
        val, val_skipped = validate_cap(inp, F_CAP)
        md[-4] = md[-4].replace("vs real 12 GiB cap)", f"vs real 12 GiB cap, cases from {F_CAP})")
    else:
        val, val_skipped = validate(inp), []
    md += [f"| {v['case']} | {v['reserved']:.3f} | {v['fits']} | {v['expect_fit']} | {'PASS' if v['ok'] else 'FAIL'} |" for v in val]
    md += [f"\nSkipped: {s}" for s in val_skipped]

    md += ["", "## Weight KL: table-based cumulative vs measured (kvq_kl)", "",
           "| k | sum per-layer | x0.94 | measured 8k | measured 32k |", "|---:|---:|---:|---:|---:|"]
    md += [f"| {k} | {inp['cum_raw'][k]:.4f} | {ADDITIVITY * inp['cum_raw'][k]:.4f} | {inp['w_meas'][k][8192]:.4f} | {inp['w_meas'][k][32768]:.4f} |" for k in range(6, 37, 6)]

    lens = sorted(L_MEAS + L_INTERP)
    table_a = {}
    for mode in MODES:
        md += ["", f"## Table A, mode `{mode}`: min k at 4 bit / KL (weights + KV)", "",
               "| L | " + " | ".join(f"B={B} {kv}" for B in BUDGETS for kv in KVS) + " |",
               "|---|" + "---:|" * (len(BUDGETS) * len(KVS))]
        for L in lens:
            cells = []
            for B in BUDGETS:
                for kv in KVS:
                    k = min_k(inp, L, kv, mode, B)
                    v = None if k is None else kl(inp, L, k, kv)
                    table_a[f"{mode}|{B}|{L}|{kv}"] = dict(k=k, kl=v, need_k0=need(inp, L, 0, kv, mode), need_k36=need(inp, L, 36, kv, mode))
                    cells.append(fmt_cfg(None) if k is None else f"{k} / {v:.4f}")
            md.append(f"| {L}{'*' if L in L_INTERP else ''} | " + " | ".join(cells) + " |")

    table_bj = {}
    for mode in MODES:
        md += ["", f"## Table B, mode `{mode}`: static vs adaptive (KV4 = nuq4 {KV4[-1]}% outliers)", "",
               "Adaptive = design rule (k=0 bf16 if it fits, else KV4 + min k). Cheapest = min-KL feasible (KV, k) per L, unadopted alternative. Static = min-KL (KV, k) fitting the largest L of the support.", ""]
        for B in BUDGETS:
            md += [f"### B = {B} GiB", "", "| L | adaptive | cheapest (unadopted) | KL adaptive | KL cheapest |" + (" ~VT log-prob nats static - adaptive (uniform static) |" if CONV_PER_LEN else ""), "|---:|---|---|---:|---:|" + ("---:|" if CONV_PER_LEN else "")]
            rows = table_b(inp, mode, B)
            pl = {d["L"]: d for d in rows[0].get("per_L", [])} if CONV_PER_LEN else {}
            for L in L_MEAS:
                ada, chp = plan_cfgs(inp, L, mode, B)
                ka = "" if ada is None else f"{kl(inp, L, *ada[::-1]):.4f}"
                kc = "" if chp is None else f"{kl(inp, L, *chp[::-1]):.4f}"
                nc = (f" {(pl[L]['kl_static'] - pl[L]['kl_adaptive']) * conv_at(L):.2f} |" if L in pl else " |") if CONV_PER_LEN else ""
                md.append(f"| {L} | {fmt_cfg(ada)} | {fmt_cfg(chp)} | {ka} | {kc} |{nc}")
            table_bj[f"{mode}|{B}"] = rows
            md += ["", "| distribution (assumed) | support | static | KL static | KL adaptive | KL cheapest | static - adaptive | ~VT log-prob nats (rough) | ~VT score pts (rough) |",
                   "|---|---|---|---:|---:|---:|---:|---:|---:|"]
            for r in rows:
                if not r["feasible_L"]:
                    md.append(f"| {r['dist']} | {'3bit 필요' if MARK_3BIT else 'none feasible'} | | | | | | | |")
                    continue
                nat_s = f"{r['nats'][0]:.2f}" if CONV_PER_LEN else f"{r['nats'][0]:.2f}-{r['nats'][1]:.2f}"
                sup = "all" if not r["restricted"] else "restricted to feasible " + ",".join(str(L) for L in r["feasible_L"])
                md.append(f"| {r['dist']} | {sup} | {fmt_cfg(r['static'])} | {r['kl_static']:.4f} | {r['kl_adaptive']:.4f} | {r['kl_cheapest']:.4f} | {r['diff']:.4f} | {nat_s} | {r['points'][0]:.2f}-{r['points'][1]:.2f}{' (계수 불안정)' if CONV_PER_LEN else ''} |")
            md.append("")

    (out / "budget_table.md").write_text("\n".join(md) + "\n")
    json.dump(dict(sources=inp["src"], kv_bytes=inp["kv_bytes"], tmp_mib=inp["tmp_mib"], kv_kl=inp["kv_kl"],
                   outside_gib=inp["outside"], demote_order=inp["order"], cum_kl_raw=inp["cum_raw"],
                   weight_kl_measured=inp["w_meas"], validation=val, validation_skipped=val_skipped, table_a=table_a, table_b=table_bj,
                   **({"switches": dict(max_new=MAX_NEW, out_reserve=OUT_RESERVE if MAX_NEW is not None else None, kv4=KV4,
                                        transition_peak=TRANSITION, act_mib_per_tok=ACT_MIB_PER_TOK,
                                        transition_gib={L: trans_gib(inp, L) for L in L_MEAS})}
                      if (MAX_NEW is not None or KV4 != "kv4o1" or TRANSITION) else {})),
              open(out / "budget_table.json", "w"), indent=1)
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
