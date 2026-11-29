#!/usr/bin/env python3
"""Static arena plan for the transient tensors of a recorded generation (CPU only, no GPU).

Input: the allocator traces of alloc_profile.py (src/snapshots/<cfg>_<kv>_<ctx>.pickle.gz, src/stages/*.jsonl,
src/records.jsonl). Question: if every transient tensor (not weights, not KV) had a fixed offset inside one arena
instead of going through the caching allocator, how large must the arena be.

Per snapshot (all snapshots in src/snapshots are processed):
  1. Block lifetimes from the device trace: time = index among alloc/free_completed entries; a block lives on
     [alloc time, free time). Sizes are rounded up to 512 B (the caching allocator's rounding, so live bytes match
     torch's allocated counter). Categories: alloc_profile.Classifier (CATEGORY_RULES). Fixed regions, not in the
     arena: resident (alive at generation start, start_segments of the snapshot), KV (category kv_cache), leftover
     (allocated during generation, still alive at trace end, not KV).
  2. Phases: prefill = trace start .. first entry labelled s1/... (includes generate bookkeeping and the KV
     quantization call "kvq"), decode = from there to the end. A phase subset clips every transient block to the
     phase window. Per subset: lower bound = max live bytes; arena (a) greedy by size (largest first, lowest offset
     that does not overlap a placed block with an overlapping lifetime; TFLite greedy-by-size, first gap not best
     gap); arena (b) first fit in allocation order (free gaps reused and coalesced, arena grows at the top).
  3. Layer repetition (prefill, layers 1..35): the window of layer i is its first..last alloc/free entry labelled
     s0/L<i>/... A signature lists inner blocks (size, alloc and free time relative to the window), outgoing blocks
     (born in the layer, freed later) and incoming blocks (born earlier, freed in the layer). Equal signatures mean
     one plan serves every layer: arena of the window (inner + clipped incoming/outgoing) and the crossing blocks.
  4. Total VRAM estimate = resident + KV (one block, allocated before prefill) + leftover + arena(a), vs the
     recorded peak allocated / reserved.
  5. Linear fit vs prompt tokens (alloc_profile.fit) of lower bound and arena(a) per (cfg, kv).

What-if fused kernels (--drop rmsnorm rope): blocks a fused kernel would not create are removed from the trace
before steps 2-5 (KV and resident unchanged). Blocks are matched by snapshot frames (filename, line, name) against
the installed transformers modeling_qwen3.py (line numbers from inspect). rmsnorm: per Qwen3RMSNorm.forward call
keep only the last allocation on the `return self.weight * ...` line (the bf16 output), drop the rest. rope: per
apply_rotary_pos_emb q_embed / k_embed line call (incl. rotate_half), keep only the last allocation (q_embed /
k_embed), drop the rest. Qwen3RotaryEmbedding (cos/sin) is kept.

  python static_plan.py --src results/20261124T151206Z_alloc_profile --out results/<UTC>_static_plan
  python static_plan.py --src ... --drop rmsnorm rope --out results/<UTC>_static_plan_drop
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from alloc_profile import CATEGORIES, GIB, MIB, Replay, fit, qwen3_ranges  # noqa: E402

ALIGN = 512
N_LAYERS = 36
DROP_RULES = ("rmsnorm", "rope")


def rnd(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def g2(b) -> str:
    return "-" if b is None else f"{b / GIB:.2f}"


def m2(b) -> str:
    return "-" if b is None else f"{b / MIB:.2f}"


def pct(over, lb) -> str:
    return "-" if over is None or not lb else f"{100.0 * over / lb:.2f}"


def step_of(label: str) -> int | None:
    if label.startswith("s"):
        p = label.split("/")[0][1:]
        if p.isdigit():
            return int(p)
    return None


# ---------------------------------------------------------------- planners


def lower_bound(a: np.ndarray, f: np.ndarray, s: np.ndarray) -> tuple[int, int]:
    """max live bytes and the time it is reached (frees at t happen before allocs at t)."""
    if len(s) == 0:
        return 0, -1
    t = np.concatenate([f, a])
    d = np.concatenate([-s, s])
    kind = np.concatenate([np.zeros(len(f), np.int8), np.ones(len(a), np.int8)])
    o = np.lexsort((kind, t))
    cs = np.cumsum(d[o])
    k = int(np.argmax(cs))
    return int(cs[k]), int(t[o][k])


def greedy_by_size(a: np.ndarray, f: np.ndarray, s: np.ndarray) -> tuple[int, np.ndarray]:
    n = len(s)
    if n == 0:
        return 0, np.zeros(0, np.int64)
    order = np.lexsort((a, -s))
    off = np.zeros(n, np.int64)
    pa = np.empty(n, np.int64)
    pf = np.empty(n, np.int64)
    po = np.empty(n, np.int64)
    pe = np.empty(n, np.int64)
    k = 0
    top = 0
    for i in order:
        ai, fi, si = a[i], f[i], s[i]
        x = 0
        if k:
            m = (pa[:k] < fi) & (pf[:k] > ai)
            if m.any():
                o = po[:k][m]
                e = pe[:k][m]
                idx = np.argsort(o, kind="stable")
                o = o[idx]
                e = e[idx]
                run = np.maximum.accumulate(e)
                prev = np.empty_like(run)
                prev[0] = 0
                prev[1:] = run[:-1]
                ok = np.nonzero(o - prev >= si)[0]
                x = int(prev[ok[0]]) if len(ok) else int(run[-1])
        off[i] = x
        pa[k], pf[k], po[k], pe[k] = ai, fi, x, x + si
        k += 1
        top = max(top, x + si)
    return int(top), off


def first_fit(a: np.ndarray, f: np.ndarray, s: np.ndarray) -> int:
    """Allocation-order first fit with coalescing free list; returns the high-water mark."""
    n = len(s)
    if n == 0:
        return 0
    ev = [(int(f[i]), 0, i) for i in range(n)] + [(int(a[i]), 1, i) for i in range(n)]
    ev.sort()
    gaps: list[list[int]] = []  # sorted [start, end) free intervals below top
    top = 0
    hw = 0
    off = [0] * n
    for _, kind, i in ev:
        si = int(s[i])
        if kind == 1:
            placed = False
            for j, (gs, ge) in enumerate(gaps):
                if ge - gs >= si:
                    off[i] = gs
                    if ge - gs == si:
                        gaps.pop(j)
                    else:
                        gaps[j][0] = gs + si
                    placed = True
                    break
            if not placed:
                if gaps and gaps[-1][1] == top:
                    off[i] = gaps.pop()[0]
                else:
                    off[i] = top
                top = off[i] + si
                hw = max(hw, top)
        else:
            st, en = off[i], off[i] + si
            lo, hi = 0, len(gaps)
            while lo < hi:
                mid = (lo + hi) // 2
                if gaps[mid][0] < st:
                    lo = mid + 1
                else:
                    hi = mid
            gaps.insert(lo, [st, en])
            if lo + 1 < len(gaps) and gaps[lo][1] == gaps[lo + 1][0]:
                gaps[lo][1] = gaps.pop(lo + 1)[1]
            if lo > 0 and gaps[lo - 1][1] == gaps[lo][0]:
                gaps[lo - 1][1] = gaps.pop(lo)[1]
    return hw


def plan(a: np.ndarray, f: np.ndarray, s: np.ndarray, cats: np.ndarray | None = None) -> dict[str, Any]:
    lb, t_lb = lower_bound(a, f, s)
    ga, _ = greedy_by_size(a, f, s)
    fb = first_fit(a, f, s)
    out = {"n_blocks": int(len(s)), "lower_bound": lb, "arena_a": ga, "arena_b": fb,
           "over_a": ga - lb, "over_b": fb - lb}
    if cats is not None and len(s):
        live = (a <= t_lb) & (f > t_lb)
        cb: dict[str, int] = defaultdict(int)
        for c, z in zip(cats[live], s[live]):
            cb[str(c)] += int(z)
        out["cats_at_lb"] = dict(sorted(cb.items(), key=lambda kv: -kv[1]))
    return out


# ---------------------------------------------------------------- per snapshot


def load_records(src: Path) -> dict[str, dict[str, Any]]:
    out = {}
    p = src / "records.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("snapshot"):
                    out[Path(r["snapshot"]).name] = r
    return out


def blocks_of(rp: Replay) -> dict[str, Any]:
    dt = rp.dt
    pre = set()
    for sg in rp.start:
        for b in sg.get("blocks", []):
            if b.get("state") in ("active_allocated", "active_awaiting_free"):
                pre.add(int(b["address"]))
    t = 0
    open_: dict[int, int] = {}
    A, F, S, R, LA, LF, C, EI = [], [], [], [], [], [], [], []
    t_dec = None
    resident_freed = 0
    unknown_free = 0
    for i, e in enumerate(dt):
        act = e.get("action")
        if act not in ("alloc", "free_completed"):
            continue
        lab = rp.labels[i]
        st = step_of(lab)
        if t_dec is None and st is not None and st >= 1:
            t_dec = t
        addr = int(e.get("addr", 0))
        if act == "alloc":
            open_[addr] = len(A)
            A.append(t)
            F.append(-1)
            S.append(rnd(int(e.get("size", 0))))
            R.append(int(e.get("size", 0)))
            LA.append(lab)
            LF.append("")
            C.append(rp.cls(e.get("frames") or []))
            EI.append(i)
        else:
            j = open_.pop(addr, None)
            if j is not None:
                F[j] = t
                LF[j] = lab
            elif addr in pre:
                pre.discard(addr)
                resident_freed += rnd(int(e.get("size", 0)))
            else:
                unknown_free += int(e.get("size", 0))
        t += 1
    T = t
    A = np.array(A, np.int64)
    F = np.array(F, np.int64)
    S = np.array(S, np.int64)
    C = np.array(C, dtype=object)
    never = F < 0
    F[never] = T
    return {"T": T, "t_dec": T if t_dec is None else t_dec, "a": A, "f": F, "s": S, "raw": np.array(R, np.int64),
            "la": LA, "lf": LF, "cat": C, "never": never, "resident_freed": resident_freed,
            "unknown_free": unknown_free, "ei": np.array(EI, np.int64)}


# ---------------------------------------------------------------- what-if drop (fused kernels)


def qwen3_drop_lines() -> dict[str, Any]:
    """Line numbers of the dropped code in the installed transformers modeling_qwen3.py."""
    import inspect

    import transformers.models.qwen3.modeling_qwen3 as mq

    def span(obj) -> tuple[list[str], int]:
        return inspect.getsourcelines(inspect.unwrap(obj))

    rl, r0 = span(mq.Qwen3RMSNorm.forward)
    al, a0 = span(mq.apply_rotary_pos_emb)
    hl, h0 = span(mq.rotate_half)
    return {"file": inspect.getsourcefile(mq),
            "rms": [r0, r0 + len(rl) - 1],
            "rms_out": [r0 + k for k, x in enumerate(rl) if x.strip().startswith("return ")][-1],
            "rope": [a0 + k for k, x in enumerate(al) if "_embed = " in x],
            "rotate_half": [h0, h0 + len(hl) - 1]}


def drop_entries(rp: Replay, rules: list[str], src_lines: dict[str, Any]) -> dict[str, Any]:
    """Trace entry indices of the allocs a fused kernel would not create. A call = consecutive matching allocs with
    the same rule and caller chain (rmsnorm: line not decreasing; rope: same q_embed/k_embed line)."""
    base = Path(src_lines["file"]).name
    r_lo, r_hi = src_lines["rms"]
    rope_lines = set(src_lines["rope"])

    def match(fr: list[dict[str, Any]]):
        q = [(k, int(f.get("line", 0)), f.get("name", "")) for k, f in enumerate(fr)
             if str(f.get("filename", "")).endswith(base)]
        if not q:
            return None
        k0, ln0, nm0 = q[0]
        if "rmsnorm" in rules and nm0 == "forward" and r_lo <= ln0 <= r_hi:
            chain = tuple((str(f.get("filename", "")), int(f.get("line", 0)), f.get("name", "")) for f in fr[k0 + 1:])
            return ("rmsnorm", chain), ln0, (base, ln0, nm0)
        if "rope" in rules:
            for k, ln, nm in q:
                if nm == "apply_rotary_pos_emb" and ln in rope_lines:
                    chain = tuple((str(f.get("filename", "")), int(f.get("line", 0)), f.get("name", ""))
                                  for f in fr[k + 1:])
                    return ("rope", ln, chain), ln, (base, ln0, nm0)
        return None

    calls: list[list[tuple[int, int, tuple]]] = []
    keys: list[tuple] = []
    cur: list[tuple[int, int, tuple]] = []
    ck = None
    for i, e in enumerate(rp.dt):
        if e.get("action") != "alloc":
            continue
        m = match(e.get("frames") or [])
        if m is None:
            if cur:
                calls.append(cur)
                keys.append(ck)
            cur, ck = [], None
            continue
        key, ln, top = m
        if cur and (key != ck or (key[0] == "rmsnorm" and ln < cur[-1][1])):
            calls.append(cur)
            keys.append(ck)
            cur = []
        cur.append((i, ln, top))
        ck = key
    if cur:
        calls.append(cur)
        keys.append(ck)
    dropped: set[int] = set()
    stats = {r: {"calls": 0, "dropped_allocs": 0, "kept_allocs": 0, "no_output": 0} for r in rules}
    examples: dict[str, dict[str, Any]] = {}
    for c, key in zip(calls, keys):
        rule = key[0]
        if rule == "rmsnorm":
            outs = [j for j, x in enumerate(c) if x[1] == src_lines["rms_out"]]
        else:
            outs = [j for j, x in enumerate(c) if x[2][2] == "apply_rotary_pos_emb"]
        st = stats[rule]
        st["calls"] += 1
        if not outs:
            st["no_output"] += 1
            continue
        keep = outs[-1]
        for j, x in enumerate(c):
            if j != keep:
                dropped.add(x[0])
        st["dropped_allocs"] += len(c) - 1
        st["kept_allocs"] += 1
        lab = rp.labels[c[0][0]]
        caller = next((ln for fn, ln, _ in key[-1] if fn.endswith(base)), 0)
        ek = f"{rule}/{key[1]}" if rule == "rope" else f"{rule}/{caller}"
        if lab.startswith("s0/L5/") and ek not in examples:
            examples[ek] = {"rule": rule, "label": lab, "caller_line": caller, "blocks": [
                {"entry": x[0], "size": int(rp.dt[x[0]].get("size", 0)), "line": x[2][1], "name": x[2][2],
                 "label": rp.labels[x[0]], "kept": j == keep} for j, x in enumerate(c)]}
    return {"entries": dropped, "stats": stats, "examples": list(examples.values())}


def layer_analysis(B: dict[str, Any], tr: np.ndarray) -> dict[str, Any]:
    """Prefill layer windows, signatures, one-layer arena."""
    a, f, s, la, lf = B["a"], B["f"], B["s"], B["la"], B["lf"]
    # event time -> label: from alloc/free of every block (transient and not)
    lab_t: dict[int, str] = {}
    for j in range(len(s)):
        lab_t[int(a[j])] = la[j]
        if f[j] < B["T"]:
            lab_t[int(f[j])] = lf[j]
    win: dict[int, list[int]] = {}
    for t_, lab in lab_t.items():
        if lab.startswith("s0/L"):
            L = int(lab.split("/")[1][1:])
            w = win.setdefault(L, [t_, t_])
            w[0] = min(w[0], t_)
            w[1] = max(w[1], t_)
    res: dict[str, Any] = {"layers": {}}
    sigs: dict[int, tuple] = {}
    for L in sorted(win):
        w0, w1 = win[L][0], win[L][1] + 1
        foreign = sorted({lab_t[t_] for t_ in range(w0, w1) if t_ in lab_t and not lab_t[t_].startswith(f"s0/L{L}/")})
        idx_in = np.nonzero(tr & (a >= w0) & (a < w1) & (f < w1))[0]
        idx_out = np.nonzero(tr & (a >= w0) & (a < w1) & (f >= w1))[0]
        idx_inc = np.nonzero(tr & (a < w0) & (f >= w0) & (f < w1))[0]
        idx_thru = np.nonzero(tr & (a < w0) & (f >= w1))[0]

        def rel(lab: str) -> str:
            p = lab.split("/")
            if len(p) >= 2 and p[0] == "s0" and p[1].startswith("L"):
                d = int(p[1][1:]) - L
                return f"L{d:+d}/{'/'.join(p[2:])}"
            return lab

        sig = (tuple((int(B["raw"][j]), int(a[j] - w0), int(f[j] - w0), B["cat"][j]) for j in idx_in),
               tuple((int(B["raw"][j]), int(a[j] - w0), rel(lf[j]) if f[j] < B["T"] else "end", B["cat"][j])
                     for j in idx_out),
               tuple((int(B["raw"][j]), rel(la[j]), int(f[j] - w0)) for j in idx_inc),
               tuple(int(B["raw"][j]) for j in idx_thru), w1 - w0)
        sigs[L] = sig
        aa = np.clip(a, w0, w1)
        ff = np.clip(f, w0, w1)
        sel = np.concatenate([idx_in, idx_out, idx_inc, idx_thru])
        p_all = plan(aa[sel], ff[sel], s[sel])
        p_in = plan(a[idx_in], f[idx_in], s[idx_in])
        res["layers"][L] = {
            "window": [w0, w1], "events": w1 - w0, "foreign_labels": foreign,
            "n_inner": len(idx_in), "n_out": len(idx_out), "n_in": len(idx_inc), "n_through": len(idx_thru),
            "out_bytes": int(s[idx_out].sum()), "in_bytes": int(s[idx_inc].sum()), "through_bytes": int(s[idx_thru].sum()),
            "inner_lb": p_in["lower_bound"], "inner_arena_a": p_in["arena_a"], "inner_arena_b": p_in["arena_b"],
            "window_lb": p_all["lower_bound"], "window_arena_a": p_all["arena_a"], "window_arena_b": p_all["arena_b"],
            "out_blocks": [{"size": int(s[j]), "cat": B["cat"][j], "born": la[j], "freed": lf[j] if f[j] < B["T"] else "end"}
                           for j in idx_out],
            "through_blocks": [{"size": int(s[j]), "cat": B["cat"][j], "born": la[j],
                                "freed": lf[j] if f[j] < B["T"] else "end"} for j in idx_thru],
        }
    groups: dict[tuple, list[int]] = defaultdict(list)
    for L in range(1, N_LAYERS):
        if L in sigs:
            groups[sigs[L]].append(L)
    gl = sorted(groups.values(), key=lambda x: (-len(x), x[0]))
    res["groups_1_35"] = gl
    res["repeats_1_35"] = len(gl) == 1 and len(gl[0]) == N_LAYERS - 1
    res["layer0_same_as_1"] = 0 in sigs and 1 in sigs and sigs[0] == sigs[1]
    # describe differences of non-majority groups vs the majority
    diffs = []
    if gl:
        ref = sigs[gl[0][0]]
        for g in gl[1:]:
            o = sigs[g[0]]
            d = {"layers": g}
            for k, nm in enumerate(["inner", "out", "in", "through"]):
                if o[k] != ref[k]:
                    ca, cb = Counter(o[k]), Counter(ref[k])
                    d[nm] = {"n": [len(o[k]), len(ref[k])],
                             "only_here": [list(x) if isinstance(x, tuple) else x for x in list((ca - cb).elements())[:4]],
                             "only_ref": [list(x) if isinstance(x, tuple) else x for x in list((cb - ca).elements())[:4]]}
            if o[4] != ref[4]:
                d["events"] = [o[4], ref[4]]
            diffs.append(d)
    res["group_diffs"] = diffs
    if 0 in sigs and 1 in sigs and sigs[0] != sigs[1]:
        o, ref = sigs[0], sigs[1]
        d = {}
        for k, nm in enumerate(["inner", "out", "in", "through"]):
            if o[k] != ref[k]:
                ca, cb = Counter(o[k]), Counter(ref[k])
                d[nm] = {"n": [len(o[k]), len(ref[k])],
                         "only_L0": [list(x) if isinstance(x, tuple) else x for x in list((ca - cb).elements())[:6]],
                         "only_L1": [list(x) if isinstance(x, tuple) else x for x in list((cb - ca).elements())[:6]]}
        res["layer0_diff"] = d
    ls = [res["layers"][L] for L in range(1, N_LAYERS) if L in res["layers"]]
    if ls:
        for k in ("inner_lb", "inner_arena_a", "inner_arena_b", "window_lb", "window_arena_a", "window_arena_b",
                  "out_bytes", "in_bytes", "through_bytes"):
            res[f"max_1_35_{k}"] = max(x[k] for x in ls)
            res[f"min_1_35_{k}"] = min(x[k] for x in ls)
    return res


def analyze(snp: Path, src: Path, rec: dict[str, Any] | None, rules: list[str] | None = None,
            src_lines: dict[str, Any] | None = None) -> dict[str, Any]:
    t0 = time.time()
    with gzip.open(snp, "rb") as fh:
        snap = pickle.load(fh)
    name = snp.name.replace(".pickle.gz", "")
    sp = src / "stages" / f"{name}.jsonl"
    rows = [json.loads(x) for x in sp.read_text().splitlines() if x.strip()] if sp.exists() else []
    ap = snap.get("alloc_profile", {})
    rg = ap.get("qwen3_ranges") or qwen3_ranges()
    rp = Replay(snap, rows, rg)
    full = rp.run()
    B = blocks_of(rp)
    cfg, kv, ctx = name.rsplit("_", 2)
    prompt = (rec or {}).get("prompt_tokens")
    if prompt is None:
        for r in rows:
            if r.get("where") == "s0/model/pre" and r.get("q_len"):
                prompt = int(r["q_len"])
                break
    a, f, s, cat, never = B["a"], B["f"], B["s"], B["cat"], B["never"]
    is_kv = cat == "kv_cache"
    dr = None
    drop = np.zeros(len(s), bool)
    if rules:
        dr = drop_entries(rp, rules, src_lines)
        drop = np.isin(B["ei"], np.fromiter(dr["entries"], np.int64, len(dr["entries"])))
    tr = ~is_kv & ~never & ~drop
    left = ~is_kv & never & ~drop
    out: dict[str, Any] = {
        "name": name, "cfg": cfg, "kv": kv, "ctx": int(ctx), "prompt_tokens": prompt, "events": B["T"],
        "t_decode": B["t_dec"], "resident": full["a0"], "kv_bytes": int(s[is_kv].sum()), "n_kv": int(is_kv.sum()),
        "kv_never_freed": bool(never[is_kv].all()) if is_kv.any() else None,
        "kv_bytes_record": (rec or {}).get("kv_bytes"),
        "leftover": int(s[left].sum()), "n_leftover": int(left.sum()),
        "leftover_blocks": sorted([{"size": int(s[j]), "cat": str(cat[j]), "born": B["la"][j]}
                                   for j in np.nonzero(left)[0]], key=lambda x: -x["size"])[:10],
        "resident_freed": B["resident_freed"], "unknown_free": B["unknown_free"],
        "peak_alloc_trace": full["pk_a"], "peak_rsvd_trace": full["pk_r"],
        "peak_alloc": (rec or {}).get("peak_alloc") or full["pk_a"],
        "peak_rsvd": (rec or {}).get("peak_rsvd") or full["pk_r"],
        "n_transient": int(tr.sum()),
    }
    if dr is not None:
        out["drop"] = {"rules": rules, "n_blocks": int(drop.sum()), "bytes": int(s[drop].sum()),
                       "bytes_kv_overlap": int(s[drop & is_kv].sum()), "n_never_freed": int((drop & never).sum()),
                       "stats": dr["stats"], "examples": dr["examples"]}
    phases = {}
    for ph, (w0, w1) in {"all": (0, B["T"]), "prefill": (0, B["t_dec"]), "decode": (B["t_dec"], B["T"])}.items():
        aa = np.clip(a, w0, w1)
        ff = np.clip(f, w0, w1)
        sel = tr & (aa < ff)
        phases[ph] = plan(aa[sel], ff[sel], s[sel], cat[sel])
    out["phases"] = phases
    out["layers"] = layer_analysis(B, tr)
    ar = phases["all"]
    fixed = out["resident"] + out["kv_bytes"] + out["leftover"]
    out["total_lb"] = fixed + ar["lower_bound"]
    out["total_a"] = fixed + ar["arena_a"]
    out["total_b"] = fixed + ar["arena_b"]
    out["secs"] = round(time.time() - t0, 1)
    del snap, rp
    return out


# ---------------------------------------------------------------- report


def render(M: dict[str, Any]) -> str:
    C = M["conditions"]
    L: list[str] = []
    L.append("# Static arena plan for transient tensors")
    L.append("")
    if M.get("drop"):
        D = M["drop"]
        sl = D["src_lines"]
        L.append(f"**What-if: dropped blocks `{' '.join(D['rules'])}`.** All numbers below (LB, arena (a)/(b), total "
                 "estimate, fits) are computed as if fused kernels existed: the blocks listed here are removed from "
                 "the recorded trace. Resident and KV are unchanged; peak alloc / reserved are the recorded values "
                 "(with the unfused code).")
        L.append("")
        L.append(f"- Source lines: `{sl['file']}`.")
        if "rmsnorm" in D["rules"]:
            L.append(f"- rmsnorm: Qwen3RMSNorm.forward lines {sl['rms'][0]}-{sl['rms'][1]}; per call keep only the "
                     f"last allocation on line {sl['rms_out']} (`self.weight * hidden_states.to(input_dtype)`, the "
                     "bf16 output); drop the float32 copy, pow, mean, rsqrt, products and the `.to(input_dtype)` "
                     "temporary. Covers input_layernorm, post_attention_layernorm, q_norm, k_norm, final norm.")
        if "rope" in D["rules"]:
            L.append(f"- rope: apply_rotary_pos_emb lines {sl['rope']} (q_embed, k_embed) incl. rotate_half lines "
                     f"{sl['rotate_half'][0]}-{sl['rotate_half'][1]}; per line call keep only the last allocation "
                     "(q_embed / k_embed), drop the products, neg and cat. cos/sin (Qwen3RotaryEmbedding) kept.")
        L.append("")
        L.append("| cfg | kv | ctx | dropped blocks | dropped GiB (sum of sizes) | calls per rule (dropped allocs / "
                 "kept, calls without output) |")
        L.append("|---|---|---|---|---|---|")
        for c in C:
            d = c.get("drop", {})
            st = "; ".join(f"{r}: {v['calls']} calls, {v['dropped_allocs']} / {v['kept_allocs']}, {v['no_output']}"
                           for r, v in d.get("stats", {}).items())
            L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | {d.get('n_blocks')} | {g2(d.get('bytes'))} | {st} |")
        L.append("")
    L.append(f"Written {M['written']}. Source `{M['src']}` ({len(C)} snapshots).")
    L.append("")
    L.append("## Method")
    L.append("")
    L.append("- Trace replay of each alloc_profile snapshot. Time = index among alloc/free_completed entries; block "
             "lifetime [alloc, free). Sizes rounded up to 512 B. Categories from alloc_profile CATEGORY_RULES.")
    L.append("- Fixed regions (outside the arena): resident = live at generation start; KV = category kv_cache, "
             "assumed one block allocated before prefill; leftover = allocated during generation, not KV, alive at "
             "trace end (allocator-kept workspaces, generate outputs).")
    L.append("- Transient = all other blocks. Phases: prefill = up to the first `s1/...` entry (includes generate "
             "bookkeeping and the `kvq` call), decode = rest. Blocks crossing the boundary are clipped into both.")
    L.append("- Lower bound (LB) = max live transient bytes. Arena (a) = greedy by size (largest first, lowest offset "
             "free of lifetime-overlapping placed blocks; TFLite greedy-by-size). Arena (b) = first fit in "
             "allocation order with coalescing, arena grows at the top. Over = arena - LB.")
    L.append("- Total estimate = resident + KV + leftover + arena(a); compared with the recorded peak allocated / "
             "reserved of the caching allocator.")
    L.append("- Layer repetition: prefill layer windows (first..last alloc/free labelled `s0/L<i>/`), signature = "
             "inner blocks (raw size, relative alloc/free time, category), outgoing / incoming / through blocks.")
    L.append("")
    for ph in ("all", "prefill", "decode"):
        L.append(f"## Transient arena: {ph}")
        L.append("")
        L.append("| cfg | kv | ctx | prompt | blocks | LB MiB | arena(a) MiB | over(a) MiB | over(a) % | "
                 "arena(b) MiB | over(b) MiB | over(b) % |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in C:
            p = c["phases"][ph]
            L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | {c['prompt_tokens']} | {p['n_blocks']} | "
                     f"{m2(p['lower_bound'])} | {m2(p['arena_a'])} | {m2(p['over_a'])} | "
                     f"{pct(p['over_a'], p['lower_bound'])} | {m2(p['arena_b'])} | {m2(p['over_b'])} | "
                     f"{pct(p['over_b'], p['lower_bound'])} |")
        L.append("")
    L.append("## Live transient bytes by category at the LB time (phase all), MiB")
    L.append("")
    cats = [k for k in CATEGORIES if k not in ("resident", "kv_cache", "persistent")]
    L.append("| cfg | kv | ctx | " + " | ".join(cats) + " |")
    L.append("|---|---|---|" + "---|" * len(cats))
    for c in C:
        cb = c["phases"]["all"].get("cats_at_lb", {})
        L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | " + " | ".join(m2(cb.get(k, 0)) for k in cats) + " |")
    L.append("")
    L.append("## Total VRAM estimate (GiB)")
    L.append("")
    L.append("| cfg | kv | ctx | resident | KV | leftover MiB | LB total | arena(a) total | arena(b) total | "
             "peak alloc | peak reserved | (a) - peak alloc | (a) - peak reserved |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in C:
        L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | {g2(c['resident'])} | {g2(c['kv_bytes'])} | "
                 f"{m2(c['leftover'])} | {g2(c['total_lb'])} | {g2(c['total_a'])} | {g2(c['total_b'])} | "
                 f"{g2(c['peak_alloc'])} | {g2(c['peak_rsvd'])} | {g2(c['total_a'] - c['peak_alloc'])} | "
                 f"{g2(c['total_a'] - c['peak_rsvd'])} |")
    L.append("")
    L.append("## Prefill layer repetition")
    L.append("")
    L.append("| cfg | kv | ctx | layers 1-35 identical | groups (layers) | L0 = L1 | inner LB MiB | inner arena(a) MiB | "
             "window LB MiB | window arena(a) MiB | window arena(b) MiB | out MiB | in MiB | through MiB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def mm(la, k):
        lo, hi = la.get(f"min_1_35_{k}"), la.get(f"max_1_35_{k}")
        return m2(hi) if lo == hi else f"{m2(lo)}-{m2(hi)}"

    for c in C:
        la = c["layers"]
        gs = "; ".join(f"{g[0]}..{g[-1]}({len(g)})" if len(g) > 3 else ",".join(map(str, g))
                       for g in la["groups_1_35"])
        L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | {'yes' if la['repeats_1_35'] else 'no'} | {gs} | "
                 f"{'yes' if la['layer0_same_as_1'] else 'no'} | {mm(la, 'inner_lb')} | {mm(la, 'inner_arena_a')} | "
                 f"{mm(la, 'window_lb')} | {mm(la, 'window_arena_a')} | {mm(la, 'window_arena_b')} | "
                 f"{mm(la, 'out_bytes')} | {mm(la, 'in_bytes')} | {mm(la, 'through_bytes')} |")
    L.append("")
    L.append("Inner = blocks born and freed inside the layer window. Window = inner + incoming/outgoing/through "
             "blocks clipped to the window (what running one layer needs). Out = born in the layer, freed later; "
             "in = born earlier, freed in the layer; through = alive across the whole window.")
    L.append("")
    for c in C:
        if c["cfg"] == M["detail_cfg"][0] and c["kv"] == M["detail_cfg"][1] and c["ctx"] == M["detail_cfg"][2]:
            la = c["layers"]
            L.append(f"### Crossing blocks, {c['name']} layer 5 (and layer 0)")
            L.append("")
            for Lx in ("5", "0"):
                li = la["layers"].get(Lx) or la["layers"].get(int(Lx))
                if not li:
                    continue
                L.append(f"- L{Lx}: {li['n_inner']} inner, events {li['events']}, foreign labels "
                         f"{li['foreign_labels'] or 'none'}")
                for b in li["out_blocks"]:
                    L.append(f"  - out {m2(b['size'])} MiB {b['cat']} born {b['born']} freed {b['freed']}")
                for b in li["through_blocks"]:
                    L.append(f"  - through {m2(b['size'])} MiB {b['cat']} born {b['born']} freed {b['freed']}")
            if la.get("layer0_diff"):
                L.append(f"- L0 vs L1 differences (raw size, rel alloc, rel free / label, cat): "
                         f"`{json.dumps(la['layer0_diff'])[:1500]}`")
            if la.get("group_diffs"):
                L.append(f"- non-majority groups vs majority: `{json.dumps(la['group_diffs'])[:1500]}`")
            L.append("")
            if c.get("drop"):
                L.append(f"### Dropped-call examples, {c['name']} (first call per site in s0/L5)")
                L.append("")
                for ex in c["drop"]["examples"]:
                    L.append(f"- {ex['rule']} caller line {ex['caller_line']}, {ex['label']}:")
                    for b in ex["blocks"]:
                        L.append(f"  - entry {b['entry']} {m2(b['size'])} MiB line {b['line']} {b['name']} "
                                 f"{'KEPT' if b['kept'] else 'dropped'}")
                L.append("")
    L.append("## Linear fit vs prompt tokens")
    L.append("")
    L.append("| cfg | kv | phase | quantity | ctxs | MiB/token | intercept MiB | r2 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for x in M["fits"]:
        fz = x["fit"]
        if fz is None:
            L.append(f"| {x['cfg']} | {x['kv']} | {x['phase']} | {x['q']} | {x['ctxs']} | - | - | - |")
        else:
            L.append(f"| {x['cfg']} | {x['kv']} | {x['phase']} | {x['q']} | {x['ctxs']} | "
                     f"{fz['slope_mib_per_tok']:.4f} | {fz['intercept_mib']:.2f} | {fz['r2']:.5f} |")
    L.append("")
    L.append("## Checks")
    L.append("")
    L.append("| cfg | kv | ctx | KV trace = record | leftover blocks (top) | resident freed MiB | unknown free MiB | "
             "peak alloc trace - record MiB |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in C:
        kvok = "-" if c["kv_bytes_record"] is None else ("yes" if c["kv_bytes_record"] == c["kv_bytes"] else
                                                          f"no ({m2(c['kv_bytes_record'])})")
        lo = ", ".join(f"{m2(b['size'])} {b['cat']} {b['born']}" for b in c["leftover_blocks"][:3])
        L.append(f"| {c['cfg']} | {c['kv']} | {c['ctx']} | {kvok} | {c['n_leftover']}: {lo} | "
                 f"{m2(c['resident_freed'])} | {m2(c['unknown_free'])} | "
                 f"{m2(c['peak_alloc_trace'] - c['peak_alloc'])} |")
    L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="alloc_profile output dir")
    ap.add_argument("--out", type=Path, default=None,
                    help="default results/<UTC>_static_plan (with --drop: results/<UTC>_static_plan_drop)")
    ap.add_argument("--drop", nargs="+", choices=DROP_RULES, default=None, metavar="RULE",
                    help=f"what-if fused kernels: remove the blocks of these ops from the trace ({', '.join(DROP_RULES)})")
    args = ap.parse_args()
    src = args.src
    rules = sorted(set(args.drop), key=DROP_RULES.index) if args.drop else None
    src_lines = qwen3_drop_lines() if rules else None
    if rules:
        print(f"[plan] drop {rules}, source lines {json.dumps(src_lines)}", flush=True)
    suffix = "_static_plan_drop" if rules else "_static_plan"
    out = args.out or REPO / "results" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    recs = load_records(src)
    snaps = sorted((src / "snapshots").glob("*.pickle.gz"))
    C = []
    for snp in snaps:
        c = analyze(snp, src, recs.get(snp.name), rules, src_lines)
        p = c["phases"]["all"]
        print(f"[plan] {c['name']}: LB {m2(p['lower_bound'])} a {m2(p['arena_a'])} b {m2(p['arena_b'])} MiB, "
              f"layers repeat {c['layers']['repeats_1_35']} ({c['secs']} s)", flush=True)
        if rules:
            d = c["drop"]
            print(f"[drop] {c['name']}: {d['n_blocks']} blocks {m2(d['bytes'])} MiB, stats {json.dumps(d['stats'])}",
                  flush=True)
            if c["cfg"] == "fixed8" and c["kv"] == "bf16" and c["ctx"] == 24576:
                for ex in d["examples"]:
                    print(f"[drop] example {c['name']} {ex['rule']} caller line {ex['caller_line']} {ex['label']}:",
                          flush=True)
                    for b in ex["blocks"]:
                        print(f"[drop]   entry {b['entry']} {m2(b['size'])} MiB line {b['line']} {b['name']} "
                              f"{'KEPT' if b['kept'] else 'dropped'}", flush=True)
        C.append(c)
    C.sort(key=lambda c: (c["cfg"] != "fixed8", c["cfg"], c["kv"], c["ctx"]))
    fits = []
    groups: dict[tuple, list] = defaultdict(list)
    for c in C:
        if c["prompt_tokens"]:
            groups[(c["cfg"], c["kv"])].append(c)
    for (cfg, kv), cs in groups.items():
        cs.sort(key=lambda c: c["ctx"])
        xs = [float(c["prompt_tokens"]) for c in cs]
        for ph in ("all", "prefill", "decode"):
            for q, k in (("LB", "lower_bound"), ("arena(a)", "arena_a")):
                ys = [c["phases"][ph][k] / MIB for c in cs]
                fits.append({"cfg": cfg, "kv": kv, "phase": ph, "q": q, "ctxs": [c["ctx"] for c in cs],
                             "mib": ys, "fit": fit(xs, ys)})
    det = max(((c["cfg"], c["kv"], c["ctx"]) for c in C if c["cfg"] == "fixed8" and c["kv"] == "bf16"),
              key=lambda x: x[2], default=(C[0]["cfg"], C[0]["kv"], C[0]["ctx"]) if C else ("", "", 0))
    M = {"written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "src": str(src), "align": ALIGN,
         "detail_cfg": list(det), "conditions": C, "fits": fits}
    if rules:
        M["drop"] = {"rules": rules, "src_lines": src_lines}
    for c in C:  # keep json small: per-layer block lists only for layers 0, 1, 5
        for Lk in list(c["layers"]["layers"]):
            if Lk not in (0, 1, 5):
                c["layers"]["layers"][Lk].pop("out_blocks", None)
                c["layers"]["layers"][Lk].pop("through_blocks", None)
    (out / "summary.json").write_text(json.dumps(M, indent=1, default=str) + "\n")
    M2 = json.loads((out / "summary.json").read_text())
    (out / "summary.md").write_text(render(M2))
    print(f"[plan] wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
