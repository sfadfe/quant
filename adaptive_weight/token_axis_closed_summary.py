#!/usr/bin/env python3
"""Summary of token_axis_closed.py records (CPU) -> closed_summary.md, closed_summary.json.

  python token_axis_closed_summary.py --out-dir D [--boot 10000] [--seed 0]

Groups: task x ctx (vt 4096 / 16384; hotpotqa_e ctx 0). Per policy (fixed4, tau<t> ascending, all8; all8 = fixed8 of
this run, fixed4 = 4-bit prefill + 4-bit decode of this run):
  items; real p = recomputed decode tokens / decode tokens (decode tokens = output tokens - 1; the first output token
  comes from the prefill), also / all output tokens; % items whose output tokens equal all8's exactly; token match =
  sum of common-prefix length with all8 / sum of all8 output tokens (tokens before the first mismatch); flips =
  recomputed tokens whose 4-bit top1 != 8-bit top1, % of recomputed;
  score, strict, f1 (vt; hotpotqa_e: F1 = score) and lp_sum: means, and differences policy - all8 and policy - fixed4
  over the items both have, paired bootstrap 95% over items (--boot draws);
  remaining gap % = (all8 - policy) / (all8 - fixed4) and closed gap % = (policy - fixed4) / (all8 - fixed4) per metric
  (from the means; — when all8 == fixed4);
  decode time: ms per 4-bit computation, ms per 8-bit recompute, ms per switch (crop + view 4->8->4), and
  total ms/token = (sum t4 + sum t8 + sum tsw) / decode tokens; all8 ms/token = its t8 / decode tokens, fixed4 its t4.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

METRICS = {"vt": ["score", "strict", "f1", "lp_sum"], "hotpotqa_e": ["score", "lp_sum"]}
MLABEL = {"score": "score", "strict": "strict", "f1": "F1", "lp_sum": "lp_sum"}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load(out: Path) -> list[dict[str, Any]]:
    recs: dict[tuple, dict[str, Any]] = {}
    for p in sorted(out.glob("closed_lane*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[(r["task"], int(r["ctx"]), int(r["item"]), r["policy"])] = r
    return list(recs.values())


def mval(r: dict[str, Any], m: str) -> float:
    if m == "strict":
        return 1.0 if r["strict"] else 0.0
    return float(r[m])


def psort(p: str) -> tuple:
    if p == "fixed4":
        return (0, 0.0)
    if p == "all8":
        return (2, 0.0)
    return (1, float(p[3:]))


def paired(a: dict[int, float], b: dict[int, float], boot: int, rng) -> dict[str, Any] | None:
    ks = sorted(set(a) & set(b))
    if not ks:
        return None
    d = np.array([a[k] - b[k] for k in ks], dtype=float)
    n = len(d)
    if boot > 0:
        ix = rng.integers(0, n, (boot, n))
        bm = d[ix].mean(1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    else:
        lo = hi = float("nan")
    return {"n": n, "diff": float(d.mean()), "ci95": [lo, hi]}


def group(rr: list[dict[str, Any]], task: str, boot: int, seed: int) -> dict[str, Any]:
    by: dict[str, dict[int, dict]] = {}
    for r in rr:
        by.setdefault(r["policy"], {})[int(r["item"])] = r
    mets = METRICS.get(task, ["score", "lp_sum"])
    vals = {p: {m: {i: mval(r, m) for i, r in d.items()} for m in mets} for p, d in by.items()}
    means = {p: {m: float(np.mean(list(v.values()))) for m, v in vm.items()} for p, vm in vals.items()}
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    for p in sorted(by, key=psort):
        d = list(by[p].values())
        n_dec = sum(int(r["n_decode"]) for r in d)
        n_tok = sum(int(r["n_tok"]) for r in d)
        n_rc = sum(int(r["n_recomp"]) for r in d)
        n_fl = sum(int(r["n_flip"]) for r in d)
        n8 = sum(int(r["n_tok_all8"]) for r in d)
        pre = sum(int(r["prefix_eq_all8"]) for r in d)
        t4 = sum(r["times"]["t4_s"] for r in d)
        t8 = sum(r["times"]["t8_s"] for r in d)
        tsw = sum(r["times"]["tsw_s"] for r in d)
        c4 = sum(r["times"]["n4"] for r in d)
        c8 = sum(r["times"]["n8"] for r in d)
        csw = sum(r["times"]["nsw"] for r in d)
        e: dict[str, Any] = {
            "items": len(d), "decode_tokens": n_dec, "tokens": n_tok, "recomputed": n_rc,
            "p_real": (n_rc / n_dec if n_dec else None) if p.startswith("tau") else (1.0 if p == "all8" else 0.0),
            "p_real_all_tokens": (n_rc / n_tok if n_tok else None) if p.startswith("tau") else None,
            "flips": n_fl, "flip_frac": n_fl / n_rc if n_rc else None,
            "eq_all8_items": float(np.mean([1.0 if r["eq_all8"] else 0.0 for r in d])),
            "token_match": pre / n8 if n8 else None,
            "lp_recomp_frac": (sum(int(r["lp_n_recomp"]) for r in d) / max(1, sum(int(r["lp_n_decode"]) for r in d))
                               if p.startswith("tau") else None),
            "means": means[p],
            "ms_t4": 1e3 * t4 / c4 if c4 else None, "ms_t8": 1e3 * t8 / c8 if c8 else None,
            "ms_sw": 1e3 * tsw / csw if csw else None,
            "ms_per_token": 1e3 * (t4 + t8 + tsw) / n_dec if n_dec else None,
            "ms_parts_per_token": {"t4": 1e3 * t4 / n_dec, "t8": 1e3 * t8 / n_dec, "sw": 1e3 * tsw / n_dec}
            if n_dec else None,
        }
        for ref in ("all8", "fixed4"):
            if ref in vals and ref != p:
                e[f"vs_{ref}"] = {m: paired(vals[p][m], vals[ref][m], boot, rng) for m in mets}
        if "all8" in means and "fixed4" in means:
            gp = {}
            for m in mets:
                f8, f4, x = means["all8"][m], means["fixed4"][m], means[p][m]
                den = f8 - f4
                gp[m] = None if abs(den) < 1e-12 else {"remaining": (f8 - x) / den, "closed": (x - f4) / den}
            e["gap"] = gp
        res[p] = e
    a8 = list(by.get("all8", {}).values())
    oc = [r["eq_old_fixed8"] for r in a8 if r.get("eq_old_fixed8") is not None]
    ld = [abs(float(r["lp_sum"]) - float(r["lp_sum_old_fixed8"])) for r in a8 if "lp_sum_old_fixed8" in r]
    sh = [r["prompt_sha1_eq_old"] for r in a8 if r.get("prompt_sha1_eq_old") is not None]
    big = {p: e["eq_all8_items"] for p, e in res.items() if p.startswith("tau") and float(p[3:]) >= 1e6}
    chk = {"all8_eq_stored_fixed8": f"{sum(oc)}/{len(oc)}" if oc else "—",
           "all8_lp_sum_vs_stored_maxabs": max(ld) if ld else None, "n_lp_cmp": len(ld),
           "prompt_sha1_eq_stored": f"{sum(sh)}/{len(sh)}" if sh else "—",
           "large_tau_eq_all8_items": big}
    return {"policies": res, "checks": chk}


def f(x, nd=2, sc=1.0, sign=False) -> str:
    if x is None:
        return "—"
    return f"{sc * x:+.{nd}f}" if sign else f"{sc * x:.{nd}f}"


def ci(d, sc: float, nd: int) -> str:
    if d is None:
        return "—"
    return f"{sc * d['diff']:+.{nd}f} [{sc * d['ci95'][0]:+.{nd}f}, {sc * d['ci95'][1]:+.{nd}f}]"


def render(M: dict[str, Any]) -> str:
    L = [f"# Closed-loop token axis: {Path(M['out_dir']).name}", ""]
    L.append(f"Updated {M['generated']}. Records {M['n_records']}. Bit switch: {M['bit_switch']}")
    L.append("")
    L.append("Policies: all8 = every decode token at 8 bit (fixed8 of this run); tau<t> = decode token at 4 bit, "
             "top1 − top2 logit gap < t → discard it (incl. its KV) and recompute at 8 bit; fixed4 = 4-bit prefill + "
             "4-bit decode. Prefill 8 bit except fixed4. p = recomputed / decode tokens (output tokens − 1).")
    L.append("")
    if M.get("view_check"):
        L.append("View check (view 4-bit vs real demotion, short prompt): " + "; ".join(
            f"{k}: {json.dumps(v)}" for k, v in M["view_check"].items()))
        L.append("")
    L.append("## Checks")
    L.append("")
    L.append("| group | all8 == stored fixed8 output | all8 lp_sum vs stored max abs | prompt sha1 == stored | "
             "large tau (>= 1e6) items == all8 |")
    L.append("|---|---:|---:|---:|---|")
    for g, t in M["groups"].items():
        c = t["checks"]
        lb = ", ".join(f"{p}: {100 * v:.1f}%" for p, v in c["large_tau_eq_all8_items"].items()) or "—"
        L.append(f"| {g} | {c['all8_eq_stored_fixed8']} | {f(c['all8_lp_sum_vs_stored_maxabs'], 4)} "
                 f"(n={c['n_lp_cmp']}) | {c['prompt_sha1_eq_stored']} | {lb} |")
    L.append("")
    L.append("## Table: agreement and p")
    L.append("")
    L.append("| group | policy | items | decode tok | real p % | p % of all tok | == all8 items % | token match % "
             "(prefix) | flips / recomputed | lp pass recomputed % |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, t in M["groups"].items():
        for p, e in t["policies"].items():
            fl = "—" if e["flip_frac"] is None else f"{e['flips']}/{e['recomputed']} ({100 * e['flip_frac']:.1f}%)"
            L.append(f"| {g} | {p} | {e['items']} | {e['decode_tokens']} | {f(e['p_real'], 2, 100)} | "
                     f"{f(e['p_real_all_tokens'], 2, 100)} | {f(e['eq_all8_items'], 1, 100)} | "
                     f"{f(e['token_match'], 2, 100)} | {fl} | {f(e['lp_recomp_frac'], 2, 100)} |")
    L.append("")
    L.append("## Table: task metrics (means; differences paired bootstrap 95% over items)")
    L.append("")
    L.append("score / strict / F1 in %, lp_sum in nats. remaining gap = (all8 − policy)/(all8 − fixed4); "
             "closed gap = (policy − fixed4)/(all8 − fixed4), from the means.")
    L.append("")
    L.append("| group | policy | metric | mean | − all8 [CI] | − fixed4 [CI] | remaining gap % | closed gap % |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|")
    for g, t in M["groups"].items():
        for p, e in t["policies"].items():
            for m, v in e["means"].items():
                sc, nd = (1.0, 3) if m == "lp_sum" else (100.0, 2)
                gp = (e.get("gap") or {}).get(m)
                L.append(f"| {g} | {p} | {MLABEL[m]} | {f(v, nd, sc)} | {ci(e.get('vs_all8', {}).get(m), sc, nd)} | "
                         f"{ci(e.get('vs_fixed4', {}).get(m), sc, nd)} | "
                         f"{'—' if gp is None else f(gp['remaining'], 1, 100)} | "
                         f"{'—' if gp is None else f(gp['closed'], 1, 100)} |")
    L.append("")
    L.append("## Table: decode time (same run; torch.cuda.synchronize around each part)")
    L.append("")
    L.append("ms per 4-bit computation, per 8-bit computation (recompute; all8: every token), per switch "
             "(crop + view 4→8→4); per-token parts = part sum / decode tokens; total = sum / decode tokens.")
    L.append("")
    L.append("| group | policy | ms / 4-bit comp | ms / 8-bit comp | ms / switch | 4-bit ms/tok | 8-bit ms/tok | "
             "switch ms/tok | total ms/tok |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g, t in M["groups"].items():
        for p, e in t["policies"].items():
            pp = e["ms_parts_per_token"] or {}
            L.append(f"| {g} | {p} | {f(e['ms_t4'], 3)} | {f(e['ms_t8'], 3)} | {f(e['ms_sw'], 3)} | "
                     f"{f(pp.get('t4'), 3)} | {f(pp.get('t8'), 3)} | {f(pp.get('sw'), 3)} | {f(e['ms_per_token'], 3)} |")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out: Path = args.out_dir
    recs = load(out)
    if not recs:
        raise SystemExit(f"[error] no closed_lane*.jsonl records in {out}")
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(f"{r['task']}|{r['ctx']}", []).append(r)
    order = {"vt": 0, "hotpotqa_e": 1}
    gnames = sorted(groups, key=lambda k: (order.get(k.split("|")[0], 9), k.split("|")[0], int(k.split("|")[1])))
    st = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    vc = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("view_check_lane*.json"))}
    M: dict[str, Any] = {"generated": now(), "out_dir": str(out), "n_records": len(recs),
                         "bit_switch": st.get("_closed", {}).get("bit_switch", "?"), "view_check": vc,
                         "groups": {g: group(groups[g], g.split("|")[0], args.boot, args.seed) for g in gnames}}
    (out / "closed_summary.json").write_text(json.dumps(M, indent=1) + "\n")
    (out / "closed_summary.md").write_text(render(M) + "\n")
    print(f"[closed-summary] wrote {out / 'closed_summary.md'} records={len(recs)} groups={gnames}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
