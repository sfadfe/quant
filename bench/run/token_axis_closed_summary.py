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

Added (step30): policies e<m> (mixed-bit decode, time tm); tasks 2wikimqa_e, gov_report_e (score = ROUGE-L, no lp_sum);
records with kvq != none form their own group task|ctx|kvq, compared also with the all8 (kvq none) of task|ctx;
--ref-dir R --ref-policies all8,fixed4,tau0: those policies' records of R (kvq none) are used for the groups this run
has (R wins over this run's own records of the same policy; this run's all8 is then only compared with R's all8 in
the checks); gap shares: closed share per metric and for == all8 items / token match, and decode-time share given up
= (ms_policy - ms_fixed4) / (ms_all8 - ms_fixed4).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

METRICS = {"vt": ["score", "strict", "f1", "lp_sum"], "hotpotqa_e": ["score", "lp_sum"],
           "2wikimqa_e": ["score", "lp_sum"], "gov_report_e": ["score"]}
ORDER = {"vt": 0, "hotpotqa_e": 1, "2wikimqa_e": 2, "gov_report_e": 3}
MLABEL = {"score": "score", "strict": "strict", "f1": "F1", "lp_sum": "lp_sum"}


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def Load(out: Path) -> list[dict[str, Any]]:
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
            recs[(r["task"], int(r["ctx"]), int(r["item"]), r["policy"], r.get("kvq", "none"))] = r
    return list(recs.values())


def Gkey(r: dict[str, Any]) -> str:
    kq = r.get("kvq", "none")
    return f"{r['task']}|{r['ctx']}" + ("" if kq == "none" else f"|{kq}")


def Mval(r: dict[str, Any], m: str) -> float:
    if m == "strict":
        return 1.0 if r["strict"] else 0.0
    return float(r[m])


def Psort(p: str) -> tuple:
    if p == "fixed4":
        return (0, 0.0)
    if p == "all8":
        return (2, 0.0)
    if p.startswith("e"):
        return (1.5, float(p[1:]))
    return (1, float(p[3:]))


def Paired(a: dict[int, float], b: dict[int, float], boot: int, rng) -> dict[str, Any] | None:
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


def Prefix(y: list[int], y8: list[int]) -> int:
    k = 0
    while k < min(len(y), len(y8)) and y[k] == y8[k]:
        k += 1
    return k


def Share(x, f4, f8):
    if x is None or f4 is None or f8 is None or abs(f8 - f4) < 1e-12:
        return None
    return (x - f4) / (f8 - f4)


def Group(rr: list[dict[str, Any]], task: str, boot: int, seed: int, base8: dict[int, dict] | None = None,
          fresh8: dict[int, dict] | None = None) -> dict[str, Any]:
    """base8: all8 records with KV bf16 of the same task|ctx (kvq groups); fresh8: this run's all8 when the group's
    all8 comes from --ref-dir."""
    by: dict[str, dict[int, dict]] = {}
    for r in rr:
        by.setdefault(r["policy"], {})[int(r["item"])] = r
    mets = METRICS.get(task, ["score", "lp_sum"])
    vals = {p: {m: {i: Mval(r, m) for i, r in d.items()} for m in mets} for p, d in by.items()}
    means = {p: {m: float(np.mean(list(v.values()))) for m, v in vm.items()} for p, vm in vals.items()}
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    for p in sorted(by, key=Psort):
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
        tm = sum(r["times"].get("tm_s", 0.0) for r in d)
        c4 = sum(r["times"]["n4"] for r in d)
        c8 = sum(r["times"]["n8"] for r in d)
        csw = sum(r["times"]["nsw"] for r in d)
        cm = sum(r["times"].get("nm", 0) for r in d)
        e: dict[str, Any] = {
            "items": len(d), "decode_tokens": n_dec, "tokens": n_tok, "recomputed": n_rc,
            "p_real": (n_rc / n_dec if n_dec else None) if p.startswith("tau") else (1.0 if p == "all8" else 0.0),
            "p_real_all_tokens": (n_rc / n_tok if n_tok else None) if p.startswith("tau") else None,
            "flips": n_fl, "flip_frac": n_fl / n_rc if n_rc else None,
            "eq_all8_items": float(np.mean([1.0 if r["eq_all8"] else 0.0 for r in d])),
            "token_match": pre / n8 if n8 else None,
            "lp_recomp_frac": (sum(int(r["lp_n_recomp"]) for r in d) / max(1, sum(int(r["lp_n_decode"]) for r in d))
                               if p.startswith("tau") and any(r.get("lp_sum") is not None for r in d) else None),
            "means": means[p],
            "ms_t4": 1e3 * t4 / c4 if c4 else None, "ms_t8": 1e3 * t8 / c8 if c8 else None,
            "ms_sw": 1e3 * tsw / csw if csw else None,
            "ms_per_token": 1e3 * (t4 + t8 + tsw + tm) / n_dec if n_dec else None,
            "ms_parts_per_token": {"t4": 1e3 * t4 / n_dec, "t8": 1e3 * t8 / n_dec, "sw": 1e3 * tsw / n_dec}
            if n_dec else None,
        }
        if cm:
            e["ms_tm"] = 1e3 * tm / cm
            if n_dec:
                e["ms_parts_per_token"]["tm"] = 1e3 * tm / n_dec
        e["devices"] = sorted({str(r.get("device")) for r in d})
        e["source"] = sorted({r.get("_src", "this run") for r in d})
        if base8:
            ks = [i for i in by[p] if i in base8]
            m8 = sum(len(base8[i]["y"]) for i in ks)
            e["vs_all8_kvnone"] = {
                "items": len(ks),
                "eq_items": float(np.mean([1.0 if by[p][i]["y"] == base8[i]["y"] else 0.0 for i in ks])) if ks else None,
                "token_match": sum(Prefix(by[p][i]["y"], base8[i]["y"]) for i in ks) / m8 if m8 else None,
                "metrics": {m: Paired(vals[p][m], {i: Mval(base8[i], m) for i in base8}, boot, rng) for m in mets}}
        for ref in ("all8", "fixed4"):
            if ref in vals and ref != p:
                e[f"vs_{ref}"] = {m: Paired(vals[p][m], vals[ref][m], boot, rng) for m in mets}
        if "all8" in means and "fixed4" in means:
            gp = {}
            for m in mets:
                f8, f4, x = means["all8"][m], means["fixed4"][m], means[p][m]
                den = f8 - f4
                gp[m] = None if abs(den) < 1e-12 else {"remaining": (f8 - x) / den, "closed": (x - f4) / den}
            e["gap"] = gp
        res[p] = e
    if "all8" in res and "fixed4" in res:
        a8, f4 = res["all8"], res["fixed4"]
        for p, e in res.items():
            e["shares"] = {"metrics": {m: (e.get("gap") or {}).get(m) and e["gap"][m]["closed"] for m in mets},
                           "eq_all8_items": Share(e["eq_all8_items"], f4["eq_all8_items"], a8["eq_all8_items"]),
                           "token_match": Share(e["token_match"], f4["token_match"], a8["token_match"]),
                           "time_given_up": Share(e["ms_per_token"], f4["ms_per_token"], a8["ms_per_token"])}
    a8 = list(by.get("all8", {}).values())
    oc = [r["eq_old_fixed8"] for r in a8 if r.get("eq_old_fixed8") is not None]
    ld = [abs(float(r["lp_sum"]) - float(r["lp_sum_old_fixed8"])) for r in a8 if "lp_sum_old_fixed8" in r]
    sh = [r["prompt_sha1_eq_old"] for r in a8 if r.get("prompt_sha1_eq_old") is not None]
    big = {p: e["eq_all8_items"] for p, e in res.items() if p.startswith("tau") and float(p[3:]) >= 1e6}
    chk = {"all8_eq_stored_fixed8": f"{sum(oc)}/{len(oc)}" if oc else "—",
           "all8_lp_sum_vs_stored_maxabs": max(ld) if ld else None, "n_lp_cmp": len(ld),
           "prompt_sha1_eq_stored": f"{sum(sh)}/{len(sh)}" if sh else "—",
           "large_tau_eq_all8_items": big}
    if fresh8:
        ref8 = by.get("all8", {})
        ks = [i for i in fresh8 if i in ref8]
        lpd = [abs(float(fresh8[i]["lp_sum"]) - float(ref8[i]["lp_sum"])) for i in ks
               if fresh8[i].get("lp_sum") is not None and ref8[i].get("lp_sum") is not None]
        nd = sum(int(fresh8[i]["n_decode"]) for i in ks)
        t8 = sum(fresh8[i]["times"]["t8_s"] for i in ks)
        chk["fresh_all8_vs_ref"] = {
            "y_eq": f"{sum(1 for i in ks if fresh8[i]['y'] == ref8[i]['y'])}/{len(ks)}",
            "lp_tok_eq": f"{sum(1 for i in ks if fresh8[i]['lp_tok'] == ref8[i]['lp_tok'])}/{len(ks)}",
            "lp_sum_maxabs": max(lpd) if lpd else None,
            "ms_per_token_fresh": 1e3 * t8 / nd if nd else None,
            "devices_fresh": sorted({str(fresh8[i].get("device")) for i in ks}),
            "devices_ref": sorted({str(ref8[i].get("device")) for i in ks})}
    return {"policies": res, "checks": chk}


def F(x, nd=2, sc=1.0, Sign=False) -> str:
    if x is None:
        return "—"
    return f"{sc * x:+.{nd}f}" if Sign else f"{sc * x:.{nd}f}"


def Ci(d, sc: float, nd: int) -> str:
    if d is None:
        return "—"
    return f"{sc * d['diff']:+.{nd}f} [{sc * d['ci95'][0]:+.{nd}f}, {sc * d['ci95'][1]:+.{nd}f}]"


def Render(metrics: dict[str, Any]) -> str:
    l = [f"# Closed-loop token axis: {Path(metrics['out_dir']).name}", ""]
    l.append(f"Updated {metrics['generated']}. Records {metrics['n_records']}. Bit switch: {metrics['bit_switch']}")
    l.append("")
    l.append("Policies: all8 = every decode token at 8 bit (fixed8 of this run); tau<t> = decode token at 4 bit, "
             "top1 − top2 logit gap < t → discard it (incl. its KV) and recompute at 8 bit; fixed4 = 4-bit prefill + "
             "4-bit decode. Prefill 8 bit except fixed4. p = recomputed / decode tokens (output tokens − 1).")
    l.append("")
    l.append("e<m> = decode token with layers < m at 4 bit and layers ≥ m at 8 bit (no recompute). gov_report_e: score = "
             "ROUGE-L F (LongBench rouge_score, max over answers), 256 output tokens, no lp_sum. Groups task|ctx|kvq: "
             "simulated KV quantization (kv_quant_sim) of the prompt KV only, right after each prefill; the KV of "
             "output tokens stays bf16/fp16.")
    if metrics.get("ref_dir"):
        l.append("")
        l.append(f"Policies {', '.join(metrics['ref_policies'])} of the groups {', '.join(metrics['ref_groups'])} are the stored "
                 f"records of {metrics['ref_dir']} (column source); this run's all8 of those groups is compared with them "
                 "in the checks.")
    l.append("")
    if metrics.get("view_check"):
        l.append("View check (view 4-bit vs real demotion, short prompt): " + "; ".join(
            f"{k}: {json.dumps(v)}" for k, v in metrics["view_check"].items()))
        l.append("")
    l.append("## Checks")
    l.append("")
    l.append("| group | all8 == stored fixed8 output | all8 lp_sum vs stored max abs | prompt sha1 == stored | "
             "large tau (>= 1e6) items == all8 | this run's all8 vs ref all8: y / lp_tok equal, lp_sum max abs, "
             "ms/tok this run (device) vs ref (device) |")
    l.append("|---|---:|---:|---:|---|---|")
    for g, t in metrics["groups"].items():
        c = t["checks"]
        lb = ", ".join(f"{p}: {100 * v:.1f}%" for p, v in c["large_tau_eq_all8_items"].items()) or "—"
        fr = c.get("fresh_all8_vs_ref")
        frs = "—" if not fr else (
            f"{fr['y_eq']} / {fr['lp_tok_eq']}, {F(fr['lp_sum_maxabs'], 4)}, {F(fr['ms_per_token_fresh'], 3)} "
            f"({','.join(fr['devices_fresh'])}) vs {F(t['policies']['all8']['ms_per_token'], 3)} "
            f"({','.join(fr['devices_ref'])})")
        l.append(f"| {g} | {c['all8_eq_stored_fixed8']} | {F(c['all8_lp_sum_vs_stored_maxabs'], 4)} "
                 f"(n={c['n_lp_cmp']}) | {c['prompt_sha1_eq_stored']} | {lb} | {frs} |")
    l.append("")
    l.append("## Table: agreement and p")
    l.append("")
    l.append("| group | policy | items | decode tok | real p % | p % of all tok | == all8 items % | token match % "
             "(prefix) | flips / recomputed | lp pass recomputed % |")
    l.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, t in metrics["groups"].items():
        for p, e in t["policies"].items():
            fl = "—" if e["flip_frac"] is None else f"{e['flips']}/{e['recomputed']} ({100 * e['flip_frac']:.1f}%)"
            l.append(f"| {g} | {p} | {e['items']} | {e['decode_tokens']} | {F(e['p_real'], 2, 100)} | "
                     f"{F(e['p_real_all_tokens'], 2, 100)} | {F(e['eq_all8_items'], 1, 100)} | "
                     f"{F(e['token_match'], 2, 100)} | {fl} | {F(e['lp_recomp_frac'], 2, 100)} |")
    l.append("")
    l.append("## Table: task metrics (means; differences paired bootstrap 95% over items)")
    l.append("")
    l.append("score / strict / F1 in %, lp_sum in nats. remaining gap = (all8 − policy)/(all8 − fixed4); "
             "closed gap = (policy − fixed4)/(all8 − fixed4), from the means.")
    l.append("")
    l.append("| group | policy | metric | mean | − all8 [CI] | − fixed4 [CI] | remaining gap % | closed gap % |")
    l.append("|---|---|---|---:|---:|---:|---:|---:|")
    for g, t in metrics["groups"].items():
        for p, e in t["policies"].items():
            for m, v in e["means"].items():
                sc, nd = (1.0, 3) if m == "lp_sum" else (100.0, 2)
                gp = (e.get("gap") or {}).get(m)
                l.append(f"| {g} | {p} | {MLABEL[m]} | {F(v, nd, sc)} | {Ci(e.get('vs_all8', {}).get(m), sc, nd)} | "
                         f"{Ci(e.get('vs_fixed4', {}).get(m), sc, nd)} | "
                         f"{'—' if gp is None else F(gp['remaining'], 1, 100)} | "
                         f"{'—' if gp is None else F(gp['closed'], 1, 100)} |")
    l.append("")
    l.append("## Table: decode time (same run; torch.cuda.synchronize around each part)")
    l.append("")
    l.append("ms per 4-bit computation, per 8-bit computation (recompute; all8: every token), per switch "
             "(crop + view 4→8→4); per-token parts = part sum / decode tokens; total = sum / decode tokens.")
    l.append("")
    l.append("| group | policy | ms / 4-bit comp | ms / 8-bit comp | ms / switch | 4-bit ms/tok | 8-bit ms/tok | "
             "switch ms/tok | total ms/tok | mixed (e<m>) ms/tok | time gap given up % | device | source |")
    l.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for g, t in metrics["groups"].items():
        for p, e in t["policies"].items():
            pp = e["ms_parts_per_token"] or {}
            tg = (e.get("shares") or {}).get("time_given_up")
            l.append(f"| {g} | {p} | {F(e['ms_t4'], 3)} | {F(e['ms_t8'], 3)} | {F(e['ms_sw'], 3)} | "
                     f"{F(pp.get('t4'), 3)} | {F(pp.get('t8'), 3)} | {F(pp.get('sw'), 3)} | {F(e['ms_per_token'], 3)} | "
                     f"{F(pp.get('tm'), 3)} | {F(tg, 1, 100)} | {','.join(e.get('devices', []))} | "
                     f"{','.join(e.get('source', []))} |")
    l.append("")
    l.append("## Table: share of the fixed4 → all8 gap")
    l.append("")
    l.append("closed % = (policy − fixed4)/(all8 − fixed4) from the means (task metrics, == all8 items, token match); "
             "time given up % = (ms/tok policy − fixed4)/(all8 − fixed4). Time rows mixing devices: see the time table.")
    l.append("")
    l.append("| group | policy | " + " | ".join(f"{MLABEL[m]} closed %" for m in ["score", "strict", "f1", "lp_sum"])
             + " | == all8 items closed % | token match closed % | time given up % |")
    l.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g, t in metrics["groups"].items():
        for p, e in t["policies"].items():
            s = e.get("shares")
            if not s or p in ("all8", "fixed4"):
                continue
            l.append(f"| {g} | {p} | " + " | ".join(F(s["metrics"].get(m), 1, 100) for m in
                                                     ["score", "strict", "f1", "lp_sum"])
                     + f" | {F(s['eq_all8_items'], 1, 100)} | {F(s['token_match'], 1, 100)} | "
                       f"{F(s['time_given_up'], 1, 100)} |")
    l.append("")
    kv = {g: t for g, t in metrics["groups"].items() if len(g.split("|")) > 2}
    if kv:
        l.append("## Table: KV groups vs all8 with KV bf16 (same task|ctx)")
        l.append("")
        l.append("== items and token match (prefix) against the all8 (kvq none) output; metric differences policy − "
                 "all8 (kvq none), paired bootstrap 95%.")
        l.append("")
        l.append("| group | policy | items | == all8 bf16-KV items % | token match % | score − | strict − | F1 − | "
                 "lp_sum − |")
        l.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for g, t in kv.items():
            for p, e in t["policies"].items():
                v = e.get("vs_all8_kvnone")
                if not v:
                    continue
                cells = []
                for m in ["score", "strict", "f1", "lp_sum"]:
                    sc, nd = (1.0, 3) if m == "lp_sum" else (100.0, 2)
                    cells.append(Ci(v["metrics"].get(m), sc, nd))
                l.append(f"| {g} | {p} | {v['items']} | {F(v['eq_items'], 1, 100)} | {F(v['token_match'], 2, 100)} | "
                         + " | ".join(cells) + " |")
        l.append("")
    return "\n".join(l)


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-dir", type=Path, default=None, help="stored closed-loop run whose records stand in")
    ap.add_argument("--ref-policies", default="all8,fixed4,tau0")
    args = ap.parse_args()
    out: Path = args.out_dir
    recs = Load(out)
    if not recs:
        raise SystemExit(f"[error] no closed_lane*.jsonl records in {out}")
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(Gkey(r), []).append(r)
    fresh: dict[str, dict[int, dict]] = {}
    refp = [p for p in args.ref_policies.split(",") if p.strip()]
    ref_groups: list[str] = []
    ref: dict[str, list] = {}
    if args.ref_dir is not None:
        for r in Load(args.ref_dir):
            if r.get("kvq", "none") == "none" and r["policy"] in refp:
                r["_src"] = args.ref_dir.name
                ref.setdefault(Gkey(r), []).append(r)
        for g in list(groups):
            if g not in ref:
                continue
            ref_groups.append(g)
            have = {(r["policy"], int(r["item"])) for r in ref[g]}
            own = [r for r in groups[g] if (r["policy"], int(r["item"])) not in have]
            fresh[g] = {int(r["item"]): r for r in groups[g] if r["policy"] == "all8"}
            # Only items this run covers (pairing with this run's policies) // 이번 실행이 다루는 항목만 선택 (이번 실행의 정책과 쌍 비교)
            items = {int(r["item"]) for r in groups[g]}
            groups[g] = own + [r for r in ref[g] if int(r["item"]) in items]
    gnames = sorted(groups, key=lambda k: (ORDER.get(k.split("|")[0], 9), k.split("|")[0], int(k.split("|")[1]),
                                           k.split("|")[2:]))
    base8 = {g: {int(r["item"]): r for r in groups.get("|".join(g.split("|")[:2])) or ref.get("|".join(g.split("|")[:2]), [])
                 if r["policy"] == "all8"}
             for g in gnames if len(g.split("|")) > 2}
    st = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    vc = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("view_check_lane*.json"))}
    m: dict[str, Any] = {"generated": Now(), "out_dir": str(out), "n_records": len(recs),
                         "bit_switch": st.get("_closed", {}).get("bit_switch", "?"), "view_check": vc,
                         "ref_dir": str(args.ref_dir) if args.ref_dir else None, "ref_policies": refp,
                         "ref_groups": ref_groups,
                         "groups": {g: Group(groups[g], g.split("|")[0], args.boot, args.seed, base8.get(g) or None,
                                             fresh.get(g) or None) for g in gnames}}
    (out / "closed_summary.json").write_text(json.dumps(m, indent=1) + "\n")
    (out / "closed_summary.md").write_text(Render(m) + "\n")
    print(f"[closed-summary] wrote {out / 'closed_summary.md'} records={len(recs)} groups={gnames}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(Main())
