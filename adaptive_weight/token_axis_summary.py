#!/usr/bin/env python3
"""Summary of token_axis_probe.py records (CPU): .autopilot/PROGRESS.md tables 1, 2, 3 -> summary.md, summary.json.

  python token_axis_summary.py --out-dir D [--boot 10000]

Groups: task x ctx (vt 4096/16384/32768; LongBench tasks ctx 0) and "all" (every token of every group pooled).
Mismatch = top1 of the condition != y (y = R's greedy output = A's top1). pos 0 (first output token) is the prefill's
last position: for B, E_m, F it is the 8-bit prefill (identical to A, never a mismatch); C has its own 4-bit prefill.

Table 1: per condition: tokens, mismatch % (all positions / pos >= 1), mean KL(A || cond) over tokens (all positions),
  mean per-item (sum lp_y(cond) - sum lp_y(A)), % items with no mismatched token. B - C: paired bootstrap 95% over items.
Table 2 (base B): a signal s per token; tokens with s below a threshold are computed at 8 bit (taken as equal to A, i.e.
  no mismatch). Threshold = the s value that puts a fraction p of the tokens below it (pooled over the group).
  Remaining mismatch = mismatched tokens not upgraded / all tokens. Signals (low = upgrade):
    cur_gap / cur_pgap: this token's 4-bit final top1 - top2 logit / probability gap; cur_negent: -entropy
    prev_gap / prev_negent: previous position's 4-bit final gap / -entropy (pos 0: none -> never upgraded)
    midL_gap: B's layer-L (0-based) output -> norm -> lm_head top1 - top2 logit gap (pos 0: from the 8-bit prefill)
    random: expected value (1 - p) * mismatch rate; AUROC 0.5
  AUROC: mismatch (positive) predicted by -s (ties averaged). "excl first" = positions >= 1 only; "incl first" = all
  positions (pos 0 counted as a 4-bit-decided token that never mismatches; prev signals there = +inf).
Table 3 (base F, if F records exist): same with F's own signals; (a) upgraded tokens at 8 bit (no mismatch),
  (b) upgraded tokens at 4 bit (take B's outcome at that token: same prefix y, so B's forced value).
Thresholds for the closed-loop step: cur_gap thresholds at p = 0.05, 0.1, 0.2 pooled over all tasks ("all"), excl first
  (primary) and incl first; also per group.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CONDS = ["B", "C", "E18", "E24", "E30", "F"]
PS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
TH_PS = [0.05, 0.1, 0.2]
MID = ("12", "18", "24", "30")
CTX_ORDER = {"vt": 0, "hotpotqa_e": 1, "2wikimqa_e": 2, "gov_report_e": 3}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load(out: Path) -> list[dict[str, Any]]:
    recs: dict[tuple, dict[str, Any]] = {}
    for p in sorted(out.glob("tokens_lane*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[(r["task"], int(r["ctx"]), int(r["item"]))] = r
    return list(recs.values())


def gkey(r) -> str:
    return f"{r['task']}|{r['ctx']}"


def gsort(k: str) -> tuple:
    t, c = k.split("|")
    return (CTX_ORDER.get(t, 9), t, int(c))


# ---------------------------------------------------------------- table 1


def item_stats(r, c: str) -> dict[str, float]:
    d = r[c]
    eq = d["eq_y"]
    return {"n": len(eq), "mis": sum(1 for x in eq if not x), "mis1": sum(1 for x in eq[1:] if not x),
            "kl": float(sum(d["kl"])), "dlp": float(sum(d["lp_y"]) - sum(r["A"]["lp_y"])),
            "zero": 1.0 if all(eq) else 0.0}


def table1(recs: list[dict[str, Any]], boot: int, seed: int) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for c in CONDS:
        rr = [r for r in recs if c in r]
        if not rr:
            continue
        s = [item_stats(r, c) for r in rr]
        n = sum(x["n"] for x in s)
        n1 = sum(x["n"] - 1 for x in s if x["n"])
        res[c] = {"items": len(rr), "tokens": n, "mis_rate": sum(x["mis"] for x in s) / n if n else None,
                  "mis_rate_excl_first": sum(x["mis1"] for x in s) / n1 if n1 else None,
                  "kl_mean": sum(x["kl"] for x in s) / n if n else None,
                  "dlp_sum_mean": float(np.mean([x["dlp"] for x in s])),
                  "zero_mis_items": float(np.mean([x["zero"] for x in s]))}
    rr = [r for r in recs if "B" in r and "C" in r]
    if rr:
        b = [item_stats(r, "B") for r in rr]
        cc = [item_stats(r, "C") for r in rr]
        A = {k: np.array([x[k] for x in b], dtype=float) for k in b[0]}
        C = {k: np.array([x[k] for x in cc], dtype=float) for k in cc[0]}
        n = A["n"]
        n1 = np.maximum(A["n"] - 1, 0)

        def metrics(ix):
            return {"mis_rate": A["mis"][ix].sum() / n[ix].sum() - C["mis"][ix].sum() / n[ix].sum(),
                    "mis_rate_excl_first": (A["mis1"][ix].sum() - C["mis1"][ix].sum()) / max(1.0, n1[ix].sum()),
                    "kl_mean": (A["kl"][ix].sum() - C["kl"][ix].sum()) / n[ix].sum(),
                    "dlp_sum_mean": float(np.mean(A["dlp"][ix] - C["dlp"][ix])),
                    "zero_mis_items": float(np.mean(A["zero"][ix] - C["zero"][ix]))}

        m = len(rr)
        point = metrics(np.arange(m))
        rng = np.random.default_rng(seed)
        draws = {k: [] for k in point}
        for _ in range(boot):
            ix = rng.integers(0, m, m)
            for k, v in metrics(ix).items():
                draws[k].append(v)
        res["B-C"] = {k: {"diff": float(v), "ci95": [float(np.percentile(draws[k], 2.5)),
                                                     float(np.percentile(draws[k], 97.5))]}
                      for k, v in point.items()}
        res["B-C"]["items"] = m
    return res


# ---------------------------------------------------------------- tables 2, 3


def auroc(score_pos: np.ndarray, y: np.ndarray) -> float | None:
    """AUROC of score_pos (high = positive) for binary y, ties averaged."""
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(score_pos, kind="mergesort")
    s = score_pos[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty_like(ranks)
    r[order] = ranks
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def token_arrays(recs, base: str, first: bool) -> dict[str, np.ndarray]:
    """Per-token arrays (concatenated over items) for base condition `base` (B or F)."""
    out: dict[str, list] = {k: [] for k in ("mis", "mis_B", "cur_gap", "cur_pgap", "cur_negent", "prev_gap",
                                            "prev_negent", *(f"mid{L}_gap" for L in MID))}
    for r in recs:
        d = r[base]
        n = len(d["eq_y"])
        j0 = 0 if first else 1
        for j in range(j0, n):
            out["mis"].append(not d["eq_y"][j])
            out["mis_B"].append(not r["B"]["eq_y"][j])
            out["cur_gap"].append(d["gap"][j])
            out["cur_pgap"].append(d["pgap"][j])
            out["cur_negent"].append(-d["ent"][j])
            out["prev_gap"].append(d["gap"][j - 1] if j > 0 else math.inf)
            out["prev_negent"].append(-d["ent"][j - 1] if j > 0 else math.inf)
            for L in MID:
                v = r["B_mid"][L]["gap"][j] if base == "B" and "B_mid" in r else math.nan
                out[f"mid{L}_gap"].append(v)
    a = {k: np.array(v, dtype=bool if k.startswith("mis") else float) for k, v in out.items()}
    if base != "B":
        for L in MID:
            a.pop(f"mid{L}_gap")
    return a


SIGNALS_B = ["cur_gap", "cur_pgap", "cur_negent", "prev_gap", "prev_negent", *(f"mid{L}_gap" for L in MID)]
SIGNALS_F = ["cur_gap", "cur_pgap", "cur_negent", "prev_gap", "prev_negent"]


def curve(a: dict[str, np.ndarray], sig: str, up_mis: np.ndarray | None, seed: int) -> dict[str, Any]:
    """Upgrade the k = round(p N) lowest-signal tokens (random tie-break). Remaining = (mis of not upgraded
    + up_mis of upgraded) / N (up_mis None = upgraded tokens never mismatch)."""
    s = a[sig]
    mis = a["mis"]
    N = len(s)
    rng = np.random.default_rng(seed)
    tie = rng.random(N)
    order = np.lexsort((tie, s))  # ascending s
    res: dict[str, Any] = {"remaining": {}, "threshold": {}}
    for p in PS:
        k = int(round(p * N))
        up = np.zeros(N, dtype=bool)
        up[order[:k]] = True
        rem = mis[~up].sum() + (0 if up_mis is None else up_mis[up].sum())
        res["remaining"][str(p)] = float(rem / N) if N else None
        res["threshold"][str(p)] = float(s[order[k - 1]]) if k > 0 else None
    fin = np.isfinite(s)
    res["auroc"] = auroc(-np.where(fin, s, np.nanmax(np.where(fin, s, -np.inf)) + 1.0), mis) if N else None
    return res


def curves(recs, base: str, first: bool, up_with_B: bool, seed: int) -> dict[str, Any]:
    rr = [r for r in recs if base in r and "B" in r]
    if not rr:
        return {}
    a = token_arrays(rr, base, first)
    N = len(a["mis"])
    m = float(a["mis"].mean()) if N else None
    sigs = SIGNALS_B if base == "B" else SIGNALS_F
    res: dict[str, Any] = {"tokens": N, "mis_rate": m, "signals": {}}
    up_mis = a["mis_B"] if up_with_B else None
    for sg in sigs:
        if np.isnan(a[sg]).any():
            continue
        res["signals"][sg] = curve(a, sg, up_mis, seed)
    rnd = {}
    for p in PS:
        rnd[str(p)] = (1 - p) * m + (p * float(a["mis_B"].mean()) if up_with_B else 0.0) if N else None
    res["signals"]["random"] = {"remaining": rnd, "threshold": {}, "auroc": 0.5}
    return res


# ---------------------------------------------------------------- render


def pct(x, nd=2) -> str:
    return "—" if x is None else f"{100 * x:.{nd}f}"


def render(M: dict[str, Any]) -> str:
    L = [f"# Token-axis probe: {Path(M['out_dir']).name}", ""]
    L.append(f"Updated {M['generated']}. Records {M['n_records']}. Conditions (settings.json `_conditions`): A prefill 8 / "
             "decode 8 (reference); B prefill 8 / decode 4; C prefill 4 / decode 4 (fixed4); E_m prefill 8 / decode "
             "layers >= m at 8, < m at 4; F prefill 8 / decode 3. All forced on y = R's greedy fixed8 output; KV fp16.")
    L.append("")
    L.append(f"Long-output task: {M['long_task']}")
    L.append("")
    L.append("## Checks")
    L.append("")
    L.append("| group | items | tokens | A top1==y % | A vs generate logits max abs diff | R == stored fixed8 output | "
             "prompt sha1 == stored | items ending in EOS % | mean y tokens |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, c in M["checks"].items():
        L.append(f"| {g} | {c['items']} | {c['tokens']} | {pct(c['A_top1_eq_y'], 3)} | {c['A_vs_R_maxdiff']:.3g} | "
                 f"{c['R_eq_fixed8']} | {c['sha_eq']} | {pct(c['eos_end'], 1)} | {c['mean_tok']:.1f} |")
    L.append("")
    L.append("## Table 1: per condition (vs A)")
    L.append("")
    L.append("mis % = top1 != y over all positions (pos >= 1 in brackets); KL = mean KL(A || cond) per token (nats); "
             "Δlp = mean per item of Σ log p(y) cond − A (nats); zero-mis = % items with no mismatched token. "
             "B − C: paired bootstrap 95% over items.")
    L.append("")
    L.append("| group | cond | items | tokens | mis % [pos>=1] | KL | Δlp_sum | zero-mis % |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for g, t in M["table1"].items():
        for c in CONDS:
            if c not in t:
                continue
            e = t[c]
            L.append(f"| {g} | {c} | {e['items']} | {e['tokens']} | {pct(e['mis_rate'])} [{pct(e['mis_rate_excl_first'])}] "
                     f"| {e['kl_mean']:.4f} | {e['dlp_sum_mean']:+.3f} | {pct(e['zero_mis_items'], 1)} |")
        if "B-C" in t:
            d = t["B-C"]

            def f(k, sc, nd):
                return (f"{sc * d[k]['diff']:+.{nd}f} [{sc * d[k]['ci95'][0]:+.{nd}f}, "
                        f"{sc * d[k]['ci95'][1]:+.{nd}f}]")
            L.append(f"| {g} | **B−C** | {d['items']} | | {f('mis_rate', 100, 2)}; pos>=1: {f('mis_rate_excl_first', 100, 2)} "
                     f"| {f('kl_mean', 1, 4)} | {f('dlp_sum_mean', 1, 3)} | {f('zero_mis_items', 100, 1)} |")
    L.append("")

    def ctable(title: str, key: str) -> None:
        L.append(title)
        L.append("")
        for first in ("excl_first", "incl_first"):
            L.append(f"### {first.replace('_', ' ')}")
            L.append("")
            L.append("Remaining mismatch % of all tokens at upgraded fraction p; AUROC of the signal for mismatch.")
            L.append("")
            L.append("| group | tokens | base mis % | signal | " + " | ".join(f"p={p}" for p in PS) + " | AUROC |")
            L.append("|---|---:|---:|---|" + "---:|" * (len(PS) + 1))
            for g, t in M[key].items():
                cu = t.get(first, {})
                if not cu:
                    continue
                for sg, e in cu["signals"].items():
                    au = "—" if e["auroc"] is None else f"{e['auroc']:.3f}"
                    L.append(f"| {g} | {cu['tokens']} | {pct(cu['mis_rate'])} | {sg} | "
                             + " | ".join(pct(e["remaining"][str(p)]) for p in PS) + f" | {au} |")
            L.append("")

    ctable("## Table 2: token-axis curve, base B (upgraded tokens = A)", "table2")
    if any(M["table3a"].values()):
        ctable("## Table 3a: base F (3 bit), upgraded tokens at 8 bit (= A)", "table3a")
        ctable("## Table 3b: base F (3 bit), upgraded tokens at 4 bit (= B's forced value)", "table3b")
    L.append("## Mid-layer signal in B (top1 of layer L -> norm -> lm_head)")
    L.append("")
    L.append("| group | layer | == B final top1 % | == y % | mean gap |")
    L.append("|---|---:|---:|---:|---:|")
    for g, t in M["mid"].items():
        for Lr, e in t.items():
            L.append(f"| {g} | {Lr} | {pct(e['eq_final'], 1)} | {pct(e['eq_y'], 1)} | {e['gap']:.3f} |")
    L.append("")
    L.append("## Thresholds (cur_gap, base B, pooled over all tasks)")
    L.append("")
    th = M["thresholds"]
    for first in ("excl_first", "incl_first"):
        L.append(f"- {first}: " + ", ".join(f"p={p}: {th['all'][first].get(str(p))}" for p in TH_PS))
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
        raise SystemExit(f"[error] no tokens_lane*.jsonl records in {out}")
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(gkey(r), []).append(r)
    gnames = sorted(groups, key=gsort)
    allg = {**{g: groups[g] for g in gnames}, "all": recs}
    st = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    long_task = next((v["source"] for k, v in st.items() if k.startswith("gov_report_e")), "not run")
    M: dict[str, Any] = {"generated": now(), "out_dir": str(out), "n_records": len(recs), "long_task": long_task,
                         "groups": gnames, "checks": {}, "table1": {}, "table2": {}, "table3a": {}, "table3b": {},
                         "mid": {}, "thresholds": {}}
    for g, rr in allg.items():
        ntok = sum(r["n_tok"] for r in rr)
        a_ok = sum(sum(1 for x in r["A"]["eq_y"] if x) for r in rr)
        rc = [r["R_eq_fixed8"] for r in rr if r.get("R_eq_fixed8") is not None]
        sh = [r["prompt_sha1_eq_old"] for r in rr if r.get("prompt_sha1_eq_old") is not None]
        M["checks"][g] = {"items": len(rr), "tokens": ntok, "A_top1_eq_y": a_ok / ntok if ntok else None,
                          "A_vs_R_maxdiff": max(float(r["A_vs_R_logit_maxdiff"]) for r in rr),
                          "R_eq_fixed8": f"{sum(rc)}/{len(rc)}" if rc else "—",
                          "sha_eq": f"{sum(sh)}/{len(sh)}" if sh else "—",
                          "eos_end": sum(1 for r in rr if r["eos_end"]) / len(rr),
                          "mean_tok": ntok / len(rr)}
        M["table1"][g] = table1(rr, args.boot, args.seed)
        M["table2"][g] = {"excl_first": curves(rr, "B", False, False, args.seed),
                          "incl_first": curves(rr, "B", True, False, args.seed)}
        M["table3a"][g] = {"excl_first": curves(rr, "F", False, False, args.seed),
                           "incl_first": curves(rr, "F", True, False, args.seed)}
        M["table3b"][g] = {"excl_first": curves(rr, "F", False, True, args.seed),
                           "incl_first": curves(rr, "F", True, True, args.seed)}
        if not any(M["table3a"][g].values()):
            M["table3a"][g] = {}
            M["table3b"][g] = {}
        md = {}
        rb = [r for r in rr if "B_mid" in r]
        for Lr in MID:
            eqf = [x for r in rb for x in r["B_mid"][Lr]["eq_final"][1:]]
            eqy = [x for r in rb for x in r["B_mid"][Lr]["eq_y"][1:]]
            gp = [x for r in rb for x in r["B_mid"][Lr]["gap"][1:]]
            if eqf:
                md[Lr] = {"eq_final": sum(eqf) / len(eqf), "eq_y": sum(eqy) / len(eqy), "gap": sum(gp) / len(gp)}
        M["mid"][g] = md
        th = {}
        for first in ("excl_first", "incl_first"):
            cu = M["table2"][g][first]
            th[first] = {str(p): cu["signals"]["cur_gap"]["threshold"][str(p)] for p in TH_PS} if cu else {}
        M["thresholds"][g] = th
    M["thresholds_note"] = ("cur_gap = top1 - top2 logit gap of the token's 4-bit (B) final logits; upgrade a token when "
                            "gap <= threshold (threshold = largest upgraded value at p). Primary: thresholds['all']"
                            "['excl_first'] (all tasks pooled, positions >= 1).")
    (out / "summary.json").write_text(json.dumps(M, indent=1) + "\n")
    (out / "summary.md").write_text(render(M) + "\n")
    print(f"[summary] wrote {out / 'summary.md'} {out / 'summary.json'} records={len(recs)} groups={gnames}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
