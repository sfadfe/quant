#!/usr/bin/env python3
"""Paired comparisons and K-trends between configs of one ceiling_eval.py out-dir (CPU).

Why: ceiling_eval.py summarize pairs every config only against one base without KV quantization
(--base fixed8, kvq none), so e.g. fixed4+nuq4-o1 - fixed4 and trends over order:K are missing.

Labels: <cfg>[+<kvq>]; cfg = fixed8 | fixed4 | fixed3 | order:K | bits:<36 digits> | bf16
(order:K resolved with --rank-json demote_order, so order:0 == fixed8 and order:36 == fixed4 by bits).
kvq = kv_quant_sim spec (e.g. nuq4-o1); none if omitted.

  --pair A B   (repeatable) per (task, ctx), items present in both: mean of A, mean of B, mean A - B,
               paired bootstrap 95% CI of the difference (10k), n; binary metrics (niah score/strict,
               vt strict) also discordant counts and exact two-sided McNemar p.
  --trend L1 L2 ...  K per label: order:K -> K, fixed8 -> 0, fixed4 -> n_layers (same kvq suffix
               allowed). Per (task, ctx) on items present in ALL labels: mean per K (bootstrap CI),
               OLS slope of the mean over K reported per 6 layers with a paired bootstrap 95% CI
               (items resampled jointly across K), and whether the means are monotone in K.
Metrics: niah_mk score, strict, lp_sum, lp_first; vt score, strict, precision, f1, lp_sum, lp_first
(definitions as ceiling_eval.py: precision = n_found / (n_found + distractor names), F1 with recall = score).
Records: records_lane*.jsonl of --out-dir; a torn last line of a lane still being written is skipped.

  python ceiling_pairs.py --out-dir D --name pairs_main --pair fixed4 fixed8 --pair fixed8+nuq4-o1 fixed8 \
      [--trend fixed8 order:6 order:12 order:18 order:24 order:30 fixed4] [--ctxs 8192 24576]
Writes D/<name>.md and D/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from ceiling_eval import McnemarP, Mval, NumLayers, ReadRecords  # noqa: E402
from nested_longctx_eval import TASKS, BootCi  # noqa: E402

DEFAULT_RANK = REPO / "results" / "20261123T120441Z_layer_rank128" / "summary.json"
METRICS = {"niah_mk": ["score", "strict", "lp_sum", "lp_first"],
           "vt": ["score", "strict", "precision", "f1", "lp_sum", "lp_first"]}
BINARY = {("niah_mk", "score"), ("niah_mk", "strict"), ("vt", "strict")}
LP = ("lp_sum", "lp_first")


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ParseLabel(label: str, tag: str, n_layers: int, rank_json: Path) -> dict[str, Any]:
    cfg, kvq = (label.rsplit("+", 1) + ["none"])[:2] if "+" in label else (label, "none")
    cfg = cfg.strip()
    if cfg == "bf16":
        return {"label": label, "cfg_name": cfg, "tag": "bf16", "cfg": "bf16", "kvq": kvq, "K": None}
    k = None
    if cfg.startswith("fixed") and cfg[5:].isdigit():
        bits = [int(cfg[5:])] * n_layers
        k = {8: 0, 4: n_layers}.get(int(cfg[5:]))
    elif cfg.startswith("order:"):
        k = int(cfg[6:])
        order = [int(x) for x in json.loads(Path(rank_json).read_text())["demote_order"]]
        if sorted(order) != list(range(n_layers)) or not 0 <= k <= n_layers:
            raise SystemExit(f"[error] {label}: bad K or demote_order in {rank_json}")
        bits = [8] * n_layers
        for l in order[:k]:
            bits[l] = 4
    elif cfg.startswith("bits:") and len(cfg) == 5 + n_layers and cfg[5:].isdigit():
        bits = [int(c) for c in cfg[5:]]
    else:
        raise SystemExit(f"[error] bad label {label!r}: <fixedN|order:K|bits:<{n_layers} digits>|bf16>[+<kvq>]")
    return {"label": label, "cfg_name": cfg, "tag": tag, "cfg": "".join(map(str, bits)), "kvq": kvq, "K": k}


def Has(r: dict[str, Any], metric: str) -> bool:
    return metric not in LP or r.get(metric) is not None


def BootSlope(v, xs, b: int, seed: int):
    """V: n_items x n_K values; OLS slope of the item-mean over xs, point + bootstrap 95% (items resampled)."""
    import numpy as np

    x = np.asarray(xs, dtype=float)
    xc = x - x.mean()
    den = float((xc ** 2).sum())
    m = v.mean(axis=0)
    point = float(((m - m.mean()) * xc).sum() / den)
    rng = np.random.default_rng(seed)
    n = v.shape[0]
    sl = []
    for b0 in range(0, b, 1000):
        idx = rng.integers(0, n, size=(min(1000, b - b0), n))
        mat = v[idx].mean(axis=1)  # b x nK // b x nK 행렬
        sl.append(((mat - mat.mean(axis=1, keepdims=True)) * xc).sum(axis=1) / den)
    s = np.concatenate(sl)
    return point, (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def Monotone(m: list[float]) -> str:
    d = [b - a for a, b in zip(m, m[1:])]
    if all(x == 0 for x in d):
        return "constant"
    if all(x <= 0 for x in d):
        return "non-increasing"
    if all(x >= 0 for x in d):
        return "non-decreasing"
    return f"no ({sum(1 for x in d if x > 0)} up, {sum(1 for x in d if x < 0)} down)"


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", required=True, help="output basename: <out-dir>/<name>.md / .json")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="A - B")
    ap.add_argument("--trend", nargs="+", default=None)
    ap.add_argument("--ctxs", type=int, nargs="+", default=None, help="default: all ctxs in the records")
    ap.add_argument("--tag", default="843")
    ap.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    if not args.pair and not args.trend:
        raise SystemExit("[error] give --pair and/or --trend")
    import numpy as np

    out: Path = args.out_dir
    recs = ReadRecords(sorted(out.glob("records_lane*.jsonl")))
    if not recs:
        raise SystemExit(f"[error] no records in {out}")
    n_layers = NumLayers()
    labels = {lab for p in args.pair for lab in p} | set(args.trend or [])
    groups = {lab: ParseLabel(lab, args.tag, n_layers, args.rank_json) for lab in labels}
    # cells[(label, task, ctx)] = {item: record} // cells[(레이블, 태스크, ctx)] = {항목: 레코드}
    cells: dict[tuple, dict[int, dict[str, Any]]] = {}
    by_key: dict[tuple, list[str]] = {}
    for lab, g in groups.items():
        by_key.setdefault((g["tag"], g["cfg"], g["kvq"]), []).append(lab)
    for k, r in recs.items():
        task, ctx, tag, cfg, kvq, item = k
        for lab in by_key.get((tag, cfg, kvq), []):
            cells.setdefault((lab, task, ctx), {})[item] = r
    ctxs = args.ctxs or sorted({k[1] for k in recs})
    tasks = [t for t in TASKS if any(k[0] == t for k in recs)]
    metrics: dict[str, Any] = {"generated": Now(), "out_dir": str(out), "records": len(recs), "ctxs": ctxs, "tasks": tasks,
                         "labels": {lab: {k: v for k, v in g.items() if k != "label"} for lab, g in groups.items()},
                         "n_records": {f"{lab}|{t}|{c}": len(cells.get((lab, t, c), {})) for lab in sorted(labels)
                                       for t in tasks for c in ctxs},
                         "pairs": [], "trend": None}
    l = [f"# Paired comparisons: {out.name} ({args.name})", ""]
    l.append(f"Updated {metrics['generated']}; {len(recs)} records. Per (task, ctx), items present in both configs. "
             "diff = A − B, mean over items; 95% CI paired bootstrap over items (10k); rates in pp, lp in nats. "
             "Binary metrics: discordant counts (A✓B✗ / A✗B✓) and exact two-sided McNemar p.")
    l.append("")
    for a, b in args.pair:
        l.append(f"## {a} − {b}")
        l.append("")
        l.append("| ctx | task | metric | n | mean A | mean B | diff [95% CI] | A✓B✗ | A✗B✓ | McNemar p |")
        l.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        pairs: dict[str, Any] = {"a": a, "b": b, "cells": {}}
        for ctx in ctxs:
            for task in tasks:
                a_vals, b_c = cells.get((a, task, ctx), {}), cells.get((b, task, ctx), {})
                ii = sorted(set(a_vals) & set(b_c))
                if not ii:
                    continue
                d: dict[str, Any] = {}
                for metric in METRICS[task]:
                    jj = [i for i in ii if Has(a_vals[i], metric) and Has(b_c[i], metric)]
                    if not jj:
                        continue
                    va = [Mval(a_vals[i], metric) for i in jj]
                    vb = [Mval(b_c[i], metric) for i in jj]
                    diffs = [x - y for x, y in zip(va, vb)]
                    lo, hi = BootCi(diffs, b=args.boot, seed=ctx)
                    e: dict[str, Any] = {"n": len(jj), "mean_a": sum(va) / len(va), "mean_b": sum(vb) / len(vb),
                                         "diff": sum(diffs) / len(diffs), "ci95": [lo, hi]}
                    if (task, metric) in BINARY:
                        ab = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                        ba = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                        e.update({"a_right_b_wrong": ab, "a_wrong_b_right": ba, "mcnemar_p": McnemarP(ab, ba)})
                    d[metric] = e
                    sc, nd = (1, 3) if metric in LP else (100, 1)
                    l.append(f"| {ctx} | {task} | {metric} | {e['n']} | {sc * e['mean_a']:.{nd}f} | "
                             f"{sc * e['mean_b']:.{nd}f} | {sc * e['diff']:+.{nd}f} [{sc * lo:+.{nd}f}, {sc * hi:+.{nd}f}] | "
                             f"{e.get('a_right_b_wrong', '')} | {e.get('a_wrong_b_right', '')} | "
                             f"{format(e['mcnemar_p'], '.3g') if 'mcnemar_p' in e else ''} |")
                pairs["cells"][f"{task}|{ctx}"] = d
        if not pairs["cells"]:
            l.append("| — | — | — | 0 | | | no common items | | | |")
        metrics["pairs"].append(pairs)
        l.append("")
    if args.trend:
        pts = [(groups[lab]["K"], lab) for lab in args.trend]
        bad = [lab for k, lab in pts if k is None]
        if bad:
            raise SystemExit(f"[error] --trend labels without K: {bad} (use order:K, fixed8, fixed4)")
        pts.sort()
        xs = [k for k, _ in pts]
        tasks_map: dict[str, Any] = {"labels": [lab for _, lab in pts], "K": xs, "cells": {}}
        l.append("## Trend over K (K = layers at 4 bit in demote order; slope per 6 layers)")
        l.append("")
        l.append("Items present in all of: " + ", ".join(f"K={k} `{lab}`" for k, lab in pts) + ". Labels with no "
                 "records for a (task, ctx) are dropped from that cell (listed). Slope = OLS of the item-mean on K "
                 "× 6; CI: items resampled jointly across K (10k).")
        l.append("")
        l.append("| ctx | task | metric | n | K used | means by K | slope / 6 layers [95% CI] | monotone |")
        l.append("|---:|---|---|---:|---|---|---:|---|")
        for ctx in ctxs:
            for task in tasks:
                use = [(k, lab) for k, lab in pts if cells.get((lab, task, ctx))]
                if len(use) < 2:
                    continue
                ii = sorted(set.intersection(*[set(cells[(lab, task, ctx)]) for _, lab in use]))
                if not ii:
                    continue
                d = {}
                for metric in METRICS[task]:
                    jj = [i for i in ii if all(Has(cells[(lab, task, ctx)][i], metric) for _, lab in use)]
                    if len(jj) < 2:
                        continue
                    vals_map = np.array([[Mval(cells[(lab, task, ctx)][i], metric) for _, lab in use] for i in jj], dtype=float)
                    ks = [k for k, _ in use]
                    sl, (lo, hi) = BootSlope(vals_map, ks, args.boot, seed=ctx)
                    means = [float(x) for x in vals_map.mean(axis=0)]
                    cis = [list(BootCi(list(vals_map[:, j]), b=args.boot, seed=ctx)) for j in range(vals_map.shape[1])]
                    e = {"n": len(jj), "K": ks, "labels": [lab for _, lab in use], "means": means, "means_ci95": cis,
                         "slope_per_6": 6 * sl, "slope_per_6_ci95": [6 * lo, 6 * hi], "monotone": Monotone(means),
                         "dropped": [lab for k, lab in pts if (k, lab) not in use]}
                    d[metric] = e
                    sc, nd = (1, 3) if metric in LP else (100, 1)
                    l.append(f"| {ctx} | {task} | {metric} | {len(jj)} | {','.join(map(str, ks))} | "
                             + " ".join(f"{sc * m:.{nd}f}" for m in means)
                             + f" | {6 * sc * sl:+.{nd + 1}f} [{6 * sc * lo:+.{nd + 1}f}, {6 * sc * hi:+.{nd + 1}f}] | "
                             f"{e['monotone']} |")
                tasks_map["cells"][f"{task}|{ctx}"] = d
        metrics["trend"] = tasks_map
        l.append("")
    l.append("## Records per label (task, ctx)")
    l.append("")
    l.append("| label | tag | kvq | " + " | ".join(f"{t} {c}" for c in ctxs for t in tasks) + " |")
    l.append("|---|---|---|" + "---:|" * (len(ctxs) * len(tasks)))
    for lab in sorted(labels):
        g = groups[lab]
        l.append(f"| {lab} | {g['tag']} | {g['kvq']} | "
                 + " | ".join(str(len(cells.get((lab, t, c), {}))) for c in ctxs for t in tasks) + " |")
    (out / f"{args.name}.md").write_text("\n".join(l) + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[pairs] wrote {out / (args.name + '.md')} {out / (args.name + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
