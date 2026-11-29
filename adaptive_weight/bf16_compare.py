#!/usr/bin/env python3
"""BF16 vs fixed8 (or any two configs) on the niah_mk / vt records of several result directories (CPU).

Why: ceiling_eval.py summarize reads records_lane*.jsonl of ONE out-dir. BF16 items 50..99 at
4096 / 16384 / 32768 go to a new out-dir, while fixed8 items 0..99 and BF16 items 0..49 sit in
results/20261123T041024Z_longctx_acc (records_lane*.jsonl, records_bf16_lane*.jsonl).

Records are matched on (task, ctx, item) per group, group = (tag, cfg) with kvq "none" only:
  bf16   = tag "bf16", cfg "bf16"   (old: nested_longctx_eval bf16; new: ceiling_eval --configs bf16)
  fixed8 = tag "843",  cfg "8"*36   (fixed4 / fixed3 likewise; or "tag:cfg")
Field differences handled: old records (nested_longctx_eval.make_record) have no kvq / cfg_name /
lp_* fields (kvq read as "none"); new ceiling_eval records add kvq, cfg_name, lp_*, gold_text.
Only task, ctx, tag, cfg, item, prompt_sha1, output, score, strict are used.
Duplicates of one key across dirs: the first read wins (--old dirs in order, then --new); output
equality is reported. prompt_sha1 must agree between the two groups for every paired item.

  python bf16_compare.py --old results/20261123T041024Z_longctx_acc --new results/<bf16 50-100 dir> \
      --out-dir results/<bf16 50-100 dir> [--ctxs 4096 16384 32768] [--other bf16 --base fixed8]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ceiling_eval import mcnemar_p  # noqa: E402
from nested_longctx_eval import TASKS, boot_ci, wilson  # noqa: E402

NAMED = {"bf16": ("bf16", "bf16"), "fixed8": ("843", "8" * 36), "fixed4": ("843", "4" * 36),
         "fixed3": ("843", "3" * 36)}


def group(spec: str) -> tuple[str, str]:
    if spec in NAMED:
        return NAMED[spec]
    if ":" in spec:
        t, c = spec.split(":", 1)
        return (t, c)
    raise SystemExit(f"[error] group {spec!r}: one of {sorted(NAMED)} or tag:cfg")


def ranges(ii: list[int]) -> str:
    if not ii:
        return "—"
    ii = sorted(ii)
    out, a, b = [], ii[0], ii[0]
    for x in ii[1:]:
        if x == b + 1:
            b = x
            continue
        out.append(f"{a}-{b}" if a != b else f"{a}")
        a = b = x
    out.append(f"{a}-{b}" if a != b else f"{a}")
    return ",".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, nargs="+", required=True)
    ap.add_argument("--new", type=Path, nargs="+", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--other", default="bf16")
    ap.add_argument("--base", default="fixed8")
    ap.add_argument("--ctxs", type=int, nargs="+", default=None, help="default: all ctxs where both groups have items")
    args = ap.parse_args()
    gO, gB = group(args.other), group(args.base)

    recs: dict[tuple, dict[str, Any]] = {}
    src_of: dict[tuple, str] = {}
    dup = {"n": 0, "same_output": 0, "sha_mismatch": 0}
    per_src: dict[str, dict[str, int]] = {}
    for d in list(args.old) + list(args.new):
        files = sorted(d.glob("records*.jsonl"))
        if not files:
            print(f"[warn] no records*.jsonl in {d}", flush=True)
        for p in files:
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("kvq", "none") != "none":
                    continue
                g = (r["tag"], r["cfg"])
                if g not in (gO, gB):
                    continue
                k = (g, r["task"], int(r["ctx"]), int(r["item"]))
                lab = args.other if g == gO else args.base
                if k in recs:
                    dup["n"] += 1
                    dup["same_output"] += int(recs[k]["output"] == r["output"])
                    dup["sha_mismatch"] += int(recs[k]["prompt_sha1"] != r["prompt_sha1"])
                    continue
                recs[k] = r
                src_of[k] = str(p)
                per_src.setdefault(f"{p} [{lab}]", {})
                per_src[f"{p} [{lab}]"][str(r["ctx"])] = per_src[f"{p} [{lab}]"].get(str(r["ctx"]), 0) + 1

    ctxs = args.ctxs or sorted({k[2] for k in recs if k[0] == gO} & {k[2] for k in recs if k[0] == gB})
    tasks = [t for t in TASKS if any(k[1] == t for k in recs)]
    M: dict[str, Any] = {"generated": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                         "old": [str(x) for x in args.old], "new": [str(x) for x in args.new],
                         "other": {"name": args.other, "tag": gO[0], "cfg": gO[1]},
                         "base": {"name": args.base, "tag": gB[0], "cfg": gB[1]},
                         "duplicates": dup, "sources": per_src, "cells": {}}
    sha_bad_total = 0
    L = [f"# {args.other} vs {args.base} (niah_mk / vt, merged records)", ""]
    L.append(f"Generated {M['generated']}. Sources (first read wins on duplicate keys): old {M['old']}, new {M['new']}. "
             f"Duplicates {dup['n']} (identical output {dup['same_output']}, prompt_sha1 mismatches {dup['sha_mismatch']}).")
    L.append("")
    L.append("Per (ctx, task): means over the items both groups have (paired); n other / base = items each group has. "
             "niah score and strict rates: Wilson 95%; vt score (fraction of names): bootstrap 95% (10k). "
             "diff = other − base per item, paired bootstrap 95% (10k); binary metrics also discordant pairs "
             "(base✓ other✗ / base✗ other✓) and exact McNemar p.")
    L.append("")
    L.append("| ctx | task | metric | n other | n base | n paired | paired items | other % [CI] | base % [CI] | "
             "diff pp [95% CI] | base✓ other✗ | base✗ other✓ | McNemar p |")
    L.append("|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for ctx in ctxs:
        for task in tasks:
            o = {k[3]: r for k, r in recs.items() if k[0] == gO and k[1] == task and k[2] == ctx}
            b = {k[3]: r for k, r in recs.items() if k[0] == gB and k[1] == task and k[2] == ctx}
            ii = sorted(set(o) & set(b))
            sha_bad = [i for i in ii if o[i]["prompt_sha1"] != b[i]["prompt_sha1"]]
            sha_bad_total += len(sha_bad)
            metrics = [("score", True)] if task == "niah_mk" else [("score", False), ("strict", True)]
            for metric, binary in metrics:
                def val(r):
                    return (1.0 if r["strict"] else 0.0) if metric == "strict" else float(r["score"])

                xo = [val(o[i]) for i in ii]
                xb = [val(b[i]) for i in ii]
                d = [p - q for p, q in zip(xo, xb)]
                e: dict[str, Any] = {"n_other": len(o), "n_base": len(b), "n_paired": len(ii),
                                     "paired_items": ranges(ii), "prompt_sha1_mismatch": len(sha_bad)}
                if ii:
                    ci = (lambda x: list(wilson(sum(x), len(x)))) if binary else (lambda x: list(boot_ci(x)))
                    e.update({"other": sum(xo) / len(ii), "other_ci95": ci(xo), "base": sum(xb) / len(ii),
                              "base_ci95": ci(xb), "diff": sum(d) / len(d), "diff_ci95": list(boot_ci(d, seed=ctx))})
                    if binary:
                        bw = sum(1 for p, q in zip(xo, xb) if q == 1.0 and p == 0.0)
                        wb = sum(1 for p, q in zip(xo, xb) if q == 0.0 and p == 1.0)
                        e.update({"base_right_other_wrong": bw, "base_wrong_other_right": wb,
                                  "mcnemar_p": mcnemar_p(bw, wb)})
                M["cells"].setdefault(str(ctx), {}).setdefault(task, {})[metric] = e
                if not ii:
                    L.append(f"| {ctx} | {task} | {metric} | {len(o)} | {len(b)} | 0 | — | — | — | — | | | |")
                    continue
                pc = lambda x, c: f"{100 * x:.1f} [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"  # noqa: E731
                lo, hi = e["diff_ci95"]
                L.append(f"| {ctx} | {task} | {metric} | {len(o)} | {len(b)} | {len(ii)} | {e['paired_items']} | "
                         f"{pc(e['other'], e['other_ci95'])} | {pc(e['base'], e['base_ci95'])} | "
                         f"{100 * e['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                         f"{e.get('base_right_other_wrong', '')} | {e.get('base_wrong_other_right', '')} | "
                         f"{format(e['mcnemar_p'], '.3g') if 'mcnemar_p' in e else ''} |")
    L.append("")
    L.append("## Records per source file and ctx")
    L.append("")
    for s, c in sorted(per_src.items()):
        L.append(f"- {s}: " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: int(kv[0]))))
    if sha_bad_total:
        L += ["", f"**ERROR: {sha_bad_total} paired items with different prompt_sha1** (prompts not identical)."]
    M["prompt_sha1_mismatch_total"] = sha_bad_total
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.other}_vs_{args.base}".replace(":", "_")
    (args.out_dir / f"{stem}.md").write_text("\n".join(L) + "\n")
    (args.out_dir / f"{stem}.json").write_text(json.dumps(M, indent=2) + "\n")
    print(f"[compare] wrote {args.out_dir / (stem + '.md')} records={len(recs)} ctxs={ctxs} "
          f"sha_mismatch={sha_bad_total}", flush=True)
    return 1 if sha_bad_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
