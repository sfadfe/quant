"""LongBench per-request vs fixed config, measured, paired by item (CPU only).

  python longbench_mix.py --out-dir D --name NAME --fixed CFG \
      --case 4096 CFG4 --case 8192 CFG8 --case 16384 CFG16 --case 24576 CFG24 \
      [--pair A B ...] [--seed 0] [--boot 10000] [--metric score] [--records 'records_lane*.jsonl'] \
      [--tasks T ...] [--exclude TASK:IDX ...] [--min-prompt-tokens N] [--max-prompt-tokens N]

Records: <out-dir>/records_lane*.jsonl (longbench_eval.py run). Item = (task, idx). CFG = cfg_name, exact.
Per-request: each item takes the config of the smallest --case threshold >= its prompt_tokens; its score is
that config's score for the item. Items above the largest threshold: error. Only items present in every
needed config are used. diff = A - B, scores x100 (points); 95% CI bootstrap over items (--boot resamples,
--seed). Splits: overall, by LongBench `bucket`, by chosen case (per-request vs fixed only).
--pair A B: A - B for two cfg_names, overall and by bucket (same item set).
--metric FIELD (default score): per-record value compared; score is printed x100, any other field (e.g. lp_sum
from longbench_lp.py, --records 'lp_records_lane*.jsonl') as-is (nats). --records: glob relative to out-dir.
--tasks T ...: only items of these tasks (default all). --exclude TASK:IDX ...: drop these items (default none).
--min-prompt-tokens N / --max-prompt-tokens N: only items with N_min <= prompt_tokens <= N_max (inclusive; the
prompt_tokens that picks the --case, from the --fixed record), for per-request - fixed and every --pair. Applied
before the every-needed-config check, so "dropped" counts only in-range items. Default: no filter.
Output: <out-dir>/<name>.md / .json.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEEP = ("task", "idx", "bucket", "cfg_name", "prompt_tokens", "score")


def load(out: Path, records: str = "records_lane*.jsonl",
         metric: str = "score") -> tuple[dict[str, dict[tuple, dict[str, Any]]], dict[str, int]]:
    """cfg_name -> {(task, idx): rec (KEEP fields; "score" = the --metric field)}; last record wins. Streams lines."""
    cells: dict[str, dict[tuple, dict[str, Any]]] = {}
    for p in sorted(out.glob(records)):
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "cfg_name" not in r or metric not in r:
                    continue
                rec = {k: r.get(k) for k in KEEP}
                rec["score"] = r.get(metric)
                cells.setdefault(r["cfg_name"], {})[(r["task"], int(r["idx"]))] = rec
    return cells, {k: len(v) for k, v in cells.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", required=True, help="output basename: <out-dir>/<name>.md / .json")
    ap.add_argument("--fixed", required=True, help="fixed cfg_name (B of per-request - fixed)")
    ap.add_argument("--case", nargs=2, action="append", default=[], metavar=("THR", "CFG"),
                    help="prompt_tokens <= THR -> CFG (smallest matching THR)")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="A - B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--metric", default="score", help="record field to compare (score: x100; others as-is)")
    ap.add_argument("--records", default="records_lane*.jsonl", help="records glob relative to --out-dir")
    ap.add_argument("--tasks", nargs="+", default=None, help="only items of these tasks (default all)")
    ap.add_argument("--exclude", nargs="+", default=None, metavar="TASK:IDX", help="drop these items")
    ap.add_argument("--min-prompt-tokens", type=int, default=None, metavar="N",
                    help="only items with prompt_tokens >= N (default no filter)")
    ap.add_argument("--max-prompt-tokens", type=int, default=None, metavar="N",
                    help="only items with prompt_tokens <= N (default no filter)")
    args = ap.parse_args()
    ptf = args.min_prompt_tokens is not None or args.max_prompt_tokens is not None
    if ptf and args.min_prompt_tokens is not None and args.max_prompt_tokens is not None \
            and args.min_prompt_tokens > args.max_prompt_tokens:
        raise SystemExit(f"[error] --min-prompt-tokens {args.min_prompt_tokens} > "
                         f"--max-prompt-tokens {args.max_prompt_tokens}")
    sc100 = args.metric == "score"
    mul, fd = (100, 1) if sc100 else (1, 3)
    import numpy as np

    if not args.case:
        raise SystemExit("[error] give at least one --case THR CFG")
    cases = []
    for thr, cfg in args.case:
        if not thr.isdigit():
            raise SystemExit(f"[error] --case {thr} {cfg}: THR must be an integer")
        cases.append((int(thr), cfg))
    cases.sort()
    thrs = [t for t, _ in cases]
    if len(set(thrs)) != len(thrs):
        raise SystemExit(f"[error] duplicate thresholds: {thrs}")

    out: Path = args.out_dir
    cells, counts = load(out, args.records, args.metric)
    if not cells:
        raise SystemExit(f"[error] no records in {out}")
    excl: list[tuple[str, int]] = []
    for x in args.exclude or []:
        t, _, ix = x.rpartition(":")
        if not t or not ix.lstrip("-").isdigit():
            raise SystemExit(f"[error] --exclude {x}: expected TASK:IDX")
        excl.append((t, int(ix)))
    if args.tasks or excl:
        cells = {c: {i: r for i, r in v.items() if (not args.tasks or i[0] in args.tasks) and i not in excl}
                 for c, v in cells.items()}
    need = list(dict.fromkeys([args.fixed] + [c for _, c in cases] + [x for p in args.pair for x in p]))
    miss = [c for c in need if c not in cells]
    if miss:
        print("[error] cfg_name not found: " + ", ".join(miss), flush=True)
        print("available cfg_names (records):")
        for k, n in sorted(counts.items()):
            print(f"  {k}  ({n})")
        return 1

    items_all = set().union(*(set(cells[c]) for c in need))
    items = sorted(set.intersection(*(set(cells[c]) for c in need)))
    n_pt_out = 0
    if ptf:
        # prompt_tokens per item: first needed config that has it (need[0] = --fixed, as used for --case)
        pt_lo = args.min_prompt_tokens if args.min_prompt_tokens is not None else float("-inf")
        pt_hi = args.max_prompt_tokens if args.max_prompt_tokens is not None else float("inf")
        keep = {i for i in items_all
                if pt_lo <= next(cells[c][i]["prompt_tokens"] for c in need if i in cells[c]) <= pt_hi}
        n_pt_out = len(items_all) - len(keep)
        items_all = keep
        items = [i for i in items if i in keep]
    dropped = len(items_all) - len(items)
    if not items:
        raise SystemExit("[error] no item present in every needed config"
                         + (" within the prompt-token filter" if ptf else ""))

    # prompt_tokens / bucket per item: from the fixed config's record (same prompt for every config)
    meta = {i: cells[args.fixed][i] for i in items}
    over = [(i, meta[i]["prompt_tokens"]) for i in items if meta[i]["prompt_tokens"] > thrs[-1]]
    if over:
        raise SystemExit(f"[error] {len(over)} items above the largest threshold {thrs[-1]}: "
                         + ", ".join(f"{t}/{ix} ({n})" for (t, ix), n in over))
    choice = {}
    for i in items:
        pt = meta[i]["prompt_tokens"]
        choice[i] = next(k for k, t in enumerate(thrs) if pt <= t)

    buckets = sorted({meta[i]["bucket"] for i in items}, key=lambda b: (str(b) != "0-4k", str(b) != "4-8k", str(b)))
    rng_seed = args.seed

    def stat(a: dict, b: dict, ii: list) -> dict[str, Any] | None:
        if not ii:
            return None
        va = np.array([float(a[i]) for i in ii])
        vb = np.array([float(b[i]) for i in ii])
        d = va - vb
        idx = np.random.default_rng(rng_seed).integers(0, len(ii), size=(args.boot, len(ii)))
        bm = d[idx].mean(axis=1)
        return {"n": len(ii), "mean_a": float(va.mean()), "mean_b": float(vb.mean()), "diff": float(d.mean()),
                "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                "higher": int((d > 0).sum()), "equal": int((d == 0).sum()), "lower": int((d < 0).sum())}

    sc = {c: {i: cells[c][i]["score"] for i in items} for c in need}
    per_req = {i: sc[cases[choice[i]][1]][i] for i in items}
    fixed = sc[args.fixed]
    by_b = {b: [i for i in items if meta[i]["bucket"] == b] for b in buckets}

    R: dict[str, Any] = {"overall": stat(per_req, fixed, items),
                         "bucket": {b: stat(per_req, fixed, by_b[b]) for b in buckets}, "case": []}
    for k, (thr, cfg) in enumerate(cases):
        ii = [i for i in items if choice[i] == k]
        pts = [meta[i]["prompt_tokens"] for i in ii]
        R["case"].append({"thr": thr, "cfg": cfg, "lo_thr": thrs[k - 1] + 1 if k else 0,
                          "pt_range": [min(pts), max(pts)] if pts else None, "stat": stat(per_req, fixed, ii)})
    P = []
    for a, b in args.pair:
        P.append({"a": a, "b": b, "overall": stat(sc[a], sc[b], items),
                  "bucket": {bk: stat(sc[a], sc[b], by_b[bk]) for bk in buckets}})

    M = {"generated": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "out_dir": str(out), "name": args.name,
         "fixed": args.fixed, "cases": [{"thr": t, "cfg": c} for t, c in cases], "boot": args.boot,
         "seed": args.seed, "n_items": len(items), "n_dropped": dropped, "records_per_cfg": counts,
         "per_request_vs_fixed": R, "pairs": P}
    if not sc100 or args.records != "records_lane*.jsonl":
        M["metric"], M["records"] = args.metric, args.records
    if args.tasks:
        M["tasks"] = args.tasks
    if excl:
        M["exclude"] = [f"{t}:{ix}" for t, ix in excl]
    if ptf:
        kept = {}
        for t, _ in items:
            kept[t] = kept.get(t, 0) + 1
        M["prompt_tokens_filter"] = {"min": args.min_prompt_tokens, "max": args.max_prompt_tokens,
                                     "n_out_of_range": n_pt_out, "kept_per_task": kept}
    filt = ((f" Tasks: {', '.join(args.tasks)}." if args.tasks else "")
            + (f" Excluded items: {', '.join(M['exclude'])}." if excl else ""))
    if ptf:
        lo_s = "" if args.min_prompt_tokens is None else f"{args.min_prompt_tokens} ≤ "
        hi_s = "" if args.max_prompt_tokens is None else f" ≤ {args.max_prompt_tokens}"
        filt += (f" Prompt-token filter: {lo_s}prompt_tokens{hi_s} ({n_pt_out} items out of range); items kept "
                 f"per task: " + ", ".join(f"{t} {n}" for t, n in sorted(kept.items())) + ".")

    def row(label: str, e: dict | None, extra: str = "") -> str:
        if e is None:
            return f"| {label} |{extra} 0 | | | | |"
        return (f"| {label} |{extra} {e['n']} | {mul * e['mean_a']:.{fd}f} | {mul * e['mean_b']:.{fd}f} | "
                f"{mul * e['diff']:+.{fd}f} [{mul * e['ci95'][0]:+.{fd}f}, {mul * e['ci95'][1]:+.{fd}f}] | "
                f"{e['higher']}/{e['equal']}/{e['lower']} |")

    hdr = " n | mean A | mean B | diff [95% CI] | A higher/equal/lower |"
    sep = "---:|---:|---:|---:|---:|"
    rule = ", ".join(f"≤{t}: {c}" for t, c in cases)
    L = [f"# LongBench per-request vs fixed: {out.name} ({args.name})", "",
         f"Updated {M['generated']}. Per-request: config chosen per item by prompt_tokens ≤ threshold (smallest "
         f"threshold): {rule}. Fixed: {args.fixed}. "
         + ("Scores ×100 (points)" if sc100 else f"Metric {args.metric} from {args.records}, as-is (nats)")
         + f"; diff = A − B, paired by item "
         f"(task, idx); 95% CI bootstrap over items ({args.boot} resamples, seed {args.seed}). "
         f"Items used: {len(items)} (present in every needed config; dropped {dropped})." + filt, "",
         "## Per-request − fixed (A = per-request, B = fixed)", "",
         "| split |" + hdr, "|---|" + sep, row("all", R["overall"])]
    L += ["", "### By bucket", "", "| bucket |" + hdr, "|---|" + sep]
    L += [row(b, R["bucket"][b]) for b in buckets]
    L += ["", "### By chosen case", "", "| case | config | prompt_tokens |" + hdr, "|---|---|---|" + sep]
    for c in R["case"]:
        pr = f"{c['pt_range'][0]}–{c['pt_range'][1]}" if c["pt_range"] else "—"
        L.append(row(f"{c['lo_thr']}–{c['thr']}", c["stat"], f" {c['cfg']} | {pr} |"))
    for p in P:
        L += ["", f"## Pair: A = {p['a']}, B = {p['b']}", "", "| split |" + hdr, "|---|" + sep,
              row("all", p["overall"])]
        L += [row(b, p["bucket"][b]) for b in buckets]
    (out / f"{args.name}.md").write_text("\n".join(L) + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(M, indent=1) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out / args.name}.md / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
