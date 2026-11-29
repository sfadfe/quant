"""Measured per-request (adaptive) vs static comparison over a length distribution (CPU only).

  python mix_pairs.py --out-dir D --name mix_reserved --mode reserved \
      --case 4096 fixed8 order:31+nuq4-o1 --case 16384 order:1+nuq4-o1 order:31+nuq4-o1 --zero 32768

--case [NAME] CTX A B   A = adaptive (per-request) label, B = static label; diff = A - B (positive = adaptive
                        better), paired by item within ctx, task vt. Labels as in ceiling_pairs.py.
--zero CTX              length where A == B (identical config): diff 0, zero variance.
Per case: n, mean A, mean B, paired diff, 95% bootstrap CI (items resampled, seed = ctx).
Per length distribution (weights from budget_table.DISTS over 4k..32k): weighted mean diff, 95% CI from
the same per-length resamples (items resampled independently within each length). Lengths not covered by
a --case/--zero are dropped and the weights renormalized (flagged "partial").
Predicted KL difference (static - adaptive) from the budget table json (table_b[<mode>|<budget>]), and
predicted lp_sum nats = KL x 54 and x 70.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from ceiling_eval import mval, num_layers, read_records  # noqa: E402
from ceiling_pairs import DEFAULT_RANK, has, parse_label  # noqa: E402

DEFAULT_BUDGET_JSON = REPO / "results" / "20261124T065151Z_budget_table" / "budget_table.json"
TASK = "vt"
METRICS = ["lp_sum", "score", "strict", "f1"]
CONV_NATS = (54, 70)


def load_dists() -> tuple[list[int], dict[str, list[float]]]:
    """L_MEAS and DISTS from budget_table.py, read from the source (importing it hides the GPUs)."""
    import ast

    src = (ROOT / "budget_table.py").read_text()
    vals: dict[str, Any] = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("L_MEAS", "DISTS"):
            vals[node.targets[0].id] = eval(compile(ast.Expression(node.value), "budget_table.py", "eval"),
                                            {"__builtins__": {}})
    return vals["L_MEAS"], vals["DISTS"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", required=True, help="output basename: <out-dir>/<name>.md / .json")
    ap.add_argument("--case", nargs="+", action="append", default=[], metavar="X", help="[NAME] CTX A B (diff = A - B)")
    ap.add_argument("--zero", type=int, action="append", default=[], metavar="CTX")
    ap.add_argument("--mode", choices=["alloc", "reserved", "process"], default="reserved")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--budget-json", type=Path, default=DEFAULT_BUDGET_JSON)
    ap.add_argument("--tag", default="843")
    ap.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    import numpy as np

    cases = []
    for c in args.case:
        if len(c) == 3:
            c = [f"{c[0]}"] + c
        if len(c) != 4 or not c[1].isdigit():
            raise SystemExit(f"[error] --case {' '.join(c)}: expected [NAME] CTX A B")
        cases.append({"name": c[0], "ctx": int(c[1]), "a": c[2], "b": c[3]})
    if not cases and not args.zero:
        raise SystemExit("[error] give --case and/or --zero")
    ctx_seen = [c["ctx"] for c in cases] + list(args.zero)
    if len(set(ctx_seen)) != len(ctx_seen):
        raise SystemExit(f"[error] each ctx may appear once over --case/--zero: {ctx_seen}")

    out: Path = args.out_dir
    recs = read_records(sorted(out.glob("records_lane*.jsonl")))
    if not recs:
        raise SystemExit(f"[error] no records in {out}")
    n_layers = num_layers()
    labels = {lab for c in cases for lab in (c["a"], c["b"])}
    G = {lab: parse_label(lab, args.tag, n_layers, args.rank_json) for lab in labels}
    by_key: dict[tuple, list[str]] = {}
    for lab, g in G.items():
        by_key.setdefault((g["tag"], g["cfg"], g["kvq"]), []).append(lab)
    cells: dict[tuple, dict[int, dict[str, Any]]] = {}
    for k, r in recs.items():
        task, ctx, tag, cfg, kvq, item = k
        if task != TASK:
            continue
        for lab in by_key.get((tag, cfg, kvq), []):
            cells.setdefault((lab, ctx), {})[item] = r

    # per-case paired diffs and bootstrap resample means (B,) per metric
    boot: dict[int, dict[str, np.ndarray]] = {}
    point: dict[int, dict[str, float]] = {}
    C: list[dict[str, Any]] = []
    for c in cases:
        A, Bc = cells.get((c["a"], c["ctx"]), {}), cells.get((c["b"], c["ctx"]), {})
        ii = sorted(i for i in set(A) & set(Bc) if all(has(A[i], m) and has(Bc[i], m) for m in METRICS))
        e: dict[str, Any] = dict(c, n=len(ii), n_a=len(A), n_b=len(Bc), metrics={})
        if not ii:
            e["note"] = "no common items"
            C.append(e)
            continue
        idx = np.random.default_rng(c["ctx"]).integers(0, len(ii), size=(args.boot, len(ii)))
        boot[c["ctx"]], point[c["ctx"]] = {}, {}
        for m in METRICS:
            va = np.array([mval(A[i], m) for i in ii])
            vb = np.array([mval(Bc[i], m) for i in ii])
            d = va - vb
            bm = d[idx].mean(axis=1)
            boot[c["ctx"]][m], point[c["ctx"]][m] = bm, float(d.mean())
            e["metrics"][m] = {"mean_a": float(va.mean()), "mean_b": float(vb.mean()), "diff": float(d.mean()),
                               "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
        C.append(e)
    for z in args.zero:
        boot[z] = {m: np.zeros(args.boot) for m in METRICS}
        point[z] = {m: 0.0 for m in METRICS}

    # predicted KL from the budget table
    bkey = f"{args.mode}|{args.budget}"
    pred_rows = None
    if args.budget_json.exists():
        bj = json.loads(args.budget_json.read_text())
        pred_rows = {r["dist"]: r for r in bj.get("table_b", {}).get(bkey, [])} or None
    pred_L: dict[int, float] = {}
    if pred_rows:
        for r in pred_rows.values():
            for p in r.get("per_L", []):
                v = p["kl_static"] - p["kl_adaptive"]
                if p["L"] in pred_L and abs(pred_L[p["L"]] - v) > 1e-9:
                    pred_L[p["L"]] = float("nan")  # differs by distribution (restricted support)
                else:
                    pred_L.setdefault(p["L"], v)

    L_MEAS, DISTS = load_dists()
    D: list[dict[str, Any]] = []
    for dn, w in DISTS.items():
        use = [(L, p) for L, p in zip(L_MEAS, w) if L in boot]
        e = {"dist": dn, "weights": dict(zip(L_MEAS, w)), "covered": [L for L, _ in use],
             "partial": len(use) < len(L_MEAS), "metrics": {}}
        if use:
            tot = sum(p for _, p in use)
            for m in METRICS:
                bm = sum(p / tot * boot[L][m] for L, p in use)
                e["metrics"][m] = {"diff": sum(p / tot * point[L][m] for L, p in use),
                                   "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
        if pred_rows and dn in pred_rows and "diff" in pred_rows[dn]:
            kd = pred_rows[dn]["diff"]
            e["pred"] = {"kl_static": pred_rows[dn]["kl_static"], "kl_adaptive": pred_rows[dn]["kl_adaptive"],
                         "kl_diff": kd, "nats": [kd * k for k in CONV_NATS], "static": pred_rows[dn]["static"]}
        D.append(e)

    M = {"generated": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "out_dir": str(out), "task": TASK,
         "mode": args.mode, "budget": args.budget, "budget_json": str(args.budget_json),
         "budget_key_found": bool(pred_rows), "boot": args.boot, "cases": C, "zero": args.zero,
         "pred_kl_diff_per_L": {str(k): v for k, v in pred_L.items()}, "dists": D}

    def f(x, m, sign=True):
        sc, nd = (1, 3) if m == "lp_sum" else (100, 1)
        return f"{sc * x:{'+' if sign else ''}.{nd}f}"

    L = [f"# Per-request vs static, measured: {out.name} ({args.name})", "",
         f"Updated {M['generated']}. Task {TASK}. diff = A − B = adaptive − static (positive = per-request better), "
         f"paired by item; 95% CI bootstrap over items ({args.boot}, seed = ctx). lp in nats, rates in pp. "
         f"Predicted: budget table `{bkey}` ({args.budget_json}), KL static − adaptive; nats = KL × {CONV_NATS[0]} / × {CONV_NATS[1]}.", ""]
    if not pred_rows:
        L += [f"Budget table has no `{bkey}`; predicted columns empty.", ""]
    L += ["## Per length", "",
          "| ctx | A (adaptive) | B (static) | n | metric | mean A | mean B | diff [95% CI] | pred KL diff | pred nats ×54 / ×70 |",
          "|---:|---|---|---:|---|---:|---:|---:|---:|---:|"]

    def pcols(ctx):
        v = pred_L.get(ctx)
        if v is None or v != v:
            return "| | |" if v is None else "| varies | |"
        return f"| {v:.4f} | {v * CONV_NATS[0]:.2f} / {v * CONV_NATS[1]:.2f} |"

    rows = sorted([(c["ctx"], c) for c in C] + [(z, None) for z in args.zero], key=lambda t: t[0])
    for ctx, c in rows:
        if c is None:
            L.append(f"| {ctx} | (= B) | (= B) | | all | | | 0 (zero) {pcols(ctx)}")
            continue
        if not c["metrics"]:
            L.append(f"| {ctx} | {c['a']} | {c['b']} | 0 | | | | no common items (A {c['n_a']}, B {c['n_b']}) {pcols(ctx)}")
            continue
        for j, m in enumerate(METRICS):
            e = c["metrics"][m]
            pc = pcols(ctx) if j == 0 else "| | |"
            L.append(f"| {ctx} | {c['a'] if j == 0 else ''} | {c['b'] if j == 0 else ''} | {c['n'] if j == 0 else ''} | {m} | "
                     f"{f(e['mean_a'], m, False)} | {f(e['mean_b'], m, False)} | {f(e['diff'], m)} "
                     f"[{f(e['ci95'][0], m)}, {f(e['ci95'][1], m)}] {pc}")
    L += ["", "## Per distribution (weighted over lengths)", "",
          "| distribution | weights 4k/8k/16k/24k/32k | covered | metric | diff [95% CI] | pred KL diff | pred nats ×54 / ×70 |",
          "|---|---|---|---|---:|---:|---:|"]
    for e in D:
        ws = "/".join(f"{p:g}" for p in e["weights"].values())
        cov = ("partial: " if e["partial"] else "all: ") + ",".join(map(str, e["covered"]))
        pr = e.get("pred")
        pc = f"| {pr['kl_diff']:.4f} | {pr['nats'][0]:.2f} / {pr['nats'][1]:.2f} |" if pr else "| | |"
        if e["partial"] and pr:
            pc = pc[:-1] + " (pred over all L) |"
        if not e["metrics"]:
            L.append(f"| {e['dist']} | {ws} | {cov} | | none covered {pc}")
            continue
        for j, m in enumerate(METRICS):
            x = e["metrics"][m]
            L.append(f"| {e['dist'] if j == 0 else ''} | {ws if j == 0 else ''} | {cov if j == 0 else ''} | {m} | "
                     f"{f(x['diff'], m)} [{f(x['ci95'][0], m)}, {f(x['ci95'][1], m)}] {pc if j == 0 else "| | |"}")
    (out / f"{args.name}.md").write_text("\n".join(L) + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(M, indent=1) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out / args.name}.md / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
