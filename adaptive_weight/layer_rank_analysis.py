#!/usr/bin/env python3
"""Merge and analyse per-layer 8->4 demotion KL tables (build_nested_layer_rank.py outputs).

  python adaptive_weight/layer_rank_analysis.py --dir <results dir> \
      [--old adaptive_weight/results/layer_rank_matgptq843_8to4.json]

Reads <dir>/rank_seed*.json, writes <dir>/summary.md and <dir>/summary.json.
CPU only (numpy). All resampling is over documents.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

STAB_NS = (8, 16, 32, 64)
CUM_KS = (3, 6, 7, 11, 12, 15, 18, 20, 23, 24, 29, 30, 34)
OLD_KS = (3, 7, 11, 20)


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) along the last axis."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty_like(flat)
    for i, row in enumerate(flat):
        order = np.argsort(row, kind="mergesort")
        r = np.empty(len(row))
        r[order] = np.arange(1, len(row) + 1, dtype=np.float64)
        s = row[order]
        j = 0
        while j < len(s):
            k = j
            while k + 1 < len(s) and s[k + 1] == s[j]:
                k += 1
            if k > j:
                r[order[j : k + 1]] = (j + k + 2) / 2.0
            j = k + 1
        out[i] = r
    return out.reshape(x.shape)


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation along the last axis (broadcast over leading axes)."""
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean(-1, keepdims=True)
    rb = rb - rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra**2).sum(-1) * (rb**2).sum(-1))


def summ(v: np.ndarray) -> dict[str, float]:
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


def load_runs(d: Path) -> tuple[np.ndarray, list[int], list[dict[str, Any]], dict[str, Any]]:
    paths = sorted(
        glob.glob(str(d / "rank_seed*.json")),
        key=lambda p: int(re.search(r"rank_seed(\d+)\.json$", p).group(1)),
    )
    if not paths:
        raise SystemExit(f"[error] no rank_seed*.json in {d}")
    blocks, rows, files = [], [], []
    n_layers = None
    seen: set[int] = set()
    dup = 0
    for p in paths:
        j = json.loads(Path(p).read_text())
        L = int(j["n_layers"])
        if n_layers is None:
            n_layers = L
        elif L != n_layers:
            raise SystemExit(f"[error] {p}: n_layers {L} != {n_layers}")
        layers = sorted(j["layers"], key=lambda r: r["layer"])
        K = np.array([r["kl_per_sample"] for r in layers], dtype=np.float64).T  # [docs, layers]
        r_ = [int(x) for x in j["eval_data"]["rows"]]
        if K.shape[0] != len(r_):
            raise SystemExit(f"[error] {p}: {K.shape[0]} per-sample KLs vs {len(r_)} rows")
        keep = []
        for i, row in enumerate(r_):
            if row in seen:
                dup += 1
                continue
            seen.add(row)
            keep.append(i)
        blocks.append(K[keep])
        rows += [r_[i] for i in keep]
        files.append(
            {"file": Path(p).name, "seed": j["args"].get("seed"), "docs": len(r_), "kept": len(keep),
             "base_ppl": j.get("base_ppl"), "elapsed_s": j.get("elapsed_s")}
        )
    K = np.concatenate(blocks, 0)
    return K, rows, files, {"duplicates_dropped": dup, "n_layers": n_layers}


def cum_ratio(order_means: np.ndarray, eval_means: np.ndarray, ks) -> tuple[dict, dict]:
    """order_means/eval_means: [S, L]. Cheapest-k (ascending order_means) and most-expensive-k
    cumulative KL on eval_means, divided by k * mean(eval_means)."""
    order = np.argsort(order_means, axis=-1, kind="mergesort")
    ev = np.take_along_axis(eval_means, order, axis=-1)
    csum_f = np.cumsum(ev, -1)
    csum_r = np.cumsum(ev[..., ::-1], -1)
    mu = eval_means.mean(-1)
    fwd, rev = {}, {}
    for k in ks:
        fwd[k] = csum_f[..., k - 1] / (k * mu)
        rev[k] = csum_r[..., k - 1] / (k * mu)
    return fwd, rev


def analyse(K: np.ndarray, rows: list[int], old: dict[str, Any] | None, seed: int, n_rep: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N, L = K.shape
    mean = K.mean(0)
    boot_idx = rng.integers(0, N, size=(n_rep * 2, N))
    boot = K[boot_idx].mean(1)  # [B, L]
    lo, hi = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
    order = np.argsort(mean, kind="mergesort")
    rank = np.empty(L, dtype=int)
    rank[order] = np.arange(L)
    boot_sum = boot.sum(1)
    per_layer = [
        {"layer": l, "kl": float(mean[l]), "ci_lo": float(lo[l]), "ci_hi": float(hi[l]),
         "rank": int(rank[l]), "sd_docs": float(K[:, l].std(ddof=1)) if N > 1 else 0.0}
        for l in range(L)
    ]
    out: dict[str, Any] = {
        "docs": N,
        "n_layers": L,
        "per_layer": per_layer,
        "demote_order": [int(x) for x in order],
        "sum_kl": float(mean.sum()),
        "sum_kl_ci": [float(np.percentile(boot_sum, 2.5)), float(np.percentile(boot_sum, 97.5))],
        "min": {"layer": int(order[0]), "kl": float(mean[order[0]])},
        "median_kl": float(np.median(mean)),
        "max": {"layer": int(order[-1]), "kl": float(mean[order[-1]])},
        "max_over_min": float(mean[order[-1]] / mean[order[0]]),
    }

    # stability: disjoint pairs of size n
    ns = [n for n in STAB_NS if 2 * n <= N]
    half = N // 2
    if half >= 2 and half not in ns:
        ns.append(half)
    stab = {}
    for n in ns:
        perms = np.argsort(rng.random((n_rep, N)), axis=1)
        A = K[perms[:, :n]].mean(1)
        B = K[perms[:, n : 2 * n]].mean(1)
        rho = spearman(A, B)
        stab[str(n)] = summ(rho)
    out["stability"] = stab
    if half >= 2:
        r = stab[str(half)]["mean"]
        out["spearman_brown_full"] = float(2 * r / (1 + r)) if r > -1 else float("nan")
        out["spearman_brown_half_n"] = half

    # held-out usefulness: order from half A, evaluated on half B
    if half >= 2:
        perms = np.argsort(rng.random((n_rep, N)), axis=1)
        A = K[perms[:, :half]].mean(1)
        B = K[perms[:, half : 2 * half]].mean(1)
        fwd, rev = cum_ratio(A, B, CUM_KS)
        out["heldout"] = {
            "half_n": half,
            "splits": n_rep,
            "cheapest_k_ratio": {str(k): summ(fwd[k]) for k in CUM_KS},
            "expensive_k_ratio": {str(k): summ(rev[k]) for k in CUM_KS},
        }
    fwd_in, rev_in = cum_ratio(mean[None], mean[None], CUM_KS)
    out["insample"] = {
        "cheapest_k_ratio": {str(k): float(fwd_in[k][0]) for k in CUM_KS},
        "expensive_k_ratio": {str(k): float(rev_in[k][0]) for k in CUM_KS},
        "cheapest_k_kl": {str(k): float(np.sort(mean)[:k].sum()) for k in CUM_KS},
    }

    if old is not None:
        o_layers = sorted(old["layers"], key=lambda r: r["layer"])
        o_mean = np.array([r["kl"] for r in o_layers], dtype=np.float64)
        if len(o_mean) != L:
            raise SystemExit(f"[error] --old has {len(o_mean)} layers, new {L}")
        o_rows = [int(x) for x in old["eval_data"]["rows"]]
        o_order = np.argsort(o_mean, kind="mergesort")
        new_mask = np.array([r not in set(o_rows) for r in rows])
        n_new = int(new_mask.sum())
        cmp: dict[str, Any] = {
            "old_docs": len(o_rows),
            "old_rows_in_new": int((~new_mask).sum()),
            "new_only_docs": n_new,
            "spearman_old_vs_all": float(spearman(o_mean, mean)),
            "old_demote_order": [int(x) for x in o_order],
        }
        overlap = {}
        for k in OLD_KS:
            overlap[str(k)] = {
                "overlap": len(set(o_order[:k].tolist()) & set(order[:k].tolist())),
                "random_expect": k * k / L,
            }
        cmp["cheapest_overlap_vs_all"] = overlap
        if n_new >= 2:
            Kn = K[new_mask]
            mn = Kn.mean(0)
            cmp["spearman_old_vs_new_only"] = float(spearman(o_mean, mn))
            order_n = np.argsort(mn, kind="mergesort")
            cmp["cheapest_overlap_vs_new_only"] = {
                str(k): len(set(o_order[:k].tolist()) & set(order_n[:k].tolist())) for k in OLD_KS
            }
            # old order evaluated on new-only docs; CI by bootstrap over new docs
            bi = rng.integers(0, n_new, size=(n_rep, n_new))
            Bm = Kn[bi].mean(1)  # [B, L]
            fwd_b, rev_b = cum_ratio(np.broadcast_to(o_mean, Bm.shape), Bm, CUM_KS)
            fwd_p, rev_p = cum_ratio(o_mean[None], mn[None], CUM_KS)
            # oracle: new-only order on new-only docs (in-sample upper reference)
            fwd_o, _ = cum_ratio(mn[None], mn[None], CUM_KS)
            cmp["old_order_on_new_docs"] = {
                str(k): {
                    "ratio": float(fwd_p[k][0]),
                    "ci_lo": float(np.percentile(fwd_b[k], 2.5)),
                    "ci_hi": float(np.percentile(fwd_b[k], 97.5)),
                    "reverse_ratio": float(rev_p[k][0]),
                    "oracle_insample_ratio": float(fwd_o[k][0]),
                    "cum_kl": float(mn[o_order[:k]].sum()),
                    "random_kl": float(k * mn.mean()),
                }
                for k in CUM_KS
            }
        out["old_compare"] = cmp
    return out


def fmt(x: float) -> str:
    return f"{x:.4g}"


def write_md(path: Path, s: dict[str, Any], files: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    L = []
    L.append("# Per-layer 8->4 demotion KL: merged analysis\n")
    L.append(f"Docs used: **{s['docs']}** (duplicates dropped: {meta['duplicates_dropped']}), layers: {s['n_layers']}.\n")
    L.append("| file | seed | docs | kept | base ppl | elapsed s |")
    L.append("|---|---|---|---|---|---|")
    for f in files:
        bp = f["base_ppl"]
        el = f["elapsed_s"]
        L.append(
            f"| {f['file']} | {f['seed']} | {f['docs']} | {f['kept']} | "
            f"{bp:.4f} | {el:.0f} |" if bp is not None and el is not None else
            f"| {f['file']} | {f['seed']} | {f['docs']} | {f['kept']} | - | - |"
        )
    L.append("")
    L.append("## Per-layer KL (mean over docs, bootstrap 95% CI)\n")
    L.append(
        f"Sum over layers: {s['sum_kl']:.5g} (CI {s['sum_kl_ci'][0]:.5g} .. {s['sum_kl_ci'][1]:.5g}). "
        f"Min: layer {s['min']['layer']} {s['min']['kl']:.4g}; median {s['median_kl']:.4g}; "
        f"max: layer {s['max']['layer']} {s['max']['kl']:.4g} (max/min {s['max_over_min']:.2f}).\n"
    )
    L.append(f"Demote order (ascending KL): `{s['demote_order']}`\n")
    L.append("| layer | KL | CI lo | CI hi | rank | sd over docs |")
    L.append("|---|---|---|---|---|---|")
    for r in s["per_layer"]:
        L.append(
            f"| {r['layer']} | {r['kl']:.4e} | {r['ci_lo']:.4e} | {r['ci_hi']:.4e} | {r['rank']} | {r['sd_docs']:.3e} |"
        )
    L.append("")
    L.append("## Rank stability (Spearman between disjoint doc subsets of size n)\n")
    L.append("| n per side | mean rho | 2.5% | 97.5% |")
    L.append("|---|---|---|---|")
    for n, v in s["stability"].items():
        L.append(f"| {n} | {v['mean']:.3f} | {v['lo']:.3f} | {v['hi']:.3f} |")
    if "spearman_brown_full" in s:
        L.append(
            f"\nSpearman-Brown projection from half-split (n={s['spearman_brown_half_n']}) to all {s['docs']} docs: "
            f"**{s['spearman_brown_full']:.3f}**\n"
        )
    if "heldout" in s:
        h = s["heldout"]
        L.append(
            f"## Order usefulness: order from half A, cumulative KL on half B (n={h['half_n']}, {h['splits']} splits)\n"
        )
        L.append("Ratio = cum KL of chosen k layers / (k x mean layer KL on B). 1.0 = random order.\n")
        L.append("| k | cheapest-k mean | 2.5% | 97.5% | expensive-k mean | 2.5% | 97.5% | in-sample cheapest | in-sample expensive | in-sample cheapest cum KL |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in CUM_KS:
            a = h["cheapest_k_ratio"][str(k)]
            b = h["expensive_k_ratio"][str(k)]
            L.append(
                f"| {k} | {a['mean']:.3f} | {a['lo']:.3f} | {a['hi']:.3f} | {b['mean']:.3f} | {b['lo']:.3f} | {b['hi']:.3f} | "
                f"{s['insample']['cheapest_k_ratio'][str(k)]:.3f} | {s['insample']['expensive_k_ratio'][str(k)]:.3f} | "
                f"{s['insample']['cheapest_k_kl'][str(k)]:.4e} |"
            )
        L.append("")
    if "old_compare" in s:
        c = s["old_compare"]
        L.append("## Comparison with the old 8-doc table\n")
        L.append(
            f"Old docs: {c['old_docs']}, of which in the new set: {c['old_rows_in_new']}; new-only docs: {c['new_only_docs']}.\n"
        )
        L.append(f"- Spearman old vs merged (all docs): {c['spearman_old_vs_all']:.3f}")
        if "spearman_old_vs_new_only" in c:
            L.append(f"- Spearman old vs new-only docs: {c['spearman_old_vs_new_only']:.3f}")
        L.append("")
        L.append("| k | overlap old vs all | overlap old vs new-only | random expectation |")
        L.append("|---|---|---|---|")
        for k in OLD_KS:
            o = c["cheapest_overlap_vs_all"][str(k)]
            on = c.get("cheapest_overlap_vs_new_only", {}).get(str(k), "-")
            L.append(f"| {k} | {o['overlap']} | {on} | {o['random_expect']:.2f} |")
        L.append("")
        if "old_order_on_new_docs" in c:
            L.append("Old order evaluated on new-only docs (ratio to random; CI = bootstrap over new docs; oracle = new-only order in-sample):\n")
            L.append("| k | old-order ratio | CI lo | CI hi | old reverse ratio | oracle ratio | old cum KL | random cum KL |")
            L.append("|---|---|---|---|---|---|---|---|")
            for k in CUM_KS:
                v = c["old_order_on_new_docs"][str(k)]
                L.append(
                    f"| {k} | {v['ratio']:.3f} | {v['ci_lo']:.3f} | {v['ci_hi']:.3f} | {v['reverse_ratio']:.3f} | "
                    f"{v['oracle_insample_ratio']:.3f} | {v['cum_kl']:.4e} | {v['random_kl']:.4e} |"
                )
            L.append("")
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--old", type=Path, default=None)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    K, rows, files, meta = load_runs(args.dir)
    old = json.loads(args.old.read_text()) if args.old else None
    s = analyse(K, rows, old, args.seed, args.reps)
    s["files"] = files
    s["duplicates_dropped"] = meta["duplicates_dropped"]
    s["rows"] = rows
    s["old_file"] = str(args.old) if args.old else None
    (args.dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    write_md(args.dir / "summary.md", s, files, meta)
    print(f"[analysis] docs={s['docs']} dup_dropped={meta['duplicates_dropped']} sum_kl={s['sum_kl']:.5g}")
    for n, v in s["stability"].items():
        print(f"[stability] n={n} rho={v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    if "spearman_brown_full" in s:
        print(f"[stability] spearman-brown full={s['spearman_brown_full']:.3f}")
    print(f"[wrote] {args.dir / 'summary.md'} {args.dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
