"""Transition cost of per-request layer configs (CPU only, no model).

Per budget, each length bucket maps to a 36-layer bit string (8/4 per layer). A request stream of
--n-req requests draws buckets from a length distribution (budget_table.DISTS over L_MEAS; buckets a
budget does not serve are dropped and the weights renormalised, as budget_table does). Per request the
layers changed vs the previous request's state are counted: demotions (8->4) and restores (4->8).
The server starts at fixed8 (all 8 bit, load state); request 1 is reported separately and excluded
from the per-request statistics (requests 2..N).

Time per request = restores x --ms-per-layer (restore only; demotion in the arena frees nothing to copy)
and, as an upper bound, (restores + demotions) x --ms-per-layer; both at 1x and 10x.
Share of request work time: work(L, k) = prefill(L) + n_out x (ms8(L) - k (ms8(L) - ms4(L)) / 36),
time split table (progress.md "### 시간 분리", results/20261123T130000Z_timesplit/summary.md), n_out 64 and 512.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adaptive_weight"))
from budget_table import DISTS, L_MEAS  # noqa: E402

# results/_queue/step24.sh
BITS = {
    "fixed8": "8" * 36,
    "A26": "884844844444448884484844444444444448",
    "T28": "884844844444448484444844444444444448",
    "P13": "888844844888888884488884848844448488",
    "P9": "888848884888888884888888848844448488",
    "P2": "888888888888888884888888888888488888",
    "P17": "888844844848488884488844448844448488",
    "P20": "888844844444488884488844448844448448",
}
PLANS = {  # budget -> {L: config}; missing L = not served
    "10": {4096: "T28", 8192: "P2", 16384: "P9", 24576: "P17", 32768: "A26"},
    "9": {4096: "T28", 8192: "P13", 16384: "P20", 24576: "T28"},
}
# time split: L -> (prefill s, fixed8 ms/token, fixed4 ms/token)
TIME_SPLIT = {4096: (0.73, 17.4, 11.9), 8192: (1.51, 18.4, 12.9), 16384: (3.43, 20.3, 14.9),
              24576: (5.87, 22.2, 16.9), 32768: (8.67, 24.1, 18.8)}
SRC_TIME = "progress.md '### 시간 분리' (results/20261123T130000Z_timesplit/summary.md)"
N_OUTS = (64, 512)


def work_s(L, cfg, n_out):
    pre, m8, m4 = TIME_SPLIT[L]
    k = BITS[cfg].count("4")
    return pre + n_out * (m8 - k * (m8 - m4) / 36) / 1000


def diff(prev, cur):
    a, b = BITS[prev], BITS[cur]
    dem = sum(x == "8" and y == "4" for x, y in zip(a, b))
    res = sum(x == "4" and y == "8" for x, y in zip(a, b))
    return dem, res


def simulate(plan, weights, n_req, seed):
    rng = random.Random(seed)
    Ls = [L for L in L_MEAS if L in plan]
    w = [weights[L_MEAS.index(L)] for L in Ls]
    state, out = "fixed8", []
    for i in range(n_req):
        L = rng.choices(Ls, weights=w)[0]
        cfg = plan[L]
        dem, res = diff(state, cfg)
        out.append(dict(i=i, L=L, cfg=cfg, demote=dem, restore=res))
        state = cfg
    return out


def stats(xs):
    return dict(mean=statistics.mean(xs), max=max(xs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-req", type=int, default=100)
    ap.add_argument("--seeds", default="0-9", help="a-b range or comma list")
    ap.add_argument("--ms-per-layer", type=float, default=3.4, help="restore time per layer (progress.md 결정 3 검증 estimate)")
    args = ap.parse_args()
    seeds = (list(range(int(args.seeds.split("-")[0]), int(args.seeds.split("-")[1]) + 1))
             if "-" in args.seeds else [int(s) for s in args.seeds.split(",")])
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_transition_cost"
    out.mkdir(parents=True, exist_ok=True)
    mults = (1, 10)

    md = ["# Transition cost of per-request layer configs (simulated, no GPU)", "",
          f"- Configs (bit strings from results/_queue/step24.sh): " + ", ".join(f"{n} {s} ({s.count('4')} at 4 bit)" for n, s in BITS.items()) + ".",
          "- Plans: " + "; ".join(f"{B} GiB " + ", ".join(f"<={L // 1024}k {c}" for L, c in p.items())
                                  + ("" if len(p) == len(L_MEAS) else " (32k not served; weights renormalised over served lengths)")
                                  for B, p in PLANS.items()) + ".",
          "- Length distributions (budget_table.DISTS over " + ",".join(str(L) for L in L_MEAS) + "): "
          + "; ".join(f"{n} {w}" for n, w in DISTS.items()) + ".",
          f"- {args.n_req} requests per seed, seeds {seeds[0]}..{seeds[-1]}. Start state fixed8; request 1 reported separately, statistics over requests 2..{args.n_req}.",
          f"- Time: restore-only = restores x ms/layer; all = (restores + demotions) x ms/layer. ms/layer {args.ms_per_layer} and {args.ms_per_layer * 10:g} (10x).",
          f"- Work time per request: prefill + n_out x decode ms/token interpolated in k between fixed8 and fixed4, {SRC_TIME}; n_out {N_OUTS}. Share = transition time / work time of the same request (restore-only).",
          "", "## Layers changed between configs (demote 8->4 / restore 4->8, row = from, col = to)", ""]
    names = list(BITS)
    md += ["| from \\ to | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for a in names:
        md.append(f"| {a} | " + " | ".join("{}/{}".format(*diff(a, b)) for b in names) + " |")

    res = {}
    for B, plan in PLANS.items():
        md += ["", f"## {B} GiB", "",
               "| distribution | layers changed mean / max | demote mean / max | restore mean / max | seed means of changed (min-max) | first request demote/restore (mean) |"
               + "".join(f" restore ms mean / max @{args.ms_per_layer * m:g} | all ms mean / max @{args.ms_per_layer * m:g} |" for m in mults)
               + "".join(f" share % mean / max @{args.ms_per_layer * m:g}, out {n} |" for m in mults for n in N_OUTS),
               "|---|---:|---:|---:|---:|---:|" + "---:|---:|" * len(mults) + "---:|" * (len(mults) * len(N_OUTS))]
        for dist, wts in DISTS.items():
            reqs, seed_means, first = [], [], []
            for s in seeds:
                r = simulate(plan, wts, args.n_req, s)
                first.append(r[0])
                reqs += r[1:]
                seed_means.append(statistics.mean(x["demote"] + x["restore"] for x in r[1:]))
            ch = [x["demote"] + x["restore"] for x in reqs]
            dm = [x["demote"] for x in reqs]
            rs = [x["restore"] for x in reqs]
            row = dict(changed=stats(ch), demote=stats(dm), restore=stats(rs),
                       seed_mean_changed=dict(min=min(seed_means), max=max(seed_means)),
                       first=dict(demote=statistics.mean(f["demote"] for f in first), restore=statistics.mean(f["restore"] for f in first)),
                       length_counts={L: sum(x["L"] == L for x in reqs) for L in L_MEAS if L in plan})
            for m in mults:
                ms = args.ms_per_layer * m
                row[f"restore_ms@{ms:g}"] = stats([x * ms for x in rs])
                row[f"all_ms@{ms:g}"] = stats([x * ms for x in ch])
                for n in N_OUTS:
                    row[f"share_pct@{ms:g}_out{n}"] = stats([100 * x["restore"] * ms / 1000 / work_s(x["L"], x["cfg"], n) for x in reqs])
            res[f"{B}|{dist}"] = row
            cells = [f"{row['changed']['mean']:.2f} / {row['changed']['max']}", f"{row['demote']['mean']:.2f} / {row['demote']['max']}",
                     f"{row['restore']['mean']:.2f} / {row['restore']['max']}",
                     f"{row['seed_mean_changed']['min']:.2f}-{row['seed_mean_changed']['max']:.2f}",
                     f"{row['first']['demote']:.1f}/{row['first']['restore']:.1f}"]
            for m in mults:
                ms = args.ms_per_layer * m
                cells += [f"{row[f'restore_ms@{ms:g}']['mean']:.1f} / {row[f'restore_ms@{ms:g}']['max']:.1f}",
                          f"{row[f'all_ms@{ms:g}']['mean']:.1f} / {row[f'all_ms@{ms:g}']['max']:.1f}"]
            for m in mults:
                for n in N_OUTS:
                    st = row[f"share_pct@{args.ms_per_layer * m:g}_out{n}"]
                    cells.append(f"{st['mean']:.2f} / {st['max']:.2f}")
            md.append(f"| {dist} | " + " | ".join(cells) + " |")

    md += ["", "## Work time per request (s) used for the share", "", "| L | config 10 GiB | out 64 | out 512 | config 9 GiB | out 64 | out 512 |", "|---:|---|---:|---:|---|---:|---:|"]
    for L in L_MEAS:
        c = []
        for B in ("10", "9"):
            cfg = PLANS[B].get(L)
            c += [cfg, f"{work_s(L, cfg, 64):.2f}", f"{work_s(L, cfg, 512):.2f}"] if cfg else ["not served", "", ""]
        md.append(f"| {L} | " + " | ".join(c) + " |")

    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(dict(args=vars(args), bits=BITS, plans=PLANS, dists=DISTS, time_split=TIME_SPLIT, time_src=SRC_TIME, results=res),
              open(out / "summary.json", "w"), indent=1)
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
