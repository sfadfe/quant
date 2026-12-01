#!/usr/bin/env python3
"""Group probe correction: correct the KL demote order with task (vt) measurements of layer groups (CPU only).

The KL order (rank file demote_order, cheapest-first) can mispredict the task cost of a few layers: some cost
several times the KL-predicted lp_sum, some make the model stop early (fewer tokens / names; lp_sum does not
see this), some cost nothing. This tool turns the hand procedure into rounds:

  plan     round 1: consecutive groups of --group-size layers along the KL order, one config per group
           (only that group at 4 bit, rest 8 bit) + the all-8-bit baseline. Later rounds (--round-from
           <analyze out>): sub-groups (halves | singles) of the groups analyze put in split_next.
           Writes <out>/plan.json (cumulative over rounds) and <out>/<name>.sh, a queue script that runs
           ceiling_eval.py run for the new configs (not executed here).
  analyze  per group, paired over items against the baseline (same ctx, kvq): mean and 95% paired bootstrap
           CI of lp_sum, score, f1, new_tokens, names written, correct names; per ctx and pooled over ctxs
           with equal weight. Flags: expensive / early_stop / cheap / as_kl. Writes order_correction.json
           and summary.md.

  python calib_group_probe.py plan --rank R/summary.json --out P1 [--group-size 4 --ctxs 2048 --items 0-399]
  python calib_group_probe.py analyze --plan P1/plan.json --records <run dir> --conv-per-len "4096:20,8192:67" --out A1
  python calib_group_probe.py plan --round-from A1 --out P2 [--split halves|singles]
  python calib_group_probe.py analyze --plan P2/plan.json --records <run dir 1> <run dir 2> --conv-per-len ... --out A2

Definitions (reused by import, not re-implemented): lp_sum, score, f1 = ceiling_eval.mval; names written
(n_names) and correct names (n_found) = vt_output_stats.feats; per-ctx CI = nested_longctx_eval.boot_ci
(10k, seed = ctx); pooled CI = equal-weight mean of the per-ctx bootstrap means drawn with the same per-ctx
indices (items resampled independently within each ctx, as mix_pairs.py). diff = group - baseline.
"""
from __future__ import annotations

import argparse
import json
import math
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

from ceiling_eval import Mval, RecKey  # noqa: E402
from nested_longctx_eval import BootCi  # noqa: E402
from vt_output_stats import Feats  # noqa: E402

TASK = "vt"
PY_DEFAULT = "/home/r97002way/venvs/llm/bin/python"
KVQ_CALIB_DEFAULT = "adaptive_weight/results/kvq_calib_843_w8.pt"
FLAGGED = ("expensive", "early_stop")
# metric -> (source, md scale, md decimals); source "mval" = ceiling_eval.mval, "feats" = vt_output_stats.feats // 지표 매핑: metric -> (source, md scale, md decimals)
METRICS = {"lp_sum": ("mval", 1, 3), "score": ("mval", 100, 1), "f1": ("mval", 100, 1),
           "new_tokens": ("feats", 1, 2), "n_names": ("feats", 1, 2), "n_found": ("feats", 1, 2)}


class Fail(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"[error] {msg}")


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# Shared helpers // 공통 도우미


def LoadRank(path: Path) -> dict[str, Any]:
    d = json.loads(Path(path).read_text())
    order = [int(x) for x in d.get("demote_order", [])]
    n = int(d["n_layers"]) if "n_layers" in d else len(order)
    if sorted(order) != list(range(n)):
        raise Fail(f"{path}: demote_order is not a permutation of {n} layers")
    kl = {int(e["layer"]): float(e["kl"]) for e in d.get("per_layer", [])}
    if sorted(kl) != list(range(n)):
        raise Fail(f"{path}: per_layer must give 'kl' for every layer 0..{n - 1}")
    return {"path": str(path), "n_layers": n, "order": order, "kl": kl}


def BitsFor(layers: list[int], n: int) -> str:
    b = ["8"] * n
    for l in layers:
        b[l] = "4"
    return "".join(b)


def ParseItems(s: str) -> list[int]:
    a, sep, b = s.partition("-")
    if not sep or not a.strip().isdigit() or not b.strip().isdigit() or int(b) < int(a):
        raise Fail(f"--items {s!r}: expected S-E (inclusive), e.g. 0-399")
    return [int(a), int(b)]


def ParseCtxs(s: str) -> list[int]:
    try:
        v = [int(x) for x in s.replace(" ", ",").split(",") if x]
    except ValueError:
        raise Fail(f"--ctxs {s!r}: expected comma-separated integers")
    if not v or len(set(v)) != len(v):
        raise Fail(f"--ctxs {s!r}: empty or duplicate")
    return sorted(v)


def ParseConv(s: str) -> dict[int, float]:
    # Same format as budget_table.py `--conv-per-len` // budget_table.py `--conv-per-len`과 동일한 형식
    try:
        return {int(a): float(b) for a, b in (x.split(":") for x in s.split(","))}
    except ValueError:
        raise Fail(f"--conv-per-len {s!r}: expected L:nats,L:nats,...")


def ConvAt(conv: dict[int, float], ctx: int) -> tuple[int, float]:
    """nats per unit KL at ctx: the listed ctx itself, else the nearest listed ctx (tie: the smaller)."""
    l = min(conv, key=lambda k: (abs(k - ctx), k))
    return l, conv[l]


# Plan // 계획 수립


def ResolveOutRecords(oc_path: Path) -> Path:
    p = Path(oc_path)
    if p.is_dir():
        p = p / "order_correction.json"
    if not p.exists():
        raise Fail(f"--round-from {oc_path}: no order_correction.json")
    return p


def ChildGroups(g: dict[str, Any], split: str) -> list[list[int]]:
    ls = g["layers"]
    if split == "singles":
        return [[l] for l in ls]
    h = math.ceil(len(ls) / 2)
    return [ls[:h], ls[h:]]


def WriteQueue(path: Path, plan: dict[str, Any], jobs: list[tuple[str, str]], args, plan_path: Path,
                prev: dict[str, Any] | None) -> None:
    devs = [d for d in args.devices.split(",") if d]
    lanes = [int(x) for x in args.lanes.split(",")] if args.lanes else list(range(args.lane_base, args.lane_base + len(devs)))
    if len(lanes) != len(devs) or len(set(lanes)) != len(lanes):
        raise Fail(f"--lanes {lanes} must be distinct, one per device {devs}")
    st = plan["settings"]
    name = args.name or f"gprobe_r{plan['round']}"
    chains: list[list[tuple[str, str]]] = [[] for _ in devs]
    for k, j in enumerate(jobs):  # Round-robin; baseline (if any) is first on device 0 // 라운드 로빈; 기준선(있는 경우)이 device 0의 첫 번째 작업
        chains[k % len(devs)].append(j)
    kvq = st["kvq"]
    kvq_arg = "" if kvq == "none" else f"--kvq {kvq} --kvq-calib {st['kvq_calib']}"
    i0, i1 = st["items"]
    l = ["#!/bin/bash",
         f"# {name}: group probe round {plan['round']} (calib_group_probe.py plan, {plan['generated']}).",
         f"# plan {plan_path}; task {TASK}, ctxs {' '.join(map(str, st['ctxs']))}, items {i0}-{i1}, kvq {kvq}.",
         "# " + "; ".join(f"{d} lane {ln}: " + ", ".join(n for n, _ in ch) for d, ln, ch in zip(devs, lanes, chains)) + ".",
         f"cd {REPO} || exit 1",
         f"PY={args.python}",
         f"RANK={st['rank']}",
         f"Q={args.queue_dir}",
         f"OD={plan['run_dir']}",
         f'KVQ="{kvq_arg}"',
         f'CTXS="{" ".join(map(str, st["ctxs"]))}"',
         "mkdir -p $OD $Q",
         "",
         "job() {  # job NAME LANE DEVICE CONFIG",
         "  local n=$1 lane=$2 dev=$3 cfg=$4",
         f'  echo "[{name} $(date \'+%F %T\')] start $n $OD lane $lane $dev" >> $Q/{name}.log',
         "  $PY -u adaptive_weight/ceiling_eval.py run --out-dir $OD --lane $lane --device $dev --configs $cfg \\",
         f"    --ctxs $CTXS --items {i0} {i1 + 1} --tasks {TASK} --tag {st['tag']} --rank-json $RANK $KVQ"
         f" > $Q/{name}_$n.log 2>&1",
         "  local rc=$?",
         f'  echo "rc=$rc $(date \'+%F %T\')" > $Q/{name}_$n.done',
         f'  echo "[{name} $(date \'+%F %T\')] end $n rc=$rc" >> $Q/{name}.log',
         "}",
         "",
         f'echo "[{name} $(date \'+%F %T\')] {name} start OD=$OD" >> $Q/{name}.log',
         ""]
    pids = []
    for k, (d, ln, ch) in enumerate(zip(devs, lanes, chains)):
        if not ch:
            continue
        l.append("(")
        l.append(f'  {{ echo "[{name} $(date \'+%F %T\')] {d} chain; GPU processes:"; rocm-smi --showpids 2>&1; }} >> $Q/{name}.log')
        for n, spec in ch:
            l.append(f"  job {n} {ln} {d} {spec}")
        l.append(") &")
        l.append(f"P{k}=$!")
        pids.append(f"$P{k}")
        if k == 0 and len([c for c in chains if c]) > 1:
            l.append("sleep 10  # first lane writes settings.json first")
    l.append("wait " + " ".join(pids))
    l.append("")
    if args.conv_per_len:
        recs = [*(prev or {}).get("inputs", {}).get("records_args", []), "$OD"]
        aout = f"{plan['run_dir']}/analyze_r{plan['round']}"
        l += ["{",
              "  r=0",
              f"  $PY -u adaptive_weight/calib_group_probe.py analyze --plan {plan_path} --records {' '.join(recs)} \\",
              f"    --conv-per-len {args.conv_per_len} --ratio {args.ratio} --out {aout} || r=1",
              "  echo \"rc=$r $(date '+%F %T')\" > $Q/" + f"{name}_summary.done",
              f"}} > $Q/{name}_summary.log 2>&1"]
    else:
        l.append("# no --conv-per-len given to plan: run calib_group_probe.py analyze by hand.")
    l.append(f'echo "[{name} $(date \'+%F %T\')] all done" >> $Q/{name}.log')
    path.write_text("\n".join(l) + "\n")
    path.chmod(0o755)


def CmdPlan(args) -> int:
    out: Path = args.out
    if args.round_from:
        ocp = ResolveOutRecords(args.round_from)
        oc = json.loads(ocp.read_text())
        plans = oc["inputs"]["plans"]
        prev_plan = json.loads(Path(plans[-1]).read_text())
        # The analyze run may have merged several plan files; take the union of their groups // analyze 실행이 여러 계획 파일을 병합했을 수 있으므로 그룹의 합집합을 사용
        groups = MergePlans([json.loads(Path(p).read_text()) for p in plans], plans)["groups"]
        st = dict(prev_plan["settings"])
        for k, v in (("rank", args.rank), ("ctxs", args.ctxs), ("items", args.items), ("kvq", args.kvq),
                     ("kvq_calib", args.kvq_calib), ("tag", args.tag), ("group_size", args.group_size)):
            if v is None:
                continue
            v2 = {"rank": str(Path(v).resolve()), "ctxs": ParseCtxs(v) if k == "ctxs" else v, "items": ParseItems(v) if k == "items" else v}.get(k, v)
            if v2 != st[k]:
                raise Fail(f"--{k.replace('_', '-')} {v} differs from the previous round ({st[k]}); settings are fixed across rounds")
        rank = LoadRank(Path(st["rank"]))
        rnd = max(g["round"] for g in groups) + 1
        st["split"] = args.split
        by_id = {g["id"]: g for g in groups}
        have = {g["cfg"] for g in groups}
        new: list[dict[str, Any]] = []
        for gid in oc["split_next"]:
            if gid not in by_id:
                raise Fail(f"split_next group {gid} not in plans {plans}")
            parent = by_id[gid]
            if any(g["parent"] == gid for g in groups):
                raise Fail(f"group {gid} already has measured sub-groups")
            for k, ls in enumerate(ChildGroups(parent, args.split), 1):
                cfg = BitsFor(ls, rank["n_layers"])
                if cfg in have:
                    print(f"[plan] skip {gid}.{k} layers {ls}: config already in the plan", flush=True)
                    continue
                have.add(cfg)
                new.append({"id": f"{gid}.{k}", "layers": ls, "n": len(ls), "bits": f"bits:{cfg}", "cfg": cfg,
                            "kl_sum": sum(rank["kl"][l] for l in ls), "parent": gid, "round": rnd})
        groups = groups + new
        jobs = [(g["id"], g["bits"]) for g in new]
        base = prev_plan["baseline"]
        prev = {"inputs": {"records_args": oc["inputs"]["records_args"]}}
        if args.conv_per_len is None:
            args.conv_per_len = oc["settings"]["conv_per_len"]
        if args.ratio is None:
            args.ratio = oc["settings"]["ratio"]
    else:
        if not args.rank:
            raise Fail("round 1 needs --rank (or give --round-from)")
        rank = LoadRank(args.rank)
        gs = args.group_size or 4
        if gs < 1:
            raise Fail("--group-size must be >= 1")
        kvq = args.kvq or "nuq4-o1"
        st = {"rank": str(Path(args.rank).resolve()), "ctxs": ParseCtxs(args.ctxs or "2048"), "items": ParseItems(args.items or "0-399"),
              "kvq": kvq, "kvq_calib": (args.kvq_calib or KVQ_CALIB_DEFAULT) if kvq != "none" else None,
              "tag": args.tag or "843", "group_size": gs, "split": args.split, "task": TASK}
        rnd = 1
        n = rank["n_layers"]
        o = rank["order"]
        base = {"id": "base", "layers": [], "bits": f"bits:{'8' * n}", "cfg": "8" * n}
        groups = []
        for k in range(0, n, gs):
            ls = o[k:k + gs]
            cfg = BitsFor(ls, n)
            groups.append({"id": f"g{k // gs + 1:02d}", "layers": ls, "n": len(ls), "bits": f"bits:{cfg}", "cfg": cfg,
                           "kl_sum": sum(rank["kl"][l] for l in ls), "parent": None, "round": 1})
        jobs = [("base", base["bits"])] + [(g["id"], g["bits"]) for g in groups]
        prev = None
        if args.ratio is None:
            args.ratio = 3.0
    out.mkdir(parents=True, exist_ok=True)
    plan_path = (out / "plan.json").resolve()
    run_dir = args.run_dir or f"results/{Now()}_group_probe_r{rnd}"
    plan = {"generated": Now(), "round": rnd, "settings": st, "n_layers": rank["n_layers"], "base_order": rank["order"],
            "baseline": base, "groups": groups, "run_dir": run_dir, "new_jobs": [j[0] for j in jobs],
            "round_from": str(args.round_from) if args.round_from else None}
    plan_path.write_text(json.dumps(plan, indent=1) + "\n")
    if jobs:
        qp = out / f"{args.name or f'gprobe_r{rnd}'}.sh"
        WriteQueue(qp, plan, jobs, args, plan_path, prev)
        print(f"[plan] round {rnd}: {len(jobs)} configs -> {plan_path}, {qp}", flush=True)
    else:
        print(f"[plan] round {rnd}: nothing to measure (split_next empty or all configs measured); wrote {plan_path}",
              flush=True)
    return 0


# Analyze // 분석


def MergePlans(plans: list[dict[str, Any]], paths: list[str]) -> dict[str, Any]:
    p0 = plans[0]
    keys = ("rank", "ctxs", "items", "kvq", "tag", "task")
    groups: dict[str, dict[str, Any]] = {}
    for p, path in zip(plans, paths):
        if any(p["settings"][k] != p0["settings"][k] for k in keys) or p["baseline"]["cfg"] != p0["baseline"]["cfg"]:
            raise Fail(f"plan {path}: settings or baseline differ from {paths[0]}")
        for g in p["groups"]:
            if g["id"] in groups and groups[g["id"]] != g:
                raise Fail(f"plan {path}: group {g['id']} defined differently in another plan")
            groups[g["id"]] = g
    cfgs: dict[str, str] = {}
    for g in groups.values():
        if g["cfg"] in cfgs or g["cfg"] == p0["baseline"]["cfg"]:
            raise Fail(f"groups {g['id']} and {cfgs.get(g['cfg'], 'base')} share config {g['bits']}")
        cfgs[g["cfg"]] = g["id"]
    return {"settings": p0["settings"], "baseline": p0["baseline"], "n_layers": p0["n_layers"],
            "base_order": p0["base_order"], "groups": sorted(groups.values(), key=lambda g: (g["round"], g["id"]))}


def LoadRecords(args_records: list[str]) -> tuple[list[str], dict[tuple, dict[str, Any]]]:
    files: list[Path] = []
    for a in args_records:
        p = Path(a)
        if p.is_dir():
            fs = sorted(p.glob("records_lane*.jsonl"))
            if not fs:
                raise Fail(f"--records {a}: no records_lane*.jsonl")
            files += fs
        elif p.is_file():
            files.append(p)
        else:
            raise Fail(f"--records {a}: not found")
    files = list(dict.fromkeys(f.resolve() for f in files))  # A dir given twice is read once // 두 번 지정된 디렉토리는 한 번만 읽음
    recs: dict[tuple, dict[str, Any]] = {}
    where: dict[tuple, str] = {}
    for f in files:
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                raise Fail(f"{f}:{ln}: not valid JSON (torn line of a run still writing?)")
            k = RecKey(r)
            if k in recs:
                raise Fail(f"duplicate record {k} in {where[k]} and {f}:{ln}")
            recs[k], where[k] = r, f"{f}:{ln}"
    return [str(f) for f in files], recs


def CmdAnalyze(args) -> int:
    import numpy as np

    plan_paths = [str(Path(p).resolve()) for p in args.plan]
    plan_data = MergePlans([json.loads(Path(p).read_text()) for p in plan_paths], plan_paths)
    st, base, groups = plan_data["settings"], plan_data["baseline"], plan_data["groups"]
    n_layers, order = plan_data["n_layers"], plan_data["base_order"]
    conv = ParseConv(args.conv_per_len)
    ctxs, (i0, i1), kvq, tag = st["ctxs"], st["items"], st["kvq"], st["tag"]
    rank = LoadRank(Path(st["rank"]))
    if rank["order"] != order:
        raise Fail(f"rank file {st['rank']} demote_order changed since the plan was made")
    covered = sorted(l for g in groups if g["round"] == 1 for l in g["layers"])
    if covered != list(range(n_layers)):
        raise Fail("round-1 groups do not cover every layer exactly once; give the round-1 plan")

    files, recs = LoadRecords(args.records)
    by_cfg = {g["cfg"]: g["id"] for g in groups}
    by_cfg[base["cfg"]] = "base"
    cells: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    bad: list[str] = []
    for k, r in recs.items():
        task, ctx, rtag, cfg, rkvq, item = k
        why = ("task" if task != TASK else "tag" if rtag != tag else "kvq" if rkvq != kvq else
               "ctx" if ctx not in ctxs else "item" if not i0 <= item <= i1 else "cfg" if cfg not in by_cfg else None)
        if why:
            bad.append(f"{why}: task={task} ctx={ctx} tag={rtag} kvq={rkvq} item={item} cfg={cfg}")
            continue
        cells.setdefault((by_cfg[cfg], ctx), {})[item] = r
    if bad:
        raise Fail(f"{len(bad)} records not in the plan (task {TASK}, tag {tag}, kvq {kvq}, ctxs {ctxs}, items "
                   f"{i0}-{i1}, cfg = baseline or a plan group), e.g.\n  " + "\n  ".join(bad[:10]))
    miss_b = [c for c in ctxs if not cells.get(("base", c))]
    if miss_b:
        raise Fail(f"no baseline records ({base['bits']}, kvq {kvq}) at ctx {miss_b}")
    miss = [f"{g['id']}@{c}" for g in groups for c in ctxs if not cells.get((g["id"], c))]
    if miss:
        raise Fail(f"no records for planned group(s) {miss}")
    n_items: dict[int, int] = {}
    for c in ctxs:
        bi = set(cells[("base", c)])
        for g in groups:
            gi = set(cells[(g["id"], c)])
            if gi != bi:
                raise Fail(f"ctx {c}: group {g['id']} items unpaired with baseline: only group "
                           f"{sorted(gi - bi)[:10]}, only baseline {sorted(bi - gi)[:10]}")
        n_items[c] = len(bi)
        if len(bi) != i1 - i0 + 1:
            print(f"[warn] ctx {c}: {len(bi)} paired items, plan has {i1 - i0 + 1}", file=sys.stderr, flush=True)

    # Per-record metric values, loudly failing on missing fields // 레코드별 지표 값, 누락된 필드가 있으면 즉시 오류 발생
    f1_ok = all("n_distractor_names" in r and "n_found" in r for r in recs.values())
    metrics = [m for m in METRICS if m != "f1" or f1_ok]

    def Vals(r: dict[str, Any]) -> dict[str, float]:
        fe = Feats(r)
        v = {}
        for m in metrics:
            x = fe[m] if METRICS[m][0] == "feats" else (Mval(r, m) if r.get(m, 0) is not None else None)
            if x is None:
                raise Fail(f"record ctx={r['ctx']} cfg={r['cfg']} item={r['item']}: {m} is missing")
            v[m] = float(x)
        return v

    val_vec = {k: {i: Vals(r) for i, r in d.items()} for k, d in cells.items()}
    b = args.boot
    idx = {c: np.random.default_rng(c).integers(0, n_items[c], size=(b, n_items[c])) for c in ctxs}
    items = {c: sorted(cells[("base", c)]) for c in ctxs}
    conv_used = {c: ConvAt(conv, c) for c in ctxs}
    conv_pool = sum(conv_used[c][1] for c in ctxs) / len(ctxs)

    def Flag(s: dict[str, Any], pred: float) -> str:
        lp, nt, nn, sc = s["lp_sum"], s["new_tokens"], s["n_names"], s["score"]
        if lp["ci95"][1] < 0 and -lp["diff"] >= args.ratio * pred:
            return "expensive"
        if nt["ci95"][1] < 0 and nn["ci95"][1] < 0:
            return "early_stop"
        if lp["ci95"][1] >= 0 and sc["ci95"][1] >= 0:
            return "cheap"
        return "as_kl"

    grp_tbl: dict[str, dict[str, Any]] = {}
    for g in groups:
        per_ctx: dict[str, Any] = {}
        pooled: dict[str, Any] = {}
        bms: dict[str, list] = {m: [] for m in metrics}
        for c in ctxs:
            e: dict[str, Any] = {"n": n_items[c], "conv_ctx": conv_used[c][0], "conv": conv_used[c][1],
                                 "pred_loss": g["kl_sum"] * conv_used[c][1]}
            for m in metrics:
                va = np.array([val_vec[(g["id"], c)][i][m] for i in items[c]])
                vb = np.array([val_vec[("base", c)][i][m] for i in items[c]])
                d = va - vb
                lo, hi = BootCi(list(d), b=b, seed=c)
                bms[m].append(d[idx[c]].mean(axis=1))
                e[m] = {"mean_group": float(va.mean()), "mean_base": float(vb.mean()), "diff": float(d.mean()),
                        "ci95": [lo, hi]}
            e["flag"] = Flag(e, e["pred_loss"])
            per_ctx[str(c)] = e
        for m in metrics:
            bm = sum(bms[m]) / len(ctxs)
            pooled[m] = {"diff": sum(per_ctx[str(c)][m]["diff"] for c in ctxs) / len(ctxs),
                         "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
            if len(ctxs) == 1:  # Identical draws; keep boot_ci's numbers exactly // 동일한 추출; boot_ci의 수치를 그대로 유지
                pooled[m]["ci95"] = per_ctx[str(ctxs[0])][m]["ci95"]
        pred = g["kl_sum"] * conv_pool
        pooled["pred_loss"] = pred
        pooled["lp_loss"] = -pooled["lp_sum"]["diff"]
        grp_tbl[g["id"]] = dict(g, pooled=pooled, per_ctx=per_ctx, flag=Flag(pooled, pred))

    kids: dict[str, list[str]] = {}
    for g in groups:
        if g["parent"]:
            kids.setdefault(g["parent"], []).append(g["id"])
    split_next = [gid for gid, g in grp_tbl.items() if g["flag"] in FLAGGED and g["n"] > 1 and gid not in kids]

    # Layer -> deciding group: walk down from the round-1 group; stop where the group has no measured // 층 -> 결정 그룹: 라운드 1 그룹부터 내려가며 측정된 하위 그룹이 없거나
    # sub-groups, or is flagged while all its sub-groups are unflagged (layers keep the parent's flag) // 본인이 플래그되고 모든 하위 그룹이 미플래그인 지점에서 멈춤(층은 부모 플래그 유지)
    decide: dict[int, str] = {}
    for g0 in (g for g in groups if g["round"] == 1):
        for l in g0["layers"]:
            cur = g0["id"]
            while True:
                ch = kids.get(cur, [])
                if not ch or (grp_tbl[cur]["flag"] in FLAGGED and all(grp_tbl[k]["flag"] not in FLAGGED for k in ch)):
                    break
                nxt = [k for k in ch if l in grp_tbl[k]["layers"]]
                if not nxt:
                    break
                cur = min(nxt, key=lambda k: (grp_tbl[k]["n"], -grp_tbl[k]["round"]))
            decide[l] = cur
    pos = {l: k for k, l in enumerate(order)}
    layer_flag = {l: grp_tbl[decide[l]]["flag"] for l in order}
    by = {f: [l for l in order if layer_flag[l] == f] for f in ("cheap", "as_kl", "early_stop", "expensive")}
    by["expensive"].sort(key=lambda l: (grp_tbl[decide[l]]["pooled"]["lp_loss"], pos[l]))
    corrected = by["cheap"] + by["as_kl"] + by["early_stop"] + by["expensive"]
    assert sorted(corrected) == list(range(n_layers))

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    metric_map = {"generated": Now(), "base_order": order, "corrected_order": corrected, "front": by["cheap"],
         "back_early_stop": by["early_stop"], "back_expensive": by["expensive"], "exclude": [],
         "layers": {str(l): {"flag": layer_flag[l], "group": decide[l]} for l in order},
         "split_next": split_next, "groups": list(grp_tbl.values()), "baseline": base,
         "n_items": {str(c): n_items[c] for c in ctxs}, "metrics": metrics,
         "settings": {**st, "conv_per_len": args.conv_per_len, "conv_used": {str(c): list(v) for c, v in conv_used.items()},
                      "conv_pooled": conv_pool, "ratio": args.ratio, "boot": b, "pool": "equal weight over ctxs",
                      "diff": "group - baseline"},
         "inputs": {"plans": plan_paths, "records_args": [str(Path(a).resolve()) for a in args.records],
                    "record_files": [str(Path(f).resolve()) for f in files], "rank": st["rank"]}}
    (out / "order_correction.json").write_text(json.dumps(metric_map, indent=1) + "\n")

    def Fm(e: dict[str, Any], m: str) -> str:
        if m not in e:
            return "-"
        sc, nd = METRICS[m][1], METRICS[m][2]
        x = e[m]
        return f"{sc * x['diff']:+.{nd}f} [{sc * x['ci95'][0]:+.{nd}f}, {sc * x['ci95'][1]:+.{nd}f}]"

    hdr = ["| group | layers | KL sum | pred loss | lp_sum diff [95% CI] | new_tokens diff | names diff | "
           "score diff (pp) | flag |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]

    def Row(g: dict[str, Any], e: dict[str, Any], pred: float, fl: str) -> str:
        return (f"| {g['id']} | {','.join(map(str, g['layers']))} | {g['kl_sum']:.5f} | {pred:.3f} | {Fm(e, 'lp_sum')} | "
                f"{Fm(e, 'new_tokens')} | {Fm(e, 'n_names')} | {Fm(e, 'score')} | {fl} |")

    l_md = ["# Group probe correction", "",
           f"Generated {metric_map['generated']}. Task {TASK}, kvq {kvq}, ctxs {ctxs}, items {i0}-{i1} "
           f"(paired n per ctx: {', '.join(f'{c}: {n_items[c]}' for c in ctxs)}). diff = group − baseline "
           f"(`{base['bits']}`); 95% CI paired bootstrap over items ({b}, seed = ctx); pooled = equal-weight mean over ctxs. "
           f"pred loss = KL sum × conv (`{args.conv_per_len}`, nearest listed ctx; pooled conv {conv_pool:g}). "
           f"expensive: lp_sum CI < 0 and loss ≥ {args.ratio:g} × pred; early_stop: new_tokens and names CI < 0; "
           "cheap: lp_sum and score CI upper ≥ 0.", "",
           f"- base_order: {order}", f"- corrected_order: {corrected}", f"- front (cheap): {by['cheap']}",
           f"- back_early_stop: {by['early_stop']}", f"- back_expensive: {by['expensive']}",
           f"- split_next: {split_next}", "", "## Pooled", ""] + hdr
    for g in grp_tbl.values():
        l_md.append(Row(g, g["pooled"], g["pooled"]["pred_loss"], g["flag"]))
    for c in ctxs:
        l_md += ["", f"## ctx {c} (n = {n_items[c]}, conv {conv_used[c][1]:g} from {conv_used[c][0]})", ""] + hdr
        for g in grp_tbl.values():
            e = g["per_ctx"][str(c)]
            l_md.append(Row(g, e, e["pred_loss"], e["flag"]))
    (out / "summary.md").write_text("\n".join(l_md) + "\n")
    print("\n".join(l_md), flush=True)
    print(f"\n[analyze] wrote {out / 'order_correction.json'} {out / 'summary.md'}", flush=True)
    return 0


# Main // 메인 진입점


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="write plan.json and a queue script (round 1, or sub-groups with --round-from)")
    p.add_argument("--rank", type=Path, default=None, help="layer rank summary.json (demote_order, per_layer kl)")
    p.add_argument("--group-size", type=int, default=None, help="round 1 group size (default 4)")
    p.add_argument("--ctxs", default=None, help="comma-separated (default 2048)")
    p.add_argument("--items", default=None, help="S-E inclusive (default 0-399)")
    p.add_argument("--kvq", default=None, help="kv_quant_sim spec for baseline and groups (default nuq4-o1; 'none' = off)")
    p.add_argument("--kvq-calib", default=None, help=f"default {KVQ_CALIB_DEFAULT}")
    p.add_argument("--tag", default=None, help="nested checkpoint tag for ceiling_eval.py (default 843)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round-from", type=Path, default=None, help="previous analyze --out dir or its order_correction.json")
    p.add_argument("--split", choices=["halves", "singles"], default="halves")
    p.add_argument("--devices", default="cuda:0,cuda:1", help="comma-separated; one chain of jobs per device")
    p.add_argument("--lanes", default=None, help="comma-separated lane per device (default lane-base, lane-base+1, ...)")
    p.add_argument("--lane-base", type=int, default=0)
    p.add_argument("--run-dir", default=None, help="records dir for this round (default results/<TS>_group_probe_r<N>)")
    p.add_argument("--queue-dir", default="results/_queue", help="logs and .done files")
    p.add_argument("--name", default=None, help="script / log basename (default gprobe_r<N>)")
    p.add_argument("--python", default=PY_DEFAULT)
    p.add_argument("--conv-per-len", default=None,
                   help="if given (or inherited from --round-from), the script runs analyze after the jobs")
    p.add_argument("--ratio", type=float, default=None, help="passed to analyze in the script (default 3.0 / inherited)")

    p = sub.add_parser("analyze", help="paired stats per group, flags, order_correction.json")
    p.add_argument("--plan", nargs="+", required=True, help="plan.json file(s); later rounds' plans contain earlier groups")
    p.add_argument("--records", nargs="+", required=True, help="run dirs (records_lane*.jsonl) or record files")
    p.add_argument("--conv-per-len", required=True, help='nats of lp_sum per unit KL by ctx, e.g. "4096:20,8192:67"')
    p.add_argument("--ratio", type=float, default=3.0)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    return {"plan": CmdPlan, "analyze": CmdAnalyze}[args.cmd](args)


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
