#!/usr/bin/env python3
"""Closed-loop eval of "decode keeps the calib-table top-N layers at 8 bit" (step35). Nested Qwen3-8B (843), KV bf16
(PreallocCache, as step29), no budget / arena. Greedy, one token at a time through the decode path.

Items, prompts, max_new_tokens and scoring are step29's (results/20261126T144001Z_token_axis_closed,
token_axis_closed.py): token_axis_probe.build_items, token_axis_closed.gold_for / Closed.generate / Closed.gold_lp,
nested_longctx_eval.score (vt), longbench_eval.score_item (hotpotqa_e). Tasks: vt 4k (items 0-199), vt 16k (0-199),
hotpotqa_e (selection positions 0-299).

Configurations (names as in the summary; step29 policy name in brackets):
  fixed8 [all8]   prefill 8 bit, decode all layers 8 bit
  fixed4 [fixed4] prefill 4 bit (own prefill), decode all layers 4 bit
  tau0   [tau0]   prefill 8 bit, decode all layers 4 bit (no recompute)
  top5 / top10    prefill 8 bit, decode: the layers of calib_top.json top5 / top10 (0-based) read 8 bit, all other
                  layers 4 bit (bench_short_eval.LayerView.set_keep8; no copy)
One 8-bit prefill per item is shared by fixed8 / tau0 / topN (cache cropped back to the prompt before each); the first
output token is the argmax of that prefill's last position. Each config: generate, then the gold-forced lp pass
(step29 order).

Baselines: scores and outputs of fixed8 / fixed4 / tau0 come from the step29 records. Each lane (one GPU) re-runs the
three baselines on the first --baseline-n (20) items of each task to check (a) the output equals the step29 record
and (b) this GPU's ms/token. If any baseline output differs on a task, the lane re-runs the three baselines on all
items of that task (written to baseline_mismatch_lane{L}.json; summarize then uses that lane's rerun as its baseline).

  python topk_closed_eval.py check --out-dir D --device cuda:0 --lane 0 --method top5
  python topk_closed_eval.py run --out-dir D --device cuda:0 --lane 0 --method top5 [--limit 3] [--eta FILE]
  python topk_closed_eval.py summarize --out-dir D [--boot 10000] [--seed 0]

Records: D/records_lane{L}.jsonl, one line per (task, ctx, item, config); present keys are skipped (resumable).
ms/token = sum of synchronized per-token decode forward times / sum of decode tokens (own output tokens - 1; the first
output token comes from the prefill), as step29's ms_per_token.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, Score, StripThink  # noqa: E402
from token_axis_closed import N_LAYERS, Closed, GoldFor  # noqa: E402
from token_axis_probe import BuildItems, G5  # noqa: E402

STEP29 = REPO / "results" / "20261126T144001Z_token_axis_closed"
CALIB_TOP = REPO / "results" / "_queue" / "calib_top.json"
EXPECT = {"top5": [35, 22, 23, 34, 24], "top10": [35, 22, 23, 34, 24, 19, 18, 21, 20, 5]}
TASKS = (("vt", 4096, 200), ("vt", 16384, 200), ("hotpotqa_e", 0, 300))
BASE = ("fixed8", "tau0", "fixed4")
P29 = {"fixed8": "all8", "tau0": "tau0", "fixed4": "fixed4"}
ORDER = ("fixed4", "tau0", "top5", "top10", "fixed8")


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def Kst(ts: float) -> str:
    from zoneinfo import ZoneInfo

    return datetime.fromtimestamp(ts, ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")


def Tkey(task: str, ctx: int) -> str:
    return f"{task}|{ctx}"


def ReadKeep(method: str) -> list[int]:
    d = json.loads(CALIB_TOP.read_text())
    v = [int(x) for x in d[method]]
    assert v == EXPECT[method], f"{CALIB_TOP} {method} = {v}, expected {EXPECT[method]}"
    assert len(set(v)) == len(v) and all(0 <= l < N_LAYERS for l in v)
    return v


def ReadJsonl(paths) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def Step29Records() -> dict[tuple, dict[str, Any]]:
    """(task, ctx, item, config) -> step29 record for the three baselines (kvq none)."""
    inv = {v: k for k, v in P29.items()}
    recs = {}
    for r in ReadJsonl(sorted(STEP29.glob("closed_lane*.jsonl"))):
        if r["policy"] in inv and r.get("kvq", "none") == "none":
            recs[(r["task"], int(r["ctx"]), int(r["item"]), inv[r["policy"]])] = r
    return recs


def LaneRecords(out: Path, lane: int) -> dict[tuple, dict[str, Any]]:
    return {(r["task"], int(r["ctx"]), int(r["item"]), r["config"]): r
            for r in ReadJsonl([out / f"records_lane{lane}.jsonl"])}


def ScoreRec(task: str, it: dict[str, Any], text: str) -> dict[str, Any]:
    """Scoring exactly as token_axis_closed.main (vt: nested_longctx_eval.score + ceiling_eval._prec/_f1;
    hotpotqa_e: longbench_eval.score_item on strip_think(output))."""
    o = StripThink(text)
    rec: dict[str, Any] = {}
    if task == "vt":
        from ceiling_eval import F1, Prec

        sc = Score("vt", it["pr"], o)
        rec.update({"score": sc["score"], "strict": sc["strict"], "n_found": sc["n_found"],
                    "n_distractor_names": sc["n_distractor_names"]})
        rec["precision"], rec["f1"] = round(Prec(rec), 6), round(F1(rec), 6)
    else:
        import longbench_eval as lbe

        rec["score"] = lbe.ScoreItem(task, o, list(it["answers"]))
        rec["f1"] = rec["score"]
    return rec


def LoadItems(tok, task: str, ctx: int, n: int, limit: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    a = argparse.Namespace(task=task, ctx=ctx, items=f"0:{limit or n}", max_new=None)
    return BuildItems(a, tok)


def RunConfig(closed: Closed, cache, n_in: int, L0, mx: int, gold: list[int], c: str, keep: list[int] | None):
    if c == "fixed8":
        closed.view.Set(8)
        mode, tau = "all8", 0.0
    elif c == "tau0":
        closed.view.Set(4)
        mode, tau = "tau", 0.0
    else:
        closed.view.SetKeep8(keep)
        mode, tau = "mixed", 0.0
    y, t = closed.Generate(cache, n_in, L0, mx, mode, tau)
    lp, TL = closed.GoldLp(cache, n_in, L0, gold, mode, tau) if gold else ([], None)
    closed.view.Set(8)
    return y, t, lp, TL


def DecTime(t: dict) -> tuple[float, int]:
    return sum(t["t4"]) + sum(t["t8"]) + sum(t["tsw"]) + sum(t.get("tm", [])), len(t["gap"])


# Check // 점검

def CmdCheck(args) -> int:
    """keep8 = all 36 layers must give the fixed8 decode output, keep8 = [] the tau0 output (step29 records and a fresh
    run), on --n items per task; plus bench_short_eval.check_keep8 (view vs a real demotion) for the method's list."""
    import torch
    from transformers import AutoTokenizer

    from bench_short_eval import LayerView, CheckKeep8
    from kv_prealloc import PreallocCache

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    keep = ReadKeep(args.method)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[tkc check lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    S29 = Step29Records()
    c = Closed(dev, Log)
    c.view = LayerView(c.model)
    res: dict[str, Any] = {"method": args.method, "keep8": keep, "device": str(dev), "items_per_task": args.n,
                           "rows": []}
    ok = True
    for task, ctx, _n in TASKS:
        items, _ = LoadItems(tok, task, ctx, _n, args.n)
        for it in items:
            ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            mx = int(it["max_new"])
            c.view.Set(8)
            cache = PreallocCache(N_LAYERS, n_in + mx + 8)
            L8, _ = c.Prefill(cache, ids)
            ys = {}
            gaps = {}
            for name, kp in (("keep_all36", list(range(N_LAYERS))), ("keep_none", [])):
                c.view.SetKeep8(kp)
                y, t = c.Generate(cache, n_in, L8, mx, "mixed", 0.0)
                c.view.Set(8)
                ys[name], gaps[name] = y, [G5(x) for x in t["gap"]]
            for name, mode in (("fixed8", "all8"), ("tau0", "tau")):
                c.view.Set(8 if name == "fixed8" else 4)
                y, t = c.Generate(cache, n_in, L8, mx, mode, 0.0)
                c.view.Set(8)
                ys[name], gaps[name] = y, [G5(x) for x in t["gap"]]
            r8, r0 = S29[(task, ctx, it["item"], "fixed8")], S29[(task, ctx, it["item"], "tau0")]
            row = {"task": task, "ctx": ctx, "item": it["item"], "n_in": n_in,
                   "all36_eq_fixed8_fresh": ys["keep_all36"] == ys["fixed8"],
                   "all36_eq_fixed8_step29": ys["keep_all36"] == r8["y"],
                   "all36_gap_eq_step29": gaps["keep_all36"] == r8["gap"],
                   "none_eq_tau0_fresh": ys["keep_none"] == ys["tau0"],
                   "none_eq_tau0_step29": ys["keep_none"] == r0["y"],
                   "none_gap_eq_step29": gaps["keep_none"] == r0["gap"],
                   "fresh_fixed8_eq_step29": ys["fixed8"] == r8["y"], "fresh_tau0_eq_step29": ys["tau0"] == r0["y"]}
            ok &= all(v for k, v in row.items() if k.endswith(("step29", "fresh")))
            res["rows"].append(row)
            Log(str(row))
            del cache, ids, L8
    ids = tok(LoadItems(tok, "vt", 4096, 1, 1)[0][0]["prompt"], return_tensors="pt", add_special_tokens=False)
    res["view_vs_real"] = CheckKeep8(c, {k: v.to(dev) for k, v in ids.items()}, keep, Log)
    ok &= res["view_vs_real"]["view_vs_real_maxabs"] == 0.0
    res["all_ok"] = bool(ok)
    res["t"] = Now()
    (out / f"keep8_check_lane{args.lane}.json").write_text(json.dumps(res, indent=2) + "\n")
    Log(f"all_ok={ok}")
    return 0 if ok else 1


# Run // 실행

def WriteEta(args, out: Path, plan: list[tuple], t_start: float, measured: dict) -> None:
    """plan: [(task, ctx, kind A/B, items left)]; measured: (task|ctx, kind) -> [item seconds]. Unmeasured kinds use
    step29-derived estimates scaled by the measured / estimated ratio of this run."""
    if args.eta is None:
        return
    est = args._est
    num = sum(sum(v) for k, v in measured.items())
    den = sum(est[k] * len(v) for k, v in measured.items() if k in est)
    ratio = num / den if den > 0 else 1.0
    s = 0.0
    l = [f"lane {args.lane} {args.method} {args.device}: updated {Kst(time.time())}, started {Kst(t_start)}, "
         f"measured/estimate ratio {ratio:.2f}"]
    for task, ctx, kind, left in plan:
        k = (Tkey(task, ctx), kind)
        v = measured.get(k)
        per = (sum(v) / len(v)) if v else est.get(k, 0.0) * ratio
        s += left * per
        l.append(f"  {Tkey(task, ctx)} {kind}: {left} items left, {per:.2f} s/item ({'measured' if v else 'estimate'})")
    l.append(f"lane {args.lane} projected finish {Kst(time.time() + s)}")
    Path(args.eta).write_text("\n".join(l) + "\n")
    if args.eta_all:
        parts = []
        for p in sorted(Path(args.eta).parent.glob(Path(args.eta).name.replace(f"lane{args.lane}", "lane*"))):
            parts.append(p.read_text())
        Path(args.eta_all).write_text(f"step35 ETA (summarize runs after both lanes, < 1 min)\n" + "\n".join(parts))


def Estimates(S29: dict, keep_n: int) -> dict[tuple, float]:
    """Per-item seconds from step29 timings: B = 8-bit prefill + topN (generate + lp, interpolated tau0 -> fixed8 by
    the share of 8-bit layers), A = B + fixed8 + tau0 + fixed4 (incl. its prefill); +0.1 s per item overhead."""
    import numpy as np

    out = {}
    for task, ctx, _n in TASKS:
        g = {}
        for c in BASE:
            rr = [r for (t, x, _i, cc), r in S29.items() if t == task and x == ctx and cc == c]
            g[c] = {"pre": float(np.mean([r["times"]["prefill_s"] for r in rr])),
                    "dec": float(np.mean([r["times"]["decode_wall_s"] + r["times"]["lp"]["t4_s"]
                                          + r["times"]["lp"]["t8_s"] for r in rr]))}
        top = g["tau0"]["dec"] + (g["fixed8"]["dec"] - g["tau0"]["dec"]) * keep_n / N_LAYERS
        b = g["fixed8"]["pre"] + top + 0.1
        out[(Tkey(task, ctx), "B")] = b
        out[(Tkey(task, ctx), "A")] = b + g["fixed8"]["dec"] + g["tau0"]["dec"] + g["fixed4"]["pre"] + g["fixed4"]["dec"]
    return out


def BaselineMismatch(recs: dict, S29: dict, task: str, ctx: int, n: int) -> dict[str, Any]:
    rows = {c: [] for c in BASE}
    for i in range(n):
        for c in BASE:
            r = recs.get((task, ctx, i, c))
            if r is not None:
                rows[c].append(r["y"] == S29[(task, ctx, i, c)]["y"])
    return {c: {"n": len(v), "eq": int(sum(v))} for c, v in rows.items()}


def CmdRun(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from bench_short_eval import LayerView
    from kv_prealloc import PreallocCache

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    keep = ReadKeep(args.method)
    lane = args.lane

    def Log(msg: str) -> None:
        print(f"[tkc lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    S29 = Step29Records()
    args._est = Estimates(S29, len(keep))
    sp = out / "settings.json"
    sett = json.loads(sp.read_text()) if sp.exists() else {}
    sett.setdefault("lanes", {})[str(lane)] = {"method": args.method, "keep8": keep, "device": str(dev)}
    sett.update({"ckpt": str(CKPT["843"]), "kv": "bf16 PreallocCache (as step29, kvq none)", "step29": str(STEP29),
                 "calib_top": str(CALIB_TOP), "tasks": [list(t) for t in TASKS], "baseline_n": args.baseline_n,
                 "configs": {"fixed8": "step29 all8", "tau0": "step29 tau0", "fixed4": "step29 fixed4",
                             "topN": "prefill 8 bit; decode keep8 layers 8 bit, others 4 bit (LayerView.set_keep8)"},
                 "order_per_item": "8-bit prefill; fixed8, tau0, topN (each generate then gold lp); fixed4 (own "
                                   "prefill) last"})
    sp.write_text(json.dumps(sett, indent=2) + "\n")
    mpath = out / f"baseline_mismatch_lane{lane}.json"
    mism = json.loads(mpath.read_text()) if mpath.exists() else {}
    recs = LaneRecords(out, lane)
    tasks = [t for t in TASKS if not args.tasks or Tkey(t[0], t[1]) in args.tasks.split(",")]
    closed = None
    app = Appender(out / f"records_lane{lane}.jsonl")
    t_start = time.perf_counter()
    t_wall0 = time.time()
    measured: dict[tuple, list[float]] = {}
    loaded = {}

    def PlanLeft() -> list[tuple]:
        p = []
        for task, ctx, n in tasks:
            n_ = min(n, args.limit) if args.limit else n
            nb = n_ if Tkey(task, ctx) in mism else min(args.baseline_n, n_)
            la = sum(1 for i in range(nb) if any((task, ctx, i, c) not in recs for c in BASE + (args.method,)))
            lb = sum(1 for i in range(nb, n_) if (task, ctx, i, args.method) not in recs)
            p += [(task, ctx, "A", la), (task, ctx, "B", lb)]
        return p

    WriteEta(args, out, PlanLeft(), t_wall0, measured)
    for task, ctx, n in tasks:
        tk = Tkey(task, ctx)
        n_ = min(n, args.limit) if args.limit else n
        items, ts = LoadItems(tok, task, ctx, n, n_)
        sett = json.loads(sp.read_text())
        sett.setdefault("task_settings", {})[tk] = ts
        sp.write_text(json.dumps(sett, indent=2) + "\n")
        for phase in ("A", "B"):
            if phase == "B" and not args.limit and tk not in mism:
                st = BaselineMismatch(recs, S29, task, ctx, min(args.baseline_n, n_))
                if any(v["eq"] != v["n"] for v in st.values()):
                    mism[tk] = {"first_n": st, "t": Now(), "action": "baselines re-run on all items of this task"}
                    mpath.write_text(json.dumps(mism, indent=2) + "\n")
                    Log(f"[baseline mismatch] {tk} {st}: re-running baselines on all items")
                else:
                    Log(f"[baseline check] {tk} first {args.baseline_n}: {st}")
            nb = n_ if tk in mism else min(args.baseline_n, n_)
            sub = items[:nb] if phase == "A" else items[nb:]
            for it in sub:
                i = it["item"]
                want = [args.method] + (list(BASE) if (phase == "A" or tk in mism) else [])
                need = [c for c in want if (task, ctx, i, c) not in recs]
                if not need:
                    continue
                if closed is None:
                    closed = Closed(dev, Log)
                    closed.view = LayerView(closed.model)
                kind = "A" if any(c in BASE for c in need) else "B"
                t_it = time.perf_counter()
                res: dict[str, dict] = {}
                try:
                    closed.view.Set(8)
                    sha = hashlib.sha1(it["prompt"].encode()).hexdigest()[:16]
                    ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
                    ids = {k: v.to(dev) for k, v in ids.items()}
                    n_in = int(ids["input_ids"].shape[1])
                    mx = int(it["max_new"])
                    gold, m_lp, _name_tok, _gt = GoldFor(task, tok, it)
                    cache = PreallocCache(N_LAYERS, n_in + max(mx, len(gold)) + 8)
                    if any(c != "fixed4" for c in need):
                        L8, pre8 = closed.Prefill(cache, ids)
                        for c in ("fixed8", "tau0", args.method):
                            if c in need:
                                y, timings, lp, TL = RunConfig(closed, cache, n_in, L8, mx, gold, c, keep)
                                res[c] = {"y": y, "T": timings, "lp": lp, "pre": pre8}
                        del L8
                    if "fixed4" in need:
                        closed.view.Set(4)
                        L4, pre4 = closed.Prefill(cache, ids)
                        y, timings = closed.Generate(cache, n_in, L4, mx, "all4", 0.0)
                        lp, _TL = closed.GoldLp(cache, n_in, L4, gold, "all4", 0.0) if gold else ([], None)
                        closed.view.Set(8)
                        res["fixed4"] = {"y": y, "T": timings, "lp": lp, "pre": pre4}
                        del L4
                    del cache, ids
                except torch.OutOfMemoryError as e:
                    closed.view.Set(8)
                    with (out / f"errors_lane{lane}.jsonl").open("a") as f:
                        f.write(json.dumps({"task": task, "ctx": ctx, "item": i, "error": f"OOM: {str(e)[:200]}",
                                            "t": Now()}) + "\n")
                    Log(f"OOM {tk} item {i}")
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                item_s = time.perf_counter() - t_it
                r8 = S29[(task, ctx, i, "fixed8")]
                for c in [x for x in ("fixed8", "tau0", "fixed4", args.method) if x in res]:
                    r = res[c]
                    y, timings, lp = r["y"], r["T"], r["lp"]
                    text = tok.decode(y, skip_special_tokens=True)
                    dt, nd = DecTime(timings)
                    pref = 0
                    while pref < min(len(y), len(r8["y"])) and y[pref] == r8["y"][pref]:
                        pref += 1
                    rec: dict[str, Any] = {"task": task, "ctx": ctx, "item": i, "config": c, "method": args.method,
                                           "prompt_sha1": sha, "prompt_sha1_eq_step29": sha == r8["prompt_sha1"],
                                           "n_in": n_in, "output": text, "y": y, "n_tok": len(y),
                                           "n_decode": max(0, len(y) - 1), "eos_end": bool(y and y[-1] in closed.eos)}
                    if c == args.method:
                        rec["keep8"] = keep
                    for kk in ("idx", "_id", "length", "truncated"):
                        if kk in it:
                            rec[kk] = it[kk]
                    rec.update(ScoreRec(task, it, text))
                    s = sum(lp[:m_lp])
                    rec.update({"n_gold_tok": m_lp, "lp_tok": [round(x, 4) for x in lp],
                                "lp_sum": round(s, 4) if lp else None})
                    rec.update({"eq_step29_fixed8": y == r8["y"], "prefix_eq_step29_fixed8": pref,
                                "n_tok_step29_fixed8": len(r8["y"])})
                    if c in BASE:
                        r29 = S29[(task, ctx, i, c)]
                        rec.update({"eq_step29": y == r29["y"], "lp_tok_eq_step29": rec["lp_tok"] == r29["lp_tok"],
                                    "score_eq_step29": rec["score"] == r29["score"]})
                    rec.update({"decode_s": round(dt, 6), "decode_steps": nd, "decode_wall_s": round(timings["wall"], 6),
                                "ms_per_tok": round(1e3 * dt / nd, 4) if nd else None,
                                "prefill_s": round(r["pre"], 6), "item_s": round(item_s, 4), "item_kind": kind,
                                "gap": [G5(x) for x in timings["gap"]], "lane": lane, "device": str(dev), "t": Now()})
                    app.Write(rec)
                    recs[(task, ctx, i, c)] = rec
                measured.setdefault((tk, kind), []).append(item_s)
                k_all = len(measured.get((tk, "A"), [])) + len(measured.get((tk, "B"), []))
                if k_all <= 3 or k_all % 20 == 0:
                    eq = {c: res[c]["y"] == (S29[(task, ctx, i, c)]["y"] if c in BASE else r8["y"]) for c in res}
                    Log(f"  {tk} item {i} ({kind}) n_in={n_in} {item_s:.2f}s eq_step29={eq} "
                        f"elapsed {time.perf_counter() - t_start:.0f}s")
                    WriteEta(args, out, PlanLeft(), t_wall0, measured)
        Log(f"task {tk} done")
    WriteEta(args, out, PlanLeft(), t_wall0, measured)
    Log("run done")
    return 0


# Summarize // 요약

def CmdSummarize(args) -> int:
    import numpy as np

    from token_axis_closed_summary import Paired

    out: Path = args.out_dir
    S29 = Step29Records()
    sett = json.loads((out / "settings.json").read_text())
    lanes = {int(k): v for k, v in sett["lanes"].items()}
    meth_lane = {v["method"]: l for l, v in lanes.items()}
    LR = {l: LaneRecords(out, l) for l in lanes}
    mism = {l: (json.loads((out / f"baseline_mismatch_lane{l}.json").read_text())
                if (out / f"baseline_mismatch_lane{l}.json").exists() else {}) for l in lanes}
    checks = {l: (json.loads((out / f"keep8_check_lane{l}.json").read_text())
                  if (out / f"keep8_check_lane{l}.json").exists() else None) for l in lanes}
    nb = int(sett.get("baseline_n", 20))
    j: dict[str, Any] = {"generated": Now(), "out_dir": str(out), "step29": str(STEP29), "lanes": lanes,
                         "boot": args.boot, "seed": args.seed, "tasks": {}}
    md: list[str] = []
    verdict: list[str] = []

    def Boot(a, b):
        return Paired(a, b, args.boot, np.random.default_rng(args.seed))

    def Iv(d, sc=100.0) -> str:
        if d is None:
            return "—"
        return f"{sc * d['diff']:+.1f} [{sc * d['ci95'][0]:+.1f}, {sc * d['ci95'][1]:+.1f}]"

    def Excl0(d) -> bool:
        return d is not None and (d["ci95"][0] > 0 or d["ci95"][1] < 0)

    for task, ctx, n in TASKS:
        tk = Tkey(task, ctx)
        ids = list(range(n))
        # Baseline records per lane: step29 unless that lane re-ran all items after a mismatch // 레인별 기준선 레코드: 불일치 후 전체 항목을 재실행한 레인이 아니면 step29 사용
        base: dict[int, dict[str, dict[int, dict]]] = {}
        for l in lanes:
            if tk in mism[l]:
                base[l] = {c: {i: LR[l][(task, ctx, i, c)] for i in ids if (task, ctx, i, c) in LR[l]} for c in BASE}
            else:
                base[l] = {c: {i: S29[(task, ctx, i, c)] for i in ids} for c in BASE}
        recs: dict[str, dict[int, dict]] = {c: {i: S29[(task, ctx, i, c)] for i in ids} for c in BASE}
        for m, l in meth_lane.items():
            recs[m] = {i: LR[l][(task, ctx, i, m)] for i in ids if (task, ctx, i, m) in LR[l]}
        sc = {c: {i: float(r["score"]) for i, r in d.items()} for c, d in recs.items()}
        lps = {c: {i: float(r["lp_sum"]) for i, r in d.items() if r.get("lp_sum") is not None} for c, d in recs.items()}
        t: dict[str, Any] = {"n_items": n, "configs": {}, "baseline_check": {}, "pairs": {}}
        # This-GPU baseline speed / output check on the first nb items // 첫 nb개 항목에 대한 현재 GPU 기준선 속도 및 출력 점검
        for l in lanes:
            bc = {}
            for c in BASE:
                rr = [LR[l][(task, ctx, i, c)] for i in range(nb) if (task, ctx, i, c) in LR[l]]
                dt, nd = sum(r["decode_s"] for r in rr), sum(r["decode_steps"] for r in rr)
                bc[c] = {"n": len(rr), "eq_step29": sum(1 for r in rr if r["eq_step29"]),
                         "lp_tok_eq_step29": sum(1 for r in rr if r["lp_tok_eq_step29"]),
                         "ms_tok_first_n": 1e3 * dt / nd if nd else None,
                         "ms_tok_step29_same_items": (lambda q: 1e3 * sum(x["times"]["t4_s"] + x["times"]["t8_s"]
                                                                          + x["times"]["tsw_s"] for x in q)
                                                      / max(1, sum(x["n_decode"] for x in q)))(
                             [S29[(task, ctx, r["item"], c)] for r in rr])}
            bc["device"] = lanes[l]["device"]
            bc["full_rerun"] = tk in mism[l]
            t["baseline_check"][str(l)] = bc
        for c in ORDER:
            if c not in recs or not recs[c]:
                continue
            d = recs[c]
            e: dict[str, Any] = {"n": len(d), "score": float(np.mean(list(sc[c].values())))}
            if c in BASE:
                e["source"] = "step29"
                e["same_out_fixed8"] = float(np.mean([d[i]["y"] == recs["fixed8"][i]["y"] for i in d]))
                e["diff8"] = None if c == "fixed8" else Boot(sc[c], sc["fixed8"])
                e["lp_diff8"] = None if c == "fixed8" else Boot(lps[c], lps["fixed8"])
                e["ms_tok"] = {lanes[l]["device"]: t["baseline_check"][str(l)][c]["ms_tok_first_n"] for l in lanes}
            else:
                l = meth_lane[c]
                b8 = base[l]["fixed8"]
                e["device"] = lanes[l]["device"]
                e["keep8"] = lanes[l]["keep8"]
                e["same_out_fixed8"] = float(np.mean([d[i]["y"] == b8[i]["y"] for i in d if i in b8]))
                e["diff8"] = Boot(sc[c], {i: float(r["score"]) for i, r in b8.items()})
                e["lp_diff8"] = Boot(lps[c], {i: float(r["lp_sum"]) for i, r in b8.items()
                                              if r.get("lp_sum") is not None})
                dt, nd = sum(r["decode_s"] for r in d.values()), sum(r["decode_steps"] for r in d.values())
                f = [d[i] for i in range(nb) if i in d]
                dtf, ndf = sum(r["decode_s"] for r in f), sum(r["decode_steps"] for r in f)
                e["ms_tok_all"] = 1e3 * dt / nd if nd else None
                e["ms_tok_first_n"] = 1e3 * dtf / ndf if ndf else None
                bc = t["baseline_check"][str(l)]
                f4 = bc["fixed4"]["ms_tok_first_n"]
                f8 = bc["fixed8"]["ms_tok_first_n"]
                e["slow_vs_fixed4_pct"] = 100 * (e["ms_tok_first_n"] / f4 - 1) if f4 and e["ms_tok_first_n"] else None
                e["time_gap_share_pct"] = (100 * (e["ms_tok_first_n"] - f4) / (f8 - f4)
                                           if f4 and f8 and e["ms_tok_first_n"] else None)
            t["configs"][c] = e
        for a, b in (("top5", "tau0"), ("top10", "tau0"), ("top10", "top5")):
            if recs.get(a) and recs.get(b):
                t["pairs"][f"{a}-{b}"] = {"score": Boot(sc[a], sc[b]), "lp_sum": Boot(lps[a], lps[b])}
        j["tasks"][tk] = t
        # Markdown table output // 마크다운 표 출력
        name = {"vt|4096": "변수 추적 4k", "vt|16384": "변수 추적 16k", "hotpotqa_e|0": "hotpotqa_e"}[tk]
        unit = "점수 ×100" if task == "vt" else "F1 ×100"
        md += [f"## {name} ({n}문항, {unit})", "",
               "| 방식 | 점수 | 점수 − fixed8 [95%] | 출력이 fixed8과 같은 문항 % | ms/token | fixed4 대비 느려짐 % |",
               "|---|---|---|---|---|---|"]
        devs = [lanes[l]["device"] for l in sorted(lanes)]
        for c in ORDER:
            e = t["configs"].get(c)
            if e is None:
                continue
            if c in BASE:
                ms = " / ".join(f"{e['ms_tok'][dv]:.2f}" if e["ms_tok"][dv] else "—" for dv in devs)
                slow = " / ".join(
                    f"{100 * (e['ms_tok'][dv] / t['configs']['fixed4']['ms_tok'][dv] - 1):+.1f}"
                    if e["ms_tok"][dv] and t["configs"]["fixed4"]["ms_tok"][dv] else "—" for dv in devs)
                ms = f"{ms} ({' / '.join(devs)}, 앞 {nb}문항)"
            else:
                ms = (f"{e['ms_tok_first_n']:.2f} (앞 {nb}문항, {e['device']}); 전 문항 {e['ms_tok_all']:.2f}"
                      if e["ms_tok_first_n"] else "—")
                slow = f"{e['slow_vs_fixed4_pct']:+.1f}" if e["slow_vs_fixed4_pct"] is not None else "—"
            d8 = "0" if c == "fixed8" else Iv(e["diff8"])
            md.append(f"| {c} | {100 * e['score']:.1f} | {d8} | {100 * e['same_out_fixed8']:.1f} | {ms} | {slow} |")
        md.append("")
        for k, v in t["pairs"].items():
            md.append(f"- {k.replace('-', ' − ')}: 점수 {Iv(v['score'])}, lp_sum {Iv(v['lp_sum'], 1.0)}")
        for c in ("top5", "top10"):
            e = t["configs"].get(c)
            if e and e.get("time_gap_share_pct") is not None:
                md.append(f"- {c}: lp_sum − fixed8 {Iv(e['lp_diff8'], 1.0)}; decode 시간 격차(fixed4 → fixed8, "
                          f"{e['device']} 앞 {nb}문항) 가운데 {e['time_gap_share_pct']:.1f}%를 내놓는다.")
        md.append(f"- 기준선 점검(앞 {nb}문항, 출력이 step29와 같은 문항 / ms/token, step29 같은 문항 값): " + "; ".join(
            f"{bc['device']} " + ", ".join(f"{c} {bc[c]['eq_step29']}/{bc[c]['n']} {bc[c]['ms_tok_first_n']:.2f} "
                                           f"({bc[c]['ms_tok_step29_same_items']:.2f})" for c in BASE)
            + (" — 전 문항 다시 돌림" if bc["full_rerun"] else "")
            for _k, bc in sorted(t["baseline_check"].items())))
        md.append("")
        # Verdict pieces // 판정 요약 조각
        vs = []
        for c in ("top5", "top10"):
            e = t["configs"].get(c)
            if e and e["diff8"]:
                vs.append(f"{c} {Iv(e['diff8'])}" + ("" if Excl0(e["diff8"]) else " (구분 안 됨)")
                          + (f", {e['slow_vs_fixed4_pct']:+.0f}%" if e.get("slow_vs_fixed4_pct") is not None else ""))
        e0 = t["configs"].get("tau0")
        if e0:
            vs.insert(0, f"tau0 {Iv(e0['diff8'])}" + ("" if Excl0(e0["diff8"]) else " (구분 안 됨)"))
        verdict.append(f"{name}: " + ", ".join(vs))
    head = ["# step35: decode에서 calib 표 상위 N개 층만 8bit (닫힌 루프)", "",
            "판정(점수 − fixed8 [95%], fixed4 대비 decode 느려짐 %): " + "; ".join(verdict) + ".", "",
            f"생성 {Now()}, `{out}`. 문항·프롬프트·max_new_tokens·채점은 step29(`{STEP29.relative_to(REPO)}`)와 같다. "
            f"fixed8·fixed4·tau0의 점수와 출력은 step29 기록이다(기준선 점검에서 출력이 다른 GPU가 있으면 그 GPU의 "
            f"topN은 그 GPU에서 다시 돌린 기준선과 비교한다). top5 = {lanes[meth_lane['top5']]['keep8'] if 'top5' in meth_lane else '—'} "
            f"({lanes[meth_lane['top5']]['device'] if 'top5' in meth_lane else '—'}), top10 = "
            f"{lanes[meth_lane['top10']]['keep8'] if 'top10' in meth_lane else '—'} "
            f"({lanes[meth_lane['top10']]['device'] if 'top10' in meth_lane else '—'}). prefill 전 층 8bit, decode는 "
            f"목록 층만 8bit, KV bf16. 짝지은 bootstrap {args.boot}회, seed {args.seed}(비교마다 새 rng).", ""]
    tail = [f"ms/token 비교는 같은 GPU에서 잰 기준선 {nb}문항 값과 한다: 기준선 행의 ms/token은 각 GPU에서 과제별 앞 {nb}문항을 "
            f"다시 돌린 값이고, topN의 느려짐 %는 그 GPU의 fixed4와 같은 앞 {nb}문항끼리 비교한다. ms/token = decode forward "
            "시간 합(동기화) / decode 토큰 합(자기 출력 토큰 − 1, 첫 토큰은 prefill). 출력이 fixed8과 같은 문항 %: 출력 토큰열 "
            "전체가 같은 문항."]
    ck = []
    for l, c in checks.items():
        if c is None:
            ck.append(f"- lane {l}: keep8 확인 기록 없음")
            continue
        rows = c["rows"]
        ck.append(f"- lane {l} ({c['device']}, {c['method']}): keep8 = 36개 전부 → fixed8 출력과 같음 "
                  f"{sum(r['all36_eq_fixed8_step29'] for r in rows)}/{len(rows)}(step29), "
                  f"{sum(r['all36_eq_fixed8_fresh'] for r in rows)}/{len(rows)}(새로 돌림); keep8 = [] → tau0 출력과 같음 "
                  f"{sum(r['none_eq_tau0_step29'] for r in rows)}/{len(rows)}(step29), "
                  f"{sum(r['none_eq_tau0_fresh'] for r in rows)}/{len(rows)}(새로 돌림); 보기 대 실제 내림 logit 최대 차이 "
                  f"{c['view_vs_real']['view_vs_real_maxabs']}")
    j["keep8_checks"] = checks
    j["baseline_mismatch"] = mism
    text = "\n".join(head + md + tail + ["", "확인:", ""] + ck) + "\n"
    (out / "summary.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(j, indent=2) + "\n")
    print(text)
    return 0


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        r = sub.add_parser(name)
        r.add_argument("--out-dir", type=Path, required=True)
        r.add_argument("--device", required=True)
        r.add_argument("--lane", type=int, required=True)
        r.add_argument("--method", choices=list(EXPECT), required=True)
        if name == "run":
            r.add_argument("--limit", type=int, default=0, help="first N items per task (smoke)")
            r.add_argument("--tasks", default="", help="comma list of task|ctx (default all)")
            r.add_argument("--baseline-n", type=int, default=20)
            r.add_argument("--eta", default=None)
            r.add_argument("--eta-all", default=None, help="combined ETA file (concatenates the lane*.eta files)")
        else:
            r.add_argument("--n", type=int, default=3, help="items per task")
    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--boot", type=int, default=10000)
    s.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    return {"run": CmdRun, "check": CmdCheck, "summarize": CmdSummarize}[args.cmd](args)


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
