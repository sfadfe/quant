#!/usr/bin/env python3
"""step36: the step35 closed-loop comparison (fixed8 / fixed4 / tau0 / top5 / top10) on six LongBench-E datasets that
are not in the calib mix (calib = lcc_e, niah_mk, fineweb_edu; never evaluated here): repobench-p_e,
passage_retrieval_en_e, trec_e, samsum_e, qasper_e, multifieldqa_en_e. Nested Qwen3-8B (843), KV unquantized 16 bit (PreallocCache, model dtype),
greedy, one token at a time through the decode path (token_axis_closed.Closed), no recompute, no gold lp pass.

Loading, truncation, prompts and scoring as the hotpotqa_e path of step29 / step35: longbench_eval.load_task, Builder
(max_prompt_tokens 31500 as results/20261125T062912Z_longbench_hotpot300, LongBench pred.py head+tail truncation,
Qwen3 chat template enable_thinking=False unless pred.py skips build_chat), strip_think, longbench_eval.score_item.
longbench_eval.py defines only hotpotqa_e / passage_retrieval_en_e / 2wikimqa_e / triviaqa_e; the other datasets get
runtime entries (PROMPT, MAXLEN, NO_CHAT, FIRST_LINE, METRIC; longbench_eval.py itself is not changed), taken from the
official LongBench files in data/longbench_v1/official (dataset2prompt.json, dataset2maxlen.json, pred.py / eval.py
lists, metrics.py functions copied below). A dataset whose metric needs a package that is not installed is left out.

Items: per dataset sorted(random.Random(0).sample(range(N), min(200, N))) over the jsonl rows, stored in
selection.json. Item = position in that list.

Configurations (all five on every item, same GPU):
  fixed8  prefill 8 bit, decode all layers 8 bit
  tau0    prefill 8 bit, decode all layers 4 bit
  top5 / top10  prefill 8 bit, decode: calib_top.json top5 / top10 layers 8 bit, others 4 bit (LayerView.set_keep8)
  fixed4  prefill 4 bit (own prefill), decode all layers 4 bit
One 8-bit prefill per item is shared by fixed8 / tau0 / top5 / top10 (cache cropped back to the prompt before each);
the first output token is the argmax of the prefill's last position. fixed4 runs last with its own 4-bit prefill.

  python lb6_closed_eval.py check --out-dir D --device cuda:0 --lane 0 [--n 2]
  python lb6_closed_eval.py run --out-dir D --device cuda:0 --lane 0 --tasks a,b [--limit 2] [--est F] [--eta F]
  python lb6_closed_eval.py summarize --out-dir D [--boot 10000] [--seed 0]

Records: D/records_lane{L}.jsonl, one line per (task, item, config), appended at once; present keys are skipped
(resumable). ms/token = sum of synchronized per-token decode forward times / sum of (own output tokens - 1).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, StripThink  # noqa: E402
from token_axis_closed import N_LAYERS, Closed  # noqa: E402
from token_axis_probe import LB_DIR, G5  # noqa: E402
from topk_closed_eval import CALIB_TOP, DecTime, Kst, Now, ReadJsonl, ReadKeep, RunConfig  # noqa: E402

import longbench_eval as lbe  # noqa: E402

TASKS6 = ["repobench-p_e", "passage_retrieval_en_e", "trec_e", "samsum_e", "qasper_e", "multifieldqa_en_e"]
CALIB = {"lcc_e", "niah_mk", "fineweb_edu"}
assert not CALIB & set(TASKS6)
OFFICIAL = lbe.DATA_DIR / "official"
N_ITEMS, SEED = 200, 0
_HOTPOT_SETTINGS = LB_DIR["hotpotqa_e"] / "settings.json"
MAXP = int(json.loads(_HOTPOT_SETTINGS.read_text())["max_prompt_tokens"]) if _HOTPOT_SETTINGS.exists() else 31500
# LongBench pred.py: no build_chat; eval.py scorer_e: first output line only // LongBench pred.py는 build_chat 미사용; eval.py scorer_e는 첫 출력 줄만 사용
PRED_NO_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
EVAL_FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}
# eval.py dataset2metric; package the metric needs // eval.py dataset2metric 및 각 메트릭에 필요한 패키지
METRIC_OF = {"repobench-p": "code_sim_score", "passage_retrieval_en": "retrieval_score", "trec": "classification_score",
             "samsum": "rouge_score", "qasper": "qa_f1_score", "multifieldqa_en": "qa_f1_score"}
PKG = {"code_sim_score": "fuzzywuzzy", "rouge_score": "rouge"}
CONFIGS = ("fixed8", "tau0", "top5", "top10", "fixed4")
ORDER = ("fixed4", "tau0", "top5", "top10", "fixed8")
TOPN = ("top5", "top10")


# Official metrics (LongBench/metrics.py, verbatim) // 공식 메트릭 (LongBench/metrics.py 원문 그대로)

def CodeSimScore(prediction, ground_truth, **kwargs):
    from fuzzywuzzy import fuzz

    all_lines = prediction.lstrip('\n').split('\n')
    prediction = ""
    for line in all_lines:
        if ('`' not in line) and ('#' not in line) and ('//' not in line):
            prediction = line
            break
    return (fuzz.ratio(prediction, ground_truth) / 100)


def ClassificationScore(prediction, ground_truth, **kwargs):
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if ground_truth in em_match_list:
        score = (1.0 / len(em_match_list))
    else:
        score = 0.0
    return score


def RougeScore(prediction, ground_truth, **kwargs):
    from rouge import Rouge

    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except:  # noqa: E722 (as metrics.py)
        return 0.0
    return scores["rouge-l"]["f"]


FUNCS = {"code_sim_score": CodeSimScore, "classification_score": ClassificationScore, "rouge_score": RougeScore,
         "qa_f1_score": lbe.QaF1Score, "retrieval_score": lbe.RetrievalScore}


def Excluded() -> dict[str, str]:
    """task -> reason, for tasks whose metric package is not installed."""
    out = {}
    for t in TASKS6:
        m = METRIC_OF[t[:-2]]
        p = PKG.get(m)
        if p and importlib.util.find_spec(p) is None:
            out[t] = f"metric {m} (LongBench metrics.py) needs the package {p}, not installed"
    return out


def Register() -> dict[str, Any]:
    """Runtime longbench_eval entries for TASKS6 (existing entries are checked against the official files)."""
    p = json.loads((OFFICIAL / "dataset2prompt.json").read_text())
    m = json.loads((OFFICIAL / "dataset2maxlen.json").read_text())
    info = {}
    for t in TASKS6:
        b = t[:-2]
        if t in lbe.PROMPT:
            assert lbe.PROMPT[t] == p[b] and lbe.MAXLEN[t] == m[b], t
        else:
            lbe.PROMPT[t], lbe.MAXLEN[t] = p[b], m[b]
        if b in PRED_NO_CHAT:
            lbe.NO_CHAT.add(t)
        if b in EVAL_FIRST_LINE:
            lbe.FIRST_LINE.add(t)
        if t not in lbe.METRIC:
            lbe.METRIC[t] = FUNCS[METRIC_OF[b]]
        info[t] = {"prompt": lbe.PROMPT[t], "max_new": lbe.MAXLEN[t], "metric": METRIC_OF[b],
                   "chat_template": t not in lbe.NO_CHAT, "first_line": t in lbe.FIRST_LINE}
    return info


def ScoreText(task: str, it: dict[str, Any], text: str) -> float:
    o = StripThink(text)
    if task == "trec_e":  # classification_score needs the row's all_classes (eval.py passes it as a kwarg) // classification_score는 행의 all_classes가 필요함 (eval.py가 kwarg로 전달)
        ac = list(it["all_classes"])
        lbe.METRIC[task] = lambda p, g: ClassificationScore(p, g, all_classes=ac)
    return lbe.ScoreItem(task, o, list(it["answers"]))


def Selection(n_rows: int) -> list[int]:
    return sorted(random.Random(SEED).sample(range(n_rows), min(N_ITEMS, n_rows)))


def LoadItems(tok, task: str, limit: int = 0) -> tuple[list[dict[str, Any]], list[int]]:
    data = lbe.LoadTask(lbe.DATA_DIR, task)
    sel = Selection(len(data))
    b = lbe.Builder(tok, MAXP)
    items = []
    for j, idx in enumerate(sel[:limit] if limit else sel):
        r = data[idx]
        pr = b.Build(task, r)
        items.append({"item": j, "idx": idx, "_id": r["_id"], "length": int(r["length"]), "answers": r["answers"],
                      "all_classes": r.get("all_classes"), "prompt": pr["prompt"], "max_new": int(pr["max_new"]),
                      "truncated": pr["truncated"], "raw_tokens": pr["raw_tokens"]})
    return items, sel


def SaveSelection(out: Path, task: str, sel: list[int]) -> None:
    p = out / "selection.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    if task in d:
        assert d[task] == sel, f"{p} {task} differs"
        return
    d[task] = sel
    p.write_text(json.dumps(d) + "\n")


def LaneRecords(out: Path, lane: int) -> dict[tuple, dict[str, Any]]:
    return {(r["task"], int(r["item"]), r["config"]): r for r in ReadJsonl([out / f"records_lane{lane}.jsonl"])}


# Check // 점검

def CmdCheck(args) -> int:
    """keep8 = all 36 -> fixed8 output, keep8 = [] -> tau0 output, 4-bit prefill + keep8 = [] -> fixed4 output, on --n
    items per task; plus bench_short_eval.check_keep8 (view vs a real demotion) for top5 and top10."""
    import torch
    from transformers import AutoTokenizer

    from bench_short_eval import LayerView, CheckKeep8
    from kv_prealloc import PreallocCache

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    keeps = {m: ReadKeep(m) for m in TOPN}
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    Register()
    ex = Excluded()

    def Log(msg: str) -> None:
        print(f"[lb6 check lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    c = Closed(dev, Log)
    c.view = LayerView(c.model)
    res: dict[str, Any] = {"device": str(dev), "items_per_task": args.n, "excluded": ex, "rows": []}
    ok = True
    for task in [t for t in TASKS6 if t not in ex]:
        items, _ = LoadItems(tok, task, args.n)
        for it in items:
            ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            mx = it["max_new"]
            ys = {}
            c.view.Set(8)
            cache = PreallocCache(N_LAYERS, n_in + mx + 8)
            L8, _ = c.Prefill(cache, ids)
            for name, kp in (("keep_all36", list(range(N_LAYERS))), ("keep_none", [])):
                c.view.SetKeep8(kp)
                ys[name] = c.Generate(cache, n_in, L8, mx, "mixed", 0.0)[0]
                c.view.Set(8)
            for name in ("fixed8", "tau0"):
                ys[name] = RunConfig(c, cache, n_in, L8, mx, [], name, None)[0]
            c.view.Set(4)
            L4, _ = c.Prefill(cache, ids)
            ys["fixed4"] = c.Generate(cache, n_in, L4, mx, "all4", 0.0)[0]
            c.view.Set(8)
            c.view.SetKeep8([])
            ys["pre4_keep_none"] = c.Generate(cache, n_in, L4, mx, "mixed", 0.0)[0]
            c.view.Set(8)
            row = {"task": task, "item": it["item"], "n_in": n_in,
                   "all36_eq_fixed8": ys["keep_all36"] == ys["fixed8"], "none_eq_tau0": ys["keep_none"] == ys["tau0"],
                   "pre4_none_eq_fixed4": ys["pre4_keep_none"] == ys["fixed4"],
                   "n_tok": {k: len(v) for k, v in ys.items()}}
            ok &= row["all36_eq_fixed8"] and row["none_eq_tau0"] and row["pre4_none_eq_fixed4"]
            res["rows"].append(row)
            Log(str(row))
            del cache, ids, L8, L4
    it0 = LoadItems(tok, "passage_retrieval_en_e", 1)[0][0]
    ids = tok(it0["prompt"], return_tensors="pt", add_special_tokens=False)
    res["view_vs_real"] = {}
    for m, kp in keeps.items():
        v = CheckKeep8(c, {k: x.to(dev) for k, x in ids.items()}, kp, Log)
        res["view_vs_real"][m] = v
        ok &= v["view_vs_real_maxabs"] == 0.0
    res["all_ok"] = bool(ok)
    res["t"] = Now()
    (out / f"keep8_check_lane{args.lane}.json").write_text(json.dumps(res, indent=2) + "\n")
    Log(f"all_ok={ok}")
    return 0 if ok else 1


# Run // 실행

def EstItem(e: dict, task: str, n_in: int) -> float:
    """Smoke-fitted item seconds: two prefills (a k + b k^2, k = prompt ktok) + decode tokens of the five configs
    (E dtok[task]) at ms0 + slope (k - 4) ms/token + overhead."""
    k = n_in / 1000.0
    return (2 * (e["prefill_a"] * k + e["prefill_b"] * k * k)
            + e["dtok"][task] * (e["ms0"] + e["ms_slope"] * (k - 4)) / 1e3 + e["overhead"])


def WriteEta(args, plan: list[tuple], t_start: float, measured: dict) -> None:
    """plan: [(task, [estimated s of each item left])]; measured: task -> [(estimated s, item s)]. Remaining time =
    estimates x (measured / estimated over all items measured so far in this lane)."""
    if args.eta is None:
        return
    num = sum(a for v in measured.values() for _e, a in v)
    den = sum(e for v in measured.values() for e, _a in v)
    ratio = num / den if den > 0 else 1.0
    s = 0.0
    l = [f"lane {args.lane} {args.device}: updated {Kst(time.time())}, started {Kst(t_start)}, measured/estimate "
         f"ratio {ratio:.2f} ({sum(len(v) for v in measured.values())} items measured)"]
    for task, left in plan:
        rem = sum(left) * ratio
        s += rem
        l.append(f"  {task}: {len(left)} items left, {rem / 60:.1f} min")
    l.append(f"lane {args.lane} projected finish {Kst(time.time() + s)}")
    Path(args.eta).write_text("\n".join(l) + "\n")
    if args.eta_all:
        parts = [p.read_text() for p in
                 sorted(Path(args.eta).parent.glob(Path(args.eta).name.replace(f"lane{args.lane}", "lane*")))]
        Path(args.eta_all).write_text("step36 ETA (summarize runs after both lanes, < 1 min)\n" + "\n".join(parts))


def CmdRun(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from bench_short_eval import LayerView
    from kv_prealloc import PreallocCache

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    keeps = {m: ReadKeep(m) for m in TOPN}
    lane = args.lane
    info = Register()
    ex = Excluded()
    tasks = [t for t in args.tasks.split(",") if t]
    for t in tasks:
        assert t in TASKS6, t
        if t in ex:
            raise SystemExit(f"[error] {t} excluded: {ex[t]}")
    args._est = json.loads(Path(args.est).read_text()) if args.est else {}

    def Log(msg: str) -> None:
        print(f"[lb6 lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    sp = out / "settings.json"
    sett = json.loads(sp.read_text()) if sp.exists() else {}
    sett.setdefault("lanes", {})[str(lane)] = {"device": str(dev), "tasks": tasks}
    sett.update({"ckpt": str(CKPT["843"]), "kv": "PreallocCache in the model dtype (float16; step35 settings call it bf16), kvq none", "calib_top": str(CALIB_TOP),
                 "keep8": keeps, "tasks6": TASKS6, "excluded": ex, "calib_tasks_never_evaluated": sorted(CALIB),
                 "max_prompt_tokens": MAXP, "selection": f"sorted(random.Random({SEED}).sample(range(N), "
                                                         f"min({N_ITEMS}, N))) over the jsonl rows",
                 "task_info": {t: info[t] for t in TASKS6 if t not in ex}, "limit": args.limit,
                 "configs": {"fixed8": "prefill 8, decode all 8", "tau0": "prefill 8, decode all 4",
                             "top5/top10": "prefill 8, decode keep8 layers 8, others 4 (LayerView.set_keep8)",
                             "fixed4": "prefill 4 (own), decode all 4"},
                 "order_per_item": "8-bit prefill; fixed8, tau0, top5, top10 (generate); fixed4 (own prefill) last"})
    sp.write_text(json.dumps(sett, indent=2) + "\n")
    recs = LaneRecords(out, lane)
    closed = None
    app = Appender(out / f"records_lane{lane}.jsonl")
    t_start = time.perf_counter()
    t_wall0 = time.time()
    measured: dict[str, list[tuple]] = {}
    loaded: dict[str, list] = {}
    for task in tasks:
        loaded[task], sel = LoadItems(tok, task, args.limit)
        SaveSelection(out, task, sel)
        for it in loaded[task]:
            it["est_s"] = (EstItem(args._est, task, len(tok(it["prompt"], add_special_tokens=False).input_ids))
                           if args._est else 0.0)
        Log(f"{task}: {len(loaded[task])} items (of {len(sel)} selected), estimate "
            f"{sum(it['est_s'] for it in loaded[task]) / 60:.1f} min")

    def PlanLeft() -> list[tuple]:
        return [(t, [it["est_s"] for it in loaded[t] if any((t, it["item"], c) not in recs for c in CONFIGS)])
                for t in tasks]

    WriteEta(args, PlanLeft(), t_wall0, measured)
    for task in tasks:
        for it in loaded[task]:
            i = it["item"]
            need = [c for c in CONFIGS if (task, i, c) not in recs]
            if not need:
                continue
            if closed is None:
                closed = Closed(dev, Log)
                closed.view = LayerView(closed.model)
            t_it = time.perf_counter()
            res: dict[str, dict] = {}
            try:
                closed.view.Set(8)
                sha = hashlib.sha1(it["prompt"].encode()).hexdigest()[:16]
                ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
                ids = {k: v.to(dev) for k, v in ids.items()}
                n_in = int(ids["input_ids"].shape[1])
                mx = it["max_new"]
                cache = PreallocCache(N_LAYERS, n_in + mx + 8)
                if any(c != "fixed4" for c in need):
                    L8, pre8 = closed.Prefill(cache, ids)
                    for c in ("fixed8", "tau0") + TOPN:
                        if c in need:
                            y, timings, _lp, _TL = RunConfig(closed, cache, n_in, L8, mx, [], c, keeps.get(c))
                            res[c] = {"y": y, "T": timings, "pre": pre8}
                    del L8
                if "fixed4" in need:
                    closed.view.Set(4)
                    L4, pre4 = closed.Prefill(cache, ids)
                    y, timings = closed.Generate(cache, n_in, L4, mx, "all4", 0.0)
                    closed.view.Set(8)
                    res["fixed4"] = {"y": y, "T": timings, "pre": pre4}
                    del L4
                del cache, ids
            except torch.OutOfMemoryError as e:
                closed.view.Set(8)
                with (out / f"errors_lane{lane}.jsonl").open("a") as f:
                    f.write(json.dumps({"task": task, "item": i, "error": f"OOM: {str(e)[:200]}", "t": Now()}) + "\n")
                Log(f"OOM {task} item {i}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            item_s = time.perf_counter() - t_it
            y8 = res["fixed8"]["y"] if "fixed8" in res else recs.get((task, i, "fixed8"), {}).get("y")
            for c in [x for x in CONFIGS if x in res]:
                r = res[c]
                y, timings = r["y"], r["T"]
                text = tok.decode(y, skip_special_tokens=True)
                dt, nd = DecTime(timings)
                rec: dict[str, Any] = {"task": task, "item": i, "config": c, "idx": it["idx"], "_id": it["_id"],
                                       "length": it["length"], "truncated": it["truncated"],
                                       "raw_tokens": it["raw_tokens"], "prompt_sha1": sha, "n_in": n_in,
                                       "max_new": mx, "output": text, "y": y, "n_tok": len(y),
                                       "n_decode": max(0, len(y) - 1), "eos_end": bool(y and y[-1] in closed.eos),
                                       "score": ScoreText(task, it, text),
                                       "eq_fixed8": None if y8 is None else y == y8}
                if c in TOPN:
                    rec["keep8"] = keeps[c]
                rec.update({"decode_s": round(dt, 6), "decode_steps": nd, "decode_wall_s": round(timings["wall"], 6),
                            "ms_per_tok": round(1e3 * dt / nd, 4) if nd else None, "prefill_s": round(r["pre"], 6),
                            "item_s": round(item_s, 4), "n_configs_in_item": len(res),
                            "gap": [G5(x) for x in timings["gap"]], "lane": lane, "device": str(dev), "t": Now()})
                app.Write(rec)
                recs[(task, i, c)] = rec
            if len(res) == len(CONFIGS):
                measured.setdefault(task, []).append((it["est_s"], item_s))
            k = len(measured.get(task, []))
            if k <= 3 or k % 20 == 0:
                sc = {c: round(recs[(task, i, c)]["score"], 3) for c in CONFIGS if (task, i, c) in recs}
                nt = {c: len(res[c]["y"]) for c in res}
                Log(f"  {task} item {i} n_in={n_in} {item_s:.2f}s score={sc} n_tok={nt} "
                    f"elapsed {time.perf_counter() - t_start:.0f}s")
                WriteEta(args, PlanLeft(), t_wall0, measured)
        Log(f"task {task} done")
    WriteEta(args, PlanLeft(), t_wall0, measured)
    Log("run done")
    return 0


# Summarize // 요약

def CmdSummarize(args) -> int:
    import numpy as np

    from token_axis_closed_summary import Paired

    out: Path = args.out_dir
    sett = json.loads((out / "settings.json").read_text())
    sel = json.loads((out / "selection.json").read_text())
    lanes = {int(k): v for k, v in sett["lanes"].items()}
    recs_by: dict[tuple, dict] = {}
    for l in lanes:
        recs_by.update(LaneRecords(out, l))
    checks = {l: (json.loads((out / f"keep8_check_lane{l}.json").read_text())
                  if (out / f"keep8_check_lane{l}.json").exists() else None) for l in lanes}
    ex = sett.get("excluded", {})
    j: dict[str, Any] = {"generated": Now(), "out_dir": str(out), "lanes": lanes, "keep8": sett["keep8"],
                         "excluded": ex, "boot": args.boot, "seed": args.seed, "tasks": {}}

    def Boot(a, b):
        return Paired(a, b, args.boot, np.random.default_rng(args.seed))

    def Iv(d, sc=100.0) -> str:
        if d is None:
            return "—"
        return f"{sc * d['diff']:+.1f} [{sc * d['ci95'][0]:+.1f}, {sc * d['ci95'][1]:+.1f}]"

    def Sign(d) -> int:
        if d is None:
            return 0
        return 1 if d["ci95"][0] > 0 else (-1 if d["ci95"][1] < 0 else 0)

    md: list[str] = []
    verdict: list[str] = []
    PAIRS = (("top10", "tau0"), ("top5", "tau0"), ("top10", "top5"), ("fixed4", "fixed8"))
    cnt = {f"{a}-{b}": [0, 0, 0] for a, b in PAIRS + tuple((c, "fixed8") for c in ("tau0", "top5", "top10"))}
    slow_all = {c: [] for c in CONFIGS}
    task_lane = {t: l for l, v in lanes.items() for t in v["tasks"]}
    for task in [t for t in TASKS6 if t in task_lane]:
        l = task_lane[task]
        dev = lanes[l]["device"]
        n_sel = len(sel[task])
        full = [i for i in range(n_sel) if all((task, i, c) in recs_by for c in CONFIGS)]
        d = {c: {i: recs_by[(task, i, c)] for i in full} for c in CONFIGS}
        sc = {c: {i: float(r["score"]) for i, r in d[c].items()} for c in CONFIGS}
        task_rows: dict[str, Any] = {"lane": l, "device": dev, "n_selected": n_sel, "n_complete": len(full),
                             "metric": sett["task_info"][task]["metric"], "configs": {}, "pairs": {}}
        ms = {}
        for c in CONFIGS:
            dt = sum(r["decode_s"] for r in d[c].values())
            nd = sum(r["decode_steps"] for r in d[c].values())
            ms[c] = 1e3 * dt / nd if nd else None
        m8 = float(np.mean(list(sc["fixed8"].values()))) if full else None
        for c in CONFIGS:
            if not full:
                continue
            e: dict[str, Any] = {"score": float(np.mean(list(sc[c].values())))}
            e["diff8"] = None if c == "fixed8" else Boot(sc[c], sc["fixed8"])
            e["rel8_pct"] = (100 * (e["score"] - m8) / m8) if m8 else None
            e["same_out_fixed8"] = float(np.mean([d[c][i]["y"] == d["fixed8"][i]["y"] for i in full]))
            e["ms_tok"] = ms[c]
            e["decode_tokens"] = int(sum(r["decode_steps"] for r in d[c].values()))
            e["mean_n_tok"] = float(np.mean([r["n_tok"] for r in d[c].values()]))
            e["slow_vs_fixed4_pct"] = (100 * (ms[c] / ms["fixed4"] - 1)) if ms[c] and ms["fixed4"] else None
            if e["slow_vs_fixed4_pct"] is not None:
                slow_all[c].append(e["slow_vs_fixed4_pct"])
            task_rows["configs"][c] = e
        for a, b in PAIRS:
            if full:
                task_rows["pairs"][f"{a}-{b}"] = Boot(sc[a], sc[b])
        for c in ("tau0", "top5", "top10"):
            if full:
                cnt[f"{c}-fixed8"][1 + Sign(task_rows["configs"][c]["diff8"])] += 1
        for k, v in task_rows["pairs"].items():
            cnt[k][1 + Sign(v)] += 1
        j["tasks"][task] = task_rows
        info = sett["task_info"][task]
        md += [f"## {task} ({len(full)}문항 / 선택 {n_sel}, 지표 {info['metric']} ×100, max_new_tokens {info['max_new']}, "
               f"chat 틀 {'씀' if info['chat_template'] else '안 씀'}{', 첫 줄만 채점' if info['first_line'] else ''}, "
               f"{dev})", "",
               "| 구성 | 점수 | 점수 − fixed8 [95%] | (점수 − fixed8) / fixed8 % | 출력이 fixed8과 같은 문항 % | "
               "decode ms/token | fixed4 대비 느려짐 % |", "|---|---|---|---|---|---|---|"]
        for c in ORDER:
            e = task_rows["configs"].get(c)
            if e is None:
                continue
            d8 = "0" if c == "fixed8" else Iv(e["diff8"])
            rel = "0" if c == "fixed8" else (f"{e['rel8_pct']:+.1f}" if e["rel8_pct"] is not None else "—")
            msv = f"{e['ms_tok']:.2f}" if e["ms_tok"] else "—"
            sl = f"{e['slow_vs_fixed4_pct']:+.1f}" if e["slow_vs_fixed4_pct"] is not None else "—"
            md.append(f"| {c} | {100 * e['score']:.1f} | {d8} | {rel} | {100 * e['same_out_fixed8']:.1f} | {msv} | {sl} |")
        md.append("")
        for k, v in task_rows["pairs"].items():
            md.append(f"- {k.replace('-', ' − ')}: 점수 {Iv(v)}")
        md.append("")
        if full:
            C_ = task_rows["configs"]
            verdict.append(f"{task} tau0 {Iv(C_['tau0']['diff8'])}, top5 {Iv(C_['top5']['diff8'])}, top10 "
                           f"{Iv(C_['top10']['diff8'])}, top10 − tau0 {Iv(task_rows['pairs']['top10-tau0'])}")
    j["ci_sign_counts"] = {k: {"below0": v[0], "includes0": v[1], "above0": v[2]} for k, v in cnt.items()}
    j["mean_slow_vs_fixed4_pct"] = {c: (float(np.mean(v)) if v else None) for c, v in slow_all.items()}
    nt = len(j["tasks"])

    def Cs(k: str) -> str:
        v = cnt[k]
        return f"0보다 큼 {v[2]}, 0을 포함 {v[1]}, 0보다 작음 {v[0]}"

    sl = j["mean_slow_vs_fixed4_pct"]
    head = ["# step36: calib 밖 LongBench-E에서 decode 상위 N개 층만 8bit (닫힌 루프)", "",
            f"판정: 데이터셋 {nt}종에서 95% 구간의 부호를 세면 tau0 − fixed8은 {Cs('tau0-fixed8')}, top5 − fixed8은 "
            f"{Cs('top5-fixed8')}, top10 − fixed8은 {Cs('top10-fixed8')}이다. top10 − tau0은 {Cs('top10-tau0')}, "
            f"top5 − tau0은 {Cs('top5-tau0')}, top10 − top5는 {Cs('top10-top5')}, fixed4 − fixed8은 "
            f"{Cs('fixed4-fixed8')}이다. fixed4 대비 decode 느려짐은 데이터셋 평균으로 top5 "
            + (f"{sl['top5']:+.1f}%" if sl["top5"] is not None else "—") + ", top10 "
            + (f"{sl['top10']:+.1f}%" if sl["top10"] is not None else "—") + ", fixed8 "
            + (f"{sl['fixed8']:+.1f}%" if sl["fixed8"] is not None else "—") + "이다. 데이터셋별(점수 − fixed8 ×100 "
            "[95%]): " + "; ".join(verdict) + ".", "",
            f"생성 {Now()}, `{out}`. calib(lcc_e, niah_mk, fineweb_edu)에 들어가지 않은 LongBench-E 데이터셋이다. "
            f"문항은 데이터셋마다 `{sett['selection']}`이고 번호는 `selection.json`에 있다. 로딩·자르기·프롬프트·채점은 "
            f"step29/step35의 hotpotqa_e 경로(longbench_eval.load_task, Builder(max_prompt_tokens {sett['max_prompt_tokens']}), "
            "strip_think, score_item)이고, longbench_eval.py에 없는 데이터셋의 프롬프트 틀·max_new_tokens·chat 틀 생략·첫 줄 "
            "채점·지표는 공식 LongBench 파일(data/longbench_v1/official)에서 실행 중에만 넣었다. "
            f"top5 = {sett['keep8']['top5']}, top10 = {sett['keep8']['top10']}. prefill은 fixed4만 4bit, 나머지는 8bit. "
            f"KV는 양자화하지 않은 16bit(모델 dtype float16, step35와 같은 PreallocCache), 탐욕 생성, 다시 계산 없음. 짝지은 bootstrap {args.boot}회, seed {args.seed}(비교마다 새 rng).", ""]
    if ex:
        head += ["뺀 데이터셋: " + "; ".join(f"{t} ({r})" for t, r in ex.items()) + ".", ""]
    tail = ["ms/token = decode forward 시간 합(동기화) / (자기 출력 토큰 − 1) 합. 한 데이터셋의 다섯 구성은 같은 GPU에서 "
            "같은 문항으로 잰다. 출력이 fixed8과 같은 문항 %: 출력 토큰열 전체가 같은 문항. (점수 − fixed8) / fixed8 %는 평균 "
            "점수끼리의 비율이다."]
    ck = []
    for l, c in checks.items():
        if c is None:
            ck.append(f"- lane {l}: keep8 확인 기록 없음")
            continue
        rows = c["rows"]
        ck.append(f"- lane {l} ({c['device']}, 데이터셋마다 {c['items_per_task']}문항): keep8 = 36개 전부 → fixed8 출력과 같음 "
                  f"{sum(r['all36_eq_fixed8'] for r in rows)}/{len(rows)}; keep8 = [] → tau0 출력과 같음 "
                  f"{sum(r['none_eq_tau0'] for r in rows)}/{len(rows)}; 4bit prefill + keep8 = [] → fixed4 출력과 같음 "
                  f"{sum(r['pre4_none_eq_fixed4'] for r in rows)}/{len(rows)}; 보기 대 실제 내림 logit 최대 차이 "
                  + ", ".join(f"{m} {v['view_vs_real_maxabs']}" for m, v in c["view_vs_real"].items()))
    j["keep8_checks"] = checks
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
        if name == "run":
            r.add_argument("--tasks", required=True, help="comma list of datasets")
            r.add_argument("--limit", type=int, default=0, help="first N items per dataset (smoke)")
            r.add_argument("--est", default=None, help="JSON of est_item parameters (ETA only)")
            r.add_argument("--eta", default=None)
            r.add_argument("--eta-all", default=None, help="combined ETA file (concatenates the lane*.eta files)")
        else:
            r.add_argument("--n", type=int, default=2, help="items per dataset")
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
