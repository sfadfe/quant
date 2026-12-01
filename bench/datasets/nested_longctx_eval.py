#!/usr/bin/env python3
"""Long-context accuracy of the per-layer bit configs the nested serving bench used.

Two self-generated, length-controlled tasks in the style of RULER (not RULER itself):
  niah_mk  multi-key needle retrieval in a wikitext-2 haystack (local HF cache):
           one target "One of the special magic numbers for {key} is: {7 digits}." plus
           distractor needles with other keys at random depths; correct if the target
           number appears in the output.
  vt       variable tracking: chains "VAR A = 12345", "VAR B = VAR A", ... scattered
           through repeated noise sentences; score = fraction of the target chain's
           variable names in the output; strict = all of them.
Prompts use the Qwen3 chat template (enable_thinking=False); total prompt tokens are in
[ctx - 64, ctx]. Item i of (task, ctx) is seeded by (task, ctx, i) only, so every config
and both checkpoints see the same prompt (paired comparisons). Greedy decoding through
the bench serving path (load_nested_model defaults + nested_bench.timed_generate).

Each distinct (checkpoint, bits_per_layer) is evaluated once per ctx; policies that had
that config at that ctx (sweep raw JSON steps) share the records.

  python nested_longctx_eval.py calib --out-dir D --round 1 --task niah_mk --device cuda:0 [settings flags]
  python nested_longctx_eval.py init  --out-dir D [settings flags]     # settings.json + plan.json
  python nested_longctx_eval.py run   --out-dir D --lane 0 --device cuda:0 --items 0 25
  python nested_longctx_eval.py bf16  --out-dir D --device cuda:0 --items 0 25
  python nested_longctx_eval.py summarize --out-dir D                  # metrics.md / metrics.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import string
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

QUANT = REPO / "quantized"
SWEEP = REPO / "results" / "20261123T033328Z_kvpre_mlpchunk2"
SWEEP_ARENA = REPO / "results" / "20261123T033328Z_kvpre_mlpchunk2_arena"
CTXS = [4096, 8192, 16384, 24576, 32768]
TASKS = ["niah_mk", "vt"]
# Row name -> (sweep dir, policy in that dir, nested tag) // 행 이름 -> (스윕 디렉터리, 해당 디렉터리 내 정책, nested 태그)
ROWS: dict[str, tuple[Path, str, str]] = {
    "fixed8": (SWEEP, "fixed8", "843"),
    "fixed4": (SWEEP, "fixed4", "843"),
    "fixed3": (SWEEP, "fixed3", "843"),
    "adaptive843": (SWEEP, "adaptive843", "843"),
    "adaptive842": (SWEEP, "adaptive842", "842"),
    "adaptive843+arena": (SWEEP_ARENA, "adaptive843", "843"),
    "adaptive842+arena": (SWEEP_ARENA, "adaptive842", "842"),
}
CKPT = {"843": QUANT / "Qwen3-8B-MatGPTQ-843", "842": QUANT / "Qwen3-8B-MatGPTQ-842"}
BF16_DIR = QUANT / "Qwen3-8B-BF16"
# Measured bench prefill seconds per ctx (+ ~0.5 s decode), for lane balancing / ETA only // 레인 균형 및 ETA 계산 전용 ctx별 측정 bench prefill 시간 (+ 약 0.5 s decode)
COST_S = {4096: 0.7, 8192: 1.5, 16384: 3.4, 24576: 5.7, 32768: 8.5}
DECODE_S = 0.5

DEFAULT_SETTINGS = {
    "niah_distractors": 4,
    "niah_max_new": 32,
    "niah_confusable": 0.0,  # Fraction of distractor keys sharing one word with the target key // 대상 키와 한 단어를 공유하는 방해 키 비율
    "vt_chains": 2,  # Total chains incl. the target one // 대상 체인을 포함한 전체 체인 수
    "vt_hops": 4,  # Assignments after the value one -> hops + 1 names per chain // 값 할당 이후 대입 수 -> 체인당 hops + 1개 이름
    "vt_max_new": 64,
    "vt_count_hint": False,  # Question states the chain-following rule and the number of target variables // 질문에 체인 추적 규칙과 대상 변수 수 명시 여부
    "vt_answer_prefix": False,  # RULER-style answer prefix appended after the assistant generation prompt // assistant 생성 프롬프트 뒤에 붙는 RULER 형식 정답 접두사
    "slack_tokens": 64,  # Prompt tokens in [ctx - slack, ctx] // [ctx - slack, ctx] 범위의 프롬프트 토큰 수
    "aim_below_ctx": 24,
}

ADJ = ("amber azure bitter brave calm clever crimson curious dusty eager faded fancy fierce frosty gentle "
       "glossy golden hollow humble icy jolly keen lively lonely lucky mellow misty modest noble odd "
       "pale plain proud quiet rapid rusty sandy silent silky smooth solid spicy steady sturdy sunny "
       "swift tender tidy velvet vivid wary wild windy witty young").split()
NOUN = ("anchor badger banner beacon bison cactus canyon castle cedar comet compass coral cricket dagger "
        "desert dolphin ember falcon feather forest fountain garnet glacier harbor helmet heron island "
        "jaguar kettle lantern lemon meadow mirror orchid otter panther pebble pigeon pillar quartz "
        "raven ribbon saddle salmon shadow spruce summit temple thistle tiger tulip valley violin walrus "
        "willow wizard").split()
NOISE = ["The grass is green.", "The sky is blue.", "The sun is yellow.", "Here we go.", "There and back again."]

NIAH_PRE = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. "
            "I will quiz you about the numbers afterwards.\n\n")
NIAH_Q = ("\n\nWhat is the special magic number for {key} mentioned in the provided text? "
          "Answer with only the number.")
VT_PRE = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
VT_Q = ("\n\nQuestion: Find all variables that are assigned the value {value} in the text above. "
        "Answer with only the variable names, separated by commas.")
VT_ANSWER = "Answer: According to the chain(s) of variable assignment in the text above, {n} variables are assigned the value {value}, they are:"
VT_Q_HINT = ("\n\nQuestion: Find all variables that are assigned the value {value} in the text above, either directly "
             "or through a chain of assignments. There are {n} such variables. "
             "Answer with only the variable names, separated by commas.")


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def HistStr(bits: list[int]) -> str:
    h: dict[int, int] = {}
    for b in bits:
        h[b] = h.get(b, 0) + 1
    return "/".join(f"{b}b:{n}" for b, n in sorted(h.items(), key=lambda kv: -kv[0]))


def CfgKey(bits: list[int]) -> str:
    return "".join(str(b) for b in bits)


def StripThink(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = re.sub(r"<think>.*", "", s, flags=re.S)  # Unterminated think block // 닫히지 않은 think 블록 제거
    return s.strip()


def RecKey(r: dict[str, Any]) -> tuple:
    return (r["task"], int(r["ctx"]), r["tag"], r["cfg"], int(r["item"]))


def ReadJsonl(paths) -> dict[tuple, dict[str, Any]]:
    out: dict[tuple, dict[str, Any]] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # Torn last line after a kill // 강제 종료 후 잘린 마지막 줄 무시
                continue
            out[RecKey(r)] = r
    return out


# Prompts // 프롬프트 생성


def CleanWikitext(texts: list[str]) -> str:
    lines = []
    for t in texts:
        t = t.strip()
        if not t or t.startswith("= "):
            continue
        t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        t = re.sub(r" ([.,;:!?)\]'])", r"\1", t)
        t = re.sub(r"([(\[]) ", r"\1", t)
        t = t.replace(" n't", "n't")
        lines.append(t)
    return "\n".join(lines)


class Prompts:
    def __init__(self, tok, st: dict[str, Any]) -> None:
        from nested_ppl import LoadWikitextTest

        self.tok = tok
        self.st = st
        self.hay_ids = tok(CleanWikitext(LoadWikitextTest()), add_special_tokens=False).input_ids
        self.cache: dict[tuple, dict[str, Any]] = {}

    def Chat(self, user: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def Ntok(self, s: str) -> int:
        return len(self.tok(s, add_special_tokens=False).input_ids)

    def Fit(self, build, n0: int, ctx: int, per_unit: float) -> tuple[str, int, int]:
        lo, hi = ctx - int(self.st["slack_tokens"]), ctx
        aim = ctx - int(self.st["aim_below_ctx"])
        n = n0
        for _ in range(12):
            p = build(n)
            t = self.Ntok(p)
            if lo <= t <= hi:
                return p, t, n
            n = max(1, n + int(round((aim - t) / per_unit)))
        raise RuntimeError(f"could not fit prompt into [{lo}, {hi}] (last {t} tokens)")

    def Get(self, task: str, ctx: int, item: int) -> dict[str, Any]:
        k = (task, ctx, item)
        if k not in self.cache:
            self.cache[k] = self.Niah(ctx, item) if task == "niah_mk" else self.Vt(ctx, item)
        return self.cache[k]

    def Niah(self, ctx: int, item: int) -> dict[str, Any]:
        rng = random.Random(f"niah_mk|{ctx}|{item}")
        n_needles = 1 + int(self.st["niah_distractors"])
        pairs = rng.sample([(a, b) for a in ADJ for b in NOUN], n_needles)
        n_conf = int(round(float(self.st.get("niah_confusable", 0.0)) * (n_needles - 1)))
        used = set(pairs)
        ta, tn = pairs[0]
        for j in range(1, 1 + n_conf):
            while True:
                cand = (ta, rng.choice(NOUN)) if rng.random() < 0.5 else (rng.choice(ADJ), tn)
                if cand not in used:
                    break
            used.discard(pairs[j])
            used.add(cand)
            pairs[j] = cand
        keys = [f"{a}-{b}" for a, b in pairs]
        nums = rng.sample(range(1_000_000, 10_000_000), n_needles)
        depths = [rng.random() for _ in range(n_needles)]
        start = rng.randrange(0, len(self.hay_ids) - ctx - 1)
        needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, nums)]
        q = NIAH_Q.format(key=keys[0])

        def Build(n_hay: int) -> str:
            body = self.tok.decode(self.hay_ids[start : start + n_hay])
            bounds = [m.start() + 1 for m in re.finditer(r"[.!?]\s", body)] or [len(body)]
            ins = []
            for d, nd in zip(depths, needles):
                tgt = d * len(body)
                pos = min(bounds, key=lambda b: abs(b - tgt))
                ins.append((pos, nd))
            for pos, nd in sorted(ins, key=lambda x: -x[0]):
                body = body[:pos] + " " + nd + body[pos:]
            return self.Chat(NIAH_PRE + body + q)

        p, t, n = self.Fit(Build, ctx - 120 - 20 * n_needles, ctx, 1.0)
        return {
            "prompt": p, "prompt_tokens": t, "gold": str(nums[0]), "target_key": keys[0],
            "target_depth": round(depths[0], 4), "distractor_numbers": [str(x) for x in nums[1:]],
            "max_new": int(self.st["niah_max_new"]),
        }

    def Vt(self, ctx: int, item: int) -> dict[str, Any]:
        rng = random.Random(f"vt|{ctx}|{item}")
        n_ch, hops = int(self.st["vt_chains"]), int(self.st["vt_hops"])
        names: list[str] = []
        seen = set()
        while len(names) < n_ch * (hops + 1):
            s = "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
            if s not in seen:
                seen.add(s)
                names.append(s)
        chains = [names[c * (hops + 1) : (c + 1) * (hops + 1)] for c in range(n_ch)]
        values = rng.sample(range(10_000, 100_000), n_ch)
        stmts = []  # (depth, order, text) // (깊이, 순서, 텍스트) 목록
        for c, ch in enumerate(chains):
            ds = sorted(rng.random() for _ in range(hops + 1))
            for j, (d, nm) in enumerate(zip(ds, ch)):
                rhs = str(values[c]) if j == 0 else f"VAR {ch[j - 1]}"
                stmts.append((d, c, j, f"VAR {nm} = {rhs}."))
        phase = rng.randrange(len(NOISE))
        q = (VT_Q_HINT if self.st.get("vt_count_hint") else VT_Q).format(value=values[0], n=hops + 1)
        ans = VT_ANSWER.format(value=values[0], n=hops + 1) if self.st.get("vt_answer_prefix") else ""

        def Build(n_sent: int) -> str:
            sents = [NOISE[(phase + k) % len(NOISE)] for k in range(n_sent)]
            ins = sorted(((int(round(d * n_sent)), c, j, s) for d, c, j, s in stmts), key=lambda x: (x[0], x[2], x[1]))
            out, it = [], 0
            for k in range(n_sent + 1):
                while it < len(ins) and ins[it][0] == k:
                    out.append(ins[it][3])
                    it += 1
                if k < n_sent:
                    out.append(sents[k])
            return self.Chat(VT_PRE + " ".join(out) + q) + ans

        per = self.Ntok(" ".join(NOISE)) / len(NOISE)
        p, t, n = self.Fit(Build, int((ctx - 150) / per), ctx, per)
        return {
            "prompt": p, "prompt_tokens": t, "gold": chains[0], "value": values[0],
            "distractor_names": [x for ch in chains[1:] for x in ch],
            "max_new": int(self.st["vt_max_new"]),
        }


def Score(task: str, item: dict[str, Any], out: str) -> dict[str, Any]:
    if task == "niah_mk":
        hit = item["gold"] in out
        return {"score": 1.0 if hit else 0.0, "strict": hit,
                "distractor_hit": any(d in out for d in item["distractor_numbers"])}
    found = [n for n in item["gold"] if re.search(rf"\b{n}\b", out)]
    extra = [n for n in item["distractor_names"] if re.search(rf"\b{n}\b", out)]
    return {"score": len(found) / len(item["gold"]), "strict": len(found) == len(item["gold"]),
            "n_found": len(found), "n_distractor_names": len(extra)}


# Generation // 생성


def GenOne(model, tok, pr: dict[str, Any], dev) -> dict[str, Any]:
    from nested_bench import TimedGenerate

    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    n_in = int(ids["input_ids"].shape[1])
    r = TimedGenerate(model, ids, pr["max_new"])
    text = tok.decode(r["out"][0][n_in:], skip_special_tokens=True)
    del r["out"], ids
    return {"output": text, "total_s": round(r["total_s"], 4), "prefill_s": round(r["prefill_s"], 4),
            "decode_s": round(r["decode_s"], 4), "new_tokens": r["new_tokens"]}


def MakeRecord(task, ctx, tag, cfg, item, pr, g, extra) -> dict[str, Any]:
    out = StripThink(g["output"])
    rec = {"task": task, "ctx": ctx, "tag": tag, "cfg": cfg, "item": item,
           "prompt_tokens": pr["prompt_tokens"],
           "prompt_sha1": hashlib.sha1(pr["prompt"].encode()).hexdigest()[:16],
           "gold": pr["gold"], "output": g["output"]}
    rec.update(Score(task, pr, out))
    rec.update({k: g[k] for k in ("total_s", "prefill_s", "decode_s", "new_tokens")})
    rec.update(extra)
    rec["t"] = Now()
    return rec


class Appender:
    def __init__(self, path: Path) -> None:
        self.f = path.open("a")

    def Write(self, rec: dict[str, Any]) -> None:
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()


# Plan // 실행 계획


def BuildPlan() -> dict[str, Any]:
    cfgs: dict[tuple[str, str], dict[str, Any]] = {}
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    for row, (d, pol, tag) in ROWS.items():
        raw = json.loads((d / f"raw_{pol}.json").read_text())
        if Path(raw["meta"]["ckpt_dir"]).name != CKPT[tag].name:
            raise SystemExit(f"[error] {row}: ckpt {raw['meta']['ckpt_dir']} != {CKPT[tag]}")
        steps = {int(s["ctx_len"]): s for s in raw["steps"]}
        cells[row] = {}
        for ctx in CTXS:
            if ctx not in steps:
                raise SystemExit(f"[error] {row}: no step at ctx {ctx}")
            bits = [int(b) for b in steps[ctx]["bits_per_layer"]]
            k = CfgKey(bits)
            c = cfgs.setdefault((tag, k), {"tag": tag, "cfg": k, "hist": HistStr(bits), "bits": bits,
                                           "ctxs": [], "uses": []})
            if ctx not in c["ctxs"]:
                c["ctxs"].append(ctx)
            c["uses"].append({"row": row, "ctx": ctx})
            cells[row][str(ctx)] = {"tag": tag, "cfg": k, "hist": c["hist"]}
    clist = list(cfgs.values())
    for c in clist:
        c["ctxs"].sort()
        c["cost_s_per_item"] = round(sum(COST_S[x] + DECODE_S for x in c["ctxs"]) * len(TASKS), 2)
    # Lanes: 842 on lane 1, then 843 configs largest-first onto the lighter lane // 레인 배정: 842는 레인 1, 이후 843 설정은 큰 것부터 가벼운 레인에 배치
    load = [0.0, 0.0]
    for c in clist:
        if c["tag"] == "842":
            c["lane"] = 1
            load[1] += c["cost_s_per_item"]
    for c in sorted((c for c in clist if c["tag"] == "843"), key=lambda c: (-c["cost_s_per_item"], -sum(c["bits"]))):
        ln = 0 if load[0] <= load[1] else 1
        c["lane"] = ln
        load[ln] += c["cost_s_per_item"]
    return {"created": Now(), "sweep": str(SWEEP), "sweep_arena": str(SWEEP_ARENA), "ctxs": CTXS, "tasks": TASKS,
            "rows": {r: {"sweep_dir": str(v[0]), "policy": v[1], "tag": v[2]} for r, v in ROWS.items()},
            "cells": cells, "configs": clist, "lane_cost_s_per_item": [round(x, 2) for x in load]}


def SettingsFromArgs(args) -> dict[str, Any]:
    st = dict(DEFAULT_SETTINGS)
    for k in DEFAULT_SETTINGS:
        v = getattr(args, k, None)
        if v is not None:
            st[k] = v
    return st


def CmdInit(args) -> int:
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    st = SettingsFromArgs(args)
    sp = out / "settings.json"
    if sp.exists() and json.loads(sp.read_text()) != st and not args.force:
        raise SystemExit(f"[error] {sp} exists with different settings (use --force)")
    sp.write_text(json.dumps(st, indent=2) + "\n")
    plan = BuildPlan()
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for c in plan["configs"]:
        print(f"lane{c['lane']} {c['tag']} {c['hist']:>14} ctx={c['ctxs']} cost/item={c['cost_s_per_item']}s")
    print(f"lane cost s/item: {plan['lane_cost_s_per_item']}")
    return 0


# Run (nested) // 실행 (nested)


def CmdRun(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_linear import BitStates, DemoteLayer, LayerBits, LoadNestedModel, WidthsForCkpt

    out: Path = args.out_dir
    st = json.loads((out / "settings.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    items = list(range(args.items[0], args.items[1]))
    rec_path = out / f"records_lane{args.lane}.jsonl"
    done = ReadJsonl(out.glob("records_lane*.jsonl"))

    def Log(msg: str) -> None:
        print(f"[lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    p = Prompts(tok, st)
    app = Appender(rec_path)
    lane_cfgs = [c for c in plan["configs"] if c["lane"] == args.lane]

    def Pending(c) -> int:
        return sum(1 for ctx in c["ctxs"] for t in TASKS for i in items if (t, ctx, c["tag"], c["cfg"], i) not in done)

    Log(f"items {items[0]}..{items[-1]} configs={len(lane_cfgs)} pending={sum(Pending(c) for c in lane_cfgs)} device={dev}")
    t_lane = time.perf_counter()
    n_done = 0
    for tag in ("843", "842"):
        todo = [c for c in lane_cfgs if c["tag"] == tag and Pending(c)]
        if not todo:
            continue
        ckpt = CKPT[tag]
        _, widths = WidthsForCkpt(ckpt)
        states = BitStates(widths)
        model = None
        cur = None
        n_layers = None
        while todo:
            def Reach(c) -> bool:
                return cur is not None and all(
                    t in states and states.index(t) >= states.index(b) for b, t in zip(cur, c["bits"]))
            cand = [c for c in todo if Reach(c)]
            if not cand:
                if model is not None:
                    Log(f"reload {tag} (next configs not reachable from {HistStr(cur)})")
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                _, model, _ = LoadNestedModel(BF16_DIR, ckpt, states[0], str(dev), log=Log)
                n_layers = int(model.config.num_hidden_layers)
                cur = LayerBits(model, n_layers)
                cand = [c for c in todo if Reach(c)]
            c = max(cand, key=lambda c: (sum(c["bits"]), c["cfg"]))
            todo.remove(c)
            for l in range(n_layers):
                while cur[l] != c["bits"][l]:
                    nxt = states[states.index(cur[l]) + 1]
                    DemoteLayer(model, l, nxt)
                    cur[l] = nxt
            gc.collect()
            torch.cuda.empty_cache()
            got = LayerBits(model, n_layers)
            if got != c["bits"]:
                raise RuntimeError(f"bits mismatch: {CfgKey(got)} != {c['cfg']}")
            Log(f"config {tag} {c['hist']} ctx={c['ctxs']} pending={Pending(c)}")
            for ctx in c["ctxs"]:
                for task in TASKS:
                    t0 = time.perf_counter()
                    sc = []
                    for i in items:
                        k = (task, ctx, tag, c["cfg"], i)
                        if k in done:
                            continue
                        pr = p.Get(task, ctx, i)
                        g = GenOne(model, tok, pr, dev)
                        rec = MakeRecord(task, ctx, tag, c["cfg"], i, pr, g,
                                          {"hist": c["hist"], "lane": args.lane, "device": str(dev)})
                        app.Write(rec)
                        done[k] = rec
                        sc.append(rec["score"])
                        n_done += 1
                    if sc:
                        Log(f"  {tag} {c['hist']:>14} {task:7s} ctx={ctx:5d} n={len(sc)} mean={sum(sc) / len(sc):.3f} "
                            f"{time.perf_counter() - t0:.1f}s")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    Log(f"lane done: {n_done} records in {time.perf_counter() - t_lane:.1f}s")
    return 0


# Calibration // calibration 실행부


def CmdCalib(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_linear import LoadNestedModel

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    st = SettingsFromArgs(args)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    p = Prompts(tok, st)
    _, model, _ = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(dev), log=print)
    items = list(range(args.items[0], args.items[1]))
    res: dict[str, Any] = {"round": args.round, "task": args.task, "settings": st, "items": [items[0], items[-1]],
                           "config": "843 all-8", "device": str(dev), "acc": {}, "strict": {}, "outputs": {}}
    app = Appender(out / f"calib_r{args.round}_{args.task}.jsonl")
    for ctx in args.ctxs:
        sc, stc = [], []
        for i in items:
            pr = p.Get(args.task, ctx, i)
            g = GenOne(model, tok, pr, dev)
            rec = MakeRecord(args.task, ctx, "843", "8" * 36, i, pr, g, {"round": args.round})
            app.Write(rec)
            sc.append(rec["score"])
            stc.append(1.0 if rec["strict"] else 0.0)
            print(f"[calib r{args.round}] {args.task} ctx={ctx} item={i} tok={pr['prompt_tokens']} score={rec['score']:.2f} "
                  f"prefill={g['prefill_s']:.2f}s out={StripThink(g['output'])[:80]!r}", flush=True)
        res["acc"][str(ctx)] = sum(sc) / len(sc)
        res["strict"][str(ctx)] = sum(stc) / len(stc)
    (out / f"calib_r{args.round}_{args.task}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[calib r{args.round}] {args.task} acc={res['acc']} strict={res['strict']}", flush=True)
    return 0


# BF16 reference // BF16 기준선


def CmdBf16(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nested_bench import TimedGenerate

    out: Path = args.out_dir
    st = json.loads((out / "settings.json").read_text())
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    items = list(range(args.items[0], args.items[1]))
    tag = f"lane{args.lane}"
    done = ReadJsonl(out.glob("records_bf16_lane*.jsonl"))
    status_path = out / f"bf16_status_{tag}.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"oom_ctx": {}}
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    p = Prompts(tok, st)
    model = AutoModelForCausalLM.from_pretrained(str(BF16_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.eval()
    app = Appender(out / f"records_bf16_{tag}.jsonl")

    def Log(msg: str) -> None:
        print(f"[bf16 {tag} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    Log(f"items {items[0]}..{items[-1]} device={dev}")
    for ctx in CTXS:
        if str(ctx) in status["oom_ctx"]:
            continue
        for task in TASKS:
            if str(ctx) in status["oom_ctx"]:
                break
            sc = []
            for i in items:
                k = (task, ctx, "bf16", "bf16", i)
                if k in done:
                    continue
                pr = p.Get(task, ctx, i)
                ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
                ids = {kk: v.to(dev) for kk, v in ids.items()}
                try:
                    r = TimedGenerate(model, ids, pr["max_new"], kv="dynamic")
                except torch.OutOfMemoryError as e:
                    status["oom_ctx"][str(ctx)] = f"{task} item {i}: {str(e)[:200]}"
                    status_path.write_text(json.dumps(status, indent=2) + "\n")
                    Log(f"OOM at ctx={ctx} ({task} item {i}): skipping this ctx")
                    del ids
                    gc.collect()
                    torch.cuda.empty_cache()
                    break
                text = tok.decode(r["out"][0][int(ids["input_ids"].shape[1]):], skip_special_tokens=True)
                g = {"output": text, "total_s": round(r["total_s"], 4), "prefill_s": round(r["prefill_s"], 4),
                     "decode_s": round(r["decode_s"], 4), "new_tokens": r["new_tokens"]}
                del r, ids
                rec = MakeRecord(task, ctx, "bf16", "bf16", i, pr, g,
                                  {"hist": "bf16", "lane": args.lane, "device": str(dev),
                                   "path": "stock HF AutoModelForCausalLM bfloat16 sdpa DynamicCache"})
                app.Write(rec)
                done[k] = rec
                sc.append(rec["score"])
            if sc:
                Log(f"  {task:7s} ctx={ctx:5d} n={len(sc)} mean={sum(sc) / len(sc):.3f}")
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    Log("done")
    return 0


# Summarize // 요약


def Wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def BootCi(x: list[float], b: int = 10000, seed: int = 0) -> tuple[float, float]:
    import numpy as np

    if not x:
        return (float("nan"), float("nan"))
    a = np.asarray(x, dtype=float)
    if np.all(a == a[0]):
        return (float(a[0]), float(a[0]))
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), size=(b, len(a)))].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def LoadSweepRows() -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for row, (d, pol, _) in ROWS.items():
        with (d / "summary.csv").open() as f:
            for r in csv.DictReader(f):
                if r["policy"] == pol and int(r["ctx"]) in CTXS:
                    out[(row, int(r["ctx"]))] = r
    return out


def CmdSummarize(args) -> int:
    out: Path = args.out_dir
    st = json.loads((out / "settings.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    recs = ReadJsonl(out.glob("records_lane*.jsonl"))
    brecs = ReadJsonl(out.glob("records_bf16_lane*.jsonl"))
    sweep = LoadSweepRows()
    rows = list(ROWS)
    bf16_oom: dict[str, str] = {}
    for p in out.glob("bf16_status_lane*.json"):
        bf16_oom.update(json.loads(p.read_text()).get("oom_ctx", {}))

    def CellItems(tag, cfg, task, ctx, src) -> dict[int, dict[str, Any]]:
        return {k[4]: r for k, r in src.items() if k[0] == task and k[1] == ctx and k[2] == tag and k[3] == cfg}

    metrics: dict[str, Any] = {"generated": Now(), "settings": st, "tasks": TASKS, "ctxs": CTXS, "rows": {}, "bf16": {},
                               "paired": {}, "bf16_oom_ctx": bf16_oom}
    per: dict[tuple[str, int, str], dict[int, dict[str, Any]]] = {}
    for row in rows:
        metrics["rows"][row] = {}
        for ctx in CTXS:
            c = plan["cells"][row][str(ctx)]
            sw = sweep.get((row, ctx), {})
            m: dict[str, Any] = {"hist": c["hist"], "tag": c["tag"], "cfg": c["cfg"],
                                 "task_s": float(sw["task_s"]) if sw.get("task_s") else None,
                                 "prefill_s": float(sw["prefill_s"]) if sw.get("prefill_s") else None,
                                 "decode_s": float(sw["decode_s"]) if sw.get("decode_s") else None,
                                 "peak_alloc_gib": float(sw["peak_alloc_gib"]) if sw.get("peak_alloc_gib") else None,
                                 "peak_rsvd_gib": float(sw["peak_rsvd_gib"]) if sw.get("peak_rsvd_gib") else None,
                                 "over_budget": sw.get("over_budget") == "True"}
            for task in TASKS:
                it = CellItems(c["tag"], c["cfg"], task, ctx, recs)
                per[(row, ctx, task)] = it
                m[task] = SummTask(task, it)
            metrics["rows"][row][str(ctx)] = m
    for ctx in CTXS:
        metrics["bf16"][str(ctx)] = {task: SummTask(task, CellItems("bf16", "bf16", task, ctx, brecs)) for task in TASKS}

    # Paired diffs vs baselines (items present in both) // 기준선 대비 쌍 비교 차이 (양쪽에 모두 있는 항목)
    for base in ("fixed4", "fixed8"):
        metrics["paired"][base] = {}
        for row in rows:
            metrics["paired"][base][row] = {}
            for ctx in CTXS:
                d: dict[str, Any] = {}
                same = plan["cells"][row][str(ctx)]["cfg"] == plan["cells"][base][str(ctx)]["cfg"] and \
                    plan["cells"][row][str(ctx)]["tag"] == plan["cells"][base][str(ctx)]["tag"]
                for task in TASKS:
                    for metric in (("score", "strict") if task == "vt" else ("score",)):
                        a, b = per[(row, ctx, task)], per[(base, ctx, task)]
                        ii = sorted(set(a) & set(b))
                        diffs = [float(a[i][metric]) - float(b[i][metric]) for i in ii]
                        lo, hi = BootCi(diffs, seed=ctx)
                        d[f"{task}_{metric}"] = {"n": len(ii), "diff": (sum(diffs) / len(diffs)) if diffs else None,
                                                 "ci95": [lo, hi], "same_config": same}
                metrics["paired"][base][row][str(ctx)] = d

    calib = []
    for p in sorted(out.glob("calib_r*_*.json")):
        x = json.loads(p.read_text())
        calib.append({k: x[k] for k in ("round", "task", "settings", "items", "acc", "strict")})
    metrics["calibration"] = calib
    status = {p.name: True for p in out.glob("block*.done")}
    metrics["markers"] = sorted(status)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "metrics.md").write_text(RenderMd(out, metrics, plan) + "\n")
    print(f"[summary] wrote {out / 'metrics.md'} {out / 'metrics.json'} records={len(recs)} bf16={len(brecs)}", flush=True)
    return 0


def SummTask(task: str, it: dict[int, dict[str, Any]]) -> dict[str, Any]:
    n = len(it)
    if n == 0:
        return {"n": 0}
    s = [float(r["score"]) for r in it.values()]
    k = sum(1 for r in it.values() if r["strict"])
    res = {"n": n, "acc": sum(s) / n, "wall_s_mean": sum(float(r["total_s"]) for r in it.values()) / n,
           "prompt_tokens_mean": sum(int(r["prompt_tokens"]) for r in it.values()) / n}
    if task == "niah_mk":
        res["ci95"] = list(Wilson(k, n))
        res["distractor_hit_rate"] = sum(1 for r in it.values() if r.get("distractor_hit")) / n
    else:
        res["ci95"] = list(BootCi(s))
        res["strict_acc"] = k / n
        res["strict_ci95"] = list(Wilson(k, n))
    return res


def RenderMd(out: Path, metrics: dict[str, Any], plan: dict[str, Any]) -> str:
    st = metrics["settings"]
    rows = list(ROWS)

    def Pct(x):
        return "" if x is None else f"{100 * x:.1f}"

    def AccCell(t: dict[str, Any], key="acc", ci="ci95") -> str:
        if not t or not t.get("n"):
            return "—"
        return f"{Pct(t[key])} [{Pct(t[ci][0])}, {Pct(t[ci][1])}]"

    def F2(x, nd=2):
        return "" if x is None else f"{x:.{nd}f}"

    ns = sorted({metrics["rows"][r][str(c)][t].get("n", 0) for r in rows for c in CTXS for t in TASKS})
    l = [f"# Long-context accuracy of nested bit configs: {out.name}", ""]
    l.append(f"Updated {metrics['generated']}. Completed markers: {', '.join(metrics['markers']) or 'none'}. "
             f"Items per (task, ctx, config) so far: n in {ns} (target 100).")
    l.append("")
    l.append("Tasks are **self-generated, RULER-style** (not RULER itself), seeded by (task, ctx, item); every config sees "
             "identical prompts, so differences are paired. Qwen3 chat template, `enable_thinking=False`, greedy, "
             "bench serving path (fused kernels, prealloc KV). Total prompt tokens in "
             f"[ctx - {st['slack_tokens']}, ctx].")
    l.append("")
    l.append("Frozen task settings:")
    l.append(f"- niah_mk (multi-key needle): wikitext-2 test haystack (local cache), 1 target + "
             f"{st['niah_distractors']} distractor needles ({100 * st.get('niah_confusable', 0.0):.0f}% share one key word with the target) `One of the special magic numbers for {{adj-noun}} is: "
             f"{{7 digits}}.` at uniform random depths (sentence boundaries); correct if the target number is in the "
             f"output. max_new_tokens={st['niah_max_new']}.")
    l.append(f"- vt (variable tracking): {st['vt_chains']} chains (1 target) x {st['vt_hops']} hops "
             f"({st['vt_hops'] + 1} names per chain, 5 random capitals), 5-digit values, statements at sorted random "
             f"depths in repeated noise sentences; question "
             + ("states the chain rule and the number of target names" if st.get("vt_count_hint") else "plain")
             + ("; RULER-style answer prefix after the generation prompt" if st.get("vt_answer_prefix") else "")
             + f"; score = fraction of target names in output, strict = all. "
             f"max_new_tokens={st['vt_max_new']}.")
    l.append("- task_s / VRAM / over-12-GiB come from the final sweep `summary.csv` "
             "(task_s = prefill ctx + 64-token decode; peak alloc / reserved GiB). Arena rows use the arena sweep's bit "
             "configs evaluated through the non-arena path.")
    l.append("- CIs: niah and vt-strict Wilson 95%; vt fraction bootstrap 95% (10k). Paired diffs: per-item difference, "
             "paired bootstrap 95% (10k) over items present in both.")
    if metrics["calibration"]:
        l.append("")
        l.append("Calibration (843 all-8 config, items 1000-1009, disjoint from eval items 0-99):")
        l.append("")
        l.append("| round | task | settings | acc @8192 | acc @32768 | strict @8192 | strict @32768 |")
        l.append("|---:|---|---|---:|---:|---:|---:|")
        for c in sorted(metrics["calibration"], key=lambda c: (c["round"], c["task"])):
            s = c["settings"]
            ss = (f"distractors={s['niah_distractors']} confusable={s.get('niah_confusable', 0.0)}" if c["task"] == "niah_mk"
                  else f"chains={s['vt_chains']} hops={s['vt_hops']} count_hint={bool(s.get('vt_count_hint'))} "
                  f"answer_prefix={bool(s.get('vt_answer_prefix'))}")
            l.append(f"| {c['round']} | {c['task']} | {ss} | {Pct(c['acc'].get('8192'))} | {Pct(c['acc'].get('32768'))} | "
                     f"{Pct(c['strict'].get('8192'))} | {Pct(c['strict'].get('32768'))} |")
    l.append("")
    for ctx in CTXS:
        l.append(f"## ctx {ctx}")
        l.append("")
        l.append("| policy | bits | task_s | peak alloc GiB | peak rsvd GiB | >12 GiB | niah_mk % [95% CI] | vt % [95% CI] | "
                 "vt strict % [95% CI] | n |")
        l.append("|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|")
        for r in rows:
            m = metrics["rows"][r][str(ctx)]
            n = min(m[t].get("n", 0) for t in TASKS)
            l.append(f"| {r} | {m['hist']} | {F2(m['task_s'])} | {F2(m['peak_alloc_gib'], 3)} | {F2(m['peak_rsvd_gib'], 3)} | "
                     f"{'yes' if m['over_budget'] else 'no'} | {AccCell(m['niah_mk'])} | {AccCell(m['vt'])} | "
                     f"{AccCell(m['vt'], 'strict_acc', 'strict_ci95')} | {n} |")
        b = metrics["bf16"][str(ctx)]
        if str(ctx) in metrics["bf16_oom_ctx"]:
            l.append(f"| BF16 ref | bf16 | | | | | OOM | OOM | OOM | 0 |")
        elif any(b[t].get("n") for t in TASKS):
            n = min(b[t].get("n", 0) for t in TASKS)
            l.append(f"| BF16 ref | bf16 | | | | | {AccCell(b['niah_mk'])} | {AccCell(b['vt'])} | "
                     f"{AccCell(b['vt'], 'strict_acc', 'strict_ci95')} | {n} |")
        l.append("")

    def Xtable(title, fn, bf=None):
        t = [f"### {title}", "", "| policy | " + " | ".join(str(c) for c in CTXS) + " |", "|---|" + "---:|" * len(CTXS)]
        for r in rows:
            t.append(f"| {r} | " + " | ".join(fn(metrics["rows"][r][str(c)]) for c in CTXS) + " |")
        if bf is not None:
            t.append("| BF16 ref | " + " | ".join("OOM" if str(c) in metrics["bf16_oom_ctx"] else bf(metrics["bf16"][str(c)])
                                                 for c in CTXS) + " |")
        return t + [""]

    def AOnly(t, key="acc"):
        return Pct(t[key]) if t.get("n") else "—"

    l.append("## Cross-ctx")
    l.append("")
    l += Xtable("task_s (s, prefill + 64-token decode, sweep)", lambda m: F2(m["task_s"]))
    l += Xtable("peak alloc GiB (sweep; * = over 12 GiB)",
                lambda m: F2(m["peak_alloc_gib"], 3) + ("*" if m["over_budget"] else ""))
    l += Xtable("niah_mk accuracy %", lambda m: AOnly(m["niah_mk"]), lambda b: AOnly(b["niah_mk"]))
    l += Xtable("vt score % (fraction of names)", lambda m: AOnly(m["vt"]), lambda b: AOnly(b["vt"]))
    l += Xtable("vt strict %", lambda m: AOnly(m["vt"], "strict_acc"), lambda b: AOnly(b["vt"], "strict_acc"))
    l += Xtable("mean per-item wall s on this eval (prefill + decode, niah_mk / vt)",
                lambda m: (f"{m['niah_mk']['wall_s_mean']:.2f} / {m['vt']['wall_s_mean']:.2f}"
                           if m["niah_mk"].get("n") and m["vt"].get("n") else "—"))

    l.append("## Paired differences (percentage points, [95% paired bootstrap CI]; `=` same config as baseline)")
    l.append("")
    for base in ("fixed4", "fixed8"):
        for tm in ("niah_mk_score", "vt_score", "vt_strict"):
            l.append(f"### {tm} vs {base}")
            l.append("")
            l.append("| policy | " + " | ".join(str(c) for c in CTXS) + " |")
            l.append("|---|" + "---:|" * len(CTXS))
            for r in rows:
                if r == base:
                    continue
                cells = []
                for c in CTXS:
                    d = metrics["paired"][base][r][str(c)][tm]
                    if d["same_config"]:
                        cells.append("=")
                    elif not d["n"]:
                        cells.append("—")
                    else:
                        cells.append(f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]")
                l.append(f"| {r} | " + " | ".join(cells) + " |")
            l.append("")

    l.append("## Distinct configs evaluated")
    l.append("")
    l.append("| lane | ckpt | bits | ctx | used by | per-layer bits (L0..L35) |")
    l.append("|---:|---|---|---|---|---|")
    for c in plan["configs"]:
        uses = ", ".join(f"{u['row']}@{u['ctx']}" for u in c["uses"])
        l.append(f"| {c['lane']} | {c['tag']} | {c['hist']} | {','.join(map(str, c['ctxs']))} | {uses} | `{c['cfg']}` |")
    if metrics["bf16_oom_ctx"]:
        l.append("")
        l.append("BF16 reference skipped (OOM): " + "; ".join(f"ctx {k}: {v}" for k, v in metrics["bf16_oom_ctx"].items()))
    return "\n".join(l)


# Main // 진입점


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def SettingsFlags(p):
        p.add_argument("--niah-distractors", dest="niah_distractors", type=int, default=None)
        p.add_argument("--niah-max-new", dest="niah_max_new", type=int, default=None)
        p.add_argument("--vt-chains", dest="vt_chains", type=int, default=None)
        p.add_argument("--vt-hops", dest="vt_hops", type=int, default=None)
        p.add_argument("--vt-max-new", dest="vt_max_new", type=int, default=None)
        p.add_argument("--vt-count-hint", dest="vt_count_hint", type=int, choices=[0, 1], default=None)
        p.add_argument("--vt-answer-prefix", dest="vt_answer_prefix", type=int, choices=[0, 1], default=None)
        p.add_argument("--niah-confusable", dest="niah_confusable", type=float, default=None)

    p = sub.add_parser("init")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    SettingsFlags(p)

    p = sub.add_parser("calib")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ctxs", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--items", type=int, nargs=2, default=[1000, 1010])
    SettingsFlags(p)

    for name in ("run", "bf16"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--lane", type=int, required=True)
        p.add_argument("--device", required=True)
        p.add_argument("--items", type=int, nargs=2, required=True, help="[start, end)")

    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()
    try:
        return {"init": CmdInit, "calib": CmdCalib, "run": CmdRun, "bf16": CmdBf16, "summarize": CmdSummarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(Main())
