#!/usr/bin/env python3
"""Short-benchmark closed-loop eval (GSM8K, MMLU) of decode bit configurations. Nested Qwen3-8B (843), KV fp16,
no budget / arena. Greedy, batch 1, one token at a time through the decode path (as token_axis_closed.py).

Configurations (same items for all, paired):
  fixed8  prefill 8 bit, decode all layers 8 bit
  fixed4  prefill 4 bit (own prefill), decode all layers 4 bit
  tau0    prefill 8 bit, decode all layers 4 bit
  topk    prefill 8 bit, decode 4 bit except the layers of --topk-json (key top5, 0-based), which read 8 bit
fixed8 / tau0 / topk share one 8-bit prefill per item (PreallocCache cropped back to the prompt before each); the first
output token is the argmax of that prefill's last position. Bit switch = token_axis_closed.BitView (all segments stay
in VRAM; 4-bit reads hide the lowest segment); topk uses LayerView.set_keep8 below (BitView with a layer list).

Prompts: Qwen3 chat template, one user message, add_generation_prompt, enable_thinking=False.
  gsm8k: GSM8K_PROMPT, max 320 new tokens; score = final number (after the last '####', else the last number of the
         output) == gold number (after '####'), compared as Decimal after removing ',', '$', '%'.
  mmlu:  MMLU_PROMPT, max 4 new tokens; score = first standalone letter A-D of the output == gold letter.
Items (seed 0): gsm8k 500 of 1319 test items (uniform without replacement); mmlu 2000 of 14042 test items stratified
over the 57 subjects with proportional allocation (largest remainder), uniform within a subject. Ids = row index in
the HF test split; stored in OUT/items.json (reused if present).

  python bench_short_eval.py run --out-dir D --device cuda:1 --topk-json results/_queue/calib_top.json \
      [--datasets gsm8k,mmlu] [--limit 5] [--check-view] [--eta FILE]
  python bench_short_eval.py summarize --out-dir D [--boot 10000] [--seed 0]
  python bench_short_eval.py selftest            # CPU: scoring on hand-written outputs, prompts, token counts

Records: D/records.jsonl, one line per (dataset, item, config); present triples are skipped (resumable).
decode ms/token = sum of synchronized per-token forward times / decode tokens (output tokens - 1; the first output
token comes from the prefill).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, StripThink  # noqa: E402
from token_axis_closed import N_LAYERS, BitView, Closed  # noqa: E402

CONFIGS = ("fixed8", "tau0", "topk", "fixed4")
DATASETS = ("gsm8k", "mmlu")
N_ITEMS = {"gsm8k": 500, "mmlu": 2000}
MAX_NEW = {"gsm8k": 320, "mmlu": 4}
SEED = 0
GSM8K_PROMPT = ("Solve the following math problem step by step. Keep the steps brief. On the last line, write the "
                "final answer as a number in the form \"#### <number>\".\n\n{question}")
MMLU_PROMPT = ("The following is a multiple choice question about {subject}.\n\n{question}\nA. {A}\nB. {B}\nC. {C}\n"
               "D. {D}\n\nAnswer with only the letter of the correct option (A, B, C, or D). Do not explain or show any "
               "work.")
# MMLU_PROMPT v1 (smoke test 04:05, records moved to records_mmlu_prompt_v1.jsonl) ended "Answer with the letter of the correct option only (A, B, C, or D)." // MMLU_PROMPT v1 (04:05 스모크 테스트, 레코드는 records_mmlu_prompt_v1.jsonl로 이동)은 "Answer with the letter of the correct option only (A, B, C, or D)."로 끝남
# 5/5 smoke items began a worked solution ("We are given ...") without a letter in 4 tokens; current wording gave a letter in 120/120 fixed8 trials (04:10). // 스모크 항목 5/5가 4토큰 안에 답 글자 없이 풀이("We are given ...")로 시작했고, 현재 문구는 fixed8 120/120 시행에서 모두 답 글자를 출력함 (04:10).
LETTERS = "ABCD"


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def Kst(ts: float) -> str:
    from zoneinfo import ZoneInfo

    return datetime.fromtimestamp(ts, ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")


# Data, prompts, scoring // 데이터, 프롬프트, 채점

def LoadSplit(ds: str):
    from datasets import load_dataset

    if ds == "gsm8k":
        return load_dataset("openai/gsm8k", "main", split="test")
    return load_dataset("cais/mmlu", "all", split="test")


def SelectItems(ds: str, data) -> list[int]:
    import numpy as np

    rng = np.random.default_rng(SEED)
    n = N_ITEMS[ds]
    if ds == "gsm8k":
        return sorted(int(i) for i in rng.choice(len(data), n, replace=False))
    subj = list(data["subject"])
    by: dict[str, list[int]] = {}
    for i, s in enumerate(subj):
        by.setdefault(s, []).append(i)
    names = sorted(by)
    quota = {s: n * len(by[s]) / len(subj) for s in names}
    alloc = {s: int(quota[s]) for s in names}
    for s in sorted(names, key=lambda s: (-(quota[s] - alloc[s]), s))[: n - sum(alloc.values())]:
        alloc[s] += 1
    out: list[int] = []
    for s in names:
        out += [int(x) for x in rng.choice(by[s], alloc[s], replace=False)]
    return sorted(out)


def UserText(ds: str, row: dict[str, Any]) -> str:
    if ds == "gsm8k":
        return GSM8K_PROMPT.format(question=row["question"])
    c = row["choices"]
    return MMLU_PROMPT.format(subject=row["subject"].replace("_", " "), question=row["question"],
                              A=c[0], B=c[1], C=c[2], D=c[3])


def ChatPrompt(tok, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def GoldOf(ds: str, row: dict[str, Any]) -> str:
    if ds == "gsm8k":
        return row["answer"].split("####")[-1].strip()
    return LETTERS[int(row["answer"])]


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def NormNum(s: str | None) -> Decimal | None:
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def Gsm8kPred(text: str) -> tuple[str | None, bool]:
    """(final number string or None, '####' present with a number after it)."""
    o = StripThink(text)
    if "####" in o:
        m = NUM.search(o.rsplit("####", 1)[1].replace("**", ""))
        if m:
            return m.group(0), True
    ms = NUM.findall(o)
    return (ms[-1] if ms else None), False


def MmluPred(text: str) -> str | None:
    o = StripThink(text).strip()
    m = re.match(r"^[\s\W]*([ABCD])\b", o)
    if m:
        return m.group(1)
    m = re.search(r"\b([ABCD])\b", o)
    return m.group(1) if m else None


def ScoreOut(ds: str, text: str, gold: str) -> dict[str, Any]:
    if ds == "gsm8k":
        p, fmt = Gsm8kPred(text)
        a, b = NormNum(p), NormNum(gold)
        return {"pred": p, "hash_line": fmt, "correct": a is not None and b is not None and a == b}
    p = MmluPred(text)
    return {"pred": p, "correct": p == gold}


# Bit view with a layer list // 레이어 목록 기반 비트 뷰

class LayerView(BitView):
    """BitView plus set_keep8(layers): from all 8 bit, the given layers keep reading 8 bit, all other layers read
    4 bit. set(8) restores (same stash convention as BitView.set_below)."""

    def __init__(self, model) -> None:
        super().__init__(model)
        self._keep: dict[tuple, list[bool]] = {}

    def SetKeep8(self, keep) -> None:
        from nested_linear import LayerModules

        key = tuple(sorted(set(int(x) for x in keep)))
        if self.stash is not None or self.mods[0].n_present != 3:
            raise RuntimeError(f"view keep8 {key} from a non-8-bit state")
        if key not in self._keep:
            low = {id(x) for l in range(N_LAYERS) if l not in key for x in LayerModules(self.model, l)}
            self._keep[key] = [id(x) in low for x in self.mods]
        self.stash = [x._seg_fields.pop() if lo else None for x, lo in zip(self.mods, self._keep[key])]
        for x, f in zip(self.mods, self.stash):
            if f is not None:
                x.n_present -= 1


def CheckKeep8(c: Closed, ids_full, keep: list[int], log, n: int = 256) -> dict[str, Any]:
    """LayerView.set_keep8 logits vs a real demotion of the other layers (transition.apply_state); prefill last
    position + one decode token in that state; 8 bit before / after the real transition."""
    import torch

    from kv_prealloc import PreallocCache
    from transition import ApplyState, TakeHostCopy

    ids = {k: v[:, :n] for k, v in ids_full.items()}
    n = int(ids["input_ids"].shape[1])

    def Run():
        cache = PreallocCache(N_LAYERS, n + 4)
        with torch.no_grad():
            o = c.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            l0 = o.logits[0, -1].float()
            l1 = c.Fwd(cache, int(l0.argmax()), n)
        return torch.stack([l0, l1])

    assert c.view.State() == 8
    l8_a = Run()
    c.view.SetKeep8(keep)
    l_kv = Run()
    c.view.Set(8)
    c.view.Set(4)
    l4_v = Run()
    c.view.Set(8)
    host = TakeHostCopy(c.model, to_bits=4, Pin=False, log=log)
    ApplyState(c.model, [8 if l in keep else 4 for l in range(N_LAYERS)], host=host)
    l_kr = Run()
    ApplyState(c.model, [8] * N_LAYERS, host=host)
    l8_b = Run()
    host.Close()
    del host
    gc.collect()
    c.view = LayerView(c.model)
    res = {"prompt_tokens": n, "keep8": sorted(keep), "view_vs_real_maxabs": float((l_kv - l_kr).abs().max()),
           "view_vs_real_top1_eq": bool((l_kv.argmax(-1) == l_kr.argmax(-1)).all()),
           "real8_before_vs_after_maxabs": float((l8_a - l8_b).abs().max()),
           "view_vs_8_maxabs": float((l_kv - l8_a).abs().max()), "view_vs_4_maxabs": float((l_kv - l4_v).abs().max())}
    log(f"[check-keep8] {res}")
    return res


def ReadTopk(path: Path) -> list[int]:
    d = json.loads(path.read_text())
    v = d["top5"]
    out = []
    for x in v:
        if isinstance(x, dict):
            x = x.get("layer", x.get("L"))
        out.append(int(x))
    if len(set(out)) != len(out) or any(not 0 <= l < N_LAYERS for l in out):
        raise SystemExit(f"[error] bad top5 {v}")
    return sorted(out)


def ReadRecords(out: Path) -> list[dict[str, Any]]:
    p = out / "records.jsonl"
    recs: dict[tuple, dict[str, Any]] = {}
    if not p.exists():
        return []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        recs[(r["dataset"], int(r["item"]), r["config"])] = r
    return list(recs.values())


def ItemsFile(out: Path, datasets) -> dict[str, list[int]]:
    p = out / "items.json"
    sel = json.loads(p.read_text()) if p.exists() else {}
    changed = False
    for ds in datasets:
        if ds not in sel:
            sel[ds] = SelectItems(ds, LoadSplit(ds))
            changed = True
    if changed:
        sel["_rule"] = {"seed": SEED, "gsm8k": "500 of openai/gsm8k main test, numpy default_rng(0).choice without "
                        "replacement, sorted", "mmlu": "2000 of cais/mmlu all test, stratified over subject, "
                        "proportional allocation (largest remainder, ties by name), rng.choice within subject in "
                        "sorted subject order, sorted; ids = row index of the test split"}
        p.write_text(json.dumps(sel) + "\n")
    return sel


# Run // 실행

def WriteEta(path: Path | None, rem: dict[str, int], per: dict[str, float], note: str) -> None:
    if path is None:
        return
    s = sum(rem[d] * per.get(d, 0.0) for d in rem)
    l = [f"updated {Kst(time.time())}", note]
    l += [f"  {d}: {rem[d]} items left, {per.get(d, float('nan')):.2f} s/item" for d in rem]
    l.append(f"projected finish {Kst(time.time() + s)}")
    path.write_text("\n".join(l) + "\n")


def CmdRun(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from kv_prealloc import PreallocCache

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if dev.index != 1 and not args.allow_any_device:
        raise SystemExit("[error] this run must use cuda:1")
    torch.cuda.set_device(dev)
    datasets = [d for d in args.datasets.split(",") if d]
    keep = ReadTopk(args.topk_json)

    def Log(msg: str) -> None:
        print(f"[bse {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    sel = ItemsFile(out, datasets)
    rows = {ds: LoadSplit(ds) for ds in datasets}
    sett_p = out / "settings.json"
    sett = json.loads(sett_p.read_text()) if sett_p.exists() else {}
    sett.update({"ckpt": str(CKPT["843"]), "kv": "fp16 (PreallocCache)", "topk_json": str(args.topk_json),
                 "topk_keep8": keep, "configs": list(CONFIGS), "max_new": MAX_NEW,
                 "prompts": {"gsm8k": GSM8K_PROMPT, "mmlu": MMLU_PROMPT},
                 "chat": "apply_chat_template([user], add_generation_prompt=True, enable_thinking=False)",
                 "greedy": "argmax, batch 1, T=1 decode steps; stop at eos or max_new output tokens",
                 "bit_switch": "token_axis_closed.BitView (+ LayerView.set_keep8 for topk), no copy"})
    sett_p.write_text(json.dumps(sett, indent=2) + "\n")

    done = {(r["dataset"], int(r["item"]), r["config"]) for r in ReadRecords(out)}
    per_prev: dict[str, list[float]] = {}
    for r in ReadRecords(out):
        if r["config"] == "fixed8" and r.get("item_s"):
            per_prev.setdefault(r["dataset"], []).append(float(r["item_s"]))
    todo = {}
    for ds in datasets:
        ids_ = sel[ds][: args.limit] if args.limit else sel[ds]
        todo[ds] = [(i, [c for c in CONFIGS if (ds, i, c) not in done]) for i in ids_]
        todo[ds] = [(i, need) for i, need in todo[ds] if need]
    Log(f"datasets={datasets} pending={ {d: len(v) for d, v in todo.items()} } keep8={keep} device={dev}")
    if not any(todo.values()) and not args.check_view:
        return 0
    closed = Closed(dev, Log)
    closed.view = LayerView(closed.model)
    if args.check_view:
        ds0 = datasets[0]
        p0 = ChatPrompt(tok, UserText(ds0, rows[ds0][sel[ds0][0]]))
        ids = tok(p0, return_tensors="pt", add_special_tokens=False)
        res = CheckKeep8(closed, {k: v.to(dev) for k, v in ids.items()}, keep, Log)
        res["t"] = Now()
        (out / "view_check.json").write_text(json.dumps(res, indent=2) + "\n")
    app = Appender(out / "records.jsonl")
    per = {d: (sum(v) / len(v)) for d, v in per_prev.items() if v}
    per_now: dict[str, list[float]] = {}
    rem = {d: len(v) for d, v in todo.items()}
    WriteEta(args.eta, rem, per, "start")
    mode_key = {"all8": "t8", "all4": "t4", "mixed": "tm"}
    for ds in datasets:
        for k, (item, need) in enumerate(todo[ds]):
            row = rows[ds][item]
            prompt = ChatPrompt(tok, UserText(ds, row))
            sha = hashlib.sha1(prompt.encode()).hexdigest()[:16]
            gold = GoldOf(ds, row)
            mx = MAX_NEW[ds]
            t_it = time.perf_counter()
            res: dict[str, dict] = {}
            try:
                closed.view.Set(8)
                ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
                ids = {kk: v.to(dev) for kk, v in ids.items()}
                n_in = int(ids["input_ids"].shape[1])
                cache = PreallocCache(N_LAYERS, n_in + mx + 8)
                if any(c in need for c in ("fixed8", "tau0", "topk")):
                    L8, pre8 = closed.Prefill(cache, ids)
                    for c in ("fixed8", "tau0", "topk"):
                        if c not in need:
                            continue
                        if c == "fixed8":
                            closed.view.Set(8)
                            mode = "all8"
                        elif c == "tau0":
                            closed.view.Set(4)
                            mode = "all4"
                        else:
                            closed.view.SetKeep8(keep)
                            mode = "mixed"
                        y, t = closed.Generate(cache, n_in, L8, mx, mode, 0.0)
                        closed.view.Set(8)
                        res[c] = {"y": y, "dt": sum(t.get(mode_key[mode], [])), "wall": t["wall"], "prefill_s": pre8}
                    del L8
                if "fixed4" in need:
                    closed.view.Set(4)
                    L4, pre4 = closed.Prefill(cache, ids)
                    y, t = closed.Generate(cache, n_in, L4, mx, "all4", 0.0)
                    closed.view.Set(8)
                    res["fixed4"] = {"y": y, "dt": sum(t["t4"]), "wall": t["wall"], "prefill_s": pre4}
                    del L4
                del cache, ids
            except torch.OutOfMemoryError as e:
                closed.view.Set(8)
                with (out / "errors.jsonl").open("a") as f:
                    f.write(json.dumps({"dataset": ds, "item": item, "error": f"OOM: {str(e)[:200]}", "t": Now()})
                            + "\n")
                Log(f"OOM {ds} item {item}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            item_s = time.perf_counter() - t_it
            for c in CONFIGS:
                if c not in res:
                    continue
                r = res[c]
                y = r["y"]
                text = tok.decode(y, skip_special_tokens=True)
                n_dec = max(0, len(y) - 1)
                rec = {"dataset": ds, "item": item, "config": c, "prompt_sha1": sha, "n_in": n_in, "output": text,
                       "y": y, "n_tok": len(y), "n_decode": n_dec, "eos_end": bool(y and y[-1] in closed.eos),
                       "gold": gold}
                rec.update(ScoreOut(ds, text, gold))
                rec.update({"decode_s": round(r["dt"], 6), "decode_wall_s": round(r["wall"], 6),
                            "decode_ms_per_tok": round(1e3 * r["dt"] / n_dec, 4) if n_dec else None,
                            "prefill_s": round(r["prefill_s"], 6), "item_s": round(item_s, 4),
                            "n_configs_in_item": len(res)})
                if c == "topk":
                    rec["keep8"] = keep
                if ds == "mmlu":
                    rec["subject"] = row["subject"]
                rec.update({"device": str(dev), "t": Now()})
                app.Write(rec)
            if len(res) == len(CONFIGS):
                per_now.setdefault(ds, []).append(item_s)
            rem[ds] -= 1
            if per_now.get(ds):
                per[ds] = sum(per_now[ds]) / len(per_now[ds])
            if (k + 1) % 20 == 0 or k + 1 == len(todo[ds]) or k < 3:
                acc = {c: res[c]["y"] == res["fixed8"]["y"] for c in res if "fixed8" in res}
                Log(f"  {ds} {k + 1}/{len(todo[ds])} item {item} n_in={n_in} n_tok8="
                    f"{len(res['fixed8']['y']) if 'fixed8' in res else '-'} {item_s:.1f}s eq8={acc}")
                WriteEta(args.eta, rem, per, f"running {ds} {k + 1}/{len(todo[ds])}")
    WriteEta(args.eta, rem, per, "done")
    Log("run done")
    return 0


# Summarize // 요약

def CmdSummarize(args) -> int:
    import numpy as np

    from token_axis_closed_summary import Paired

    out: Path = args.out_dir
    recs = ReadRecords(out)
    sel = json.loads((out / "items.json").read_text())
    sett = json.loads((out / "settings.json").read_text())
    by: dict[tuple, dict[int, dict]] = {}
    for r in recs:
        by.setdefault((r["dataset"], r["config"]), {})[int(r["item"])] = r
    l = ["# bench_short summary", "", f"Generated {Now()} from `{out}/records.jsonl` (bench_short_eval.py summarize, "
         f"paired bootstrap over items, {args.boot} draws, seed {args.seed}). topk keep8 = {sett.get('topk_keep8')}.",
         ""]
    j: dict[str, Any] = {}
    for ds in DATASETS:
        if not any((ds, c) in by for c in CONFIGS):
            continue
        rng = np.random.default_rng(args.seed)
        ids = set(sel[ds])
        for c in CONFIGS:
            ids &= set(by.get((ds, c), {}))
        ids = sorted(ids)
        n = len(ids)
        if not n:
            continue
        recs_by = {c: by[(ds, c)] for c in CONFIGS}
        corr = {c: {i: 1.0 if recs_by[c][i]["correct"] else 0.0 for i in ids} for c in CONFIGS}
        row: dict[str, Any] = {}
        for c in CONFIGS:
            ms = [recs_by[c][i]["decode_s"] for i in ids]
            nd = [recs_by[c][i]["n_decode"] for i in ids]
            d = Paired(corr[c], corr["fixed8"], args.boot, rng) if c != "fixed8" else None
            row[c] = {"acc": float(np.mean([corr[c][i] for i in ids])),
                      "diff8": d, "same_out": float(np.mean([recs_by[c][i]["y"] == recs_by["fixed8"][i]["y"] for i in ids])),
                      "same_ans": float(np.mean([recs_by[c][i]["pred"] == recs_by["fixed8"][i]["pred"] for i in ids])),
                      "ms_tok": 1e3 * sum(ms) / max(1, sum(nd)),
                      "ms_tok_item_mean": float(np.mean([recs_by[c][i]["decode_ms_per_tok"] for i in ids
                                                         if recs_by[c][i]["decode_ms_per_tok"] is not None])),
                      "mean_out_tok": float(np.mean([recs_by[c][i]["n_tok"] for i in ids])),
                      "eos_end": float(np.mean([recs_by[c][i]["eos_end"] for i in ids]))}
            if ds == "gsm8k":
                row[c]["hash_line"] = float(np.mean([recs_by[c][i]["hash_line"] for i in ids]))
            else:
                row[c]["no_letter"] = float(np.mean([recs_by[c][i]["pred"] is None for i in ids]))
        row["topk_vs_tau0"] = Paired(corr["topk"], corr["tau0"], args.boot, rng)
        row["n"] = n
        j[ds] = row
        l.append(f"## {ds} ({n} items, all four configurations)")
        l.append("")
        l.append("| config | accuracy % | − fixed8 (%p, 95%) | output == fixed8 % | answer == fixed8 % | decode ms/token | "
                 "mean output tokens | ended at eos % | " + ("'####' line %" if ds == "gsm8k" else "no letter %") + " |")
        l.append("|---|---|---|---|---|---|---|---|---|")
        for c in CONFIGS:
            x = row[c]
            d = x["diff8"]
            ds_ = "0" if d is None else f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
            ex = x["hash_line"] if ds == "gsm8k" else x["no_letter"]
            l.append(f"| {c} | {100 * x['acc']:.1f} | {ds_} | {100 * x['same_out']:.1f} | {100 * x['same_ans']:.1f} | "
                     f"{x['ms_tok']:.2f} | {x['mean_out_tok']:.1f} | {100 * x['eos_end']:.1f} | {100 * ex:.1f} |")
        l.append("")
        g = row["fixed4"]["diff8"]
        t = row["tau0"]["diff8"]
        tk = row["topk_vs_tau0"]

        def Excl0(d) -> bool:
            return d["ci95"][0] > 0 or d["ci95"][1] < 0

        def Iv(d) -> str:
            return f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] %p"

        if not Excl0(g):
            l.append(f"- fixed4 − fixed8 = {Iv(g)} contains 0: this dataset cannot tell the configurations apart.")
        else:
            l.append(f"- fixed4 − fixed8 = {Iv(g)} (outside the noise).")
        l.append(f"- tau0 vs fixed8: {Iv(t)}; " + ("distinguishable." if Excl0(t) else "not distinguishable."))
        gap = row["fixed8"]["acc"] - row["tau0"]["acc"]
        sh = f"{100 * (row['topk']['acc'] - row['tau0']['acc']) / gap:.0f}% of the tau0→fixed8 gap" \
            if abs(gap) > 1e-12 else "tau0 == fixed8 on the mean, share undefined"
        ms8, ms4, mst, msk = (row[c]["ms_tok"] for c in ("fixed8", "fixed4", "tau0", "topk"))
        l.append(f"- topk vs tau0: {Iv(tk)} ({'outside' if Excl0(tk) else 'inside'} the noise; {sh}); "
                 f"decode {msk:.2f} vs {mst:.2f} ms/token (+{msk - mst:.2f} ms, {100 * (msk - mst) / mst:+.1f}%; "
                 f"{100 * (msk - ms4) / (ms8 - ms4):.1f}% of the fixed4→fixed8 time gap).")
        if ds == "mmlu":
            f1 = float(np.mean([recs_by["fixed8"][i]["y"][:1] == recs_by["tau0"][i]["y"][:1] == recs_by["topk"][i]["y"][:1]
                                for i in ids]))
            l.append(f"- The letter is the first output token, which fixed8, tau0 and topk all take from the same 8-bit "
                     f"prefill (first token equal in {100 * f1:.1f}% of items); on mmlu tau0 and topk can differ from "
                     f"fixed8 only in tokens after it. This dataset measures the prefill bits (fixed4 vs the rest), "
                     f"not the decode bits.")
        l.append("")
    l.append("decode ms/token = sum of synchronized per-token forward times / sum of decode tokens (output tokens − 1) "
             "over the items. Answer == fixed8: the extracted final number (gsm8k) / letter (mmlu), None == None counts "
             "as equal.")
    l.append("")
    l.append("Prompts (user message, Qwen3 chat template, enable_thinking=False):")
    l.append("")
    l.append("```text\n[gsm8k, max 320 new tokens]\n" + GSM8K_PROMPT + "\n\n[mmlu, max 4 new tokens]\n" + MMLU_PROMPT
             + "\n```")
    (out / "summary.md").write_text("\n".join(l) + "\n")
    (out / "summary.json").write_text(json.dumps(j, indent=2) + "\n")
    print("\n".join(l))
    return 0


# Selftest (CPU) // 자가 점검 (CPU)

def CmdSelftest(args) -> int:
    from transformers import AutoTokenizer

    cases = [("Step 1 ... \n#### 18", "18", True), ("so $1,234.50 total\n#### $1,234.50", "1234.5", True),
             ("#### **42**", "42", True), ("answer is 7.", "7", True), ("#### 18.00", "18", True),
             ("#### -3", "-3", True), ("I got 5 and then 6", "5", False), ("no number", "3", False),
             ("#### 18\nAfter: 19", "18", True), ("The answer: \\boxed{12}", "12", True), ("#### 1,000.", "1000", True)]
    bad = 0
    for text, gold, want in cases:
        got = ScoreOut("gsm8k", text, gold)["correct"]
        bad += got != want
        print(f"gsm8k {text!r:45} gold={gold:7} -> {ScoreOut('gsm8k', text, gold)} {'OK' if got == want else 'FAIL'}")
    mc = [("B", "B"), ("B. Paris", "B"), (" (C)", "C"), ("The answer is D", "D"), ("**A**", "A"), ("", None),
          ("Answer: C", "C")]
    for text, want in mc:
        got = MmluPred(text)
        bad += got != want
        print(f"mmlu {text!r:25} -> {got} {'OK' if got == want else 'FAIL'}")
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    for ds in DATASETS:
        data = LoadSplit(ds)
        ids = SelectItems(ds, data)
        assert ids == SelectItems(ds, data) and len(ids) == N_ITEMS[ds] and len(set(ids)) == len(ids)
        golds = [GoldOf(ds, data[i]) for i in ids[:50]]
        assert all(NormNum(g) is not None for g in golds) if ds == "gsm8k" else True
        if ds == "mmlu":
            from collections import Counter

            cnt = Counter(data[i]["subject"] for i in ids)
            print(f"mmlu subjects {len(cnt)}, per subject min {min(cnt.values())} max {max(cnt.values())}")
        if ds == "gsm8k":
            allg = [NormNum(GoldOf(ds, data[i])) for i in range(len(data))]
            print(f"gsm8k gold parse failures over the whole test split: {sum(g is None for g in allg)}")
        lens = [len(tok(ChatPrompt(tok, UserText(ds, data[i])), add_special_tokens=False).input_ids) for i in ids]
        print(f"{ds}: {len(ids)} items, first ids {ids[:5]}, prompt tokens mean {sum(lens) / len(lens):.1f} "
              f"min {min(lens)} max {max(lens)}")
        if ds == "gsm8k":
            ans = [len(tok(data[i]["answer"], add_special_tokens=False).input_ids) for i in ids]
            print(f"gsm8k reference answer tokens mean {sum(ans) / len(ans):.1f} max {max(ans)}")
        print(ChatPrompt(tok, UserText(ds, data[ids[0]])))
    print("selftest", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--allow-any-device", action="store_true")
    r.add_argument("--topk-json", type=Path, required=True)
    r.add_argument("--datasets", default="gsm8k,mmlu")
    r.add_argument("--limit", type=int, default=0, help="first N selected items per dataset (smoke test)")
    r.add_argument("--check-view", action="store_true")
    r.add_argument("--eta", type=Path, default=None)
    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--boot", type=int, default=10000)
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("selftest")
    args = ap.parse_args()
    return {"run": CmdRun, "summarize": CmdSummarize, "selftest": CmdSelftest}[args.cmd](args)


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
