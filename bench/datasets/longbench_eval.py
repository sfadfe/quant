#!/usr/bin/env python3
"""LongBench (v1, LongBench-E split) hotpotqa_e (QA F1) and passage_retrieval_en_e (accuracy) for
fixed8 / fixed4 / fixed3 (and any ceiling_eval config, incl. bf16).

Data: zai-org/LongBench (formerly THUDM/LongBench) dataset repo, data.zip (no loading script),
extracted jsonl: {--data-dir}/data/<task>.jsonl. Download once (CPU):
  python -I -c "from huggingface_hub import hf_hub_download as d; print(d('zai-org/LongBench','data.zip',repo_type='dataset'))"
  then unzip data/hotpotqa_e.jsonl data/passage_retrieval_en_e.jsonl into --data-dir.
Also selectable with --tasks (not in the default): 2wikimqa_e (QA F1) and triviaqa_e (QA F1; as pred.py no chat
template, as eval.py first output line only), data/2wikimqa_e.jsonl / data/triviaqa_e.jsonl from the same zip.

Prompts / max new tokens: LongBench/config/dataset2prompt.json and dataset2maxlen.json
(github.com/THUDM/LongBench, main, LongBench/config/; copied below). Truncation as LongBench/pred.py:
if the raw prompt (before the chat template) has more than --max-prompt-tokens tokens, keep the first
and last int(max/2) tokens (decode(skip_special_tokens=True) + decode(...)). Then the Qwen3 chat
template with enable_thinking=False (nested_longctx_eval.Prompts.chat). Output: strip_think, then
the official metrics (LongBench/metrics.py qa_f1_score, retrieval_score; max over gold answers as in
eval.py scorer_e). Length buckets as scorer_e: LongBench `length` field (words) < 4000, < 8000, else.

Item selection: per task --n-per-task items, split as evenly as possible over the 3 length buckets,
random.Random(f"{task}|{seed}") per bucket; stored in selection.json; all configs see the same items.

Generation: the bench serving path (nested_bench.timed_generate: greedy, PreallocCache for nested
configs, DynamicCache for bf16), models via ceiling_eval.parse_cfg + load_nested_model with one-way
demotion (fixed8 -> fixed4 -> fixed3 on one load), as ceiling_eval.cmd_run.

  python longbench_eval.py stats [--data-dir D] [--n-per-task 100]          # CPU: length distribution, ETA
  python longbench_eval.py run --out-dir D --lane 0 --device cuda:0 --configs fixed8 fixed4 fixed3 \
      [--n-per-task 100] [--shard 0 2] [--rank-json R]
  python longbench_eval.py summarize --out-dir D [--base fixed8]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import string
import sys
import time
import traceback
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Prompts, BootCi, StripThink  # noqa: E402

DATA_DIR = REPO / "data" / "longbench_v1"
TASKS = ["hotpotqa_e", "passage_retrieval_en_e"]  # Default tasks (and stats) // 기본 태스크 (및 stats)
EXTRA_TASKS = ["2wikimqa_e", "triviaqa_e"]  # Selectable via tasks flag, not in default // tasks 플래그로 선택 가능, 기본값 제외
ALL_TASKS = TASKS + EXTRA_TASKS
# LongBench pred.py skips build_chat for trec/triviaqa/samsum/lsht/lcc/repobench-p (raw truncated prompt, no Qwen3 chat template) // LongBench pred.py는 trec/triviaqa/samsum/lsht/lcc/repobench-p에 build_chat을 생략함 (원본 절단 프롬프트, Qwen3 채팅 템플릿 미적용)
# eval.py scorer_e cuts prediction to its first line before score_item for trec/triviaqa/samsum/lsht // eval.py scorer_e는 trec/triviaqa/samsum/lsht에서 score_item 전에 예측을 첫 줄로 자름
NO_CHAT = {"triviaqa_e"}
FIRST_LINE = {"triviaqa_e"}
BUCKETS = ["0-4k", "4-8k", "8k+"]
# LongBench/config/dataset2prompt.json (THUDM/LongBench main), keys hotpotqa / passage_retrieval_en / 2wikimqa / triviaqa // LongBench/config/dataset2prompt.json (THUDM/LongBench main), 키 hotpotqa / passage_retrieval_en / 2wikimqa / triviaqa
PROMPT = {
    "hotpotqa_e": "Answer the question based on the given passages. Only give me the answer and do not output any "
                  "other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the "
                  "given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\n"
                  "Answer:",
    "passage_retrieval_en_e": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which "
                              "paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}"
                              "\n\nPlease enter the number of the paragraph that the abstract is from. The answer format "
                              "must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "2wikimqa_e": "Answer the question based on the given passages. Only give me the answer and do not output any "
                  "other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the "
                  "given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\n"
                  "Answer:",
    "triviaqa_e": "Answer the question based on the given passage. Only give me the answer and do not output any "
                  "other words. The following are some examples.\n\n{context}\n\n{input}",
}
# LongBench/config/dataset2maxlen.json // LongBench/config/dataset2maxlen.json 기준
MAXLEN = {"hotpotqa_e": 32, "passage_retrieval_en_e": 32, "2wikimqa_e": 32, "triviaqa_e": 32}
METRIC_NAME = {"hotpotqa_e": "qa_f1", "passage_retrieval_en_e": "retrieval_acc", "2wikimqa_e": "qa_f1",
               "triviaqa_e": "qa_f1"}
# Previous per-item wall time (prefill-dominated) for ETA only: quadratic through (8192, 1.9 s), (24576, 6.3 s), (32768, 9.1 s) // ETA 전용 이전 항목당 wall time (prefill 지배): (8192, 1.9 s), (24576, 6.3 s), (32768, 9.1 s) 통과 이차식
ETA_A, ETA_B, ETA_C = 0.3, 0.175, 0.003125  # s, s/ktok, s/ktok^2 // 초, 초/ktok, 초/ktok^2


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# Official metrics (LongBench/metrics.py) // 공식 메트릭 (LongBench/metrics.py)


def NormalizeAnswer(s: str) -> str:
    def RemoveArticles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def WhiteSpaceFix(text):
        return " ".join(text.split())

    def RemovePunc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def Lower(text):
        return text.lower()

    return WhiteSpaceFix(RemoveArticles(RemovePunc(Lower(s))))


def F1Score(prediction, ground_truth) -> float:
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    return (2 * precision * recall) / (precision + recall)


def QaF1Score(prediction: str, ground_truth: str) -> float:
    return F1Score(NormalizeAnswer(prediction).split(), NormalizeAnswer(ground_truth).split())


def RetrievalScore(prediction: str, ground_truth: str) -> float:
    ground_truth_id = re.findall(r"Paragraph (\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth_id))
    return float(0.0 if len(numbers) == 0 else right_num / len(numbers))


METRIC = {"hotpotqa_e": QaF1Score, "passage_retrieval_en_e": RetrievalScore, "2wikimqa_e": QaF1Score,
          "triviaqa_e": QaF1Score}  # eval.py dataset2metric // eval.py dataset2metric 매핑


def ScoreItem(task: str, pred: str, answers: list[str]) -> float:
    if task in FIRST_LINE:  # eval.py scorer_e (trec/triviaqa/samsum/lsht) // eval.py scorer_e 첫 줄 규칙 (trec/triviaqa/samsum/lsht)
        pred = pred.lstrip("\n").split("\n")[0]
    s = 0.0
    for gt in answers:  # eval.py scorer_e: max over gold answers // eval.py scorer_e: 정답 후보 중 최댓값
        s = max(s, METRIC[task](pred, gt))
    return float(s)


def Bucket(length: int) -> str:
    return "0-4k" if length < 4000 else ("4-8k" if length < 8000 else "8k+")


# Data / prompts // 데이터 및 프롬프트


def LoadTask(data_dir: Path, task: str) -> list[dict[str, Any]]:
    p = data_dir / "data" / f"{task}.jsonl"
    if not p.exists():
        raise SystemExit(f"[error] {p} missing (see the module docstring for the download)")
    # Split on "\n" only: triviaqa_e has U+2028 etc. inside strings, which str.splitlines() also splits on // "\n"으로만 분할: triviaqa_e 문자열 내부의 U+2028 등은 str.splitlines()가 함께 분할함
    # Same rows as splitlines() for hotpotqa_e / passage_retrieval_en_e / 2wikimqa_e // hotpotqa_e / passage_retrieval_en_e / 2wikimqa_e에서는 splitlines()와 동일한 행
    rows = [json.loads(line) for line in p.read_text().split("\n") if line.strip()]
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows


def Select(rows: list[dict[str, Any]], task: str, n: int, seed: int) -> list[int]:
    by: dict[str, list[int]] = {b: [] for b in BUCKETS}
    for r in rows:
        by[Bucket(int(r["length"]))].append(r["idx"])
    quota = {b: n // len(BUCKETS) + (1 if j < n % len(BUCKETS) else 0) for j, b in enumerate(BUCKETS)}
    out = []
    for b in BUCKETS:
        rng = random.Random(f"{task}|{b}|{seed}")
        k = min(quota[b], len(by[b]))
        out += sorted(rng.sample(by[b], k))
    return out


class Builder:
    def __init__(self, tok, max_prompt_tokens: int) -> None:
        self.tok = tok
        self.maxp = max_prompt_tokens
        self._chat = types.SimpleNamespace(tok=tok)

    def Chat(self, user: str) -> str:
        return Prompts.Chat(self._chat, user)  # Same call as nested_longctx_eval (enable_thinking=False) // nested_longctx_eval과 동일한 호출 (enable_thinking=False)

    def Build(self, task: str, row: dict[str, Any]) -> dict[str, Any]:
        raw = PROMPT[task].format(**row)
        ids = self.tok(raw, truncation=False).input_ids
        raw_n = len(ids)
        trunc = raw_n > self.maxp
        if trunc:  # LongBench/pred.py: keep the head and the tail // LongBench/pred.py: 앞부분과 뒷부분 유지
            half = int(self.maxp / 2)
            raw = self.tok.decode(ids[:half], skip_special_tokens=True) + self.tok.decode(ids[-half:],
                                                                                         skip_special_tokens=True)
        prompt = raw if task in NO_CHAT else self.Chat(raw)  # NO_CHAT: pred.py skips build_chat // NO_CHAT: pred.py는 build_chat 생략
        n = len(self.tok(prompt, add_special_tokens=False).input_ids)
        full_n = n if not trunc else raw_n + (n - len(self.tok(raw, truncation=False).input_ids))
        return {"prompt": prompt, "prompt_tokens": n, "raw_tokens": raw_n, "chat_tokens_untruncated": full_n,
                "truncated": trunc, "max_new": MAXLEN[task]}


def EtaS(n_tok: int) -> float:
    k = n_tok / 1000.0
    return ETA_A + ETA_B * k + ETA_C * k * k


def Quant(xs: list[int], qs=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> dict[str, int]:
    s = sorted(xs)
    return {f"p{int(q * 100)}": s[min(len(s) - 1, int(round(q * (len(s) - 1))))] for q in qs}


def CmdStats(args) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    builder = Builder(tok, args.max_prompt_tokens)
    res: dict[str, Any] = {"data_dir": str(args.data_dir), "max_prompt_tokens": args.max_prompt_tokens, "tasks": {}}
    for task in TASKS:
        rows = LoadTask(args.data_dir, task)
        sel = set(Select(rows, task, args.n_per_task, args.seed))
        full, used, used_sel = [], [], []
        per_b: dict[str, list[int]] = {b: [] for b in BUCKETS}
        for r in rows:
            b = builder.Build(task, r)
            full.append(b["chat_tokens_untruncated"])
            used.append(b["prompt_tokens"])
            per_b[Bucket(int(r["length"]))].append(b["chat_tokens_untruncated"])
            if r["idx"] in sel:
                used_sel.append(b["prompt_tokens"])
        t = {"n": len(rows), "buckets": {b: len(v) for b, v in per_b.items()},
             "chat_tokens_untruncated": Quant(full),
             "frac_over_32768": sum(1 for x in full if x > 32768) / len(full),
             "frac_over_max_prompt": sum(1 for x in full if x > args.max_prompt_tokens + 64) / len(full),
             "n_truncated": sum(1 for x, y in zip(full, used) if y < x),
             "per_bucket": {b: Quant(v) for b, v in per_b.items() if v},
             "selected_n": len(used_sel), "selected_prompt_tokens": Quant(used_sel) if used_sel else {},
             "eta_s_per_config_selected": round(sum(EtaS(x) for x in used_sel), 1),
             "eta_s_per_config_all": round(sum(EtaS(x) for x in used), 1)}
        res["tasks"][task] = t
        print(f"[stats] {task}: n={t['n']} buckets={t['buckets']} chat tokens (untruncated) {t['chat_tokens_untruncated']}"
              f" >32768 {100 * t['frac_over_32768']:.1f}% truncated(>{args.max_prompt_tokens} raw) {t['n_truncated']}",
              flush=True)
        for b, q in t["per_bucket"].items():
            print(f"[stats]   {b}: {q}", flush=True)
        print(f"[stats]   selected {t['selected_n']}: prompt tokens {t['selected_prompt_tokens']} "
              f"ETA/config {t['eta_s_per_config_selected'] / 60:.1f} min (all {t['n']}: "
              f"{t['eta_s_per_config_all'] / 60:.1f} min)", flush=True)
    tot = sum(t["eta_s_per_config_selected"] for t in res["tasks"].values())
    res["eta_s_per_config_selected_total"] = round(tot, 1)
    print(f"[stats] ETA per config (selected, both tasks): {tot / 60:.1f} min; model per-item time = "
          f"{ETA_A} + {ETA_B}*k + {ETA_C}*k^2 s (k = prompt ktok)", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2) + "\n")
    return 0


# Records // 레코드


def RecKey(r: dict[str, Any]) -> tuple:
    return (r["task"], r["tag"], r["cfg"], int(r["idx"]), r.get("kvq", "none"))


def ReadRecords(paths) -> dict[tuple, dict[str, Any]]:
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
            except json.JSONDecodeError:
                continue
            out[RecKey(r)] = r
    return out


# Run // 실행


def KvqGenerate(model, ids: dict[str, Any], max_new: int, quantizer) -> dict[str, Any]:
    """nested_bench.timed_generate (prealloc) + simulated KV quantization as ceiling_eval.gen_lp: the
    prompt's K/V are quantize-dequantized once, after the prefill produced the first token and before
    the second forward. The hook time is excluded from total_s / decode_s."""
    import torch

    from ceiling_eval import Compact, _Streamer
    from kv_prealloc import PreallocCache

    n_in = int(ids["input_ids"].shape[1])
    cache = PreallocCache(model.config.get_text_config().num_hidden_layers, n_in + max_new)
    timer = _Streamer(lambda: quantizer.QuantizeCache(cache, n_in))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, streamer=timer, past_key_values=cache)
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    if len(timer.t) < 2:
        raise RuntimeError("streamer saw no new token: KV quantization did not run")
    t_first = timer.t[1]
    kvq_s = timer.hook_s
    return {
        "out": out,
        "total_s": t_end - t0 - kvq_s,
        "prefill_s": t_first - t0,
        "decode_s": t_end - t_first - kvq_s,
        "new_tokens": int(out.shape[1]) - n_in,
        "kvq_s": kvq_s,
        "kvq_stats": Compact(timer.hook_out) if timer.hook_out is not None else None,
    }


def CmdRun(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ceiling_eval import DEFAULT_RANK, NumLayers, ParseCfg
    from nested_bench import TimedGenerate
    from nested_linear import BitStates, DemoteLayer, LayerBits, LoadNestedModel, WidthsForCkpt
    from nested_longctx_eval import Appender, CfgKey, HistStr

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    n_layers = NumLayers()
    specs = [s for x in args.configs for s in x.split(",") if s.strip()]
    cfgs = [ParseCfg(s, args.tag, n_layers, args.rank_json or DEFAULT_RANK) for s in specs]
    kvq = args.kvq or "none"
    if kvq != "none" and any(c["tag"] == "bf16" for c in cfgs):
        raise SystemExit("[error] --kvq is not supported for bf16")

    def Log(msg: str) -> None:
        print(f"[lb lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    # Selection / settings (frozen at first run) // 선택 및 설정 (첫 실행 시 고정)
    sp = out / "settings.json"
    st = {"data_dir": str(args.data_dir), "tasks": args.tasks, "n_per_task": args.n_per_task, "seed": args.seed,
          "max_prompt_tokens": args.max_prompt_tokens, "prompt_source": "THUDM/LongBench LongBench/config "
          "dataset2prompt.json / dataset2maxlen.json", "max_new": {t: MAXLEN[t] for t in args.tasks}}
    if sp.exists():
        old = json.loads(sp.read_text())
        if {k: old.get(k) for k in st} != st:
            raise SystemExit(f"[error] {sp} differs from these args: {old}")
    else:
        sp.write_text(json.dumps(st, indent=2) + "\n")
    kvq_calib = None
    if kvq != "none":
        import kv_quant_sim

        kv_quant_sim.ParseSpec(kvq)
        kvq_calib = str(args.kvq_calib if args.kvq_calib is not None else kv_quant_sim.DEFAULT_CALIB)
        old = json.loads(sp.read_text())
        runs = old.setdefault("kvq", {})
        if runs.get(kvq, kvq_calib) != kvq_calib:
            raise SystemExit(f"[error] {sp}: kvq {kvq} was run with calib {runs[kvq]}, not {kvq_calib}")
        if kvq not in runs:
            runs[kvq] = kvq_calib
            sp.write_text(json.dumps(old, indent=2) + "\n")
    selp = out / "selection.json"
    data = {t: LoadTask(args.data_dir, t) for t in args.tasks}
    if selp.exists():
        sel = {t: [int(i) for i in v] for t, v in json.loads(selp.read_text()).items()}
    else:
        sel = {t: Select(data[t], t, args.n_per_task, args.seed) for t in args.tasks}
        selp.write_text(json.dumps(sel) + "\n")
    k_sh, n_sh = args.shard
    work = [(t, i) for t in args.tasks for j, i in enumerate(sel[t]) if j % n_sh == k_sh]

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    b = Builder(tok, args.max_prompt_tokens)
    prompts: dict[tuple[str, int], dict[str, Any]] = {}
    for t, i in work:
        prompts[(t, i)] = b.Build(t, data[t][i])
    # Longest first: an OOM shows up early // 긴 항목 우선: OOM이 초기에 드러나도록 함
    work.sort(key=lambda w: -prompts[w]["prompt_tokens"])
    done = ReadRecords(out.glob("records_lane*.jsonl"))
    app = Appender(out / f"records_lane{args.lane}.jsonl")
    errp = out / f"errors_lane{args.lane}.jsonl"

    def Pending(c) -> list[tuple[str, int]]:
        return [(t, i) for t, i in work if (t, c["tag"], c["cfg"], i, kvq) not in done]

    Log(f"configs={[c['name'] for c in cfgs]} " + (f"kvq={kvq} calib={kvq_calib} " if kvq != "none" else "") + f"items={len(work)} (shard {k_sh}/{n_sh}) "
        f"pending={sum(len(Pending(c)) for c in cfgs)} max prompt tokens={max(p['prompt_tokens'] for p in prompts.values())}")

    def RunCfg(model, c, kv: str) -> None:
        todo = Pending(c)
        name = c["name"] if kvq == "none" else f"{c['name']}+{kvq}"
        quantizer = None
        if kvq != "none":
            import kv_quant_sim

            quantizer = kv_quant_sim.LoadQuantizer(kvq, Path(kvq_calib), model)
        Log(f"config {name} {c['hist']} kv={kv} pending={len(todo)}")
        t0 = time.perf_counter()
        sc: dict[str, list[float]] = {t: [] for t in args.tasks}
        for n_i, (t, i) in enumerate(todo):
            pr = prompts[(t, i)]
            row = data[t][i]
            ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            try:
                if quantizer is None:
                    r = TimedGenerate(model, ids, pr["max_new"], kv=kv)
                else:
                    r = KvqGenerate(model, ids, pr["max_new"], quantizer)
            except torch.OutOfMemoryError as e:
                with errp.open("a") as f:
                    f.write(json.dumps({"task": t, "idx": i, "cfg_name": name, "prompt_tokens": n_in,
                                        "error": f"OOM: {str(e)[:200]}", "t": Now()}) + "\n")
                Log(f"OOM {name} {t} idx={i} n_in={n_in}")
                del ids
                gc.collect()
                torch.cuda.empty_cache()
                continue
            text = tok.decode(r["out"][0][n_in:], skip_special_tokens=True)
            del r["out"], ids
            pred = StripThink(text)
            s = ScoreItem(t, pred, list(row["answers"]))
            rec = {"task": t, "idx": i, "_id": row["_id"], "length": int(row["length"]),
                   "bucket": Bucket(int(row["length"])), "tag": c["tag"], "cfg": c["cfg"], "cfg_name": name,
                   "hist": c["hist"], "prompt_tokens": n_in, "raw_tokens": pr["raw_tokens"],
                   "truncated": pr["truncated"],
                   "prompt_sha1": hashlib.sha1(pr["prompt"].encode()).hexdigest()[:16],
                   "answers": row["answers"], "output": text, "pred": pred, "score": s, "metric": METRIC_NAME[t],
                   "total_s": round(r["total_s"], 4), "prefill_s": round(r["prefill_s"], 4),
                   "decode_s": round(r["decode_s"], 4), "new_tokens": r["new_tokens"], "kv": kv,
                   "lane": args.lane, "device": str(dev), "t": Now()}
            if quantizer is not None:
                rec.update({"kvq": kvq, "kvq_calib": kvq_calib, "kvq_s": round(r["kvq_s"], 4),
                            "kvq_stats": r["kvq_stats"]})
            app.Write(rec)
            done[RecKey(rec)] = rec
            sc[t].append(s)
            if (n_i + 1) % 25 == 0 or n_i + 1 == len(todo):
                Log(f"  {name} {n_i + 1}/{len(todo)} " + " ".join(
                    f"{tt}={100 * sum(v) / len(v):.1f}(n={len(v)})" for tt, v in sc.items() if v)
                    + f" {time.perf_counter() - t0:.0f}s")

    nested = [c for c in cfgs if c["tag"] != "bf16"]
    for tag in sorted({c["tag"] for c in nested}):
        todo = [c for c in nested if c["tag"] == tag and Pending(c)]
        if not todo:
            continue
        _, widths = WidthsForCkpt(CKPT[tag])
        states = BitStates(widths)
        model = None
        cur = None

        def Reach(c) -> bool:
            return cur is not None and all(states.index(t) >= states.index(b) for b, t in zip(cur, c["bits"]))

        while todo:
            cand = [c for c in todo if Reach(c)]
            if not cand:
                if model is not None:
                    Log(f"reload {tag} (next configs not reachable from {HistStr(cur)})")
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                _, model, _ = LoadNestedModel(BF16_DIR, CKPT[tag], states[0], str(dev), log=Log)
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
            RunCfg(model, c, "prealloc")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for c in [c for c in cfgs if c["tag"] == "bf16"]:
        if not Pending(c):
            continue
        model = AutoModelForCausalLM.from_pretrained(str(BF16_DIR), dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(dev)
        model.eval()
        RunCfg(model, c, "dynamic")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    Log("lane done")
    return 0


# Summarize // 요약


def CmdSummarize(args) -> int:
    out: Path = args.out_dir
    recs = ReadRecords(out.glob("records_lane*.jsonl"))
    if not recs:
        raise SystemExit(f"[error] no records in {out}")
    sel = json.loads((out / "selection.json").read_text())
    st = json.loads((out / "settings.json").read_text())
    groups: dict[tuple[str, str, str], str] = {}
    for r in recs.values():
        groups.setdefault((r["tag"], r["cfg"], r.get("kvq", "none")), r.get("cfg_name", r["cfg"]))
    gkeys = sorted(groups, key=lambda g: (g[0] != "bf16", -sum(int(ch) for ch in g[1]) if g[1].isdigit() else 0,
                                          g[2] != "none"))
    tasks = [t for t in ALL_TASKS if t in sel]
    errs = []
    for p in out.glob("errors_lane*.jsonl"):
        errs += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

    def Cell(g, t, b=None) -> dict[int, float]:
        return {k[3]: float(r["score"]) for k, r in recs.items()
                if (k[1], k[2], k[4]) == g and k[0] == t and (b is None or r["bucket"] == b)}

    def Fmt(x: list[float]) -> str:
        if not x:
            return "—"
        lo, hi = BootCi(x)
        return f"{100 * sum(x) / len(x):.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={len(x)})"

    m: dict[str, Any] = {"generated": Now(), "settings": st, "selection_n": {t: len(sel[t]) for t in tasks},
                         "groups": [{"tag": g[0], "cfg": g[1], "name": groups[g], **({} if g[2] == "none" else
                                     {"kvq": g[2]})} for g in gkeys], "cells": {},
                         "paired": {}, "errors": errs}
    l = [f"# LongBench-E (v1) {' / '.join(tasks)}: {out.name}", ""]
    l.append(f"Updated {m['generated']}. Items per task selected: {m['selection_n']} (even over length buckets "
             f"0-4k / 4-8k / 8k+ of the LongBench `length` field, seed {st['seed']}). Official prompts "
             "(dataset2prompt.json), max new tokens 32, middle truncation of the raw prompt to "
             f"{st['max_prompt_tokens']} tokens (pred.py), Qwen3 chat template with enable_thinking=False, greedy. "
             "Scores ×100: hotpotqa_e = QA F1 (metrics.qa_f1_score), passage_retrieval_en_e = retrieval_score "
             "(fraction of numbers in the output equal to the gold paragraph id), max over gold answers. "
             "95% CI: bootstrap (10k) over items; paired: bootstrap over items present in both."
             + (" 2wikimqa_e / triviaqa_e = QA F1; triviaqa_e as pred.py / eval.py: no chat template (raw "
                "few-shot prompt), output cut to its first line before the metric." if set(tasks) & set(EXTRA_TASKS)
                else ""))
    l.append("")
    l.append("## Overall")
    l.append("")
    l.append("| config | bits | " + " | ".join(tasks) + " | mean of tasks |")
    l.append("|---|---|" + "---:|" * (len(tasks) + 1))
    for g in gkeys:
        m["cells"][groups[g]] = {}
        row = f"| {groups[g]} | {g[1] if g[0] == 'bf16' else HistLike(g[1])} |"
        ms = []
        for t in tasks:
            x = list(Cell(g, t).values())
            m["cells"][groups[g]][t] = {"n": len(x), "score": sum(x) / len(x) if x else None,
                                        "ci95": list(BootCi(x)) if x else None,
                                        "buckets": {b: (lambda y: {"n": len(y), "score": sum(y) / len(y) if y else None})(
                                            list(Cell(g, t, b).values())) for b in BUCKETS}}
            row += f" {Fmt(x)} |"
            if x:
                ms.append(sum(x) / len(x))
        row += f" {100 * sum(ms) / len(ms):.1f} |" if len(ms) == len(tasks) else " — |"
        l.append(row)
    l.append("")
    base = [g for g in gkeys if groups[g] == args.base]
    if base:
        bk = base[0]
        l.append(f"## Paired difference vs {args.base} (other − base, points ×100, [95% paired bootstrap])")
        l.append("")
        l.append("| config | task | bucket | n | diff [95% CI] | base mean | other mean |")
        l.append("|---|---|---|---:|---:|---:|---:|")
        for g in gkeys:
            if g == bk:
                continue
            m["paired"][groups[g]] = {}
            for t in tasks:
                for b in [None] + BUCKETS:
                    a, c = Cell(g, t, b), Cell(bk, t, b)
                    ii = sorted(set(a) & set(c))
                    if not ii:
                        continue
                    d = [a[i] - c[i] for i in ii]
                    lo, hi = BootCi(d, seed=len(ii))
                    e = {"n": len(ii), "diff": sum(d) / len(d), "ci95": [lo, hi]}
                    m["paired"][groups[g]][f"{t}|{b or 'all'}"] = e
                    l.append(f"| {groups[g]} | {t} | {b or 'all'} | {len(ii)} | {100 * e['diff']:+.1f} "
                             f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {100 * sum(c[i] for i in ii) / len(ii):.1f} | "
                             f"{100 * sum(a[i] for i in ii) / len(ii):.1f} |")
        l.append("")
    l.append("## By length bucket (score ×100 [95% CI] (n))")
    l.append("")
    for t in tasks:
        l.append(f"### {t}")
        l.append("")
        l.append("| config | " + " | ".join(BUCKETS) + " |")
        l.append("|---|" + "---:|" * len(BUCKETS))
        for g in gkeys:
            l.append(f"| {groups[g]} | " + " | ".join(Fmt(list(Cell(g, t, b).values())) for b in BUCKETS) + " |")
        l.append("")
    l.append("## Counts, prompt length, time")
    l.append("")
    l.append("| config | task | n | truncated | prompt tokens mean / max | prefill s mean | decode s mean | total s sum |")
    l.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in gkeys:
        for t in tasks:
            rs = [r for k, r in recs.items() if (k[1], k[2], k[4]) == g and k[0] == t]
            if not rs:
                continue
            l.append(f"| {groups[g]} | {t} | {len(rs)} | {sum(1 for r in rs if r['truncated'])} | "
                     f"{sum(r['prompt_tokens'] for r in rs) / len(rs):.0f} / {max(r['prompt_tokens'] for r in rs)} | "
                     f"{sum(r['prefill_s'] for r in rs) / len(rs):.2f} | {sum(r['decode_s'] for r in rs) / len(rs):.2f} | "
                     f"{sum(r['total_s'] for r in rs):.0f} |")
    if errs:
        l += ["", f"Errors (OOM etc.): {len(errs)}: " + "; ".join(f"{e['cfg_name']} {e['task']} idx={e['idx']} "
                                                              f"n_in={e['prompt_tokens']}" for e in errs[:20])]
    (out / "summary.md").write_text("\n".join(l) + "\n")
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"[lb] wrote {out / 'summary.md'} records={len(recs)}", flush=True)
    return 0


def HistLike(cfg: str) -> str:
    h = Counter(cfg)
    return "/".join(f"{b}b:{n}" for b, n in sorted(h.items(), key=lambda kv: -int(kv[0])))


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def Common(p):
        p.add_argument("--data-dir", type=Path, default=DATA_DIR)
        p.add_argument("--n-per-task", type=int, default=100)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-prompt-tokens", type=int, default=31500)

    p = sub.add_parser("stats")
    Common(p)
    p.add_argument("--json", default=None, help="also write the stats to this file")
    p = sub.add_parser("run")
    Common(p)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--configs", nargs="+", required=True, help="fixed8 fixed4 fixed3 | order:K | bits:<36> | bf16")
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--tag", choices=sorted(CKPT), default="843")
    p.add_argument("--rank-json", type=Path, default=None, help="layer rank json for order:K (default ceiling_eval.DEFAULT_RANK)")
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("K", "N"),
                   help="this lane runs selected items with position %% N == K")
    p.add_argument("--kvq", default=None, help="kv_quant_sim spec, e.g. nuq4-o1 (default off)")
    p.add_argument("--kvq-calib", type=Path, default=None, help="kv_quant_sim calib .pt (default kv_quant_sim.DEFAULT_CALIB)")
    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base", default="fixed8")
    args = ap.parse_args()
    try:
        return {"stats": CmdStats, "run": CmdRun, "summarize": CmdSummarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(Main())
