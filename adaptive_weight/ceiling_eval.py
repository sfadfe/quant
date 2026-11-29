#!/usr/bin/env python3
"""Accuracy gap between weight bit configs of the nested Qwen3-8B model, with teacher-forced gold log-probs.

Reuses the frozen long-context tasks of nested_longctx_eval.py (niah_mk, vt; same prompts and
scoring; items 0-99 identical to results/20261123T041024Z_longctx_acc). Per item: greedy generation
on the bench serving path (PreallocCache for nested configs, DynamicCache for bf16) with the step-0
logits kept, then a teacher-forced pass over the gold answer through the same cache, cropped back to
the prompt: lp_tok[j] = log p(gold[j] | prompt, gold[:j]) in nats (float32 log_softmax).
  gold text: niah_mk str(number); vt " " + ", ".join(chain names)  (tokenized without special tokens)
Optional simulated KV quantization (--kvq SPEC): kv_quant_sim quantize-dequantizes the prompt's K/V
once, after the prefill produced the first token and before the second forward; the forced pass reads
the same quantized cache.

  python ceiling_eval.py selfcheck --device cuda:0 [--ctx 4096] [--items 0 4]
  python ceiling_eval.py run --out-dir D --lane 0 --device cuda:0 --configs fixed8 --ctxs 8192 24576 --items 0 400
  python ceiling_eval.py summarize --out-dir D [--base fixed8]

Configs: fixed8 | fixed4 | fixed3 | order:K (first K layers of --rank-json demote_order at 4 bit, rest 8)
| bits:<36 digits> | bf16 (stock HF BF16, sdpa, DynamicCache). Comma-separated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from nested_longctx_eval import (  # noqa: E402
    BF16_DIR,
    CKPT,
    TASKS,
    Appender,
    Prompts,
    boot_ci,
    cfg_key,
    hist_str,
    make_record,
    read_jsonl,
    score,  # noqa: F401  (scoring goes through make_record)
    strip_think,  # noqa: F401
    wilson,
)

SRC = REPO / "results" / "20261123T041024Z_longctx_acc"
DEFAULT_RANK = ROOT / "results" / "layer_rank_matgptq843_8to4.json"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def num_layers() -> int:
    return int(json.loads((BF16_DIR / "config.json").read_text())["num_hidden_layers"])


def rec_key(r: dict[str, Any]) -> tuple:
    return (r["task"], int(r["ctx"]), r["tag"], r["cfg"], r.get("kvq", "none"), int(r["item"]))


def read_records(paths) -> dict[tuple, dict[str, Any]]:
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
            except json.JSONDecodeError:  # torn last line after a kill
                continue
            out[rec_key(r)] = r
    return out


# ---------------------------------------------------------------- configs


def parse_cfg(spec: str, tag: str, n_layers: int, rank_json: Path) -> dict[str, Any]:
    spec = spec.strip()
    if spec == "bf16":
        return {"name": "bf16", "tag": "bf16", "cfg": "bf16", "bits": None, "hist": "bf16"}
    from nested_linear import bit_states, widths_for_ckpt

    _, widths = widths_for_ckpt(CKPT[tag])
    states = bit_states(widths)
    if spec.startswith("fixed"):
        bits = [int(spec[len("fixed"):])] * n_layers
    elif spec.startswith("order:"):
        k = int(spec[len("order:"):])
        order = [int(x) for x in json.loads(Path(rank_json).read_text())["demote_order"]]
        if sorted(order) != list(range(n_layers)):
            raise SystemExit(f"[error] {rank_json}: demote_order is not a permutation of {n_layers} layers")
        if not 0 <= k <= n_layers:
            raise SystemExit(f"[error] {spec}: K must be in [0, {n_layers}]")
        bits = [8] * n_layers
        for L in order[:k]:
            bits[L] = 4
    elif spec.startswith("bits:"):
        s = spec[len("bits:"):]
        if len(s) != n_layers or not s.isdigit():
            raise SystemExit(f"[error] {spec}: expected {n_layers} digits")
        bits = [int(ch) for ch in s]
    else:
        raise SystemExit(f"[error] unknown config {spec!r}")
    bad = sorted({b for b in bits if b not in states})
    if bad:
        raise SystemExit(f"[error] {spec}: bits {bad} not in nested states {states} of {tag}")
    return {"name": spec, "tag": tag, "cfg": cfg_key(bits), "bits": bits, "hist": hist_str(bits)}


# ---------------------------------------------------------------- generation + forced log-probs


class _Streamer:
    """generate() streamer: put() with the prompt, then once per new token (after next_tokens.cpu(),
    before the next forward). On the first new-token put, runs on_first (KV quantization)."""

    def __init__(self, on_first=None) -> None:
        self.t: list[float] = []
        self.on_first = on_first
        self.hook_s = 0.0
        self.hook_out = None

    def put(self, value) -> None:
        import torch

        self.t.append(time.perf_counter())
        if len(self.t) == 2 and self.on_first is not None:
            h0 = time.perf_counter()
            self.hook_out = self.on_first()
            torch.cuda.synchronize()
            self.hook_s = time.perf_counter() - h0

    def end(self) -> None:
        pass


def gold_tokens(tok, task: str, pr: dict[str, Any]) -> tuple[str, list[int], list[list[int]] | None]:
    if task == "niah_mk":
        text, spans = str(pr["gold"]), None
    else:
        names = list(pr["gold"])
        text = " " + ", ".join(names)
        spans, pos = [], 1
        for nm in names:
            spans.append((pos, pos + len(nm)))
            pos += len(nm) + 2
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    name_tok = None
    if spans is not None:
        offs = enc["offset_mapping"]
        name_tok = [[t for t, (s, e) in enumerate(offs) if s < b and e > a] for a, b in spans]
    return text, ids, name_tok


def crop_cache(cache, n: int) -> None:
    from kv_prealloc import PreallocCache

    if isinstance(cache, PreallocCache):
        for L in cache.layers:
            if L.length < n:
                raise RuntimeError(f"cannot crop PreallocCache layer of length {L.length} to {n}")
            L.length = n
            L.keys = L.kb[:, :, :n]
            L.values = L.vb[:, :, :n]
        return
    cur = int(cache.get_seq_length())
    if cur < n:
        raise RuntimeError(f"cannot crop cache of length {cur} to {n}")
    if cur > n:
        cache.crop(-(cur - n))  # transformers 5.x: negative = number of tokens to remove
    if int(cache.get_seq_length()) != n:
        raise RuntimeError(f"crop left {cache.get_seq_length()} tokens, expected {n}")


def _compact(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            x = x.item() if x.numel() == 1 else x.tolist()
    except ImportError:
        pass
    if isinstance(x, dict):
        return {str(k): _compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_compact(v) for v in x]
    if isinstance(x, float):
        return float(f"{x:.6g}")
    return x


def gen_lp(model, tok, task: str, pr: dict[str, Any], dev, kv: str, quantizer=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Greedy generate (same path as nested_bench.timed_generate) + teacher-forced gold log-probs.
    Returns (record fields, aux for selfcheck)."""
    import torch

    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    n_in = int(ids["input_ids"].shape[1])
    gold_text, gold_ids, name_tok = gold_tokens(tok, task, pr)
    m = len(gold_ids)
    max_new = int(pr["max_new"])
    kw: dict[str, Any] = {}
    cache = None
    if kv == "prealloc":
        from kv_prealloc import PreallocCache

        cache = PreallocCache(model.config.get_text_config().num_hidden_layers, n_in + max_new + m + 8)
        kw["past_key_values"] = cache
    elif kv != "dynamic":
        raise ValueError(f"unknown kv cache {kv!r}")
    on_first = None
    if quantizer is not None:
        if cache is None:
            raise RuntimeError("--kvq needs the prealloc cache (nested configs)")
        qc = cache
        on_first = lambda: quantizer.quantize_cache_(qc, n_in)  # noqa: E731
    timer = _Streamer(on_first)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, streamer=timer,
                             output_logits=True, return_dict_in_generate=True, **kw)
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    if cache is None:
        cache = out.past_key_values
    seq = out.sequences
    n_new = int(seq.shape[1]) - n_in
    text = tok.decode(seq[0][n_in:], skip_special_tokens=True)
    first_tok = int(seq[0, n_in]) if n_new > 0 else None
    t_first = timer.t[1] if len(timer.t) > 1 else t_end
    kvq_s = timer.hook_s
    if quantizer is not None and len(timer.t) < 2:
        raise RuntimeError("streamer saw no new token: KV quantization did not run")

    # teacher-forced pass
    tf0 = time.perf_counter()
    lg0 = out.logits[0][0].float()
    g0 = gold_ids[0]
    lp_t = [torch.log_softmax(lg0, dim=-1)[g0]]
    am_t = [lg0.argmax()]
    rank_first = (lg0 > lg0[g0]).sum()
    del out, seq, lg0
    crop_cache(cache, n_in)
    with torch.no_grad():
        for j in range(m - 1):
            o = model(input_ids=torch.tensor([[gold_ids[j]]], device=dev), past_key_values=cache, use_cache=True,
                      position_ids=torch.tensor([[n_in + j]], device=dev))
            lg = o.logits[0, -1].float()
            lp_t.append(torch.log_softmax(lg, dim=-1)[gold_ids[j + 1]])
            am_t.append(lg.argmax())
            del o, lg
    lp_raw = [float(x) for x in torch.stack(lp_t).tolist()]
    am = [int(x) for x in torch.stack(am_t).tolist()]
    rank_first = int(rank_first)
    torch.cuda.synchronize()
    forced_s = time.perf_counter() - tf0
    del cache, kw, ids

    g: dict[str, Any] = {
        "output": text,
        "total_s": round(t_end - t0 - kvq_s, 4),
        "prefill_s": round(t_first - t0, 4),
        "decode_s": round(t_end - t_first - kvq_s, 4),
        "new_tokens": n_new,
        "gold_text": gold_text,
        "lp_tok": [round(x, 4) for x in lp_raw],
        "lp_sum": round(sum(lp_raw), 4),
        "lp_first": round(lp_raw[0], 4),
        "rank_first": rank_first,
        "forced_top1": sum(1 for a, b in zip(am, gold_ids) if a == b),
        "n_gold_tok": m,
        "forced_s": round(forced_s, 4),
    }
    if name_tok is not None:
        g["lp_names"] = [round(sum(lp_raw[t] for t in tt), 4) for tt in name_tok]
    if quantizer is not None:
        g["kvq_s"] = round(kvq_s, 4)
        g["kvq_stats"] = _compact(timer.hook_out) if timer.hook_out is not None else None
    aux = {"n_in": n_in, "gold_ids": gold_ids, "lp_raw": lp_raw, "argmax": am, "first_tok": first_tok}
    return g, aux


TIMING = ("total_s", "prefill_s", "decode_s", "new_tokens")


# ---------------------------------------------------------------- run


def cmd_run(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nested_linear import bit_states, demote_layer, layer_bits, load_nested_model, widths_for_ckpt

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sp = out / "settings.json"
    if not sp.exists():
        shutil.copyfile(SRC / "settings.json", sp)
    st = json.loads(sp.read_text())
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    n_layers = num_layers()
    cfgs = [parse_cfg(s, args.tag, n_layers, args.rank_json) for s in args.configs.split(",") if s.strip()]
    kvq = args.kvq or "none"
    if kvq != "none" and any(c["tag"] == "bf16" for c in cfgs):
        raise SystemExit("[error] --kvq is not supported for bf16")
    tasks = list(args.tasks)
    ctxs = list(args.ctxs)
    i0, i1 = args.items
    blocks = [(b, min(b + args.block, i1)) for b in range(i0, i1, args.block)]
    rec_path = out / f"records_lane{args.lane}.jsonl"
    done = read_records(out.glob("records_lane*.jsonl"))

    def log(msg: str) -> None:
        print(f"[ceil lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    def key(c, task, ctx, i) -> tuple:
        return (task, ctx, c["tag"], c["cfg"], kvq, i)

    def pending(c) -> int:
        return sum(1 for ctx in ctxs for t in tasks for i in range(i0, i1) if key(c, t, ctx, i) not in done)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    P = Prompts(tok, st)
    app = Appender(rec_path)
    oom: set[tuple[str, int]] = set()
    n_done = 0
    t_lane = time.perf_counter()
    log(f"items [{i0}, {i1}) block={args.block} ctxs={ctxs} tasks={tasks} kvq={kvq} device={dev} "
        f"configs={[c['name'] for c in cfgs]} pending={sum(pending(c) for c in cfgs)}")

    def run_cfg(model, c, kv: str) -> None:
        nonlocal n_done
        quantizer = None
        if kvq != "none":
            import kv_quant_sim

            quantizer = kv_quant_sim.load_quantizer(kvq, args.kvq_calib, model)
        log(f"config {c['name']} tag={c['tag']} {c['hist']} kv={kv} kvq={kvq} pending={pending(c)}")
        for bi, (b0, b1) in enumerate(blocks):
            for ctx in ctxs:
                if (c["cfg"], ctx) in oom:
                    continue
                for task in tasks:
                    if (c["cfg"], ctx) in oom:
                        break
                    t0 = time.perf_counter()
                    sc, lps = [], []
                    for i in range(b0, b1):
                        k = key(c, task, ctx, i)
                        if k in done:
                            continue
                        pr = P.get(task, ctx, i)
                        try:
                            g, _ = gen_lp(model, tok, task, pr, dev, kv, quantizer)
                        except torch.OutOfMemoryError as e:
                            oom.add((c["cfg"], ctx))
                            log(f"OOM {c['name']} ctx={ctx} {task} item {i}: skipping this ctx ({str(e)[:160]})")
                            gc.collect()
                            torch.cuda.empty_cache()
                            break
                        extra = {kk: v for kk, v in g.items() if kk not in TIMING and kk != "output"}
                        extra = {"cfg_name": c["name"], "kvq": kvq, "hist": c["hist"], "lane": args.lane,
                                 "device": str(dev), **extra}
                        if c["tag"] == "bf16":
                            extra["path"] = "stock HF AutoModelForCausalLM bfloat16 sdpa DynamicCache"
                        rec = make_record(task, ctx, c["tag"], c["cfg"], i, pr, g, extra)
                        app.write(rec)
                        done[k] = rec
                        sc.append(float(rec["score"]))
                        lps.append(float(rec["lp_sum"]))
                        n_done += 1
                    if sc:
                        log(f"  block {bi} [{b0},{b1}) {c['name']} kvq={kvq} {task:7s} ctx={ctx:5d} n={len(sc)} "
                            f"score={sum(sc) / len(sc):.3f} lp_sum={sum(lps) / len(lps):.3f} "
                            f"{time.perf_counter() - t0:.1f}s")

    # nested configs: one model per checkpoint, demoted one-way; most bits first, reload when unreachable
    nested = [c for c in cfgs if c["tag"] != "bf16"]
    for tag in sorted({c["tag"] for c in nested}):
        todo = [c for c in nested if c["tag"] == tag and pending(c)]
        if not todo:
            continue
        ckpt = CKPT[tag]
        _, widths = widths_for_ckpt(ckpt)
        states = bit_states(widths)
        model = None
        cur = None

        def reach(c) -> bool:
            return cur is not None and all(states.index(t) >= states.index(b) for b, t in zip(cur, c["bits"]))

        while todo:
            cand = [c for c in todo if reach(c)]
            if not cand:
                if model is not None:
                    log(f"reload {tag} (next configs not reachable from {hist_str(cur)})")
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                _, model, _ = load_nested_model(BF16_DIR, ckpt, states[0], str(dev), log=log)
                cur = layer_bits(model, n_layers)
                cand = [c for c in todo if reach(c)]
            c = max(cand, key=lambda c: (sum(c["bits"]), c["cfg"]))
            todo.remove(c)
            for L in range(n_layers):
                while cur[L] != c["bits"][L]:
                    nxt = states[states.index(cur[L]) + 1]
                    demote_layer(model, L, nxt)
                    cur[L] = nxt
            gc.collect()
            torch.cuda.empty_cache()
            got = layer_bits(model, n_layers)
            if got != c["bits"]:
                raise RuntimeError(f"bits mismatch: {cfg_key(got)} != {c['cfg']}")
            run_cfg(model, c, "prealloc")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    for c in [c for c in cfgs if c["tag"] == "bf16"]:
        if not pending(c):
            continue
        model = AutoModelForCausalLM.from_pretrained(str(BF16_DIR), dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(dev)
        model.eval()
        run_cfg(model, c, "dynamic")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log(f"lane done: {n_done} records in {time.perf_counter() - t_lane:.1f}s")
    return 0


# ---------------------------------------------------------------- selfcheck


def cmd_selfcheck(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_bench import timed_generate
    from nested_linear import load_nested_model

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    st = json.loads((SRC / "settings.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    P = Prompts(tok, st)
    _, model, _ = load_nested_model(BF16_DIR, CKPT["843"], 8, str(dev), log=print)
    fails = 0
    worst = 0.0
    for task in TASKS:
        for i in range(args.items[0], args.items[1]):
            pr = P.get(task, args.ctx, i)
            g, aux = gen_lp(model, tok, task, pr, dev, "prealloc")
            ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            r = timed_generate(model, ids, pr["max_new"])
            ref_text = tok.decode(r["out"][0][n_in:], skip_special_tokens=True)
            del r
            ok1 = ref_text == g["output"]

            gold = aux["gold_ids"]
            m = len(gold)
            full = torch.cat([ids["input_ids"], torch.tensor([gold[:-1]], dtype=ids["input_ids"].dtype, device=dev)],
                             dim=1)
            with torch.no_grad():
                h = model.model(input_ids=full, use_cache=False).last_hidden_state[:, n_in - 1:]
                if h.shape[1] != m:
                    raise RuntimeError(f"reference hidden positions {h.shape[1]} != {m}")
                lp = torch.log_softmax(model.lm_head(h).float(), dim=-1)[0]
                ref = lp[torch.arange(m, device=dev), torch.tensor(gold, device=dev)].tolist()
                ref_arg0 = int(lp[0].argmax())
            del h, lp, full
            diff = max(abs(a - b) for a, b in zip(ref, aux["lp_raw"]))
            worst = max(worst, diff)
            ok2 = diff < args.tol
            ft = aux["first_tok"]
            ok3 = ft is not None and aux["argmax"][0] == ft and ref_arg0 == ft

            pids = ids["input_ids"][0].tolist()
            joint = tok(pr["prompt"] + g["gold_text"], add_special_tokens=False).input_ids
            tok_ok = list(joint) == pids + gold

            for name, ok in (("greedy==timed_generate", ok1), (f"forced_lp max|diff|={diff:.4f}<{args.tol}", ok2),
                             ("step0 argmax==first greedy token (gen logits, no-cache ref)", ok3)):
                print(f"[selfcheck] {task} ctx={args.ctx} item={i} {'PASS' if ok else 'FAIL'} {name}", flush=True)
                fails += 0 if ok else 1
            if not ok1:
                print(f"    wrapper={g['output']!r}\n    timed  ={ref_text!r}", flush=True)
            if not ok3:
                print(f"    first_tok={ft} gen_argmax0={aux['argmax'][0]} ref_argmax0={ref_arg0}", flush=True)
            print(f"[selfcheck] {task} ctx={args.ctx} item={i} {'INFO' if tok_ok else 'WARN'} "
                  f"tok(prompt+gold)=={'' if tok_ok else '!'}=tok(prompt)+tok(gold) gold={g['gold_text']!r} "
                  f"m={m} lp_sum={g['lp_sum']:.4f} rank_first={g['rank_first']} forced_top1={g['forced_top1']}/{m} "
                  f"score={make_record(task, args.ctx, '843', '8' * 36, i, pr, g, {})['score']:.2f}", flush=True)
            del ids
            gc.collect()
            torch.cuda.empty_cache()
    print(f"[selfcheck] {'PASS' if not fails else 'FAIL'}: {fails} failed checks, worst forced-lp |diff| {worst:.4f} nats",
          flush=True)
    return 0 if not fails else 1


# ---------------------------------------------------------------- summarize


PAIRED = {"niah_mk": ["score", "lp_sum", "lp_first"],
          "vt": ["score", "strict", "precision", "f1", "lp_sum", "lp_first"]}
BINARY = {("niah_mk", "score"), ("vt", "strict")}


def _prec(r: dict[str, Any]) -> float:
    d = int(r.get("n_found", 0)) + int(r.get("n_distractor_names", 0))
    return int(r.get("n_found", 0)) / d if d else 0.0


def _f1(r: dict[str, Any]) -> float:
    p, rc = _prec(r), float(r["score"])
    return 2 * p * rc / (p + rc) if p + rc > 0 else 0.0


def mval(r: dict[str, Any], metric: str) -> float:
    if metric == "score":
        return float(r["score"])
    if metric == "strict":
        return 1.0 if r["strict"] else 0.0
    if metric == "precision":
        return _prec(r)
    if metric == "f1":
        return _f1(r)
    return float(r[metric])


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def _mean(x: list[float]) -> float | None:
    return sum(x) / len(x) if x else None


def summ(task: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if not n:
        return {"n": 0}
    s = [float(r["score"]) for r in recs]
    k = sum(1 for r in recs if r["strict"])
    res: dict[str, Any] = {"n": n, "score": sum(s) / n,
                           "score_ci95": list(wilson(sum(s), n) if task == "niah_mk" else boot_ci(s)),
                           "strict": k / n, "strict_ci95": list(wilson(k, n))}
    if task == "vt":
        for name, fn in (("precision", _prec), ("f1", _f1)):
            x = [fn(r) for r in recs]
            res[name], res[name + "_ci95"] = sum(x) / n, list(boot_ci(x))
        x = [sum(r["lp_names"]) / len(r["lp_names"]) for r in recs if r.get("lp_names")]
        res["lp_name"], res["lp_name_ci95"] = _mean(x), list(boot_ci(x))
    for name in ("lp_sum", "lp_first"):
        x = [float(r[name]) for r in recs if r.get(name) is not None]
        res[name], res[name + "_ci95"] = _mean(x), list(boot_ci(x))
    t1 = sum(1 for r in recs if r.get("rank_first") == 0)
    res["top1_first"], res["top1_first_ci95"] = t1 / n, list(wilson(t1, n))
    for name in ("prefill_s", "decode_s", "new_tokens"):
        res[name] = _mean([float(r[name]) for r in recs])
    res["prompt_tokens_mean"] = _mean([float(r["prompt_tokens"]) for r in recs])
    return res


def cmd_summarize(args) -> int:
    out: Path = args.out_dir
    st = json.loads((out / "settings.json").read_text())
    recs = read_records(out.glob("records_lane*.jsonl"))
    if not recs:
        raise SystemExit(f"[error] no records in {out}")

    # groups = (tag, cfg, kvq); label from the config names used
    groups: dict[tuple, dict[str, Any]] = {}
    for k, r in recs.items():
        g = groups.setdefault((k[2], k[3], k[4]), {"tag": k[2], "cfg": k[3], "kvq": k[4], "names": set(),
                                                    "hist": r.get("hist", "")})
        g["names"].add(r.get("cfg_name", r.get("hist", k[3])))
    for g in groups.values():
        g["names"] = sorted(g["names"])
        g["label"] = ("=".join(g["names"]) + ("" if g["tag"] in ("843", "bf16") else f"@{g['tag']}")
                      + ("" if g["kvq"] == "none" else f" +kvq:{g['kvq']}"))

    def gsort(gk):
        g = groups[gk]
        bits = 99 * 36 if g["tag"] == "bf16" else sum(int(ch) for ch in g["cfg"])
        return (g["kvq"] != "none", -bits, g["tag"], g["cfg"], g["kvq"])

    gkeys = sorted(groups, key=gsort)
    ctxs = sorted({k[1] for k in recs})
    tasks = [t for t in TASKS if any(k[0] == t for k in recs)]
    items = sorted({k[5] for k in recs})

    def cell(gk, ctx, task) -> dict[int, dict[str, Any]]:
        return {k[5]: r for k, r in recs.items() if (k[2], k[3], k[4]) == gk and k[1] == ctx and k[0] == task}

    per = {(gk, ctx, task): cell(gk, ctx, task) for gk in gkeys for ctx in ctxs for task in tasks}
    M: dict[str, Any] = {"generated": now(), "out_dir": str(out), "settings": st, "ctxs": ctxs, "tasks": tasks,
                         "items": {"min": items[0], "max": items[-1], "distinct": len(items)},
                         "groups": [{"label": groups[gk]["label"], **{k: v for k, v in groups[gk].items() if k != "label"}}
                                    for gk in gkeys],
                         "cells": {}, "paired": {}, "determinism": [], "base": None}
    for gk in gkeys:
        lab = groups[gk]["label"]
        M["cells"][lab] = {str(ctx): {task: summ(task, list(per[(gk, ctx, task)].values())) for task in tasks}
                           for ctx in ctxs}

    # paired vs base
    base = [gk for gk in gkeys if args.base in groups[gk]["names"] and groups[gk]["kvq"] == "none"]
    if base:
        bk = base[0]
        M["base"] = groups[bk]["label"]
        for gk in gkeys:
            if gk == bk:
                continue
            lab = groups[gk]["label"]
            M["paired"][lab] = {}
            for ctx in ctxs:
                M["paired"][lab][str(ctx)] = {}
                for task in tasks:
                    a, b = per[(gk, ctx, task)], per[(bk, ctx, task)]
                    ii = sorted(set(a) & set(b))
                    d: dict[str, Any] = {}
                    for metric in PAIRED[task]:
                        ii_m = [i for i in ii if metric not in ("lp_sum", "lp_first")
                                or (a[i].get(metric) is not None and b[i].get(metric) is not None)]
                        diffs = [mval(a[i], metric) - mval(b[i], metric) for i in ii_m]
                        lo, hi = boot_ci(diffs, seed=ctx)
                        e: dict[str, Any] = {"n": len(ii_m), "diff": _mean(diffs), "ci95": [lo, hi]}
                        if (task, metric) in BINARY:
                            bw = sum(1 for i in ii_m if mval(b[i], metric) == 1.0 and mval(a[i], metric) == 0.0)
                            wb = sum(1 for i in ii_m if mval(b[i], metric) == 0.0 and mval(a[i], metric) == 1.0)
                            e.update({"base_right_other_wrong": bw, "base_wrong_other_right": wb,
                                      "mcnemar_p": mcnemar_p(bw, wb)})
                        d[metric] = e
                    M["paired"][lab][str(ctx)][task] = d

    # determinism vs old records (kvq none only)
    sha_bad = 0
    if args.old_records is not None:
        old = read_jsonl(list(Path(args.old_records).glob("records_lane*.jsonl"))
                         + list(Path(args.old_records).glob("records_bf16_lane*.jsonl")))
        for gk in gkeys:
            if groups[gk]["kvq"] != "none":
                continue
            for ctx in ctxs:
                for task in tasks:
                    mine = per[(gk, ctx, task)]
                    common = [i for i in sorted(mine) if (task, ctx, gk[0], gk[1], i) in old]
                    if not common:
                        continue
                    same = sum(1 for i in common if mine[i]["output"] == old[(task, ctx, gk[0], gk[1], i)]["output"])
                    bad = sum(1 for i in common
                              if mine[i]["prompt_sha1"] != old[(task, ctx, gk[0], gk[1], i)]["prompt_sha1"])
                    sha_bad += bad
                    M["determinism"].append({"config": groups[gk]["label"], "ctx": ctx, "task": task, "n": len(common),
                                             "identical_output": same / len(common), "prompt_sha1_mismatch": bad})
    M["old_records"] = str(args.old_records) if args.old_records is not None else None
    (out / "metrics.json").write_text(json.dumps(M, indent=2) + "\n")
    (out / "metrics.md").write_text(render_md(out, M) + "\n")
    print(f"[summary] wrote {out / 'metrics.md'} {out / 'metrics.json'} records={len(recs)}", flush=True)
    if sha_bad:
        print(f"[summary] ERROR: {sha_bad} prompt_sha1 mismatches vs {args.old_records}", flush=True)
        return 1
    return 0


def render_md(out: Path, M: dict[str, Any]) -> str:
    st = M["settings"]

    def pct(x):
        return "" if x is None else f"{100 * x:.1f}"

    def pci(t, key):
        if not t.get("n") or t.get(key) is None:
            return "—"
        lo, hi = t[key + "_ci95"]
        return f"{pct(t[key])} [{pct(lo)}, {pct(hi)}]"

    def nci(t, key, nd=3):
        if not t.get("n") or t.get(key) is None:
            return "—"
        lo, hi = t[key + "_ci95"]
        return f"{t[key]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

    def f2(x, nd=2):
        return "—" if x is None else f"{x:.{nd}f}"

    it = M["items"]
    L = [f"# Teacher-forced accuracy gap of nested bit configs: {out.name}", ""]
    L.append(f"Updated {M['generated']}. Items {it['min']}..{it['max']} ({it['distinct']} distinct ids seen); "
             f"ctxs {M['ctxs']}; tasks {M['tasks']}. Paired base: {M['base'] or '—'}.")
    L.append("")
    L.append("Tasks and prompts are those of `nested_longctx_eval.py` (self-generated RULER-style, seeded by "
             "(task, ctx, item); identical prompts for every config). Frozen settings: "
             f"niah distractors={st['niah_distractors']} confusable={st.get('niah_confusable', 0.0)} "
             f"max_new={st['niah_max_new']}; vt chains={st['vt_chains']} hops={st['vt_hops']} "
             f"count_hint={bool(st.get('vt_count_hint'))} answer_prefix={bool(st.get('vt_answer_prefix'))} "
             f"max_new={st['vt_max_new']}; prompt tokens in [ctx - {st['slack_tokens']}, ctx].")
    L.append("")
    L.append("- Greedy output scored as before: niah score = gold number in output; vt score = fraction of the "
             "target chain's names in output, strict = all; vt precision = n_found / (n_found + distractor names "
             "in output) (0 if none), F1 with recall = score.")
    L.append("- lp (nats): teacher-forced log p of the gold answer given the prompt, through the same KV cache "
             "as generation (cropped back to the prompt). Gold text: niah `str(number)`; vt `' ' + ', '.join(names)`. "
             "lp_first = log p(first gold token) from the generation's step-0 logits; lp_sum = sum over all gold "
             "tokens; vt lp/name = per item mean over names of the sum of that name's token lps (separators "
             "excluded). top1 = rank of the first gold token is 0 (argmax). Higher (closer to 0) is better.")
    L.append("- CIs 95%: niah score, strict and top1 Wilson; vt score/precision/F1 and all lp bootstrap (10k). "
             "Paired: per-item difference other - base over items present in both, paired bootstrap 95% (10k); "
             "binary metrics also discordant counts (base right & other wrong / base wrong & other right) and "
             "exact two-sided McNemar p.")
    L.append("- kvq: simulated KV-cache quantization of the prompt K/V (`none` = off). Timing: prefill_s to first "
             "token; decode_s excludes the kvq call.")
    L.append("")
    labs = [g["label"] for g in M["groups"]]
    hist = {g["label"]: g["hist"] for g in M["groups"]}
    for ctx in M["ctxs"]:
        c = str(ctx)
        L.append(f"## ctx {ctx}")
        L.append("")
        if "niah_mk" in M["tasks"]:
            L.append("### niah_mk")
            L.append("")
            L.append("| config | bits | n | score % [CI] | lp_sum [CI] | lp_first [CI] | top1 % [CI] | prefill s | "
                     "decode s | new tok |")
            L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for lab in labs:
                t = M["cells"][lab][c]["niah_mk"]
                if not t.get("n"):
                    continue
                L.append(f"| {lab} | {hist[lab]} | {t['n']} | {pci(t, 'score')} | {nci(t, 'lp_sum')} | "
                         f"{nci(t, 'lp_first')} | {pci(t, 'top1_first')} | {f2(t['prefill_s'])} | {f2(t['decode_s'])} | "
                         f"{f2(t['new_tokens'], 1)} |")
            L.append("")
        if "vt" in M["tasks"]:
            L.append("### vt")
            L.append("")
            L.append("| config | bits | n | score % [CI] | strict % [CI] | precision % [CI] | F1 % [CI] | lp_sum [CI] | "
                     "lp/name [CI] | lp_first [CI] | top1 % [CI] | prefill s | decode s | new tok |")
            L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for lab in labs:
                t = M["cells"][lab][c]["vt"]
                if not t.get("n"):
                    continue
                L.append(f"| {lab} | {hist[lab]} | {t['n']} | {pci(t, 'score')} | {pci(t, 'strict')} | "
                         f"{pci(t, 'precision')} | {pci(t, 'f1')} | {nci(t, 'lp_sum')} | {nci(t, 'lp_name')} | "
                         f"{nci(t, 'lp_first')} | {pci(t, 'top1_first')} | {f2(t['prefill_s'])} | {f2(t['decode_s'])} | "
                         f"{f2(t['new_tokens'], 1)} |")
            L.append("")
        if M["paired"]:
            L.append(f"### paired vs {M['base']} (other - base; rates in pp, lp in nats)")
            L.append("")
            L.append("| config | task | metric | n | diff [95% CI] | base✓ other✗ | base✗ other✓ | McNemar p |")
            L.append("|---|---|---|---:|---:|---:|---:|---:|")
            for lab in labs:
                if lab not in M["paired"]:
                    continue
                for task in M["tasks"]:
                    for metric, e in M["paired"][lab][c][task].items():
                        if not e["n"]:
                            continue
                        sc = 1 if metric in ("lp_sum", "lp_first") else 100
                        nd = 3 if sc == 1 else 1
                        d = f"{sc * e['diff']:+.{nd}f} [{sc * e['ci95'][0]:+.{nd}f}, {sc * e['ci95'][1]:+.{nd}f}]"
                        bw = e.get("base_right_other_wrong", "")
                        wb = e.get("base_wrong_other_right", "")
                        p = f"{e['mcnemar_p']:.3g}" if "mcnemar_p" in e else ""
                        L.append(f"| {lab} | {task} | {metric} | {e['n']} | {d} | {bw} | {wb} | {p} |")
            L.append("")
    if M["determinism"]:
        L.append(f"## Determinism vs {M['old_records']}")
        L.append("")
        L.append("Items present in both (same task, ctx, tag, cfg; kvq none). Identical greedy output strings and "
                 "prompt hashes.")
        L.append("")
        L.append("| config | ctx | task | n | identical output % | prompt_sha1 mismatches |")
        L.append("|---|---:|---|---:|---:|---:|")
        for d in M["determinism"]:
            L.append(f"| {d['config']} | {d['ctx']} | {d['task']} | {d['n']} | {pct(d['identical_output'])} | "
                     f"{d['prompt_sha1_mismatch']} |")
        L.append("")
    L.append("## Configs")
    L.append("")
    L.append("| config | tag | kvq | bits | per-layer bits (L0..L35) |")
    L.append("|---|---|---|---|---|")
    for g in M["groups"]:
        L.append(f"| {g['label']} | {g['tag']} | {g['kvq']} | {g['hist']} | `{g['cfg']}` |")
    return "\n".join(L)


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--configs", required=True, help="comma-separated: fixed8,fixed4,fixed3,order:K,bits:<36>,bf16")
    p.add_argument("--ctxs", type=int, nargs="+", required=True)
    p.add_argument("--items", type=int, nargs=2, required=True, help="[start, end)")
    p.add_argument("--block", type=int, default=100)
    p.add_argument("--tag", choices=sorted(CKPT), default="843")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    p.add_argument("--kvq", default=None, help="kv_quant_sim spec (default off)")
    p.add_argument("--kvq-calib", type=Path, default=None)

    p = sub.add_parser("selfcheck")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--items", type=int, nargs=2, default=[0, 4], help="[start, end)")
    p.add_argument("--tol", type=float, default=0.05, help="max abs forced-lp diff vs the no-cache reference (nats)")

    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base", default="fixed8")
    p.add_argument("--old-records", type=Path, default=SRC)

    args = ap.parse_args()
    try:
        return {"run": cmd_run, "selfcheck": cmd_selfcheck, "summarize": cmd_summarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
