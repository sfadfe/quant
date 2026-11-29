#!/usr/bin/env python3
"""LongBench gold-answer log-probability (teacher-forced), same method as ceiling_eval.gen_lp lp_sum.

Data, item selection (<out-dir>/selection.json reused if present), official prompt + truncation + Qwen3 chat
template (enable_thinking=False), config parsing (cfg_name as longbench_eval), model loading / one-way
demotion and kv_quant_sim loading: as longbench_eval.py run (same prompt tokens, same prompt_sha1).

Per item: answer = first gold answer; forced tokens = tok(answer, add_special_tokens=False) (the model's
answer text follows the generation prompt directly, no leading space) then <|im_end|>. triviaqa_e (no chat
template, prompt ends "Answer:\n" as its few-shot examples): same answer tokens, end token "\n" instead
(record field end_token); n_answers = number of gold answers/aliases (only the first is forced).
Method (ceiling_eval.gen_lp): model.generate greedy on the prompt (PreallocCache for nested configs,
DynamicCache for bf16) with output_logits; with --kvq the prompt's K/V are quantize-dequantized once
after the prefill produced the first token and before any further forward (streamer hook). lp of answer
token 0 = log_softmax of the step-0 (prefill) logits; cache cropped to the prompt; then answer tokens
forced one at a time through the decode path (explicit position_ids), lp_tok[j] = log p(ans[j] |
prompt, ans[:j]) in nats (float32 log_softmax). generate runs max_new_tokens=1: the hook fires on that
first token and the cache below the prompt length is the same as with longer generation (positions >=
prompt length are cropped before the forced pass in ceiling_eval).
lp_sum / lp_mean / lp_first / forced_top1 over the answer tokens only; lp_end = lp of <|im_end|> after
the full answer (not in lp_sum).

  python longbench_lp.py run --out-dir D --lane 0 --device cuda:0 --configs fixed8 --tasks hotpotqa_e \
      --n-per-task 300 --tag 843 [--kvq nuq4-o1 --kvq-calib PATH] [--items-limit N] [--idx I ...]
Output: <out-dir>/lp_records_lane{L}.jsonl (append; (task, idx, cfg_name) already present is skipped).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from longbench_eval import (  # noqa: E402
    ALL_TASKS,
    DATA_DIR,
    MAXLEN,
    NO_CHAT,
    TASKS,
    Builder,
    bucket,
    load_task,
    now,
    select,
)
from nested_longctx_eval import BF16_DIR, CKPT  # noqa: E402

END_TOKEN = "<|im_end|>"
# NO_CHAT tasks (triviaqa_e: raw few-shot prompt ending "Answer:\n", no chat template, as LongBench pred.py):
# the answer ends at the first newline (eval.py first-line rule), so the end token is "\n" instead of <|im_end|>.
END_TOKEN_NO_CHAT = "\n"


def read_done(paths) -> set[tuple]:
    out: set[tuple] = set()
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
            out.add((r["task"], int(r["idx"]), r["cfg_name"]))
    return out


def forced_lp(model, tok, prompt: str, forced: list[int], dev, kv: str, quantizer=None) -> dict[str, Any]:
    """ceiling_eval.gen_lp with the forced token ids given and max_new_tokens=1.
    Returns lp_raw[j] = log p(forced[j] | prompt, forced[:j]) and argmax[j]."""
    import torch

    from ceiling_eval import _compact, _Streamer, crop_cache

    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    n_in = int(ids["input_ids"].shape[1])
    m = len(forced)
    max_new = 1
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
    if quantizer is not None and len(timer.t) < 2:
        raise RuntimeError("streamer saw no new token: KV quantization did not run")
    greedy_first = int(out.sequences[0, n_in]) if int(out.sequences.shape[1]) > n_in else None

    tf0 = time.perf_counter()
    lg0 = out.logits[0][0].float()
    lp_t = [torch.log_softmax(lg0, dim=-1)[forced[0]]]
    am_t = [lg0.argmax()]
    rank_first = (lg0 > lg0[forced[0]]).sum()
    del out, lg0
    crop_cache(cache, n_in)
    with torch.no_grad():
        for j in range(m - 1):
            o = model(input_ids=torch.tensor([[forced[j]]], device=dev), past_key_values=cache, use_cache=True,
                      position_ids=torch.tensor([[n_in + j]], device=dev))
            lg = o.logits[0, -1].float()
            lp_t.append(torch.log_softmax(lg, dim=-1)[forced[j + 1]])
            am_t.append(lg.argmax())
            del o, lg
    lp_raw = [float(x) for x in torch.stack(lp_t).tolist()]
    am = [int(x) for x in torch.stack(am_t).tolist()]
    torch.cuda.synchronize()
    forced_s = time.perf_counter() - tf0
    del cache, kw, ids
    r = {"n_in": n_in, "lp_raw": lp_raw, "argmax": am, "rank_first": int(rank_first), "greedy_first": greedy_first,
         "prefill_s": t_end - t0 - timer.hook_s, "forced_s": forced_s}
    if quantizer is not None:
        r["kvq_s"] = timer.hook_s
        r["kvq_stats"] = _compact(timer.hook_out) if timer.hook_out is not None else None
    return r


def cmd_run(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ceiling_eval import DEFAULT_RANK, num_layers, parse_cfg
    from nested_linear import bit_states, demote_layer, layer_bits, load_nested_model, widths_for_ckpt
    from nested_longctx_eval import Appender, cfg_key, hist_str

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    n_layers = num_layers()
    specs = [s for x in args.configs for s in x.split(",") if s.strip()]
    cfgs = [parse_cfg(s, args.tag, n_layers, DEFAULT_RANK) for s in specs]
    kvq = args.kvq or "none"
    if kvq != "none" and any(c["tag"] == "bf16" for c in cfgs):
        raise SystemExit("[error] --kvq is not supported for bf16")

    def log(msg: str) -> None:
        print(f"[lp lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    # settings / selection: as longbench_eval cmd_run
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

        kv_quant_sim.parse_spec(kvq)
        kvq_calib = str(args.kvq_calib if args.kvq_calib is not None else kv_quant_sim.DEFAULT_CALIB)
        old = json.loads(sp.read_text())
        runs = old.setdefault("kvq", {})
        if runs.get(kvq, kvq_calib) != kvq_calib:
            raise SystemExit(f"[error] {sp}: kvq {kvq} was run with calib {runs[kvq]}, not {kvq_calib}")
        if kvq not in runs:
            runs[kvq] = kvq_calib
            sp.write_text(json.dumps(old, indent=2) + "\n")
    selp = out / "selection.json"
    data = {t: load_task(args.data_dir, t) for t in args.tasks}
    if selp.exists():
        sel = {t: [int(i) for i in v] for t, v in json.loads(selp.read_text()).items()}
    else:
        sel = {t: select(data[t], t, args.n_per_task, args.seed) for t in args.tasks}
        selp.write_text(json.dumps(sel) + "\n")
    work = [(t, i) for t in args.tasks for i in sel[t]]
    if args.idx:
        want = set(args.idx)
        work = [w for w in work if w[1] in want]

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    end_id = tok.convert_tokens_to_ids(END_TOKEN)
    nl_ids = tok(END_TOKEN_NO_CHAT, add_special_tokens=False).input_ids
    if len(nl_ids) != 1:
        raise RuntimeError(f"{END_TOKEN_NO_CHAT!r} is not one token: {nl_ids}")
    end_id_no_chat = int(nl_ids[0])
    B = Builder(tok, args.max_prompt_tokens)
    prompts: dict[tuple[str, int], dict[str, Any]] = {}
    for t, i in work:
        prompts[(t, i)] = B.build(t, data[t][i])
    if args.items_limit is not None:  # the N shortest prompts
        work = sorted(work, key=lambda w: (prompts[w]["prompt_tokens"], w))[:args.items_limit]
    work.sort(key=lambda w: -prompts[w]["prompt_tokens"])  # longest first: an OOM shows up early
    done = read_done(out.glob("lp_records_lane*.jsonl"))
    app = Appender(out / f"lp_records_lane{args.lane}.jsonl")
    errp = out / f"lp_errors_lane{args.lane}.jsonl"

    def name_of(c) -> str:
        return c["name"] if kvq == "none" else f"{c['name']}+{kvq}"

    def pending(c) -> list[tuple[str, int]]:
        return [(t, i) for t, i in work if (t, i, name_of(c)) not in done]

    log(f"configs={[name_of(c) for c in cfgs]} " + (f"kvq={kvq} calib={kvq_calib} " if kvq != "none" else "")
        + f"items={len(work)} pending={sum(len(pending(c)) for c in cfgs)} "
        f"max prompt tokens={max(prompts[w]['prompt_tokens'] for w in work) if work else 0}")

    def run_cfg(model, c, kv: str) -> None:
        todo = pending(c)
        name = name_of(c)
        quantizer = None
        if kvq != "none":
            import kv_quant_sim

            quantizer = kv_quant_sim.load_quantizer(kvq, Path(kvq_calib), model)
        log(f"config {name} {c['hist']} kv={kv} pending={len(todo)}")
        t0 = time.perf_counter()
        sums: list[float] = []
        for n_i, (t, i) in enumerate(todo):
            pr = prompts[(t, i)]
            row = data[t][i]
            answer = str(row["answers"][0])  # first gold answer (triviaqa_e: first of the aliases)
            ans_ids = [int(x) for x in tok(answer, add_special_tokens=False).input_ids]
            if not ans_ids:
                raise RuntimeError(f"{t} idx={i}: empty answer tokens for {answer!r}")
            e_id = end_id_no_chat if t in NO_CHAT else int(end_id)
            forced = ans_ids + [e_id]
            m = len(ans_ids)
            try:
                r = forced_lp(model, tok, pr["prompt"], forced, dev, kv, quantizer)
            except torch.OutOfMemoryError as e:
                with errp.open("a") as f:
                    f.write(json.dumps({"task": t, "idx": i, "cfg_name": name, "prompt_tokens": pr["prompt_tokens"],
                                        "error": f"OOM: {str(e)[:200]}", "t": now()}) + "\n")
                log(f"OOM {name} {t} idx={i} n_in={pr['prompt_tokens']}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            lp = r["lp_raw"]
            s = sum(lp[:m])
            rec = {"task": t, "idx": i, "_id": row["_id"], "length": int(row["length"]),
                   "bucket": bucket(int(row["length"])), "tag": c["tag"], "cfg": c["cfg"], "cfg_name": name,
                   "hist": c["hist"], "prompt_tokens": r["n_in"], "truncated": pr["truncated"],
                   "prompt_sha1": hashlib.sha1(pr["prompt"].encode()).hexdigest()[:16],
                   "answer": answer, "n_answers": len(row["answers"]), "ans_tokens": m, "lp_tok": [round(x, 4) for x in lp[:m]],
                   "lp_sum": round(s, 4), "lp_mean": round(s / m, 4), "lp_first": round(lp[0], 4),
                   "lp_end": round(lp[m], 4), "rank_first": r["rank_first"],
                   "forced_top1": sum(1 for a, b in zip(r["argmax"][:m], ans_ids) if a == b),
                   "end_top1": int(r["argmax"][m] == e_id), "greedy_first": r["greedy_first"],
                   "prefill_s": round(r["prefill_s"], 4), "forced_s": round(r["forced_s"], 4), "kv": kv,
                   "lane": args.lane, "device": str(dev), "t": now()}
            if t in NO_CHAT:
                rec["end_token"] = END_TOKEN_NO_CHAT
            if quantizer is not None:
                rec.update({"kvq": kvq, "kvq_calib": kvq_calib, "kvq_s": round(r["kvq_s"], 4),
                            "kvq_stats": r["kvq_stats"]})
            app.write(rec)
            done.add((t, i, name))
            sums.append(s)
            if (n_i + 1) % 25 == 0 or n_i + 1 == len(todo):
                log(f"  {name} {n_i + 1}/{len(todo)} mean lp_sum={sum(sums) / len(sums):.4f} (n={len(sums)}) "
                    f"{time.perf_counter() - t0:.0f}s")
        log(f"config {name} done: n={len(sums)} mean lp_sum="
            + (f"{sum(sums) / len(sums):.4f}" if sums else "—"))

    nested = [c for c in cfgs if c["tag"] != "bf16"]
    for tag in sorted({c["tag"] for c in nested}):
        todo = [c for c in nested if c["tag"] == tag and pending(c)]
        if not todo:
            continue
        _, widths = widths_for_ckpt(CKPT[tag])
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
                _, model, _ = load_nested_model(BF16_DIR, CKPT[tag], states[0], str(dev), log=log)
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
    log("lane done")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--n-per-task", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-prompt-tokens", type=int, default=31500)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--configs", nargs="+", required=True, help="fixed8 fixed4 fixed3 | order:K | bits:<36> | bf16")
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--tag", choices=sorted(CKPT), default="843")
    p.add_argument("--kvq", default=None, help="kv_quant_sim spec, e.g. nuq4-o1 (default off)")
    p.add_argument("--kvq-calib", type=Path, default=None, help="kv_quant_sim calib .pt (default kv_quant_sim.DEFAULT_CALIB)")
    p.add_argument("--items-limit", type=int, default=None, help="only the N shortest-prompt selected items")
    p.add_argument("--idx", type=int, nargs="+", default=None, help="only these selected item idx")
    args = ap.parse_args()
    try:
        return {"run": cmd_run}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
