#!/usr/bin/env python3
"""Accuracy cost of fake 8-bit activations (act_quant.py) in prefill on the nested 843 Qwen3-8B (fixed8 / fixed4).

  python a8_eval.py verify   --out-dir D [--device cuda:0]   # coverage asserts + MODE off bit-identity
  python a8_eval.py actstats --out-dir D                     # per-linear-type input rel. error, one 8192-token prompt
  python a8_eval.py ppl      --out-dir D                     # nested_ppl.py protocol (40 x 2048) + KL(no-A8 || A8)
  python a8_eval.py decide   --out-dir D                     # prints long-context jobs (policy:variant ...)
  python a8_eval.py longctx  --out-dir D --jobs fixed8:a8_all fixed4:a8_all --items 0 50   # resumable
  python a8_eval.py summarize --out-dir D                    # metrics.md / metrics.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import nested_longctx_eval as LE  # noqa: E402
from nested_ppl import make_windows  # noqa: E402

LONGCTX_DIR = LE.REPO / "results" / "20261123T041024Z_longctx_acc"
POLICY_BITS = {"fixed8": 8, "fixed4": 4}  # nested_bench.POLICIES: 843 checkpoint, uniform bits, no demotion
TAG = "843"
VARIANTS = ("a8_all", "a8_nodown")
CTXS = [2048, 8192, 16384, 32768]  # long-context ctx set of this eval (LE.CTXS left untouched)
NEW_CTXS = (2048,)  # no existing no-A8 records: baseline (A8 off) run here, stored in records_a8.jsonl as a8 = "noA8"


def log(msg: str) -> None:
    print(f"[a8 {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def setup(args):
    import torch

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    return dev


def load(dev, bits: int):
    from nested_linear import demote_layer, layer_bits, load_nested_model

    tok, model, _ = load_nested_model(LE.BF16_DIR, LE.CKPT[TAG], 8, str(dev), log=log)
    n_layers = int(model.config.num_hidden_layers)
    if bits != 8:
        for L in range(n_layers):
            demote_layer(model, L, bits)
    if layer_bits(model, n_layers) != [bits] * n_layers:
        raise RuntimeError("bits mismatch")
    return tok, model, n_layers


def demote_all(model, n_layers: int, bits: int) -> None:
    import torch

    from nested_linear import demote_layer, layer_bits

    for L in range(n_layers):
        demote_layer(model, L, bits)
    gc.collect()
    torch.cuda.empty_cache()
    if layer_bits(model, n_layers) != [bits] * n_layers:
        raise RuntimeError("bits mismatch")


# ---------------------------------------------------------------- verify


def cmd_verify(args) -> int:
    import torch

    import act_quant as AQ

    dev = setup(args)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    st = json.loads((LONGCTX_DIR / "settings.json").read_text())
    tok, model, n_layers = load(dev, 8)
    model.config.use_cache = False
    windows, _ = make_windows(tok, 40, 2048)
    w0 = windows[0:1].to(dev)
    P = LE.Prompts(tok, st)
    pr = P.get("niah_mk", 8192, 0)
    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    T8 = int(ids["input_ids"].shape[1])
    res: dict[str, Any] = {"device": str(dev), "prompt_8k_tokens": T8}

    with torch.no_grad():
        ref_logits = model(input_ids=w0, use_cache=False).logits.clone()
        ref_gen = LE.gen_one(model, tok, pr, dev)["output"]
    n_lab = AQ.install(model)
    if n_lab != 7 * n_layers:
        raise SystemExit(f"[verify] labelled {n_lab} NestedLinear, expected {7 * n_layers}")
    AQ.set_mode("off")
    with torch.no_grad():
        off_logits = model(input_ids=w0, use_cache=False).logits
        off_gen = LE.gen_one(model, tok, pr, dev)["output"]
    res["mode_off_bit_identical_2048_logits"] = bool(torch.equal(ref_logits, off_logits))
    res["mode_off_same_8k_generation"] = ref_gen == off_gen
    del ref_logits, off_logits
    assert res["mode_off_bit_identical_2048_logits"] and res["mode_off_same_8k_generation"], res

    n_int = model.model.layers[0].mlp.down_proj.in_features
    vocab = model.lm_head.out_features
    hid = model.config.hidden_size
    for bits in (8, 4):
        if bits == 4:
            demote_all(model, n_layers, 4)
        for var in VARIANTS:
            scope = AQ.VARIANTS[var]
            for case in ("ppl_window_2048_stock_mlp", "generate_8k_chunked_mlp"):
                AQ.reset_counts()
                AQ.set_mode("quant", var)
                AQ.verify_begin()
                with torch.no_grad():
                    if case.startswith("ppl"):
                        model(input_ids=w0, use_cache=False)
                        T = 2048
                    else:
                        from nested_bench import timed_generate

                        r = timed_generate(model, ids, 4)
                        res.setdefault("gen_new_tokens", r["new_tokens"])
                        T = T8
                v = AQ.verify_end()
                AQ.set_mode("off")
                nq = dict(AQ.N_QUANT)
                cons = v["consumed"]
                # every quantize call consumed by exactly one matmul, none left
                assert v["pending_left"] == 0, (bits, var, case, v)
                assert {k: n for k, n in nq.items()} == cons, (bits, var, case, nq, cons)
                n_chunks = 1
                chunked = case.startswith("generate")
                if chunked:
                    import prefill_mlp as pm

                    n_chunks = -(-T // pm.CHUNK)
                per_layer = {}
                for L in range(n_layers):
                    got = {p: cons.get((L, p), 0) for p in AQ.ALL7}
                    exp = {p: (0 if p not in scope else (n_chunks if p in ("gate", "up", "down") else 1)) for p in AQ.ALL7}
                    assert got == exp, (bits, var, case, L, got, exp)
                    per_layer[L] = got
                # T > 1 matmuls with a non-quantized input: lm_head (2048 case), and down for a8_nodown
                allowed = {f"linear{[vocab, hid]}"}  # lm_head (not a NestedLinear)
                if "down" not in scope:
                    allowed.add(f"mm{[n_int, hid]}" if chunked else f"linear{[hid, n_int]}")
                unq = v["unquant"]
                assert set(unq) <= allowed, (bits, var, case, unq, allowed)
                if "down" not in scope:
                    assert unq[f"mm{[n_int, hid]}" if chunked else f"linear{[hid, n_int]}"] == n_layers * n_chunks
                key = f"{bits}bit/{var}/{case}"
                res[key] = {"tokens": T, "mlp_chunks": n_chunks,
                            "linears_quantized": sum(1 for k, n in cons.items() if n),
                            "matmul_calls_quantized_input": sum(cons.values()),
                            "matmul_calls_unquantized_T>1": unq, "T1_matmuls_seen": v["t1_matmuls"],
                            "per_layer_L0": per_layer[0]}
                log(f"[verify] {key}: {res[key]}")
                torch.cuda.empty_cache()
    res["ok"] = True
    (out / "verify.json").write_text(json.dumps(res, indent=2) + "\n")
    log(f"[verify] ok -> {out / 'verify.json'}")
    return 0


# ---------------------------------------------------------------- activation error stats


def cmd_actstats(args) -> int:
    import torch

    import act_quant as AQ
    from nested_ppl import load_wikitext_test

    dev = setup(args)
    out: Path = args.out_dir
    tok, model, n_layers = load(dev, 8)
    model.config.use_cache = False
    AQ.install(model)
    text = "\n\n".join(load_wikitext_test())
    ids = tok(text, return_tensors="pt").input_ids[0][: args.tokens].view(1, -1).to(dev)
    res: dict[str, Any] = {"prompt": f"wikitext-2-raw-v1 test, first {args.tokens} tokens (nested_ppl.py tokenization)",
                           "mode": "measure: quantization error computed at each linear input, original x fed "
                                   "(no error propagation between layers)",
                           "policies": {}}
    for pol in ("fixed8", "fixed4"):
        if pol == "fixed4":
            demote_all(model, n_layers, 4)
        AQ.reset_counts()
        AQ.set_mode("measure", "a8_all")
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
        AQ.set_mode("off")
        groups = {}
        for g in ("qkv", "o", "gate/up", "down"):
            per = {L: AQ.STATS[(L, g)][0] / AQ.STATS[(L, g)][1] for L in range(n_layers)}
            worst = sorted(per.items(), key=lambda kv: -kv[1])[:3]
            groups[g] = {"mean": sum(per.values()) / n_layers, "worst3": [[L, v] for L, v in worst],
                         "per_layer": [per[L] for L in range(n_layers)]}
            log(f"[actstats] {pol} {g:8s} mean={groups[g]['mean']:.3e} worst={worst}")
        res["policies"][pol] = groups
    (out / "actstats.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------- PPL + KL


def cmd_ppl(args) -> int:
    import torch
    import torch.nn.functional as F

    import act_quant as AQ

    dev = setup(args)
    out: Path = args.out_dir
    tok, model, n_layers = load(dev, 8)
    model.config.use_cache = False
    AQ.install(model)
    windows, n_total = make_windows(tok, args.windows, args.seqlen)
    res: dict[str, Any] = {"dataset": "wikitext-2-raw-v1 test (local HF cache)", "windows": args.windows,
                           "seqlen": args.seqlen, "protocol": "nested_ppl.py eval_ppl (use_cache=False, logits[0,:-1] "
                           "fp32 cross-entropy, mean over all tokens); KL(no-A8 || A8) per predicted token, fp32 "
                           "log_softmax, mean over the same tokens", "policies": {}}
    for pol in ("fixed8", "fixed4"):
        if pol == "fixed4":
            demote_all(model, n_layers, 4)
        nll = {v: 0.0 for v in ("noA8",) + VARIANTS}
        kl = {v: 0.0 for v in VARIANTS}
        n_tok = 0
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(windows.shape[0]):
                x = windows[i:i + 1].to(dev)
                tgt = x[0, 1:]
                AQ.set_mode("off")
                lp0 = model(input_ids=x, use_cache=False).logits[0, :-1].float()
                nll["noA8"] += F.cross_entropy(lp0, tgt, reduction="sum").item()
                lp0 = torch.log_softmax(lp0, dim=-1)
                p0 = lp0.exp()
                for v in VARIANTS:
                    AQ.set_mode("quant", v)
                    lq = model(input_ids=x, use_cache=False).logits[0, :-1].float()
                    AQ.set_mode("off")
                    nll[v] += F.cross_entropy(lq, tgt, reduction="sum").item()
                    lq = torch.log_softmax(lq, dim=-1)
                    kl[v] += (p0 * (lp0 - lq)).sum().item()
                    del lq
                n_tok += int(tgt.numel())
                del lp0, p0, x
        r = {v: {"ppl": math.exp(nll[v] / n_tok), "mean_nll": nll[v] / n_tok} for v in nll}
        for v in VARIANTS:
            r[v]["kl_mean"] = kl[v] / n_tok
            r[v]["dppl"] = r[v]["ppl"] - r["noA8"]["ppl"]
        r["n_tokens"] = n_tok
        r["eval_s"] = round(time.perf_counter() - t0, 1)
        res["policies"][pol] = r
        log(f"[ppl] {pol}: " + " ".join(f"{v}={r[v]['ppl']:.4f}" for v in nll)
            + " " + " ".join(f"KL_{v}={r[v]['kl_mean']:.4e}" for v in VARIANTS))
        (out / "ppl.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0


def cmd_decide(args) -> int:
    ppl = json.loads((args.out_dir / "ppl.json").read_text())["policies"]
    jobs, why = [], {}
    for pol in ("fixed8", "fixed4"):
        da, dn = ppl[pol]["a8_all"]["dppl"], ppl[pol]["a8_nodown"]["dppl"]
        nodown = da > 2 * dn
        why[pol] = {"dppl_a8_all": da, "dppl_a8_nodown": dn, "run_a8_nodown": nodown}
        jobs.append(f"{pol}:a8_all")
        if nodown:
            jobs.append(f"{pol}:a8_nodown")
    (args.out_dir / "decide.json").write_text(json.dumps({"rule": "run a8_nodown for a policy iff dPPL(a8_all) > "
                                                          "2 x dPPL(a8_nodown)", "policies": why, "jobs": jobs},
                                                         indent=2) + "\n")
    print(" ".join(jobs))
    return 0


# ---------------------------------------------------------------- long context


def a8_key(r: dict[str, Any]) -> tuple:
    return (r["task"], int(r["ctx"]), r["tag"], r["cfg"], int(r["item"]), r["a8"])


def read_a8(path: Path) -> dict[tuple, dict[str, Any]]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[a8_key(r)] = r
    return out


def cmd_longctx(args) -> int:
    import torch

    import act_quant as AQ

    dev = setup(args)
    out: Path = args.out_dir
    st = json.loads((LONGCTX_DIR / "settings.json").read_text())
    (out / "longctx_settings.json").write_text(json.dumps(st, indent=2) + "\n")
    items = list(range(args.items[0], args.items[1]))
    rec_path = out / "records_a8.jsonl"
    done = read_a8(rec_path)
    jobs = [tuple(j.split(":")) for j in args.jobs]
    for pol, var in jobs:
        if pol not in POLICY_BITS or var not in VARIANTS:
            raise SystemExit(f"[error] bad job {pol}:{var}")
    jobs = [(p, "noA8") for p in POLICY_BITS if any(q == p for q, _ in jobs)] + jobs  # NEW_CTXS baselines first

    def ctxs_of(var):
        return NEW_CTXS if var == "noA8" else CTXS

    def pending(pol, var) -> int:
        cfg = str(POLICY_BITS[pol]) * 36
        return sum(1 for ctx in ctxs_of(var) for t in LE.TASKS for i in items if (t, ctx, TAG, cfg, i, var) not in done)

    todo = [(p, v) for p, v in jobs if pending(p, v)]
    log(f"[longctx] jobs={jobs} pending={sum(pending(p, v) for p, v in jobs)} items={items[0]}..{items[-1]}")
    if not todo:
        return 0
    tok = None
    model = None
    cur_bits = None
    n_layers = None
    P = None
    app = LE.Appender(rec_path)
    for pol in ("fixed8", "fixed4"):
        pj = [(p, v) for p, v in todo if p == pol]
        if not pj:
            continue
        bits = POLICY_BITS[pol]
        if model is None:
            tok, model, n_layers = load(dev, bits)
            AQ.install(model)
            P = LE.Prompts(tok, st)
        elif cur_bits != bits:
            demote_all(model, n_layers, bits)
        cur_bits = bits
        cfg = str(bits) * 36
        for _, var in pj:
            log(f"[longctx] {pol} {var} pending={pending(pol, var)}")
            for ctx in ctxs_of(var):
                for task in LE.TASKS:
                    t0 = time.perf_counter()
                    sc = []
                    for i in items:
                        k = (task, ctx, TAG, cfg, i, var)
                        if k in done:
                            continue
                        pr = P.get(task, ctx, i)
                        torch.cuda.reset_peak_memory_stats(dev)
                        AQ.set_mode(*(("off",) if var == "noA8" else ("quant", var)))
                        try:
                            g = LE.gen_one(model, tok, pr, dev)
                        finally:
                            AQ.set_mode("off")
                        rec = LE.make_record(task, ctx, TAG, cfg, i, pr, g,
                                             {"hist": f"{bits}b:36", "policy": pol, "a8": var, "device": str(dev),
                                              "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)})
                        app.write(rec)
                        done[k] = rec
                        sc.append(rec["score"])
                    if sc:
                        log(f"  {pol} {var} {task:7s} ctx={ctx:5d} n={len(sc)} mean={sum(sc) / len(sc):.3f} "
                            f"{time.perf_counter() - t0:.1f}s")
    log("[longctx] done")
    return 0


# ---------------------------------------------------------------- summarize


def cmd_summarize(args) -> int:
    out: Path = args.out_dir
    L = [f"# 8-bit activation (A8, prefill only) accuracy cost: {out.name}", ""]
    L.append("Nested MatGPTQ 843 Qwen3-8B, fp16, serving path (fused kernels, chunked prefill MLP, prealloc KV). "
             "Fake quant (act_quant.py): input x of every NestedLinear matmul with T > 1 tokens -> per-token dynamic "
             "symmetric int8, s = max|x| / 127 over the last dim, xq = clamp(round(x / s), -127, 127) * s in fp32, cast "
             "to fp16. Decode (T = 1) untouched. Variants: `a8_all` = q,k,v,o,gate,up,down; `a8_nodown` = all but "
             "down_proj input. lm_head is not quantized.")
    L.append("")
    M: dict[str, Any] = {}
    vp = out / "verify.json"
    if vp.exists():
        V = json.loads(vp.read_text())
        M["verify"] = V
        L.append("## Coverage check (verify.json)")
        L.append("")
        L.append(f"MODE off: 2048-token logits bit-identical to the unpatched model: "
                 f"{V['mode_off_bit_identical_2048_logits']}; 8k generation identical: {V['mode_off_same_8k_generation']}.")
        L.append("")
        L.append("| weights | variant | case | tokens | MLP chunks | linears quantized | matmul calls w/ quantized input | "
                 "T>1 matmuls w/ unquantized input |")
        L.append("|---|---|---|---:|---:|---:|---:|---|")
        for k, v in V.items():
            if isinstance(v, dict) and "linears_quantized" in v:
                b, var, case = k.split("/")
                unq = ", ".join(f"{a}: {n}" for a, n in v["matmul_calls_unquantized_T>1"].items()) or "none"
                L.append(f"| {b} | {var} | {case} | {v['tokens']} | {v['mlp_chunks']} | {v['linears_quantized']} | "
                         f"{v['matmul_calls_quantized_input']} | {unq} |")
        L.append("")
        L.append("Per-layer asserts passed for all 36 layers (each in-scope proj consumed exactly 1 quantized input "
                 "(attn) or 1 per MLP chunk; no quantized tensor left unconsumed). `linear[151936, 4096]` = lm_head; "
                 "`mm[12288, 4096]` / `linear[4096, 12288]` = down_proj (excluded in a8_nodown).")
        L.append("")
    ap = out / "actstats.json"
    if ap.exists():
        A = json.loads(ap.read_text())
        M["actstats"] = A
        L.append("## Table 1: activation quantization error, ||xq - x||^2 / ||x||^2")
        L.append("")
        L.append(f"{A['prompt']}; {A['mode']}. Per layer: ratio of sums over all tokens; mean over 36 layers; "
                 "3 worst layers as L<idx>=value. n = 36 layers x 8192 tokens per cell.")
        L.append("")
        L.append("| weights | input (linears) | mean over layers | worst 3 layers |")
        L.append("|---|---|---:|---|")
        names = {"qkv": "attn in (q, k, v)", "o": "o_proj in", "gate/up": "mlp in (gate, up)",
                 "down": "down_proj in (SiLU(gate)*up)"}
        for pol, G in A["policies"].items():
            for g, x in G.items():
                L.append(f"| {pol} | {names[g]} | {x['mean']:.3e} | "
                         + ", ".join(f"L{a}={b:.3e}" for a, b in x["worst3"]) + " |")
        L.append("")
    pp = out / "ppl.json"
    if pp.exists():
        Pj = json.loads(pp.read_text())
        M["ppl"] = Pj
        L.append("## Table 2: PPL and KL (wikitext-2 test, nested_ppl.py protocol)")
        L.append("")
        L.append(f"{Pj['windows']} windows x {Pj['seqlen']} tokens; {Pj['protocol']}. "
                 "Existing repo no-A8 PPL (results/20261122T145322Z_fused/ppl/ppl843_fused.json): 8b:36 9.0835, "
                 "4b:36 9.3822.")
        L.append("")
        L.append("| weights | A8 | PPL | dPPL vs no-A8 | mean KL(no-A8 \\|\\| A8) nats/token | n tokens |")
        L.append("|---|---|---:|---:|---:|---:|")
        for pol, r in Pj["policies"].items():
            for v in ("noA8",) + VARIANTS:
                x = r[v]
                L.append(f"| {pol} | {v} | {x['ppl']:.4f} | {('%+.4f' % x['dppl']) if 'dppl' in x else ''} | "
                         f"{('%.4e' % x['kl_mean']) if 'kl_mean' in x else ''} | {r['n_tokens']} |")
        L.append("")
    dp = out / "decide.json"
    if dp.exists():
        D = json.loads(dp.read_text())
        M["decide"] = D
        L.append(f"Long-context variant rule: {D['rule']}. "
                 + "; ".join(f"{p}: dPPL a8_all {x['dppl_a8_all']:+.4f}, a8_nodown {x['dppl_a8_nodown']:+.4f} -> "
                             f"{'run' if x['run_a8_nodown'] else 'skip'} a8_nodown" for p, x in D["policies"].items())
                 + ".")
        L.append("")
    rp = out / "records_a8.jsonl"
    if rp.exists():
        A8 = read_a8(rp)
        base = LE.read_jsonl([LONGCTX_DIR / "records_lane0.jsonl", LONGCTX_DIR / "records_lane1.jsonl"])
        L.append("## Table 3: long-context accuracy, A8 vs no-A8 (paired by item)")
        L.append("")
        L.append("Tasks, prompts, items, scoring: nested_longctx_eval.py with "
                 f"{LONGCTX_DIR.name}/settings.json. no-A8 = existing records of the same policy/ctx/task/item in "
                 f"{LONGCTX_DIR.name}/records_lane{{0,1}}.jsonl for ctx "
                 f"{', '.join(str(c) for c in CTXS if c not in NEW_CTXS)}; for ctx "
                 f"{', '.join(str(c) for c in NEW_CTXS)} (no existing records) the no-A8 baseline was run here "
                 "(records_a8.jsonl, a8 = noA8: same model load, prompt generator, settings, items and scoring, A8 "
                 "off). Acc % over the paired items; diff = mean per-item "
                 "(A8 - no-A8) in percentage points, paired bootstrap 95% CI (10k, seed = ctx; same as that "
                 "directory's metrics.md).")
        nb = [r for r in A8.values() if r["a8"] == "noA8"]
        if nb:
            pt = [int(r["prompt_tokens"]) for r in nb]
            L.append("")
            L.append(f"ctx {', '.join(str(c) for c in NEW_CTXS)} prompts: the existing settings.json fits "
                     f"(prompt tokens {min(pt)}-{max(pt)}), no setting changed. With niah_distractors = "
                     "64, the 65 needle sentences are ~1300 of the ~2048 niah_mk tokens.")
        L.append("")
        L.append("| weights | A8 | ctx | metric | acc no-A8 % | acc A8 % | diff pp [95% CI] | n |")
        L.append("|---|---|---:|---|---:|---:|---:|---:|")
        M["longctx"] = []
        combos = sorted({(r["policy"], r["a8"]) for r in A8.values() if r["a8"] != "noA8"},
                        key=lambda x: (-POLICY_BITS[x[0]], x[1]))
        for pol, var in combos:
            cfg = str(POLICY_BITS[pol]) * 36
            for ctx in CTXS:
                for task in LE.TASKS:
                    a = {k[4]: r for k, r in A8.items() if k[0] == task and k[1] == ctx and k[3] == cfg and k[5] == var}
                    if ctx in NEW_CTXS:
                        b = {k[4]: r for k, r in A8.items()
                             if k[0] == task and k[1] == ctx and k[3] == cfg and k[5] == "noA8"}
                    else:
                        b = {k[4]: r for k, r in base.items()
                             if k[0] == task and k[1] == ctx and k[2] == TAG and k[3] == cfg}
                    ii = sorted(set(a) & set(b))
                    for metric in (("score", "strict") if task == "vt" else ("score",)):
                        if not ii:
                            continue
                        xa = [float(a[i][metric]) for i in ii]
                        xb = [float(b[i][metric]) for i in ii]
                        d = [p - q for p, q in zip(xa, xb)]
                        lo, hi = LE.boot_ci(d, seed=ctx)
                        row = {"policy": pol, "a8": var, "ctx": ctx, "task": task, "metric": metric, "n": len(ii),
                               "acc_noA8": sum(xb) / len(ii), "acc_A8": sum(xa) / len(ii), "diff": sum(d) / len(ii),
                               "ci95": [lo, hi]}
                        M["longctx"].append(row)
                        name = f"{task} {metric}" if task == "vt" else task
                        L.append(f"| {pol} | {var} | {ctx} | {name} | {100 * row['acc_noA8']:.1f} | "
                                 f"{100 * row['acc_A8']:.1f} | {100 * row['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] "
                                 f"| {len(ii)} |")
        L.append("")
    (out / "metrics.json").write_text(json.dumps(M, indent=2) + "\n")
    (out / "metrics.md").write_text("\n".join(L) + "\n")
    print(f"[summary] wrote {out / 'metrics.md'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "actstats", "ppl", "decide", "longctx", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        if name == "actstats":
            p.add_argument("--tokens", type=int, default=8192)
        if name == "ppl":
            p.add_argument("--windows", type=int, default=40)
            p.add_argument("--seqlen", type=int, default=2048)
        if name == "longctx":
            p.add_argument("--jobs", nargs="+", required=True, help="policy:variant ...")
            p.add_argument("--items", type=int, nargs=2, default=[0, 50])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return {"verify": cmd_verify, "actstats": cmd_actstats, "ppl": cmd_ppl, "decide": cmd_decide,
                "longctx": cmd_longctx, "summarize": cmd_summarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
