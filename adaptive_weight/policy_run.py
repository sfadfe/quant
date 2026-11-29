#!/usr/bin/env python3
"""Per-request policy run in one process: bit selector + request-start transition + ceiling_eval measurement.

The model is loaded once at all-8 bit (fixed8) and a host copy of the low segments is taken
(transition.take_host_copy). For every request (task, ctx, item), in a mixed order:
  (a) bit_selector.select(budget, prompt_tokens, max_new) picks the KV format and the 4-bit layers,
  (b) transition.apply_state() moves the model there (demote 8->4 / promote 4->8 from the host copy);
      time, layers changed and max_memory_allocated / reserved during the transition are recorded,
  (c) the item is evaluated with ceiling_eval.gen_lp() (same prompt, greedy generation, simulated KV
      quantization of the prompt K/V for KV4, teacher-forced gold log-probs) and written with
      ceiling_eval's record format (make_record) plus policy fields.
KV cache and temporaries are freed (gc + empty_cache) before the next request.

  python policy_run.py run --budget 10 --out-dir D --lane 0 --device cuda:0 --items 400 800 [--order shuffle --seed 0]
  python policy_run.py check --budget 10 --device cuda:0 [--lengths 4096 16384 8192 4096 24576] [--ref reset|reload]
  python policy_run.py summarize --out-dir D [--ref-dir R ...] [--static A26]

Records: <out-dir>/records_lane<N>.jsonl (ceiling_eval keys: task, ctx, tag, cfg = selected bits, kvq = nuq4-o1
or none, item; so ceiling_eval summarize / ceiling_pairs / mix_pairs also read them), infeasible requests in
infeasible_lane<N>.jsonl, OOM / errors in errors_lane<N>.jsonl. Memory fields are bytes.
Only --arena 0 (plain buffers, PreallocCache KV) is supported; see cmd_run.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from ceiling_eval import (  # noqa: E402
    BF16_DIR,
    CKPT,
    SRC,
    TIMING,
    Appender,
    Prompts,
    cfg_key,
    gen_lp,
    hist_str,
    make_record,
    mval,
    now,
    read_records,
    rec_key,
)

GIB = 2 ** 30
DEFAULT_LENGTHS = [4096, 8192, 16384, 24576, 32768]
CHECK_LENGTHS = [4096, 16384, 8192, 4096, 24576]
DEFAULT_KVQ_CALIB = ROOT / "results" / "kvq_calib_843_w8.pt"
STATIC_BY_BUDGET = {10: "A26", 9: "T28"}
METRICS = ["lp_sum", "score", "strict", "f1"]
# run_config fields that must match when resuming into an existing out dir
POLICY_KEYS = ("budget", "tag", "task", "max_new", "out_reserve", "kv4_outlier", "transition_peak", "arena")


def load_selector():
    """Import bit_selector without hiding the GPUs: it (and budget_table) set CUDA/HIP_VISIBLE_DEVICES=''
    at import. Call after torch.cuda.init(); the variables are restored afterwards."""
    saved = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    try:
        import bit_selector
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return bit_selector


def kvq_of(sel_kv: str) -> str:
    """selector KV name -> kv_quant_sim spec ('none' = unquantized fp16 KV)."""
    if sel_kv == "bf16":
        return "none"
    if sel_kv.startswith("kv4"):
        return "nuq4-" + sel_kv[3:]
    raise ValueError(f"unknown selector KV {sel_kv!r}")


def sel_fields(sel: dict[str, Any]) -> dict[str, Any]:
    return {"sel_feasible": sel["feasible"], "sel_k": sel["k"], "sel_kv": sel["kv"], "sel_bits": sel["bits"],
            "sel_name": sel["name"], "sel_rule": sel["rule"], "sel_need_gib": sel["need_gib"],
            "sel_budget_gib": sel["budget_gib"], "sel_transition_gib": sel["transition_gib"],
            "sel_max_new": sel["max_new_tokens"], "sel_out_reserve": sel["out_reserve"],
            "sel_kv4_outlier": sel["kv4_outlier"], "sel_transition_peak": sel["transition_peak"]}


class _PeakTap:
    """Stands in for the KVQuantizer passed to gen_lp: kv_quant_sim.quantize_cache_ resets the peak memory
    stats, so read the peak so far (prefill) first."""

    def __init__(self, q, dev) -> None:
        self.q, self.dev = q, dev
        self.pre = (0, 0)

    def quantize_cache_(self, cache, n_tokens):
        import torch

        torch.cuda.synchronize(self.dev)
        self.pre = (int(torch.cuda.max_memory_allocated(self.dev)), int(torch.cuda.max_memory_reserved(self.dev)))
        return self.q.quantize_cache_(cache, n_tokens)


class Server:
    """Nested model at fixed8 + host copy + KV quantizers; transition() and request() measure memory."""

    def __init__(self, tag: str, dev, kvq_calib: Path, log, host_copy: bool = True) -> None:
        import torch

        from nested_linear import load_nested_model
        from transition import take_host_copy

        self.dev, self.log, self.kvq_calib, self.tag = dev, log, kvq_calib, tag
        self.tok, self.model, self.load_info = load_nested_model(BF16_DIR, CKPT[tag], 8, str(dev), log=log)
        self.n = int(self.model.config.num_hidden_layers)
        gc.collect()
        torch.cuda.empty_cache()
        self.host = take_host_copy(self.model, log=log) if host_copy else None
        self.quant: dict[str, Any] = {}

    def close(self) -> None:
        import torch

        torch.cuda.synchronize(self.dev)
        self.quant.clear()
        del self.model
        if self.host is not None:
            self.host.close()
            self.host = None
        gc.collect()
        torch.cuda.empty_cache()

    def quantizer(self, spec: str):
        if spec == "none":
            return None
        if spec not in self.quant:
            import torch

            import kv_quant_sim

            self.quant[spec] = kv_quant_sim.load_quantizer(spec, self.kvq_calib, self.model)
            gc.collect()
            torch.cuda.empty_cache()
        return self.quant[spec]

    def bits(self) -> list[int]:
        from nested_linear import layer_bits

        return layer_bits(self.model, self.n)

    def transition(self, target: list[int]) -> dict[str, Any]:
        import torch

        from transition import apply_state

        dev = self.dev
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        tr = apply_state(self.model, target, host=self.host)
        torch.cuda.synchronize(dev)
        out = {"trans_ms": round(tr["seconds"] * 1e3, 3), "trans_n_down": len(tr["demoted"]),
               "trans_n_up": len(tr["promoted"]), "trans_down": tr["demoted"], "trans_up": tr["promoted"],
               "trans_bytes_down": tr["bytes_down"], "trans_bytes_up": tr["bytes_up"],
               "trans_peak_alloc": int(torch.cuda.max_memory_allocated(dev)),
               "trans_peak_rsvd": int(torch.cuda.max_memory_reserved(dev)),
               "trans_alloc_before": tr.get("mem_alloc_before"), "trans_alloc_after": tr.get("mem_alloc_after"),
               "trans_rsvd_before": tr.get("mem_rsvd_before"), "trans_rsvd_after": tr.get("mem_rsvd_after"),
               "trans_non_blocking": tr["non_blocking"]}
        gc.collect()
        torch.cuda.empty_cache()
        return out

    def fresh_demote(self, target: list[int]) -> None:
        """ceiling_eval's way to a config: demote_layer one state at a time (no host copy needed)."""
        import torch

        from nested_linear import bit_states, demote_layer, widths_for_ckpt

        states = bit_states(widths_for_ckpt(CKPT[self.tag])[1])
        cur = self.bits()
        for L in range(self.n):
            while cur[L] != target[L]:
                nxt = states[states.index(cur[L]) + 1]
                demote_layer(self.model, L, nxt)
                cur[L] = nxt
        gc.collect()
        torch.cuda.empty_cache()
        if self.bits() != target:
            raise RuntimeError(f"fresh state {cfg_key(self.bits())} != {cfg_key(target)}")

    def request(self, task: str, pr: dict[str, Any], kvq: str, capture: list | None = None):
        """gen_lp on the current state; returns (g, aux, mem). capture: list that receives, per lm_head call,
        the last position's logits on the CPU (first entry = last prompt token)."""
        import torch

        dev = self.dev
        q = self.quantizer(kvq)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        a0, r0 = int(torch.cuda.memory_allocated(dev)), int(torch.cuda.memory_reserved(dev))
        tap = _PeakTap(q, dev) if q is not None else None
        h = None
        if capture is not None:
            h = self.model.lm_head.register_forward_hook(
                lambda _m, _i, o: capture.append(o[0, -1].detach().to("cpu", copy=True)))
        try:
            g, aux = gen_lp(self.model, self.tok, task, pr, dev, "prealloc", tap)
            torch.cuda.synchronize(dev)
            pa, pr_ = int(torch.cuda.max_memory_allocated(dev)), int(torch.cuda.max_memory_reserved(dev))
            if tap is not None:
                pa, pr_ = max(pa, tap.pre[0]), max(pr_, tap.pre[1])
        finally:
            if h is not None:
                h.remove()
            gc.collect()
            torch.cuda.empty_cache()
        mem = {"req_alloc_start": a0, "req_rsvd_start": r0, "req_peak_alloc": pa, "req_peak_rsvd": pr_,
               "req_prefill_s": g["prefill_s"], "req_decode_s": g["decode_s"],
               "req_work_s": round(g["prefill_s"] + g["decode_s"], 4)}
        return g, aux, mem


def init_cuda(device: str):
    import torch

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.cuda.init()
    return dev


def select_for(bs, calib, args, prompt_tokens: int, max_new: int) -> dict[str, Any]:
    return bs.select(args.budget, prompt_tokens, max_new, calib, out_reserve=args.out_reserve,
                     kv4_outlier=args.kv4_outlier, transition_peak=args.transition_peak)


def make_plan(lengths: list[int], i0: int, i1: int, order: str, seed: int, block: int) -> list[tuple[int, int]]:
    if order == "sorted":  # length-major: the state changes only at length boundaries
        return [(c, i) for c in lengths for i in range(i0, i1)]
    if order == "blocks":  # ceiling_eval loop order: item blocks, lengths inside a block
        return [(c, i) for b in range(i0, i1, block) for c in lengths for i in range(b, min(b + block, i1))]
    plan = [(c, i) for c in lengths for i in range(i0, i1)]
    random.Random(seed).shuffle(plan)
    return plan


# ---------------------------------------------------------------- run


def cmd_run(args) -> int:
    if args.arena:
        raise SystemExit("[error] --arena 1 is not supported: ceiling_eval.gen_lp allocates its own PreallocCache "
                         "(KV outside the arena) and crop_cache / kv_quant_sim only handle PreallocCache, so the "
                         "arena KV path would need a gen_lp that takes a cache. Use --arena 0.")
    import torch

    dev = init_cuda(args.device)
    bs = load_selector()
    calib = bs.load_calib()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[policy b{args.budget:g} lane{args.lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    sp = out / "settings.json"
    if not sp.exists():
        shutil.copyfile(SRC / "settings.json", sp)
    st = json.loads(sp.read_text())

    # policy config (resume must match)
    pol = {k: getattr(args, k) for k in POLICY_KEYS}
    cp = out / "run_config.json"
    if cp.exists():
        old = json.loads(cp.read_text())
        bad = {k: (old["policy"].get(k), pol[k]) for k in POLICY_KEYS if old["policy"].get(k) != pol[k]}
        if bad:
            raise SystemExit(f"[error] {cp}: policy differs from this run (old, new): {bad}")
    elif list(out.glob("records_lane*.jsonl")):
        raise SystemExit(f"[error] {out} has records but no run_config.json (not a policy_run dir)")

    # precheck at prompt = ctx (upper bound of prompt tokens)
    pre = {}
    for ctx in args.lengths:
        s = select_for(bs, calib, args, ctx, args.max_new or int(st["vt_max_new" if args.task == "vt" else "niah_max_new"]))
        pre[str(ctx)] = {k: s[k] for k in ("feasible", "kv", "k", "name", "need_gib", "rule")}
        log(f"precheck ctx={ctx}: {'kv=' + str(s['kv']) + ' k=' + str(s['k']) + ' ' + str(s['name']) if s['feasible'] else 'INFEASIBLE'} "
            f"need={s['need_gib']:.3f} GiB")
        if not s["feasible"] and not args.skip_infeasible:
            raise SystemExit(f"[error] budget {args.budget} GiB, ctx {ctx}: selector says infeasible; "
                             f"drop the length or pass --skip-infeasible")

    i0, i1 = args.items
    plan = make_plan(args.lengths, i0, i1, args.order, args.seed, args.block)
    done = {(r["task"], int(r["ctx"]), int(r["item"])) for r in read_records(out.glob("records_lane*.jsonl")).values()}
    for p in out.glob("infeasible_lane*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["task"], int(r["ctx"]), int(r["item"])))
    todo = [(c, i) for c, i in plan if (args.task, c, i) not in done]
    log(f"items [{i0}, {i1}) lengths={args.lengths} order={args.order} seed={args.seed} requests={len(plan)} "
        f"pending={len(todo)} device={dev}")
    if not todo:
        log("nothing to do")
        return 0

    srv = Server(args.tag, dev, args.kvq_calib, log)
    srv.quantizer("nuq4-" + args.kv4_outlier)  # build the KV4 levels once, before any request
    cfg_doc = {"policy": pol, "args": {k: str(v) for k, v in vars(args).items()}, "precheck": pre,
               "load_info": srv.load_info, "host": srv.host.info(), "calib_order": calib["order"],
               "order_mismatch": calib["order_mismatch"]}
    if cp.exists():
        old = json.loads(cp.read_text())
        old.setdefault("resumes", []).append({"t": now(), "args": cfg_doc["args"]})
        cp.write_text(json.dumps(old, indent=1) + "\n")
    else:
        cfg_doc["t"] = now()
        cp.write_text(json.dumps(cfg_doc, indent=1) + "\n")

    tok = srv.tok
    P = Prompts(tok, st)
    app = Appender(out / f"records_lane{args.lane}.jsonl")
    inf = Appender(out / f"infeasible_lane{args.lane}.jsonl")
    err = Appender(out / f"errors_lane{args.lane}.jsonl")
    pos = {ci: s for s, ci in enumerate(plan)}
    n_done, t_lane = 0, time.perf_counter()
    acc: list[dict[str, Any]] = []
    for ctx, i in todo:
        task = args.task
        pr = P.get(task, ctx, i)
        P.cache.pop((task, ctx, i), None)
        L = int(pr["prompt_tokens"])
        sel = select_for(bs, calib, args, L, args.max_new or int(pr["max_new"]))
        base = {"pol_budget": args.budget, "pol_seq": pos[(ctx, i)], "pol_order": args.order, "pol_seed": args.seed,
                "lane": args.lane, "device": str(dev)}
        if not sel["feasible"]:
            inf.write({"task": task, "ctx": ctx, "tag": args.tag, "item": i, "prompt_tokens": L,
                       "prompt_sha1": hashlib.sha1(pr["prompt"].encode()).hexdigest()[:16], "infeasible": True,
                       **base, **sel_fields(sel), "t": now()})
            log(f"ctx={ctx} item={i} L={L}: infeasible ({sel['rule']}), skipped")
            continue
        target = [int(c) for c in sel["bits"]]
        kvq = kvq_of(sel["kv"])
        try:
            tr = srv.transition(target)
            g, _aux, mem = srv.request(task, pr, kvq)
        except torch.OutOfMemoryError as e:
            err.write({"task": task, "ctx": ctx, "item": i, "prompt_tokens": L, "error": "oom", "msg": str(e)[:300],
                       **base, **sel_fields(sel), "t": now()})
            log(f"OOM ctx={ctx} item={i} sel k={sel['k']} kv={sel['kv']}: {str(e)[:160]}")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        extra = {kk: v for kk, v in g.items() if kk not in TIMING and kk != "output"}
        extra = {"cfg_name": "bits:" + sel["bits"], "kvq": kvq, "hist": hist_str(target), **base, **extra,
                 **sel_fields(sel), **tr, **mem}
        rec = make_record(task, ctx, args.tag, cfg_key(target), i, pr, g, extra)
        app.write(rec)
        n_done += 1
        acc.append(rec)
        log(f"#{pos[(ctx, i)]} ctx={ctx} item={i} L={L} {sel['name'] or ''} k={sel['k']} kv={kvq} "
            f"trans {tr['trans_ms']:.1f} ms (-{tr['trans_n_down']} +{tr['trans_n_up']}) "
            f"work {mem['req_work_s']:.2f}s peak {mem['req_peak_alloc'] / GIB:.3f}/{mem['req_peak_rsvd'] / GIB:.3f} GiB "
            f"need {sel['need_gib']:.3f} score={rec['score']:.2f} lp_sum={rec['lp_sum']:.3f}")
        if len(acc) >= args.report_every:
            tm = [r["trans_ms"] for r in acc]
            log(f"last {len(acc)}: trans mean {statistics.fmean(tm):.1f} ms max {max(tm):.1f}; "
                f"score {statistics.fmean(r['score'] for r in acc):.3f} lp_sum {statistics.fmean(r['lp_sum'] for r in acc):.3f}; "
                f"peak alloc max {max(r['req_peak_alloc'] for r in acc) / GIB:.3f} GiB; done {n_done}/{len(todo)} "
                f"in {time.perf_counter() - t_lane:.0f}s")
            acc = []
    log(f"lane done: {n_done} records in {time.perf_counter() - t_lane:.1f}s")
    srv.close()
    return 0


# ---------------------------------------------------------------- check


def cmd_check(args) -> int:
    if args.arena:
        raise SystemExit("[error] --arena 1 is not supported (see run)")
    import torch

    dev = init_cuda(args.device)
    bs = load_selector()
    calib = bs.load_calib()
    out: Path = args.out or REPO / "results" / f"{now()}_policy_check_b{args.budget:g}"
    out.mkdir(parents=True, exist_ok=True)
    st = json.loads((SRC / "settings.json").read_text())
    res: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}, "requests": [], "all_pass": False}

    def log(msg: str) -> None:
        print(f"[check {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    def save() -> None:
        (out / "check.json").write_text(json.dumps(res, indent=1) + "\n")

    task = args.task
    logits: dict[str, list] = {"policy": [], "ref": []}
    try:
        srv = Server(args.tag, dev, args.kvq_calib, log)
        P = Prompts(srv.tok, st)
        reqs: list[dict[str, Any]] = []
        for j, ctx in enumerate(args.lengths):
            i = args.item0 + j
            pr = P.get(task, ctx, i)
            L = int(pr["prompt_tokens"])
            sel = select_for(bs, calib, args, L, args.max_new or int(pr["max_new"]))
            e = {"j": j, "ctx": ctx, "item": i, "prompt_tokens": L, **sel_fields(sel)}
            res["requests"].append(e)
            if not sel["feasible"]:
                e["skipped"] = "infeasible"
                log(f"request {j} ctx={ctx} item={i}: infeasible, skipped")
                continue
            reqs.append({"e": e, "pr": pr, "target": [int(c) for c in sel["bits"]], "kvq": kvq_of(sel["kv"])})
        save()

        # policy pass: the requests in a row, state carried over
        for r in reqs:
            e, cap = r["e"], []
            tr = srv.transition(r["target"])
            g, aux, mem = srv.request(task, r["pr"], r["kvq"], cap)
            r["pol"] = (g, aux, cap)
            e["policy"] = {**tr, **mem, "kvq": r["kvq"], "lp_sum": g["lp_sum"], "output": g["output"],
                           "n_logits": len(cap)}
            log(f"policy {e['j']} ctx={e['ctx']} {e['sel_name']} k={e['sel_k']} kv={r['kvq']} "
                f"-{tr['trans_n_down']} +{tr['trans_n_up']} {tr['trans_ms']:.1f} ms lp_sum={g['lp_sum']:.4f}")
            save()

        # reference pass: the same config made from scratch
        if args.ref == "reset":
            for r in reqs:
                e, cap = r["e"], []
                t8 = srv.transition([8] * srv.n)
                tr = srv.transition(r["target"])
                g, aux, mem = srv.request(task, r["pr"], r["kvq"], cap)
                r["ref"] = (g, aux, cap)
                e["ref"] = {"to_fixed8": t8, **tr, **mem, "lp_sum": g["lp_sum"], "output": g["output"],
                            "n_logits": len(cap)}
                save()
        else:
            srv.close()
            del srv
            groups: dict[str, list[dict[str, Any]]] = {}
            for r in reqs:
                groups.setdefault(cfg_key(r["target"]), []).append(r)
            for key, rs in groups.items():
                fresh = Server(args.tag, dev, args.kvq_calib, log, host_copy=False)
                fresh.fresh_demote([int(c) for c in key])
                for r in rs:
                    cap = []
                    g, aux, mem = fresh.request(task, r["pr"], r["kvq"], cap)
                    r["ref"] = (g, aux, cap)
                    r["e"]["ref"] = {"reload": True, **mem, "lp_sum": g["lp_sum"], "output": g["output"],
                                     "n_logits": len(cap)}
                    save()
                fresh.close()
                del fresh

        # compare
        n_fail = 0
        for r in reqs:
            e = r["e"]
            (gp, ap, cp), (gr, ar, cr) = r["pol"], r["ref"]
            last_eq = bool(cp and cr and torch.equal(cp[0], cr[0]))
            d_last = float((cp[0].float() - cr[0].float()).abs().max()) if cp and cr else None
            same_n = len(cp) == len(cr)
            all_eq = same_n and all(torch.equal(a, b) for a, b in zip(cp, cr))
            d_all = max(float((a.float() - b.float()).abs().max()) for a, b in zip(cp, cr)) if cp and cr else None
            ok = last_eq and all_eq and gp["output"] == gr["output"] and ap["lp_raw"] == ar["lp_raw"]
            e["cmp"] = {"pass": ok, "last_prompt_logits_equal": last_eq, "max_abs_diff_last": d_last,
                        "all_logits_equal": all_eq, "n_logits": [len(cp), len(cr)],
                        "max_abs_diff_all_common": d_all, "output_equal": gp["output"] == gr["output"],
                        "lp_raw_equal": ap["lp_raw"] == ar["lp_raw"],
                        "lp_sum_diff": round(gp["lp_sum"] - gr["lp_sum"], 6)}
            logits["policy"].append(cp[0] if cp else None)
            logits["ref"].append(cr[0] if cr else None)
            n_fail += 0 if ok else 1
            print(f"[check] request {e['j']} ctx={e['ctx']} item={e['item']} {e['sel_name']} k={e['sel_k']} "
                  f"kv={r['kvq']} {'PASS' if ok else 'FAIL'} last_logits_equal={last_eq} max|diff|={d_last} "
                  f"all_steps_equal={all_eq} ({len(cp)}/{len(cr)}) max|diff|all={d_all} "
                  f"output_equal={e['cmp']['output_equal']} lp_equal={e['cmp']['lp_raw_equal']}", flush=True)
        res["n_requests"] = len(reqs)
        res["n_fail"] = n_fail
        res["all_pass"] = n_fail == 0 and len(reqs) > 0
        res["error"] = None
    except Exception as ex:  # noqa: BLE001
        traceback.print_exc()
        res["error"] = f"{type(ex).__name__}: {ex}"
        res["traceback"] = traceback.format_exc()
        res["all_pass"] = False
    torch.save(logits, out / "check_logits.pt")
    save()
    print(f"[check] {'ALL PASS' if res['all_pass'] else 'FAIL'} ref={args.ref} error={res['error']} -> {out / 'check.json'}",
          flush=True)
    return 0 if res["all_pass"] else 1


# ---------------------------------------------------------------- summarize


def _stats(x: list[float]) -> dict[str, float | None]:
    if not x:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {"n": len(x), "mean": statistics.fmean(x), "median": statistics.median(x), "max": max(x)}


def _jsonl(paths) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def cmd_summarize(args) -> int:
    import numpy as np

    from transition import NAMED_BITS

    out: Path = args.out_dir
    recs = [r for r in read_records(sorted(out.glob("records_lane*.jsonl"))).values() if "pol_budget" in r]
    if not recs:
        raise SystemExit(f"[error] no policy records in {out}")
    budgets = sorted({float(r["pol_budget"]) for r in recs})
    if len(budgets) != 1:
        raise SystemExit(f"[error] records with several budgets {budgets}")
    B = budgets[0]
    infeas = _jsonl(sorted(out.glob("infeasible_lane*.jsonl")))
    errs = _jsonl(sorted(out.glob("errors_lane*.jsonl")))
    ctxs = sorted({int(r["ctx"]) for r in recs} | {int(r["ctx"]) for r in infeas})
    by_ctx = {c: sorted([r for r in recs if int(r["ctx"]) == c], key=lambda r: r["item"]) for c in ctxs}
    M: dict[str, Any] = {"generated": now(), "out_dir": str(out), "budget_gib": B, "n_records": len(recs),
                         "n_infeasible": len(infeas), "n_errors": len(errs)}

    # (a) transition and memory
    tms = [float(r["trans_ms"]) for r in recs]
    work = [float(r["req_work_s"]) for r in recs]
    ratio = [t / 1e3 / w for t, w in zip(tms, work) if w > 0]
    nch = [int(r["trans_n_down"]) + int(r["trans_n_up"]) for r in recs]
    hist: dict[int, int] = {}
    for v in nch:
        hist[v] = hist.get(v, 0) + 1
    tpa = max(int(r["trans_peak_alloc"]) for r in recs) / GIB
    tpr = max(int(r["trans_peak_rsvd"]) for r in recs) / GIB
    rpa = [int(r["req_peak_alloc"]) / GIB for r in recs]
    rpr = [int(r["req_peak_rsvd"]) / GIB for r in recs]
    M["transition"] = {
        "trans_ms": _stats(tms), "ratio_per_request": _stats(ratio),
        "ratio_total": sum(tms) / 1e3 / sum(work) if sum(work) > 0 else None,
        "n_changed_hist": {str(k): hist[k] for k in sorted(hist)},
        "n_down": _stats([float(r["trans_n_down"]) for r in recs]), "n_up": _stats([float(r["trans_n_up"]) for r in recs]),
        "n_no_change": hist.get(0, 0),
        "peak_alloc_gib_max": tpa, "peak_rsvd_gib_max": tpr, "margin_alloc_gib": B - tpa, "margin_rsvd_gib": B - tpr}
    M["request_memory"] = {"peak_alloc_gib_max": max(rpa), "peak_rsvd_gib_max": max(rpr),
                           "n_alloc_over_budget": sum(1 for x in rpa if x > B),
                           "n_rsvd_over_budget": sum(1 for x in rpr if x > B)}
    per_len = {}
    for c in ctxs:
        rs = by_ctx[c]
        names: dict[str, int] = {}
        for r in rs:
            nm = f"{r.get('sel_name') or 'k=' + str(r['sel_k'])}/{r['kvq']}"
            names[nm] = names.get(nm, 0) + 1
        e: dict[str, Any] = {"n": len(rs), "n_infeasible": sum(1 for r in infeas if int(r["ctx"]) == c), "configs": names}
        if rs:
            e.update({
                "need_gib_mean": statistics.fmean(float(r["sel_need_gib"]) for r in rs),
                "peak_alloc_gib_max": max(int(r["req_peak_alloc"]) for r in rs) / GIB,
                "peak_rsvd_gib_max": max(int(r["req_peak_rsvd"]) for r in rs) / GIB,
                "n_alloc_over_budget": sum(1 for r in rs if int(r["req_peak_alloc"]) / GIB > B),
                "trans_ms_mean": statistics.fmean(float(r["trans_ms"]) for r in rs),
                "prefill_s_mean": statistics.fmean(float(r["prefill_s"]) for r in rs),
                "decode_s_mean": statistics.fmean(float(r["decode_s"]) for r in rs),
                **{m: statistics.fmean(mval(r, m) for r in rs) for m in METRICS},
            })
        per_len[str(c)] = e
    M["per_length"] = per_len

    # (b) against reference dirs
    refs: dict[tuple, dict[str, Any]] = {}
    n_conflict = 0
    for d in args.ref_dir:
        for k, r in read_records(sorted(Path(d).glob("records_lane*.jsonl"))).items():
            if "pol_budget" in r:
                continue
            if k in refs:
                if refs[k].get("lp_sum") != r.get("lp_sum"):
                    n_conflict += 1
                continue
            refs[k] = r
    M["ref_dirs"] = [str(d) for d in args.ref_dir]
    M["ref_conflicts"] = n_conflict
    if args.ref_dir:
        ident = {}
        for c in ctxs:
            rs = by_ctx[c]
            pairs = [(r, refs[rec_key(r)]) for r in rs if rec_key(r) in refs]
            dl = [abs(float(a["lp_sum"]) - float(b["lp_sum"])) for a, b in pairs]
            ident[str(c)] = {"n": len(rs), "n_matched": len(pairs),
                             "n_lp_sum_equal": sum(1 for a, b in pairs if a["lp_sum"] == b["lp_sum"]),
                             "n_score_equal": sum(1 for a, b in pairs if a["score"] == b["score"]),
                             "n_output_equal": sum(1 for a, b in pairs if a["output"] == b["output"]),
                             "lp_sum_absdiff_mean": statistics.fmean(dl) if dl else None,
                             "lp_sum_absdiff_max": max(dl) if dl else None,
                             "score_absdiff_max": max((abs(a["score"] - b["score"]) for a, b in pairs), default=None)}
        M["identity"] = ident

        sname = args.static or STATIC_BY_BUDGET.get(int(B))
        if sname is None:
            raise SystemExit(f"[error] no static config for budget {B}; pass --static NAME")
        scfg = NAMED_BITS[sname] if sname in NAMED_BITS else sname.replace("bits:", "")
        kv4 = sorted({r["kvq"] for r in recs if r["kvq"] != "none"}) or ["nuq4-o1"]
        skvq = args.static_kvq or kv4[0]
        items = sorted({int(r["item"]) for r in recs})
        ix = {it: n for n, it in enumerate(items)}
        D = {m: np.full((len(items), len(ctxs)), np.nan) for m in METRICS}
        pl: dict[str, Any] = {}
        for ci, c in enumerate(ctxs):
            rs = by_ctx[c]
            va = {m: [] for m in METRICS}
            vb = {m: [] for m in METRICS}
            n_self = 0
            for r in rs:
                k = (r["task"], c, r["tag"], scfg, skvq, int(r["item"]))
                s = refs.get(k)
                if s is None and r["cfg"] == scfg and r["kvq"] == skvq:
                    s, n_self = r, n_self + 1  # static = the selected config, not measured separately
                if s is None:
                    continue
                for m in METRICS:
                    a, b = mval(r, m), mval(s, m)
                    va[m].append(a)
                    vb[m].append(b)
                    D[m][ix[int(r["item"])], ci] = a - b
            n = len(va["lp_sum"])
            e = {"n": n, "n_static_is_policy_record": n_self, "metrics": {}}
            if n:
                idx = np.random.default_rng(c).integers(0, n, size=(args.boot, n))
                for m in METRICS:
                    d = np.array(va[m]) - np.array(vb[m])
                    bm = d[idx].mean(axis=1)
                    e["metrics"][m] = {"mean_policy": float(np.mean(va[m])), "mean_static": float(np.mean(vb[m])),
                                       "diff": float(d.mean()),
                                       "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
            pl[str(c)] = e
        pooled: dict[str, Any] = {}
        for m in METRICS:
            S, C = np.nan_to_num(D[m]), ~np.isnan(D[m])
            keep = C.any(axis=1)
            rs_, rc_ = S[keep].sum(axis=1), C[keep].sum(axis=1)
            if not keep.any():
                continue
            idx = np.random.default_rng(0).integers(0, len(rs_), size=(args.boot, len(rs_)))
            bm = rs_[idx].sum(axis=1) / rc_[idx].sum(axis=1)
            pooled[m] = {"n_items": int(keep.sum()), "n_requests": int(rc_.sum()), "diff": float(rs_.sum() / rc_.sum()),
                         "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
        M["vs_static"] = {"static": sname, "static_cfg": scfg, "static_kvq": skvq, "per_length": pl, "pooled": pooled}

    # ---- md
    def f(x, nd=3):
        return "—" if x is None else f"{x:.{nd}f}"

    T = M["transition"]
    L = [f"# Policy run (one process): {out.name}", "",
         f"Updated {M['generated']}. Budget {B:g} GiB (alloc basis). Records {len(recs)}, infeasible {len(infeas)}, "
         f"errors (OOM) {len(errs)}. Memory = torch.cuda max_memory_allocated / reserved (GiB = 2^30 B).", "",
         "## Transition (request start)", "",
         f"- Time per request (ms): mean {f(T['trans_ms']['mean'], 2)}, median {f(T['trans_ms']['median'], 2)}, "
         f"max {f(T['trans_ms']['max'], 2)}.",
         f"- Ratio to request work time (prefill + decode): per request mean {f(T['ratio_per_request']['mean'], 5)}, "
         f"median {f(T['ratio_per_request']['median'], 5)}, max {f(T['ratio_per_request']['max'], 5)}; "
         f"total {f(T['ratio_total'], 5)}.",
         f"- Layers changed (demoted + promoted): " + ", ".join(f"{k}: {v}" for k, v in T["n_changed_hist"].items())
         + f". Mean demoted {f(T['n_down']['mean'], 2)}, mean promoted {f(T['n_up']['mean'], 2)}; "
           f"no change {T['n_no_change']} of {len(recs)}.",
         f"- Peak during transitions: alloc {f(T['peak_alloc_gib_max'])} GiB (margin {f(T['margin_alloc_gib'])}), "
         f"reserved {f(T['peak_rsvd_gib_max'])} GiB (margin {f(T['margin_rsvd_gib'])}).",
         f"- Peak during requests: alloc max {f(M['request_memory']['peak_alloc_gib_max'])} GiB, over budget "
         f"{M['request_memory']['n_alloc_over_budget']}; reserved max {f(M['request_memory']['peak_rsvd_gib_max'])} GiB, "
         f"over budget {M['request_memory']['n_rsvd_over_budget']}.", "",
         "## Per length", "",
         "| ctx | n | infeasible | selected (count) | need GiB mean | peak alloc max | peak rsvd max | alloc > B | "
         "trans ms mean | prefill s | decode s | lp_sum | score % | strict % | F1 % |",
         "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in ctxs:
        e = per_len[str(c)]
        if not e["n"]:
            L.append(f"| {c} | 0 | {e['n_infeasible']} | | | | | | | | | | | | |")
            continue
        cf = ", ".join(f"{k} ({v})" for k, v in e["configs"].items())
        L.append(f"| {c} | {e['n']} | {e['n_infeasible']} | {cf} | {f(e['need_gib_mean'])} | {f(e['peak_alloc_gib_max'])} | "
                 f"{f(e['peak_rsvd_gib_max'])} | {e['n_alloc_over_budget']} | {f(e['trans_ms_mean'], 2)} | "
                 f"{f(e['prefill_s_mean'], 2)} | {f(e['decode_s_mean'], 2)} | {f(e['lp_sum'])} | {100 * e['score']:.1f} | "
                 f"{100 * e['strict']:.1f} | {100 * e['f1']:.1f} |")
    L.append("")
    if args.ref_dir:
        L += ["## Same request in the reference runs (same ctx, item, cfg, kvq)", "",
              f"Reference dirs: {', '.join(M['ref_dirs'])}; conflicting duplicates {n_conflict}.", "",
              "| ctx | n | matched | lp_sum equal | score equal | output equal | lp_sum abs diff mean | lp_sum abs diff max | score abs diff max |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in ctxs:
            e = M["identity"][str(c)]
            L.append(f"| {c} | {e['n']} | {e['n_matched']} | {e['n_lp_sum_equal']} | {e['n_score_equal']} | "
                     f"{e['n_output_equal']} | {f(e['lp_sum_absdiff_mean'], 4)} | {f(e['lp_sum_absdiff_max'], 4)} | "
                     f"{f(e['score_absdiff_max'], 3)} |")
        V = M["vs_static"]

        def g(x, m, sign=True):
            sc, nd = (1, 3) if m == "lp_sum" else (100, 1)
            return f"{sc * x:{'+' if sign else ''}.{nd}f}"

        L += ["", f"## Per-request − static {V['static']} (+{V['static_kvq']})", "",
              f"diff = policy − static, paired by item within ctx; 95% CI bootstrap over items ({args.boot}, seed = ctx). "
              "Static records from the reference dirs; where the selected config is the static one and no reference "
              "exists, the policy record itself is the static one (diff 0, column `self`). lp in nats, rates in pp.", "",
              "| ctx | n | self | metric | mean policy | mean static | diff [95% CI] |", "|---:|---:|---:|---|---:|---:|---:|"]
        for c in ctxs:
            e = V["per_length"][str(c)]
            if not e["n"]:
                L.append(f"| {c} | 0 | | | | | no static records |")
                continue
            for j, m in enumerate(METRICS):
                x = e["metrics"][m]
                L.append(f"| {c if j == 0 else ''} | {e['n'] if j == 0 else ''} | "
                         f"{e['n_static_is_policy_record'] if j == 0 else ''} | {m} | {g(x['mean_policy'], m, False)} | "
                         f"{g(x['mean_static'], m, False)} | {g(x['diff'], m)} [{g(x['ci95'][0], m)}, {g(x['ci95'][1], m)}] |")
        if V["pooled"]:
            L += ["", "Pooled over lengths (each request weighted equally; items resampled, all lengths of an item together):", "",
                  "| metric | items | requests | diff [95% CI] |", "|---|---:|---:|---:|"]
            for m, x in V["pooled"].items():
                L.append(f"| {m} | {x['n_items']} | {x['n_requests']} | {g(x['diff'], m)} [{g(x['ci95'][0], m)}, {g(x['ci95'][1], m)}] |")
        L.append("")
    name = args.name
    (out / f"{name}.md").write_text("\n".join(L) + "\n")
    (out / f"{name}.json").write_text(json.dumps(M, indent=1) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out / name}.md / .json")
    return 0


# ---------------------------------------------------------------- main


def _policy_args(p) -> None:
    p.add_argument("--budget", type=float, choices=[9.0, 10.0], required=True, help="GiB, alloc basis")
    p.add_argument("--device", required=True)
    p.add_argument("--tag", choices=sorted(CKPT), default="843")
    p.add_argument("--task", choices=["vt", "niah_mk"], default="vt")
    p.add_argument("--max-new", type=int, default=None,
                   help="max_new given to the selector (default: the item's max_new, as ceiling_eval generates with)")
    p.add_argument("--out-reserve", choices=["sum", "max"], default="sum")
    p.add_argument("--kv4-outlier", choices=["o1", "o2"], default="o1")
    p.add_argument("--transition-peak", nargs="?", const="lowseg", choices=["lowseg", "code8"], default=None)
    p.add_argument("--arena", type=int, choices=(0, 1), default=0, help="1 is not supported")
    p.add_argument("--kvq-calib", type=Path, default=DEFAULT_KVQ_CALIB)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run")
    _policy_args(p)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    p.add_argument("--items", type=int, nargs=2, required=True, help="[start, end)")
    p.add_argument("--order", choices=["shuffle", "sorted", "blocks"], default="shuffle",
                   help="shuffle: length x item shuffled with --seed; sorted: length-major; blocks: item blocks of "
                        "--block, lengths inside (ceiling_eval order)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--skip-infeasible", action="store_true")
    p.add_argument("--report-every", type=int, default=50)

    p = sub.add_parser("check")
    _policy_args(p)
    p.add_argument("--lengths", type=int, nargs="+", default=CHECK_LENGTHS)
    p.add_argument("--item0", type=int, default=0, help="request j uses item item0 + j")
    p.add_argument("--ref", choices=["reset", "reload"], default="reset",
                   help="reset: same process, apply_state(fixed8) then apply_state(config); "
                        "reload: fresh model, demote_layer per layer (ceiling_eval way)")
    p.add_argument("--out", type=Path, default=None, help="default results/<now>_policy_check_b<budget>")

    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, nargs="+", action="extend", default=[])
    p.add_argument("--static", default=None, help="static config name or bits:<36> (default: 10 GiB A26, 9 GiB T28)")
    p.add_argument("--static-kvq", default=None, help="default: the KV4 spec of the policy records (nuq4-o1)")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--name", default="policy_summary")

    args = ap.parse_args()
    try:
        return {"run": cmd_run, "check": cmd_check, "summarize": cmd_summarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
