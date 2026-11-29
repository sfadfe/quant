#!/usr/bin/env python3
"""GPU check of static_prefill.py: stock vs static prefill, logits equality and VRAM (allocated / reserved).

Per (config, ctx), one subprocess (model loaded once in it; parent only collects): prompt = vt item 0 of
nested_longctx_eval.Prompts at that ctx (as alloc_profile.py), PreallocCache sized prompt + new tokens, greedy generate
of --new-tokens (min = max) with output_logits. Warmup first (64-token prompt, 2 tokens; stock path) so the persistent
BLAS workspace exists before both runs. Then, each after gc.collect(); empty_cache(); reset_peak_memory_stats():
  stock   the path as loaded (decode_step / prefill_mlp / decode_attn as load_nested_model installs them).
  stock repeat  (default; --no-stock-repeat skips) the stock run again: stock_repeat_equal = torch.equal of the two
          stock logits (is the stock path itself bit-reproducible at this length?).
  static  static_prefill.install(model, max_tokens=prompt) (buffer allocated before the run, counted in alloc0),
          static_prefill.ENABLED = True.
--kv-prealloc static (default): the static run allocates all PreallocCache K/V buffers right before generate (fixed KV
region, as the design assumes); the stock run keeps PreallocCache's lazy per-layer allocation inside the prefill (as
alloc_profile measured). both / none: same for both runs.
Per run: logits of the last prompt token (generate's first raw logits, fp32), peak allocated / reserved over prefill +
decode, the same at the end of prefill (streamer callback after the first token), KV bytes, and
  torch_transient = prefill peak allocated - alloc0 - KV bytes
(alloc0 = allocated right before generate: weights + persistent workspaces + static buffer). For static this is the
uncovered remainder (SDPA output, cos/sin, logits, ...); for stock it is the whole transient peak.
static_plan columns: results/20261124T161706Z_static_plan/summary.json condition <cfg>_bf16_<ctx> (fixed8/fixed4 only;
prefill LB, arena(a), total estimate, recorded peak alloc / reserved); blank otherwise.
Row files <out>/rows/<cfg>_<ctx>.json are reused if present (delete to rerun). PASS = torch.equal(logits).

  python static_arena_check.py --device cuda:0 --tag 843 --ctxs 4096 8192 16384 24576 32768 \
      --configs fixed8 fixed4 --out results/<UTC>_static_arena_check
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

PLAN = REPO / "results" / "20261124T161706Z_static_plan" / "summary.json"
GIB, MIB = 2**30, 2**20


def safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)


def log(msg: str) -> None:
    print(f"[sacheck {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- worker


def run_gen(model, ids, n_layers: int, new_tokens: int, dev, kv_pre: bool = False) -> tuple[dict[str, Any], Any]:
    import torch

    from ceiling_eval import _Streamer
    from kv_prealloc import PreallocCache

    n_in = int(ids["input_ids"].shape[1])
    cache = PreallocCache(n_layers, n_in + new_tokens)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    alloc0, rsvd0 = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
    if kv_pre:  # all K/V buffers before the prefill (fixed KV region), not lazily per layer inside it
        cfg = model.config
        hd = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        dummy = torch.empty((1, int(cfg.num_key_value_heads), 0, hd), dtype=model.dtype, device=dev)
        for L in cache.layers:
            L.lazy_initialization(dummy, dummy)
        del dummy
    pre: dict[str, int] = {}

    def on_first():
        pre["peak_alloc"] = torch.cuda.max_memory_allocated(dev)
        pre["peak_rsvd"] = torch.cuda.max_memory_reserved(dev)
        pre["kv"] = sum(int(L.kb.nbytes) + int(L.vb.nbytes) for L in cache.layers if L.kb is not None)
        return None

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                             streamer=_Streamer(on_first), past_key_values=cache, output_logits=True,
                             return_dict_in_generate=True)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    r = {"prompt_tokens": n_in, "kv_prealloc": kv_pre, "alloc0": alloc0, "rsvd0": rsvd0,
         "peak_alloc": torch.cuda.max_memory_allocated(dev), "peak_rsvd": torch.cuda.max_memory_reserved(dev),
         "prefill_peak_alloc": pre.get("peak_alloc"), "prefill_peak_rsvd": pre.get("peak_rsvd"),
         "kv_bytes": pre.get("kv"), "secs": round(dt, 3),
         "tokens": out.sequences[0, n_in:].tolist()}
    if r["prefill_peak_alloc"] is not None and r["kv_bytes"] is not None:
        r["torch_transient"] = r["prefill_peak_alloc"] - alloc0 - r["kv_bytes"]
    logits = out.logits[0][0].float().cpu()
    del out, cache
    gc.collect()
    torch.cuda.empty_cache()
    return r, logits


def worker(args) -> int:
    import torch
    from transformers import AutoTokenizer

    import alloc_profile
    import static_prefill
    from ceiling_eval import parse_cfg
    from nested_longctx_eval import BF16_DIR, Prompts

    alloc_profile.TAG = args.tag
    spec, ctx = args.configs[0], args.ctxs[0]
    out_p = args.out / "rows" / f"{safe(spec)}_{ctx}.json"
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    n_layers = int(json.loads((BF16_DIR / "config.json").read_text())["num_hidden_layers"])
    c = parse_cfg(spec, args.tag, n_layers, args.rank_json)
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    st = json.loads((alloc_profile.SRC / "settings.json").read_text())
    pr = Prompts(tok, st).get("vt", ctx, 0)
    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    n_in = int(ids["input_ids"].shape[1])
    rec: dict[str, Any] = {"config": spec, "cfg": c["cfg"], "ctx": ctx, "prompt_tokens": n_in, "device": str(dev),
                           "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                           "env_nested": {k: v for k, v in os.environ.items() if k.startswith("NESTED_")}}
    model, load_info = alloc_profile.load_cfg_model(c, dev, log)
    rec["load"] = {k: load_info.get(k) for k in ("load_mode", "attn_implementation", "load_s")}
    rec["alloc_after_load"] = torch.cuda.memory_allocated(dev)

    warm = {k: v[:, :64] for k, v in ids.items()}
    run_gen(model, warm, n_layers, 2, dev)

    static_prefill.ENABLED = False
    rec["stock"], lg_stock = run_gen(model, ids, n_layers, args.new_tokens, dev, args.kv_prealloc == "both")
    log(f"{spec} {ctx}: stock peak alloc {rec['stock']['peak_alloc'] / GIB:.3f} rsvd {rec['stock']['peak_rsvd'] / GIB:.3f}")
    if args.stock_repeat:  # same stock run again: is the stock path itself bit-reproducible at this length?
        rep, lg_rep = run_gen(model, ids, n_layers, args.new_tokens, dev, args.kv_prealloc == "both")
        rec["stock_repeat_equal"] = bool(torch.equal(lg_stock, lg_rep))
        rec["stock_repeat_max_abs_diff"] = 0.0 if rec["stock_repeat_equal"] else float((lg_stock - lg_rep).abs().max())
        rec["stock_repeat_tokens_equal"] = rep["tokens"] == rec["stock"]["tokens"]
        del lg_rep
        log(f"{spec} {ctx}: stock repeat logits equal {rec['stock_repeat_equal']}")

    if not static_prefill.install(model, max_tokens=n_in):
        rec["error"] = "static_prefill.install failed (kernels)"
    else:
        static_prefill.ENABLED = True
        sp = static_prefill.stats(model)
        rec["buffer_bytes"] = sp["buffer_bytes"]
        st_ = model._static_prefill
        plan = next(iter(st_.plans.values()), None)
        rec["plan"] = plan.info() if plan is not None else None
        rec["uncovered_estimate"] = static_prefill.uncovered_estimate(st_.dims, n_in)
        rec["static"], lg_static = run_gen(model, ids, n_layers, args.new_tokens, dev, args.kv_prealloc != "none")
        rec["static_stats"] = static_prefill.stats(model)
        rec["buffer_bytes"] = rec["static_stats"]["buffer_bytes"]
        static_prefill.ENABLED = False
        eq = bool(torch.equal(lg_stock, lg_static))
        rec["logits_equal"] = eq
        rec["logits_max_abs_diff"] = 0.0 if eq else float((lg_stock - lg_static).abs().max())
        rec["argmax_equal"] = int(lg_stock.argmax()) == int(lg_static.argmax())
        rec["tokens_equal"] = rec["stock"]["tokens"] == rec["static"]["tokens"]
        log(f"{spec} {ctx}: static peak alloc {rec['static']['peak_alloc'] / GIB:.3f} rsvd "
            f"{rec['static']['peak_rsvd'] / GIB:.3f}; static layers {rec['static_stats']['last_static_layers']}; "
            f"logits equal {eq}")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------- parent


def plan_row(cfg_spec: str, ctx: int, plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if plan is None or cfg_spec not in ("fixed8", "fixed4"):
        return None
    for c in plan.get("conditions", []):
        if c.get("name") == f"{cfg_spec}_bf16_{ctx}":
            ph = c.get("phases", {}).get("prefill", {})
            return {"prompt_tokens": c.get("prompt_tokens"), "prefill_lb": ph.get("lower_bound"),
                    "prefill_arena_a": ph.get("arena_a"), "total_a": c.get("total_a"),
                    "peak_alloc": c.get("peak_alloc"), "peak_rsvd": c.get("peak_rsvd")}
    return None


def g3(b) -> str:
    return "" if b is None else f"{b / GIB:.3f}"


def m1(b) -> str:
    return "" if b is None else f"{b / MIB:.1f}"


def render(rows: list[dict[str, Any]], args) -> str:
    L = ["# static_prefill check: stock vs static prefill", "",
         f"Written {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}. Device {args.device}, tag {args.tag}, "
         f"{args.new_tokens} new tokens, prompt = vt item 0, K/V allocated before generate in: {args.kv_prealloc} "
         "(else lazily per layer inside the prefill, PreallocCache default). GiB unless noted; peaks over prefill + decode. "
         "torch transient = prefill peak alloc - alloc before generate - KV (static: the uncovered remainder). "
         "static_plan = results/20261124T161706Z_static_plan (stock trace; prefill LB / arena(a) MiB, total est GiB).",
         "",
         "| config | ctx | prompt | logits | max abs diff | tokens eq | stock repeat eq | static layers | stock alloc | "
         "stock rsvd | "
         "stock rsvd-alloc | static alloc | static rsvd | static rsvd-alloc | buffer MiB | buffer LB MiB | "
         "stock torch transient MiB | static uncovered MiB | plan LB MiB | plan arena(a) MiB | plan total est | "
         "plan rec alloc | plan rec rsvd |",
         "|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if "stock" not in r or "static" not in r:
            L.append(f"| {r.get('config')} | {r.get('ctx')} | {r.get('prompt_tokens', '')} | ERROR | "
                     f"{str(r.get('error', ''))[:120]} |" + " |" * 18)
            continue
        s, t, p = r["stock"], r["static"], r.get("static_plan") or {}
        L.append(
            f"| {r['config']} | {r['ctx']} | {r['prompt_tokens']} | {'PASS' if r['logits_equal'] else 'FAIL'} | "
            f"{r['logits_max_abs_diff']:.4g} | {r['tokens_equal']} | {r.get('stock_repeat_equal', '')} | "
            f"{r['static_stats'].get('last_static_layers')} | "
            f"{g3(s['peak_alloc'])} | {g3(s['peak_rsvd'])} | {g3(s['peak_rsvd'] - s['peak_alloc'])} | "
            f"{g3(t['peak_alloc'])} | {g3(t['peak_rsvd'])} | {g3(t['peak_rsvd'] - t['peak_alloc'])} | "
            f"{m1(r.get('buffer_bytes'))} | {(r.get('plan') or {}).get('lower_bound_mib', '')} | "
            f"{m1(s.get('torch_transient'))} | {m1(t.get('torch_transient'))} | {m1(p.get('prefill_lb'))} | "
            f"{m1(p.get('prefill_arena_a'))} | {g3(p.get('total_a'))} | {g3(p.get('peak_alloc'))} | "
            f"{g3(p.get('peak_rsvd'))} |")
    fb = [f"- {r['config']} {r['ctx']}: last fallback {r['static_stats'].get('last_fallback')}" for r in rows
          if r.get("static_stats", {}).get("last_fallback")]
    if fb:
        L += ["", "Fallbacks:"] + fb
    return "\n".join(L) + "\n"


def main() -> int:
    from alloc_profile import DEFAULT_RANK

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="843")
    ap.add_argument("--ctxs", type=int, nargs="+", default=[4096, 8192, 16384, 24576, 32768])
    ap.add_argument("--configs", nargs="+", default=["fixed8", "fixed4"], help="fixed8 | fixed4 | order:K | bits:<36>")
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    ap.add_argument("--kv-prealloc", choices=["static", "both", "none"], default="static",
                    help="allocate all K/V buffers before generate in: the static run (default), both runs, none")
    ap.add_argument("--no-stock-repeat", dest="stock_repeat", action="store_false",
                    help="skip the second stock run (stock_repeat_equal column: stock vs stock logits)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        try:
            return worker(args)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return 1

    args.out = args.out.resolve()  # workers run with cwd = this directory
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir(exist_ok=True)
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else None
    rows = []
    for spec in args.configs:
        for ctx in args.ctxs:
            rp = args.out / "rows" / f"{safe(spec)}_{ctx}.json"
            if not rp.exists():
                lp = args.out / "logs" / f"{safe(spec)}_{ctx}.log"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", args.device, "--tag",
                       args.tag, "--configs", spec, "--ctxs", str(ctx), "--new-tokens", str(args.new_tokens),
                       "--kv-prealloc", args.kv_prealloc, *([] if args.stock_repeat else ["--no-stock-repeat"]),
                       "--rank-json", str(args.rank_json), "--out", str(args.out)]
                log(f"{spec} {ctx}: worker -> {lp}")
                with lp.open("w") as f:
                    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
                if rc or not rp.exists():
                    rows.append({"config": spec, "ctx": ctx, "error": f"worker rc={rc}, see {lp}"})
                    print(f"FAIL {spec} {ctx}: worker error rc={rc} ({lp})", flush=True)
                    continue
            r = json.loads(rp.read_text())
            r["static_plan"] = plan_row(spec, ctx, plan)
            rows.append(r)
            if "logits_equal" in r:
                print(f"{'PASS' if r['logits_equal'] else 'FAIL'} {spec} {ctx}: logits equal {r['logits_equal']}"
                      f" (max abs diff {r['logits_max_abs_diff']:.4g}), static layers "
                      f"{r['static_stats'].get('last_static_layers')}, stock repeat equal {r.get('stock_repeat_equal')}",
                      flush=True)
            else:
                print(f"FAIL {spec} {ctx}: {r.get('error')}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "args": {k: str(v) for k, v in vars(args).items()},
         "rows": rows}, indent=1) + "\n")
    (args.out / "summary.md").write_text(render(rows, args))
    log(f"wrote {args.out / 'summary.md'}")
    return 0 if all(r.get("logits_equal") for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
