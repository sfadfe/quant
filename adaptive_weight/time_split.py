#!/usr/bin/env python3
"""Prefill vs decode time of fixed8 / fixed4 / fixed3, with 64 and 512 new tokens.

Prompt: vt item 0 of nested_longctx_eval (frozen settings of results/20261123T041024Z_longctx_acc),
prompt tokens in [ctx - 64, ctx]. Model: load_nested_model(..., keep_bits=b) per config (as the
sweep's fixed policies). Generation: the nested_bench.timed_generate call (greedy, PreallocCache
sized prompt + max_new, which holds the KV of all max_new tokens: prefill writes n_in, then
max_new - 1 decode steps write one each) plus min_new_tokens = max_new_tokens, so EOS cannot end
the run early (timed_generate itself takes no extra generate kwargs; the call is copied here).

Per (config, ctx, new_tokens): 1 warmup, then --reps (3) timed runs; median, min, max.
  prefill_s   generate() start -> first new token (streamer put after the first sampled token)
  decode_s    first new token -> end = new_tokens - 1 decode forwards
  ms/tok      decode_s / (new_tokens - 1) * 1000  (first token excluded: it belongs to prefill)
  peak alloc / reserved over warmup + reps (reset before the warmup)

The GPU must be used by this process alone (other jobs on the same card skew every number).

  python time_split.py run --out-dir D --device cuda:0 [--configs fixed8 fixed4 fixed3]
                           [--ctxs 4096 8192 16384 24576 32768] [--new-tokens 64 512] [--reps 3]
  python time_split.py summarize --out-dir D
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from nested_longctx_eval import BF16_DIR, CKPT, CTXS, Prompts, hist_str  # noqa: E402

SRC = REPO / "results" / "20261123T041024Z_longctx_acc"
MATGPTQ = Path("/home/r97002way/MatGPTQ")
CONFIGS = {"fixed8": 8, "fixed4": 4, "fixed3": 3}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class _Timer:
    def __init__(self) -> None:
        self.t: list[float] = []

    def put(self, value) -> None:
        self.t.append(time.perf_counter())

    def end(self) -> None:
        pass


def timed_generate_exact(model, ids: dict[str, Any], max_new: int) -> dict[str, Any]:
    """nested_bench.timed_generate (kv=prealloc) + min_new_tokens=max_new."""
    import torch

    from kv_prealloc import PreallocCache

    timer = _Timer()
    n_layers = model.config.get_text_config().num_hidden_layers
    n_in = int(ids["input_ids"].shape[1])
    cache = PreallocCache(n_layers, n_in + max_new)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=False, streamer=timer,
                             past_key_values=cache)
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    n_new = int(out.shape[1]) - n_in
    t_first = timer.t[1] if len(timer.t) > 1 else t_end
    kv_len = int(cache.get_seq_length())
    del out, cache
    return {"total_s": t_end - t0, "prefill_s": t_first - t0, "decode_s": t_end - t_first, "new_tokens": n_new,
            "kv_len": kv_len, "n_stream_puts": len(timer.t)}


def rec_key(r: dict[str, Any]) -> tuple:
    return (r["config"], int(r["ctx"]), int(r["max_new"]))


def read_records(path: Path) -> dict[tuple, dict[str, Any]]:
    out: dict[tuple, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[rec_key(r)] = r
    return out


def stats(x: list[float]) -> dict[str, float]:
    return {"median": statistics.median(x), "min": min(x), "max": max(x)}


def cmd_run(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_linear import layer_bits, load_nested_model

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    done = read_records(rec_path)
    st = json.loads((SRC / "settings.json").read_text())
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    def log(msg: str) -> None:
        print(f"[tsplit {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    sp = out / "settings.json"
    meta = {"configs": args.configs, "ctxs": args.ctxs, "new_tokens": args.new_tokens, "reps": args.reps,
            "warmup": args.warmup, "prompt": "nested_longctx_eval vt item 0", "task_settings": st,
            "device": str(dev), "device_name": torch.cuda.get_device_name(dev), "torch": torch.__version__}
    if not sp.exists():
        sp.write_text(json.dumps({**meta, "written": now()}, indent=2) + "\n")

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    P = Prompts(tok, st)
    prompts = {ctx: P.get("vt", ctx, 0) for ctx in args.ctxs}
    for ctx, pr in prompts.items():
        log(f"ctx {ctx}: vt item 0 prompt_tokens={pr['prompt_tokens']}")
    app = rec_path.open("a")
    for cfg in args.configs:
        todo = [(ctx, n) for ctx in args.ctxs for n in args.new_tokens if (cfg, ctx, n) not in done]
        if not todo:
            log(f"{cfg}: all done")
            continue
        bits_n = CONFIGS[cfg]
        _, model, load_info = load_nested_model(BF16_DIR, CKPT["843"], bits_n, str(dev), matgptq_dir=MATGPTQ, log=log)
        n_layers = int(model.config.num_hidden_layers)
        bits = layer_bits(model, n_layers)
        if set(bits) != {bits_n}:
            raise RuntimeError(f"{cfg}: loaded bits {hist_str(bits)}")
        gc.collect()
        torch.cuda.empty_cache()
        cold = torch.cuda.memory_allocated(dev)
        log(f"{cfg}: loaded {hist_str(bits)} cold alloc {cold / 2**30:.3f} GiB; {len(todo)} conditions")
        for ctx, n in todo:
            pr = prompts[ctx]
            ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            rec: dict[str, Any] = {"config": cfg, "ctx": ctx, "max_new": n, "prompt_tokens": n_in,
                                   "bits": hist_str(bits), "load": load_info, "device": str(dev)}
            try:
                warm = [timed_generate_exact(model, ids, n) for _ in range(args.warmup)]
                reps = [timed_generate_exact(model, ids, n) for _ in range(args.reps)]
            except torch.OutOfMemoryError as e:
                rec.update({"ok": False, "error": f"OOM: {str(e)[:200]}"})
                log(f"{cfg} ctx={ctx} new={n} OOM")
                app.write(json.dumps({**rec, "t": now()}) + "\n")
                app.flush()
                del ids
                gc.collect()
                torch.cuda.empty_cache()
                continue
            torch.cuda.synchronize(dev)
            bad = [r for r in warm + reps if r["new_tokens"] != n or r["kv_len"] != n_in + n - 1]
            for r in reps:
                r["decode_ms_per_tok"] = r["decode_s"] / max(1, r["new_tokens"] - 1) * 1000.0
            rec.update({
                "ok": True,
                "warmup": [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in warm],
                "reps": [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in reps],
                "length_check_failed": len(bad),
                "prefill_s": stats([r["prefill_s"] for r in reps]),
                "decode_s": stats([r["decode_s"] for r in reps]),
                "decode_ms_per_tok": stats([r["decode_ms_per_tok"] for r in reps]),
                "total_s": stats([r["total_s"] for r in reps]),
                "peak_alloc_gib": torch.cuda.max_memory_allocated(dev) / 2**30,
                "peak_rsvd_gib": torch.cuda.max_memory_reserved(dev) / 2**30,
            })
            if bad:
                log(f"[warn] {cfg} ctx={ctx} new={n}: {len(bad)} runs with new_tokens/kv_len off")
            app.write(json.dumps({**rec, "t": now()}) + "\n")
            app.flush()
            log(f"{cfg} ctx={ctx} new={n}: prefill {rec['prefill_s']['median']:.3f}s decode "
                f"{rec['decode_s']['median']:.3f}s ({rec['decode_ms_per_tok']['median']:.2f} ms/tok) total "
                f"{rec['total_s']['median']:.3f}s peak alloc {rec['peak_alloc_gib']:.3f} rsvd {rec['peak_rsvd_gib']:.3f}")
            del ids
        del model
        gc.collect()
        torch.cuda.empty_cache()
    app.close()
    return cmd_summarize(args)


def cmd_summarize(args) -> int:
    out: Path = args.out_dir
    recs = read_records(out / "records.jsonl")
    if not recs:
        raise SystemExit(f"[error] no records in {out}")
    cfgs = [c for c in CONFIGS if any(k[0] == c for k in recs)]
    ctxs = sorted({k[1] for k in recs})
    news = sorted({k[2] for k in recs})

    def get(c, x, n):
        r = recs.get((c, x, n))
        return r if r and r.get("ok") else None

    def mmm(d, nd=3, sc=1.0):
        return f"{sc * d['median']:.{nd}f} [{sc * d['min']:.{nd}f}–{sc * d['max']:.{nd}f}]"

    L = [f"# Prefill / decode time split: {out.name}", ""]
    L.append("Prompt: vt item 0 of the long-context eval at each ctx (prompt tokens in [ctx - 64, ctx]); greedy, "
             "PreallocCache, `min_new_tokens = max_new_tokens` (EOS cannot stop early). Per condition 1 warmup + "
             "3 timed runs; cells are median [min–max]. prefill = generate start to first new token; decode = first "
             "new token to end (new_tokens - 1 forwards); ms/tok = decode / (new_tokens - 1), first token excluded. "
             "Run with the GPU used by this process alone.")
    L.append("")
    L.append("## (a) prefill s and decode ms/token")
    L.append("")
    hdr = "| ctx | prompt tok |"
    sep = "|---:|---:|"
    for c in cfgs:
        hdr += f" {c} prefill s |" + "".join(f" {c} ms/tok @{n} |" for n in news)
        sep += "---:|" * (1 + len(news))
    L += [hdr, sep]
    for x in ctxs:
        any_r = next((recs[k] for k in recs if k[1] == x), {})
        row = f"| {x} | {any_r.get('prompt_tokens', '')} |"
        for c in cfgs:
            r0 = get(c, x, news[0])
            row += f" {mmm(r0['prefill_s']) if r0 else '—'} |"
            for n in news:
                r = get(c, x, n)
                row += f" {mmm(r['decode_ms_per_tok'], 2) if r else '—'} |"
        L.append(row)
    L.append("")
    L.append(f"prefill shown from the {news[0]}-token runs.")
    L.append("")
    L.append("## (b) total s and decode share")
    L.append("")
    hdr = "| ctx |" + "".join(f" {c} total s @{n} | {c} decode % @{n} |" for c in cfgs for n in news)
    L += [hdr, "|---:|" + "---:|" * (2 * len(cfgs) * len(news))]
    for x in ctxs:
        row = f"| {x} |"
        for c in cfgs:
            for n in news:
                r = get(c, x, n)
                if r:
                    share = 100 * r["decode_s"]["median"] / r["total_s"]["median"]
                    row += f" {mmm(r['total_s'], 2)} | {share:.1f} |"
                else:
                    row += " — | — |"
        L.append(row)
    L.append("")
    L.append("## Differences between configs (medians)")
    L.append("")
    pairs = [(a, b) for a, b in (("fixed8", "fixed4"), ("fixed4", "fixed3"), ("fixed8", "fixed3")) if a in cfgs and b in cfgs]
    if pairs:
        hdr = "| ctx |"
        for a, b in pairs:
            hdr += "".join(f" {a}−{b} ms/tok @{n} |" for n in news)
            hdr += f" {a}−{b} total s @{news[-1]} | {a}−{b} decode s @{news[-1]} | {a}−{b} prefill s |"
        L += [hdr, "|---:|" + "---:|" * (len(pairs) * (len(news) + 3))]
        for x in ctxs:
            row = f"| {x} |"
            for a, b in pairs:
                for n in news:
                    ra, rb = get(a, x, n), get(b, x, n)
                    row += (f" {ra['decode_ms_per_tok']['median'] - rb['decode_ms_per_tok']['median']:+.2f} |"
                            if ra and rb else " — |")
                ra, rb = get(a, x, news[-1]), get(b, x, news[-1])
                if ra and rb:
                    row += (f" {ra['total_s']['median'] - rb['total_s']['median']:+.3f} |"
                            f" {ra['decode_s']['median'] - rb['decode_s']['median']:+.3f} |"
                            f" {ra['prefill_s']['median'] - rb['prefill_s']['median']:+.3f} |")
                else:
                    row += " — | — | — |"
            L.append(row)
        L.append("")
    L.append("## Peak memory (GiB, alloc / reserved)")
    L.append("")
    L += ["| ctx |" + "".join(f" {c} @{n} |" for c in cfgs for n in news), "|---:|" + "---:|" * (len(cfgs) * len(news))]
    for x in ctxs:
        row = f"| {x} |"
        for c in cfgs:
            for n in news:
                r = recs.get((c, x, n))
                if r and r.get("ok"):
                    row += f" {r['peak_alloc_gib']:.3f} / {r['peak_rsvd_gib']:.3f} |"
                else:
                    row += f" {'OOM' if r else '—'} |"
        L.append(row)
    bad = [f"{k}" for k, r in recs.items() if r.get("ok") and r.get("length_check_failed")]
    if bad:
        L += ["", "Length check failed (new_tokens != max_new or KV length != prompt + max_new - 1): " + ", ".join(bad)]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(f"[tsplit] wrote {out / 'summary.md'} ({len(recs)} records)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--ctxs", type=int, nargs="+", default=list(CTXS))
    p.add_argument("--new-tokens", type=int, nargs="+", default=[64, 512])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    try:
        return {"run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
