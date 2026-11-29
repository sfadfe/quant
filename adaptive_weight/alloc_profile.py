#!/usr/bin/env python3
"""Where the caching allocator's slack (reserved - allocated) comes from in long-prompt generation.

Model: nested Qwen3-8B MatGPTQ-843, configs as ceiling_eval.parse_cfg (fixed8 | fixed4 | order:K | bits:<36>;
order:K reads demote_order of --rank-json). Uniform configs load with load_nested_model(keep_bits=b) (as
time_split.py); mixed ones load at the highest bit state and demote_layer down (as ceiling_eval.cmd_run).
Prompt: vt item 0 of nested_longctx_eval.Prompts (frozen settings of results/20261123T041024Z_longctx_acc).
Generation: greedy, PreallocCache sized prompt + new_tokens, min_new_tokens = max_new_tokens (time_split's
timed_generate_exact), no teacher-forced pass. --kv bf16 = no KV quantization (the cache holds the model dtype);
any other --kv value is a kv_quant_sim spec applied once through ceiling_eval._Streamer: after the prefill produced
the first token, before the second forward.
Per (cfg, kv, ctx), no warmup, one run, after gc.collect(); empty_cache(); reset_peak_memory_stats():
  stages    forward pre/post hooks on the model, every decoder layer, its self_attn and mlp, lm_head, and around
            the KV quantization call. Each mark reads memory_stats once: allocated, reserved and the peak allocated /
            reserved since the previous mark, then reset_peak_memory_stats. No synchronization (allocator accounting
            is host side). Step 0 (prefill) and step 1 (first decode) are marked per layer; later steps per model
            forward only. With decode_step installed, the T=1 layer step does not call self_attn/mlp as modules, so
            step 1 has layer marks only. Labels: s<step>/L<i>/{attn,mlp,layer}, s<step>/{model,lm_head}, kvq, gen.
  snapshot  torch.cuda.memory._record_memory_history(stacks="python", context="alloc", free_requested skipped),
            started after load right before generate (clear_history; a _snapshot() at that point keeps the segment
            state at generation start), torch.cuda.memory._snapshot() after generate -> snapshots/*.pickle.gz with
            the start state under key "alloc_profile". Each mark sets torch.cuda.memory._set_memory_metadata(label),
            so every trace entry carries the stage it happened in (fallback: trace time_us vs mark t_us).
summarize replays the device trace (alloc, free_completed, segment_alloc, segment_free) from the start state:
reserved growth by stage, segment table at peak reserved, live bytes by category (CATEGORY_RULES, from the
allocation's Python stack) at peak allocated, per-category peaks vs prompt length (linear fit), and a
preallocation lower bound (weights + KV + per-category transient maxima) at the longest recorded ctx.
PYTORCH_HIP_ALLOC_CONF / PYTORCH_CUDA_ALLOC_CONF are not touched (unset is the reference).

  python alloc_profile.py run --out-dir D --device cuda:0 [--configs fixed8 fixed4] [--kv bf16 nuq4-o1]
                              [--ctxs 4096 8192 16384 24576 32768] [--new-tokens 64] [--kvq-calib PATH]
                              [--rank-json PATH] [--no-snapshot] [--max-entries N]
  python alloc_profile.py summarize --out-dir D
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import pickle
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

SRC = REPO / "results" / "20261123T041024Z_longctx_acc"
MATGPTQ = Path("/home/r97002way/MatGPTQ")
DEFAULT_RANK = REPO / "results" / "20261123T120441Z_layer_rank128" / "summary.json"
DEFAULT_CALIB = ROOT / "results" / "kvq_calib_843_w8.pt"
TAG = "843"
GIB = 2**30
MIB = 2**20

# (category, file suffix, function: "Class.method" = line range of that method, plain name = frame name, None = any).
# A block's category: scan its allocation stack innermost -> outermost; the first frame matching any rule wins
# (rules checked in this order for that frame). Blocks alive when recording started are "resident".
CATEGORY_RULES: list[tuple[str, str, str | None, str]] = [
    ("kv_cache", "kv_prealloc.py", None, "PreallocCache K/V buffers"),
    ("kvq_temp", "kv_quant_sim.py", None, "simulated KV quantization temporaries"),
    ("mlp", "prefill_mlp.py", None, "chunked prefill MLP: dequantized gate/up/down, chunk intermediates, output"),
    ("decode_step", "decode_step.py", None, "T=1 fused decoder-layer step (decode attention + MLP preps)"),
    ("attention", "decode_attn.py", None, "T=1 split-K attention"),
    ("mlp", "modeling_qwen3.py", "Qwen3MLP.forward", "stock MLP forward (short prompts, chunking not engaged)"),
    ("attention", "modeling_qwen3.py", "Qwen3Attention.forward", "q/k/v/o projections, q/k norm, rope, sdpa"),
    ("attention", "modeling_qwen3.py", "apply_rotary_pos_emb", "rope"),
    ("attention", "modeling_qwen3.py", "Qwen3RotaryEmbedding.forward", "rope cos/sin"),
    ("attention", "sdpa_attention.py", None, "sdpa wrapper (output, workspace)"),
    ("attention", "masking_utils.py", None, "attention mask"),
    ("layer_io", "modeling_qwen3.py", "Qwen3DecoderLayer.forward", "layer norms, residual adds, layer output"),
    ("logits", "modeling_qwen3.py", "Qwen3ForCausalLM.forward", "lm_head output"),
    ("layer_io", "modeling_qwen3.py", "Qwen3Model.forward", "embedding, final norm, hidden state between layers"),
    ("logits", "generation/utils.py", None, "generate: logits copy/processing, token bookkeeping"),
]
# "persistent": allocated inside a forward (stage label s<step>/...) during generation, not kv_cache, still alive at the
# end of the trace (library workspaces kept by the allocator, e.g. the 32 MiB BLAS workspace of the first GEMM after
# load); later conditions see it as resident.
CATEGORIES = ["resident", "persistent", "kv_cache", "attention", "mlp", "layer_io", "logits", "kvq_temp", "decode_step", "other"]
TRANSIENT = [c for c in CATEGORIES if c not in ("resident", "kv_cache")]
QUALNAMES = sorted({f for _, _, f, _ in CATEGORY_RULES if f and "." in f})
BINS = [(0, MIB, "<1M"), (MIB, 2 * MIB, "1-2M"), (2 * MIB, 10 * MIB, "2-10M"), (10 * MIB, 20 * MIB, "10-20M"),
        (20 * MIB, 64 * MIB, "20-64M"), (64 * MIB, 256 * MIB, "64-256M"), (256 * MIB, GIB, "256M-1G"),
        (GIB, 1 << 62, ">=1G")]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def safe(s: str) -> str:
    return s.replace(":", "-").replace("/", "-")


def cond_name(cfg: str, kv: str, ctx: int) -> str:
    return f"{safe(cfg)}_{safe(kv)}_{ctx}"


def rec_key(r: dict[str, Any]) -> tuple:
    return (r["cfg"], r["kv"], int(r["ctx"]))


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
        except json.JSONDecodeError:  # torn last line after a kill
            continue
        out[rec_key(r)] = r
    return out


def qwen3_ranges() -> dict[str, list]:
    """{"Class.method": [file basename, first line, last line]} of the modeling_qwen3 methods the rules name."""
    import inspect

    from transformers.models.qwen3 import modeling_qwen3 as m

    out: dict[str, list] = {}
    for q in QUALNAMES:
        cls, fn = q.split(".")
        f = inspect.unwrap(getattr(getattr(m, cls), fn))
        lines, lo = inspect.getsourcelines(f)
        out[q] = [Path(inspect.getsourcefile(f)).name, int(lo), int(lo + len(lines) - 1)]
    return out


# ---------------------------------------------------------------- run: stage marks


class Marks:
    """Forward-hook stage marks; also sets the allocator metadata label for the stage that follows each mark."""

    def __init__(self, torch, dev, meta_ok: bool) -> None:
        self.torch = torch
        self.dev = dev
        self.meta_ok = meta_ok
        self.rows: list[dict[str, Any]] = []
        self.step = -1
        self.peak_a = 0
        self.peak_r = 0
        self.at_peak_r: dict[str, Any] | None = None
        self.label = ""

    def set_label(self, label: str) -> None:
        self.label = label
        if self.meta_ok:
            try:
                self.torch.cuda.memory._set_memory_metadata(label)
            except Exception:  # noqa: BLE001
                self.meta_ok = False

    def mark(self, where: str, label_next: str | None, **extra) -> None:
        torch = self.torch
        st = torch.cuda.memory_stats_as_nested_dict(self.dev)
        a = int(st["allocated_bytes"]["all"]["current"])
        r = int(st["reserved_bytes"]["all"]["current"])
        pa = int(st["allocated_bytes"]["all"]["peak"])
        pr = int(st["reserved_bytes"]["all"]["peak"])
        torch.cuda.reset_peak_memory_stats(self.dev)
        row = {"i": len(self.rows), "where": where, "step": self.step, "alloc": a, "rsvd": r, "peak_alloc": pa,
               "peak_rsvd": pr, "t_us": time.time_ns() // 1000, "label": label_next if label_next is not None
               else self.label, **extra}
        self.rows.append(row)
        self.peak_a = max(self.peak_a, pa)
        if pr > self.peak_r:
            self.peak_r = pr
            self.at_peak_r = {"where": where, "alloc_at_mark": a, "peak_alloc_in_interval": pa}
        if label_next is not None:
            self.set_label(label_next)

    def detailed(self) -> bool:
        return 0 <= self.step <= 1


def install_hooks(model, M: Marks) -> list:
    hs = []

    def model_pre(mod, args, kwargs):
        M.step += 1
        ii = kwargs.get("input_ids")
        if ii is None and args:
            ii = args[0]
        q = int(ii.shape[-1]) if ii is not None and hasattr(ii, "shape") else None
        M.mark(f"s{M.step}/model/pre", f"s{M.step}/model", q_len=q)

    def model_post(mod, args, kwargs, out):
        M.mark(f"s{M.step}/model/post", "gen")

    hs.append(model.register_forward_pre_hook(model_pre, with_kwargs=True))
    hs.append(model.register_forward_hook(model_post, with_kwargs=True))

    def pair(module, name_fn, inside_label_fn, after_label_fn):
        def pre(mod, args):
            if M.detailed():
                M.mark(name_fn() + "/pre", inside_label_fn())

        def post(mod, args, out):
            if M.detailed():
                M.mark(name_fn() + "/post", after_label_fn())

        hs.append(module.register_forward_pre_hook(pre))
        hs.append(module.register_forward_hook(post))

    for i, layer in enumerate(model.model.layers):
        pair(layer, lambda i=i: f"s{M.step}/L{i}", lambda i=i: f"s{M.step}/L{i}/layer", lambda: f"s{M.step}/model")
        pair(layer.self_attn, lambda i=i: f"s{M.step}/L{i}/attn", lambda i=i: f"s{M.step}/L{i}/attn",
             lambda i=i: f"s{M.step}/L{i}/layer")
        pair(layer.mlp, lambda i=i: f"s{M.step}/L{i}/mlp", lambda i=i: f"s{M.step}/L{i}/mlp",
             lambda i=i: f"s{M.step}/L{i}/layer")
    pair(model.lm_head, lambda: f"s{M.step}/lm_head", lambda: f"s{M.step}/lm_head", lambda: f"s{M.step}/model")
    return hs


def prefill_mlp_info(model, rows: int) -> dict[str, Any]:
    import nested_linear
    import prefill_mlp

    layers = model.model.layers
    inst = all("forward" in L.mlp.__dict__ for L in layers)
    info: dict[str, Any] = {"installed": inst, "chunk": prefill_mlp.CHUNK, "kernel": nested_linear.KERNEL,
                            "env_NESTED_MLP_CHUNK": os.environ.get("NESTED_MLP_CHUNK")}
    try:
        mlp = layers[0].mlp
        n = -(-rows // prefill_mlp.CHUNK) if prefill_mlp.CHUNK > 0 else 0
        silu = type(mlp.act_fn) in prefill_mlp._SILU
        if n > 0:
            pc, ps = prefill_mlp.peak_chunked(mlp, rows, n, silu), prefill_mlp.peak_stock(mlp, rows)
            info.update({"n_chunks": n, "est_peak_chunked_mib": round(pc / MIB, 2),
                         "est_peak_stock_mib": round(ps / MIB, 2),
                         "would_engage": bool(inst and nested_linear.KERNEL == "fused"
                                              and pc + prefill_mlp.MARGIN <= ps)})
        else:
            info["would_engage"] = False
    except Exception as e:  # noqa: BLE001
        info["estimate_error"] = repr(e)[:200]
    return info


def load_cfg_model(c: dict[str, Any], dev, log):
    import torch

    from nested_linear import bit_states, demote_layer, layer_bits, load_nested_model, widths_for_ckpt
    from nested_longctx_eval import BF16_DIR, CKPT

    ckpt = CKPT[TAG]
    _, widths = widths_for_ckpt(ckpt)
    states = bit_states(widths)
    bits = c["bits"]
    n_layers = len(bits)
    if len(set(bits)) == 1:
        mode = f"load_nested_model(keep_bits={bits[0]})"
        _, model, info = load_nested_model(BF16_DIR, ckpt, bits[0], str(dev), matgptq_dir=MATGPTQ, log=log)
    else:
        top = max(bits, key=lambda b: -states.index(b))
        mode = f"load_nested_model(keep_bits={top}) + demote_layer"
        _, model, info = load_nested_model(BF16_DIR, ckpt, top, str(dev), matgptq_dir=MATGPTQ, log=log)
        cur = layer_bits(model, n_layers)
        for L in range(n_layers):
            while cur[L] != bits[L]:
                nxt = states[states.index(cur[L]) + 1]
                demote_layer(model, L, nxt)
                cur[L] = nxt
    got = layer_bits(model, n_layers)
    if got != bits:
        raise RuntimeError(f"{c['name']}: loaded bits {got} != {bits}")
    gc.collect()
    torch.cuda.empty_cache()
    return model, {**info, "load_mode": mode}


def start_history(torch, max_entries: int) -> str | None:
    """Start allocator history; None on success, else the error text."""
    kw = dict(enabled="all", context="alloc", stacks="python", max_entries=max_entries, clear_history=True)
    try:
        try:
            torch.cuda.memory._record_memory_history(**kw, skip_actions=["free_requested"])
        except TypeError:
            torch.cuda.memory._record_memory_history(**kw)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}"


def stop_history(torch) -> None:
    try:
        torch.cuda.memory._record_memory_history(enabled=None)
    except Exception:  # noqa: BLE001
        pass
    try:
        torch.cuda.memory._set_memory_metadata("")
    except Exception:  # noqa: BLE001
        pass


def run_one(model, tok, pr, dev, kv: str, quantizer, new_tokens: int, M: Marks, snap_on: bool, max_entries: int,
            snap_path: Path, ranges) -> dict[str, Any]:
    import torch

    from ceiling_eval import _Streamer
    from kv_prealloc import PreallocCache

    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    n_in = int(ids["input_ids"].shape[1])
    n_layers = model.config.get_text_config().num_hidden_layers
    cache = PreallocCache(n_layers, n_in + new_tokens)
    out_rec: dict[str, Any] = {"prompt_tokens": n_in, "prefill_mlp": prefill_mlp_info(model, n_in)}

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    out_rec["alloc_gen_start"] = torch.cuda.memory_allocated(dev)
    out_rec["rsvd_gen_start"] = torch.cuda.memory_reserved(dev)

    snap_err = None
    start_state = None
    if snap_on:
        snap_err = start_history(torch, max_entries)
        if snap_err is None:
            try:
                s0 = torch.cuda.memory._snapshot()
                start_state = [s for s in s0["segments"] if int(s.get("device", dev.index)) == dev.index]
                del s0
            except Exception as e:  # noqa: BLE001
                snap_err = f"start _snapshot: {type(e).__name__}: {str(e)[:300]}"
                stop_history(torch)
    M.meta_ok = snap_on and snap_err is None
    if M.meta_ok:
        try:
            torch.cuda.memory._set_memory_metadata("gen")
        except Exception as e:  # noqa: BLE001
            M.meta_ok = False
            out_rec["metadata_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    out_rec["labels_via"] = "user_metadata" if M.meta_ok else ("time_us" if snap_on and snap_err is None else None)

    on_first = None
    if quantizer is not None:
        def on_first():
            M.mark("kvq/pre", "kvq")
            r = quantizer.quantize_cache_(cache, n_in)
            M.mark("kvq/post", "gen")
            return r
    timer = _Streamer(on_first)
    M.mark("gen_start", "gen")
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                                 streamer=timer, past_key_values=cache)
        torch.cuda.synchronize(dev)
        t_end = time.perf_counter()
        M.mark("gen_end", "end")
        if snap_on and snap_err is None:
            try:
                snap = torch.cuda.memory._snapshot()
                dt = snap["device_traces"][dev.index] if dev.index < len(snap["device_traces"]) else []
                out_rec["trace_len"] = len(dt)
                out_rec["trace_wrapped"] = len(dt) >= max_entries
                snap["alloc_profile"] = {"start_segments": start_state, "device_index": dev.index,
                                         "alloc_gen_start": out_rec["alloc_gen_start"],
                                         "rsvd_gen_start": out_rec["rsvd_gen_start"],
                                         "labels_via": out_rec["labels_via"], "qwen3_ranges": ranges}
                snap_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = snap_path.with_suffix(".tmp")
                with gzip.open(tmp, "wb", compresslevel=3) as f:
                    pickle.dump(snap, f, protocol=4)
                tmp.replace(snap_path)
                del snap, dt
            except Exception as e:  # noqa: BLE001
                snap_err = f"_snapshot/save: {type(e).__name__}: {str(e)[:300]}"
    finally:
        if snap_on:
            stop_history(torch)
    n_new = int(out.shape[1]) - n_in
    kv_len = int(cache.get_seq_length())
    kv_bytes = sum(int(L.kb.nbytes) + int(L.vb.nbytes) for L in cache.layers if L.kb is not None)
    t_first = timer.t[1] if len(timer.t) > 1 else t_end
    out_rec.update({
        "new_tokens": n_new, "kv_len": kv_len, "kv_capacity": n_in + new_tokens, "kv_bytes": kv_bytes,
        "length_ok": n_new == new_tokens and kv_len == n_in + new_tokens - 1,
        "total_s": round(t_end - t0, 4), "prefill_s": round(t_first - t0, 4),
        "decode_s": round(t_end - t_first - timer.hook_s, 4), "kvq_s": round(timer.hook_s, 4),
        "kvq_stats": timer.hook_out,
        "snapshot": str(snap_path) if snap_on and snap_err is None else None, "snapshot_error": snap_err,
    })
    del out, cache, ids
    return out_rec


def cmd_run(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from ceiling_eval import parse_cfg
    from nested_longctx_eval import BF16_DIR, Prompts

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "stages").mkdir(exist_ok=True)
    rec_path = out / "records.jsonl"
    done = read_records(rec_path)
    st = json.loads((SRC / "settings.json").read_text())
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())

    def log(msg: str) -> None:
        print(f"[allocprof {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    n_layers = int(json.loads((BF16_DIR / "config.json").read_text())["num_hidden_layers"])
    cfgs = [parse_cfg(s, TAG, n_layers, args.rank_json) for s in args.configs]
    ranges = qwen3_ranges()
    env = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
           "cuda": getattr(torch.version, "cuda", None), "device_name": torch.cuda.get_device_name(dev)}
    sp = out / "settings.json"
    if not sp.exists():
        sp.write_text(json.dumps({
            "configs": args.configs, "kv": args.kv, "ctxs": args.ctxs, "new_tokens": args.new_tokens,
            "kvq_calib": str(args.kvq_calib), "rank_json": str(args.rank_json), "snapshot": not args.no_snapshot,
            "max_entries": args.max_entries, "prompt": "nested_longctx_eval vt item 0", "task_settings": st,
            "device": str(dev), **env, "qwen3_ranges": ranges, "category_rules": CATEGORY_RULES,
            "env_alloc_conf": {k: os.environ.get(k) for k in ("PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")},
            "env_nested": {k: v for k, v in os.environ.items() if k.startswith("NESTED_")},
            "written": now()}, indent=2) + "\n")

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    P = Prompts(tok, st)
    prompts = {ctx: P.get("vt", ctx, 0) for ctx in args.ctxs}
    for ctx, pr in prompts.items():
        log(f"ctx {ctx}: vt item 0 prompt_tokens={pr['prompt_tokens']}")
    app = rec_path.open("a")
    for c in cfgs:
        todo = [(kv, ctx) for kv in args.kv for ctx in args.ctxs if (c["name"], kv, ctx) not in done]
        if not todo:
            log(f"{c['name']}: all done")
            continue
        model, load_info = load_cfg_model(c, dev, log)
        alloc_load = torch.cuda.memory_allocated(dev)
        rsvd_load = torch.cuda.memory_reserved(dev)
        pm = prefill_mlp_info(model, max(args.ctxs))
        log(f"{c['name']}: loaded {c['hist']} alloc {alloc_load / GIB:.3f} rsvd {rsvd_load / GIB:.3f} GiB; "
            f"prefill_mlp installed={pm['installed']} chunk={pm['chunk']}; attn={model.config._attn_implementation}; "
            f"decode_step installed={all('forward' in L.__dict__ for L in model.model.layers)}; {len(todo)} conditions")
        quantizers: dict[str, Any] = {}
        for kv in sorted({kv for kv, _ in todo} - {"bf16"}):
            import kv_quant_sim

            quantizers[kv] = kv_quant_sim.load_quantizer(kv, args.kvq_calib, model)
        M = Marks(torch, dev, False)
        hooks = install_hooks(model, M)
        try:
            for kv, ctx in todo:
                pr = prompts[ctx]
                name = cond_name(c["name"], kv, ctx)
                M.rows, M.step, M.peak_a, M.peak_r, M.at_peak_r, M.label = [], -1, 0, 0, None, ""
                rec: dict[str, Any] = {"cfg": c["name"], "cfg_bits": c["cfg"], "hist": c["hist"], "kv": kv,
                                       "ctx": ctx, "alloc_load": alloc_load, "rsvd_load": rsvd_load,
                                       "load": load_info, "attn_impl": model.config._attn_implementation,
                                       "decode_step_installed": all("forward" in L.__dict__ for L in model.model.layers),
                                       "device": str(dev), **env}
                try:
                    r = run_one(model, tok, pr, dev, kv, quantizers.get(kv), args.new_tokens, M,
                                not args.no_snapshot, args.max_entries, out / "snapshots" / f"{name}.pickle.gz",
                                ranges)
                    rec.update({"ok": True, **r})
                except torch.OutOfMemoryError as e:
                    rec.update({"ok": False, "error": f"OOM: {str(e)[:300]}"})
                    log(f"{name}: OOM")
                rec.update({"peak_alloc": M.peak_a, "peak_rsvd": M.peak_r, "at_peak_rsvd_mark": M.at_peak_r,
                            "n_marks": len(M.rows), "stages": f"stages/{name}.jsonl"})
                with (out / "stages" / f"{name}.jsonl").open("w") as f:
                    for row in M.rows:
                        f.write(json.dumps(row) + "\n")
                app.write(json.dumps({**rec, "t": now()}) + "\n")
                app.flush()
                if rec["ok"]:
                    log(f"{name}: prompt {rec['prompt_tokens']} peak alloc {M.peak_a / GIB:.3f} rsvd "
                        f"{M.peak_r / GIB:.3f} GiB (slack {(M.peak_r - M.peak_a) / GIB:.3f}); "
                        f"mlp chunk engage(est)={rec['prefill_mlp'].get('would_engage')}; "
                        f"snapshot={'ok' if rec['snapshot'] else rec['snapshot_error']}; {rec['total_s']:.2f}s")
                M.rows = []
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
        finally:
            for h in hooks:
                h.remove()
        del model, quantizers
        gc.collect()
        torch.cuda.empty_cache()
    app.close()
    return cmd_summarize(args)


# ---------------------------------------------------------------- summarize: stage marks


def kind_of(label: str) -> str:
    """s0/L3/attn -> prefill/attn; s1/... -> decode1/...; s>=2 -> decode; kvq; gen; end."""
    if not label:
        return "none"
    if not label.startswith("s"):
        return label
    parts = label.split("/")
    try:
        s = int(parts[0][1:])
    except ValueError:
        return label
    if s >= 2:
        return "decode"
    phase = "prefill" if s == 0 else "decode1"
    return f"{phase}/{parts[-1]}"


def layer_of(label: str) -> int | None:
    for p in label.split("/"):
        if p.startswith("L") and p[1:].isdigit():
            return int(p[1:])
    return None


def stage_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    growth = []
    for k in range(1, len(rows)):
        p, c = rows[k - 1], rows[k]
        top = max(c["peak_rsvd"], c["rsvd"])
        d = top - p["rsvd"]
        if d > 0:
            growth.append({"label": p["label"], "kind": kind_of(p["label"]), "bytes": d, "alloc_at": c["peak_alloc"],
                           "rsvd_after": top, "until": c["where"]})
    by_kind: dict[str, dict[str, Any]] = {}
    for g in growth:
        b = by_kind.setdefault(g["kind"], {"bytes": 0, "n": 0, "layers": []})
        b["bytes"] += g["bytes"]
        b["n"] += 1
        L = layer_of(g["label"])
        if L is not None:
            b["layers"].append(L)
    for b in by_kind.values():
        ls = b.pop("layers")
        b["layer_range"] = [min(ls), max(ls)] if ls else None
    # transients of pre/post pairs: max over the pair of peak alloc - alloc at pre
    trans: dict[str, int] = defaultdict(int)
    open_: dict[str, int] = {}
    run_peak: dict[str, int] = {}
    for k, r in enumerate(rows):
        for key in list(run_peak):
            run_peak[key] = max(run_peak[key], r["peak_alloc"])
        w = r["where"]
        if w.endswith("/pre"):
            base = w[:-4]
            open_[base] = k
            run_peak[base] = 0
        elif w.endswith("/post"):
            base = w[:-5]
            if base in open_:
                a = rows[open_.pop(base)]["alloc"]
                pk = run_peak.pop(base)
                parts = base.split("/")
                mod = "layer" if layer_of(parts[-1]) is not None else parts[-1]
                kd = kind_of(f"{parts[0]}/{mod}") if parts[0].startswith("s") else base
                trans[kd] = max(trans[kd], pk - a)
    frag = max(rows, key=lambda r: r["rsvd"] - r["alloc"]) if rows else None
    return {"growth": growth, "growth_by_kind": by_kind, "transient": dict(trans),
            "max_slack_mark": {"where": frag["where"], "slack": frag["rsvd"] - frag["alloc"], "alloc": frag["alloc"],
                               "rsvd": frag["rsvd"]} if frag else None}


# ---------------------------------------------------------------- summarize: trace replay


class Classifier:
    def __init__(self, ranges: dict[str, list]) -> None:
        self.ranges = ranges
        self.memo: dict[tuple, str] = {}

    def frame_cat(self, fn: str, line: int, name: str) -> str | None:
        for cat, suf, func, _ in CATEGORY_RULES:
            if not fn.endswith(suf):
                continue
            if func is None:
                return cat
            if "." in func:
                rg = self.ranges.get(func)
                if rg and fn.endswith(rg[0]) and rg[1] <= line <= rg[2]:
                    return cat
            elif name == func:
                return cat
        return None

    def __call__(self, frames: list[dict[str, Any]]) -> str:
        key = tuple((f.get("filename", ""), int(f.get("line", 0)), f.get("name", "")) for f in frames)
        c = self.memo.get(key)
        if c is None:
            c = "other"
            for fn, line, name in key:
                fc = self.frame_cat(fn, line, name)
                if fc is not None:
                    c = fc
                    break
            self.memo[key] = c
        return c


def stack_key(frames: list[dict[str, Any]], n: int = 5) -> str:
    out = []
    for f in frames:
        fn = f.get("filename", "")
        if "/site-packages/torch/" in fn:
            continue
        out.append(f"{Path(fn).name}:{f.get('line', 0)}:{f.get('name', '')}")
        if len(out) >= n:
            break
    return " < ".join(out) if out else "(no python frames)"


def bin_of(size: int) -> str:
    for lo, hi, nm in BINS:
        if lo <= size < hi:
            return nm
    return BINS[-1][2]


class Replay:
    def __init__(self, snap: dict[str, Any], rows: list[dict[str, Any]], ranges: dict[str, list]) -> None:
        ap = snap.get("alloc_profile", {})
        self.dev = int(ap.get("device_index", 0))
        tr = snap.get("device_traces", [])
        self.dt = tr[self.dev] if self.dev < len(tr) else []
        self.start = ap.get("start_segments") or []
        self.rows = rows
        self.cls = Classifier(ranges)
        self.labels = self._labels()
        never_freed: dict[int, int] = {}  # addr -> index of the alloc entry still alive at trace end
        for i, e in enumerate(self.dt):
            if e.get("action") == "alloc":
                never_freed[int(e.get("addr", 0))] = i
            elif e.get("action") == "free_completed":
                never_freed.pop(int(e.get("addr", 0)), None)
        self.persist = {i for i in never_freed.values() if self.labels[i].startswith("s")}

    def _labels(self) -> list[str]:
        """Stage label per trace entry: user_metadata, else last mark with t_us <= time_us; segment events take the
        label of the next alloc."""
        n = len(self.dt)
        lab = [""] * n
        marks = [(r["t_us"], r["label"]) for r in self.rows]
        mi = 0
        for i, e in enumerate(self.dt):
            m = e.get("user_metadata")
            if m:
                lab[i] = m
                continue
            t = e.get("time_us")
            if t is not None and marks:
                while mi + 1 < len(marks) and marks[mi + 1][0] <= t:
                    mi += 1
                lab[i] = marks[mi][1] if marks[mi][0] <= t else "gen"
        nxt = ""
        for i in range(n - 1, -1, -1):
            if self.dt[i].get("action") == "alloc":
                nxt = lab[i]
            elif self.dt[i].get("action") in ("segment_alloc", "segment_free") and not self.dt[i].get("user_metadata"):
                lab[i] = nxt or lab[i]
        return lab

    def run(self, stop: int | None = None) -> dict[str, Any]:
        pre_live: dict[int, int] = {}
        segs: dict[int, int] = {}
        for s in self.start:
            segs[int(s["address"])] = int(s["total_size"])
            for b in s.get("blocks", []):
                if b.get("state") in ("active_allocated", "active_awaiting_free"):
                    pre_live[int(b["address"])] = int(b["size"])
        a0 = sum(pre_live.values())
        r0 = sum(segs.values())
        alloc, rsvd = a0, r0
        live: dict[int, tuple[int, str, int]] = {}  # addr -> (size, cat, entry index)
        cat_live: dict[str, int] = defaultdict(int)
        cat_live["resident"] = a0
        cat_peak: dict[str, int] = defaultdict(int)
        cat_peak["resident"] = a0
        pk_a, pk_a_i, pk_r, pk_r_i = alloc, -1, rsvd, -1
        seg_events = []
        unknown_free = 0
        end = len(self.dt) if stop is None else stop + 1
        for i in range(end):
            e = self.dt[i]
            act = e.get("action")
            size = int(e.get("size", 0))
            addr = int(e.get("addr", 0))
            if act == "alloc":
                c = self.cls(e.get("frames") or [])
                if i in self.persist and c != "kv_cache":
                    c = "persistent"
                live[addr] = (size, c, i)
                alloc += size
                cat_live[c] += size
                if cat_live[c] > cat_peak[c]:
                    cat_peak[c] = cat_live[c]
                if alloc > pk_a:
                    pk_a, pk_a_i = alloc, i
            elif act == "free_completed":
                alloc -= size
                if addr in live:
                    sz, c, _ = live.pop(addr)
                    cat_live[c] -= sz
                elif addr in pre_live:
                    cat_live["resident"] -= pre_live.pop(addr)
                else:
                    unknown_free += size
                    cat_live["resident"] -= size
            elif act == "segment_alloc":
                rsvd += size
                segs[addr] = size
                seg_events.append({"i": i, "label": self.labels[i], "kind": kind_of(self.labels[i]), "bytes": size,
                                   "alloc_at": alloc, "rsvd_after": rsvd})
                if rsvd > pk_r:
                    pk_r, pk_r_i = rsvd, i
            elif act == "segment_free":
                rsvd -= size
                segs.pop(addr, None)
                seg_events.append({"i": i, "label": self.labels[i], "kind": kind_of(self.labels[i]), "bytes": -size,
                                   "alloc_at": alloc, "rsvd_after": rsvd})
        return {"a0": a0, "r0": r0, "alloc": alloc, "rsvd": rsvd, "live": live, "pre_live": pre_live, "segs": segs,
                "cat_live": dict(cat_live), "cat_peak": dict(cat_peak), "pk_a": pk_a, "pk_a_i": pk_a_i,
                "pk_r": pk_r, "pk_r_i": pk_r_i, "seg_events": seg_events, "unknown_free": unknown_free}

    def segment_table(self, st: dict[str, Any]) -> dict[str, Any]:
        blocks: list[tuple[int, int, str]] = [(a, s, "resident") for a, s in st["pre_live"].items()]
        blocks += [(a, s, c) for a, (s, c, _) in st["live"].items()]
        blocks.sort()
        seg_list = sorted(st["segs"].items())
        out_segs = []
        free_bins: dict[str, list[int]] = {nm: [0, 0] for _, _, nm in BINS}
        seg_bins: dict[str, list[int]] = {nm: [0, 0] for _, _, nm in BINS}
        j = 0
        for sa, ss in seg_list:
            se = sa + ss
            while j < len(blocks) and blocks[j][0] < sa:
                j += 1
            k = j
            cur = sa
            active = 0
            largest = 0
            cats: dict[str, int] = defaultdict(int)
            while k < len(blocks) and blocks[k][0] < se:
                ba, bs, bc = blocks[k]
                if ba > cur:
                    gap = ba - cur
                    largest = max(largest, gap)
                    free_bins[bin_of(gap)][0] += gap
                    free_bins[bin_of(gap)][1] += 1
                active += bs
                cats[bc] += bs
                cur = max(cur, ba + bs)
                k += 1
            if se > cur:
                gap = se - cur
                largest = max(largest, gap)
                free_bins[bin_of(gap)][0] += gap
                free_bins[bin_of(gap)][1] += 1
            seg_bins[bin_of(ss)][0] += ss
            seg_bins[bin_of(ss)][1] += 1
            out_segs.append({"addr": sa, "size": ss, "active": active, "inactive": ss - active,
                             "largest_free": largest, "cats": dict(cats)})
        out_segs.sort(key=lambda s: -s["inactive"])
        return {"n_segments": len(seg_list), "total": sum(s for _, s in seg_list),
                "active": sum(s["active"] for s in out_segs), "inactive": sum(s["inactive"] for s in out_segs),
                "largest_free": max((s["largest_free"] for s in out_segs), default=0),
                "segment_size_bins": seg_bins, "free_block_bins": free_bins, "top_segments": out_segs[:15]}

    def analyze(self) -> dict[str, Any]:
        full = self.run()
        res: dict[str, Any] = {"trace_len": len(self.dt), "a0": full["a0"], "r0": full["r0"],
                               "peak_alloc": full["pk_a"], "peak_rsvd": full["pk_r"], "cat_peak": full["cat_peak"],
                               "unknown_free": full["unknown_free"]}
        # growth of reserved by stage kind
        gk: dict[str, dict[str, Any]] = {}
        for ev in full["seg_events"]:
            g = gk.setdefault(ev["kind"], {"bytes": 0, "n": 0, "layers": []})
            g["bytes"] += ev["bytes"]
            g["n"] += 1
            L = layer_of(ev["label"])
            if L is not None:
                g["layers"].append(L)
        for g in gk.values():
            ls = g.pop("layers")
            g["layer_range"] = [min(ls), max(ls)] if ls else None
        res["seg_growth_by_kind"] = gk
        res["seg_events"] = full["seg_events"]
        # peak reserved: state after the alloc that needed the peak segment
        i_r = full["pk_r_i"]
        if i_r >= 0:
            j = i_r
            for k in range(i_r + 1, len(self.dt)):
                a = self.dt[k].get("action")
                if a == "alloc":
                    j = k
                    break
                if a in ("segment_alloc", "segment_free"):
                    break
            st = self.run(j)
            res["at_peak_rsvd"] = {"i": j, "label": self.labels[j], "alloc": st["alloc"], "rsvd": st["rsvd"],
                                   **self.segment_table(st)}
        else:  # no segment growth during generation: the start state
            st = self.run(-1)
            res["at_peak_rsvd"] = {"i": -1, "label": "start", "alloc": st["alloc"], "rsvd": st["rsvd"],
                                   **self.segment_table(st)}
        # peak alloc: live bytes by category, top unclassified stacks
        i_a = full["pk_a_i"]
        st = self.run(i_a) if i_a >= 0 else self.run(-1)
        cats = dict(st["cat_live"])
        other_stacks: dict[str, int] = defaultdict(int)
        if cats.get("other", 0) > 0:
            for _, (sz, c, idx) in st["live"].items():
                if c == "other":
                    other_stacks[stack_key(self.dt[idx].get("frames") or [])] += sz
        res["at_peak_alloc"] = {"i": i_a, "label": self.labels[i_a] if i_a >= 0 else "start", "alloc": st["alloc"],
                                "rsvd": st["rsvd"], "cats": cats,
                                "other_top": sorted(other_stacks.items(), key=lambda kv: -kv[1])[:8]}
        mlp_frames = any(any(str(f.get("filename", "")).endswith("prefill_mlp.py") and f.get("name") == "chunked"
                             for f in (e.get("frames") or []))
                         for e in self.dt if e.get("action") == "alloc")  # the fwd wrapper alone = stock path
        res["prefill_mlp_in_trace"] = mlp_frames
        return res


# ---------------------------------------------------------------- summarize


def fit(xs: list[float], ys: list[float]) -> dict[str, Any] | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)) / ss if ss > 0 else 1.0
    top = a + b * max(xs)
    span = b * (max(xs) - min(xs))
    if abs(top) < 1e-9:
        cls = "zero"
    elif abs(span) < 0.1 * abs(top):
        cls = "fixed"
    elif abs(a) < 0.25 * abs(top):
        cls = "proportional"
    else:
        cls = "mixed"
    return {"slope_mib_per_tok": b, "intercept_mib": a, "r2": r2, "class": cls}


def g2(b: float | int | None) -> str:
    return "-" if b is None else f"{b / GIB:.2f}"


def m2(b: float | int | None) -> str:
    return "-" if b is None else f"{b / MIB:.2f}"


def cmd_summarize(args) -> int:
    out: Path = args.out_dir
    recs = read_records(out / "records.jsonl")
    if not recs:
        print(f"[error] no records in {out}")
        return 1
    stt = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    ranges = stt.get("qwen3_ranges")
    rows_out = []
    for key in sorted(recs, key=lambda k: (k[0], k[1], k[2])):
        r = recs[key]
        item: dict[str, Any] = {"cfg": r["cfg"], "kv": r["kv"], "ctx": r["ctx"], "ok": r.get("ok", False),
                                "prompt_tokens": r.get("prompt_tokens"), "peak_alloc": r.get("peak_alloc"),
                                "peak_rsvd": r.get("peak_rsvd"), "alloc_gen_start": r.get("alloc_gen_start"),
                                "kv_bytes": r.get("kv_bytes"), "alloc_load": r.get("alloc_load"),
                                "at_peak_rsvd_mark": r.get("at_peak_rsvd_mark"),
                                "prefill_mlp": r.get("prefill_mlp"), "error": r.get("error"),
                                "snapshot_error": r.get("snapshot_error"), "trace_wrapped": r.get("trace_wrapped")}
        sp = out / r.get("stages", f"stages/{cond_name(r['cfg'], r['kv'], r['ctx'])}.jsonl")
        rows = [json.loads(x) for x in sp.read_text().splitlines() if x.strip()] if sp.exists() else []
        if rows:
            item["stages"] = stage_analysis(rows)
        snp = r.get("snapshot")
        if r.get("ok") and snp and Path(snp).exists():
            try:
                with gzip.open(snp, "rb") as f:
                    snap = pickle.load(f)
                rg = ranges or snap.get("alloc_profile", {}).get("qwen3_ranges")
                if rg is None:
                    rg = qwen3_ranges()
                rp = Replay(snap, rows, rg)
                item["replay"] = rp.analyze()
                del snap, rp
            except Exception as e:  # noqa: BLE001
                item["replay_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows_out.append(item)
        print(f"[summ] {r['cfg']} {r['kv']} {r['ctx']}: {'replay' if 'replay' in item else 'stages only'}",
              flush=True)

    # per-condition category peaks (replay) or stage transients
    def cat_peaks(it: dict[str, Any]) -> tuple[dict[str, int], str]:
        if "replay" in it:
            cp = dict(it["replay"]["cat_peak"])
            return cp, "trace"
        st = it.get("stages", {}).get("transient", {})
        cp = {"resident": it.get("alloc_gen_start") or 0, "kv_cache": it.get("kv_bytes") or 0}
        for k, v in st.items():
            cp[f"stage:{k}"] = v
        return cp, "stages"

    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for it in rows_out:
        if it["ok"]:
            groups[(it["cfg"], it["kv"])].append(it)
    fits = []
    prealloc = []
    for (cfg, kv), its in sorted(groups.items()):
        its.sort(key=lambda x: x["ctx"])
        cps = [cat_peaks(it) for it in its]
        names = sorted({k for cp, _ in cps for k in cp})
        xs = [float(it["prompt_tokens"]) for it in its]
        for nm in names:
            ys = [cp.get(nm, 0) / MIB for cp, _ in cps]
            f = fit(xs, ys)
            fits.append({"cfg": cfg, "kv": kv, "cat": nm, "src": cps[-1][1], "ctxs": [it["ctx"] for it in its],
                         "mib": ys, "fit": f})
        it, (cp, src) = its[-1], cps[-1]
        if src == "trace":
            trans = {k: v for k, v in cp.items() if k in TRANSIENT}
            resident = it["replay"]["a0"]
            kvb = cp.get("kv_cache", it.get("kv_bytes") or 0)
        else:
            st = it.get("stages", {}).get("transient", {})
            pick = {"attn": 0, "mlp": 0, "lm_head": 0, "kvq": 0}
            for k, v in st.items():
                tail = k.split("/")[-1]
                if tail in pick:
                    pick[tail] = max(pick[tail], v)
            trans = {f"stage:{k}": v for k, v in pick.items()}
            resident = it.get("alloc_gen_start") or 0
            kvb = it.get("kv_bytes") or 0
        total = resident + kvb + sum(trans.values())
        prealloc.append({"cfg": cfg, "kv": kv, "ctx": it["ctx"], "prompt_tokens": it["prompt_tokens"], "src": src,
                         "resident": resident, "kv_bytes": kvb, "transient": trans, "sum": total,
                         "peak_alloc": it["peak_alloc"], "peak_rsvd": it["peak_rsvd"]})

    M = {"written": now(), "settings": {k: stt.get(k) for k in ("configs", "kv", "ctxs", "new_tokens", "torch", "hip",
                                                                  "device_name", "snapshot")},
         "category_rules": [list(x) for x in CATEGORY_RULES], "conditions": rows_out, "fits": fits,
         "prealloc": prealloc}
    for it in rows_out:  # keep summary.json small: drop per-event lists
        if "replay" in it:
            it["replay"]["seg_events"] = sorted(it["replay"]["seg_events"], key=lambda x: -x["bytes"])[:30]
        if "stages" in it:
            g = it["stages"]["growth"]
            it["stages"]["growth"] = sorted(g, key=lambda x: -x["bytes"])[:30]
    (out / "summary.json").write_text(json.dumps(M, indent=1, default=str) + "\n")
    (out / "summary.md").write_text(render_md(M))
    print(f"[summ] wrote {out / 'summary.md'}")
    return 0


def render_md(M: dict[str, Any]) -> str:
    L: list[str] = []
    s = M["settings"]
    L.append("# Allocator slack profile (reserved - allocated)\n")
    L.append(f"torch {s.get('torch')} hip {s.get('hip')} {s.get('device_name')}; configs {s.get('configs')} kv "
             f"{s.get('kv')} ctxs {s.get('ctxs')} new_tokens {s.get('new_tokens')}. GiB unless marked MiB.\n")
    conds = M["conditions"]
    L.append("## Conditions\n")
    L.append("| cfg | kv | ctx | prompt | gen-start alloc | peak alloc | peak rsvd | slack | KV | mlp chunk (est / trace) "
             "| src | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for it in conds:
        rp = it.get("replay")
        pm = it.get("prefill_mlp") or {}
        note = it.get("error") or it.get("snapshot_error") or it.get("replay_error") or ""
        if it.get("trace_wrapped"):
            note = (note + " trace ring wrapped (raise --max-entries)").strip()
        slack = (it["peak_rsvd"] - it["peak_alloc"]) if it.get("peak_rsvd") is not None and it.get("peak_alloc") \
            is not None else None
        L.append(f"| {it['cfg']} | {it['kv']} | {it['ctx']} | {it.get('prompt_tokens')} | {g2(it.get('alloc_gen_start'))} "
                 f"| {g2(it.get('peak_alloc'))} | {g2(it.get('peak_rsvd'))} | {g2(slack)} | {g2(it.get('kv_bytes'))} | "
                 f"{pm.get('would_engage')} / {rp.get('prefill_mlp_in_trace') if rp else '-'} | "
                 f"{'trace' if rp else 'stages'} | {note[:80]} |")
    L.append("")

    L.append("## (a) Reserved growth by stage\n")
    L.append("Stage kinds: prefill/{model,attn,mlp,layer,lm_head} (layer = in the decoder layer outside attn/mlp; "
             "model = embedding, rope, between layers, after lm_head), kvq, gen (generate between forwards), "
             "decode1/* (first decode step), decode (later steps). Trace = segment_alloc events labeled by stage; "
             "stages = reserved increase between consecutive marks.\n")
    for it in conds:
        if not it["ok"]:
            continue
        rp, st = it.get("replay"), it.get("stages")
        src = rp["seg_growth_by_kind"] if rp else (st or {}).get("growth_by_kind", {})
        parts = [f"{k} {g2(v['bytes'])}" + (f" (L{v['layer_range'][0]}-{v['layer_range'][1]}, n={v['n']})"
                                             if v.get("layer_range") else f" (n={v['n']})")
                 for k, v in sorted(src.items(), key=lambda kv: -kv[1]["bytes"]) if v["bytes"]]
        ms = (st or {}).get("max_slack_mark")
        at_r = rp.get("at_peak_rsvd") if rp else None
        tail = ""
        if at_r:
            tail = f"; at peak rsvd ({at_r['label']}): slack {g2(at_r['rsvd'] - at_r['alloc'])}"
        if ms:
            tail += f"; max slack at a mark {g2(ms['slack'])} at {ms['where']}"
        L.append(f"- {it['cfg']} {it['kv']} ctx {it['ctx']}: growth {', '.join(parts) or 'none'}{tail}")
    L.append("")
    L.append("Largest single growths (top 8 per condition; alloc at that moment):\n")
    for it in conds:
        if not it["ok"]:
            continue
        rp = it.get("replay")
        evs = sorted(rp["seg_events"], key=lambda e: -e["bytes"])[:8] if rp and "seg_events" in rp else None
        if evs is None:
            evs = [{"label": g["label"], "bytes": g["bytes"], "alloc_at": g["alloc_at"]}
                   for g in (it.get("stages") or {}).get("growth", [])[:8]]
        L.append(f"- {it['cfg']} {it['kv']} ctx {it['ctx']}: " + "; ".join(
            f"{e['label']} +{m2(e['bytes'])} MiB @ alloc {g2(e['alloc_at'])}" for e in evs))
    L.append("")

    L.append("## (b) Segments at peak reserved (trace only)\n")
    L.append("| cfg | kv | ctx | stage | alloc | rsvd | segments | active | inactive | largest free | inactive by free-block "
             "size (MiB / count) | segment sizes (count) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for it in conds:
        at = (it.get("replay") or {}).get("at_peak_rsvd")
        if not at:
            continue
        fb = ", ".join(f"{k}: {m2(v[0])}/{v[1]}" for k, v in at["free_block_bins"].items() if v[1])
        sb = ", ".join(f"{k}: {v[1]}" for k, v in at["segment_size_bins"].items() if v[1])
        L.append(f"| {it['cfg']} | {it['kv']} | {it['ctx']} | {at['label']} | {g2(at['alloc'])} | {g2(at['rsvd'])} | "
                 f"{at['n_segments']} | {g2(at['active'])} | {g2(at['inactive'])} | {m2(at['largest_free'])} MiB | "
                 f"{fb} | {sb} |")
    L.append("")
    L.append("Top segments by inactive bytes at peak reserved, longest ctx per (cfg, kv) (MiB: size / active / inactive / "
             "largest free; live categories):\n")
    last: dict[tuple, dict[str, Any]] = {}
    for it in conds:
        if (it.get("replay") or {}).get("at_peak_rsvd"):
            last[(it["cfg"], it["kv"])] = it
    for (cfg, kv), it in sorted(last.items()):
        L.append(f"- {cfg} {kv} ctx {it['ctx']}:")
        for sg in it["replay"]["at_peak_rsvd"]["top_segments"][:10]:
            cats = ", ".join(f"{k} {m2(v)}" for k, v in sorted(sg["cats"].items(), key=lambda kv: -kv[1]))
            L.append(f"  - {m2(sg['size'])} / {m2(sg['active'])} / {m2(sg['inactive'])} / {m2(sg['largest_free'])}; "
                     f"{cats or 'empty'}")
    L.append("")

    L.append("## (c) Live bytes by category at peak allocated (trace only, MiB)\n")
    L.append("Category rules (allocation stack scanned innermost -> outermost; first frame matching a rule; blocks "
             "alive at generation start = resident; allocated in a forward, not KV, alive after generate = "
             "persistent):\n")
    L.append("| category | file | function / method | note |")
    L.append("|---|---|---|---|")
    for cat, suf, fn, note in M["category_rules"]:
        L.append(f"| {cat} | {suf} | {fn or '*'} | {note} |")
    L.append("")
    L.append("| cfg | kv | ctx | stage | alloc | " + " | ".join(CATEGORIES) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(CATEGORIES))
    for it in conds:
        at = (it.get("replay") or {}).get("at_peak_alloc")
        if not at:
            continue
        L.append(f"| {it['cfg']} | {it['kv']} | {it['ctx']} | {at['label']} | {g2(at['alloc'])} | "
                 + " | ".join(m2(at["cats"].get(c, 0)) for c in CATEGORIES) + " |")
    for it in conds:
        at = (it.get("replay") or {}).get("at_peak_alloc")
        if at and at["other_top"] and at["cats"].get("other", 0) > 64 * MIB:
            L.append(f"\nUnclassified at peak alloc, {it['cfg']} {it['kv']} ctx {it['ctx']}:")
            for k, v in at["other_top"]:
                L.append(f"- {m2(v)} MiB: {k}")
    L.append("")

    L.append("## (d) Per-category peak vs prompt length (MiB; fit over prompt tokens)\n")
    L.append("Peak = most bytes of that category alive at once (trace). Without a trace: stage:<kind> = largest "
             "(peak alloc in a pre/post pair - alloc at pre). Class: fixed (change over the range < 10% of the value "
             "at the longest), proportional (|intercept| < 25%), mixed.\n")
    by_g: dict[tuple, list] = defaultdict(list)
    for f in M["fits"]:
        by_g[(f["cfg"], f["kv"])].append(f)
    for (cfg, kv), fs in sorted(by_g.items()):
        ctxs = fs[0]["ctxs"]
        L.append(f"### {cfg} {kv} ({fs[0]['src']})\n")
        L.append("| category | " + " | ".join(str(c) for c in ctxs) + " | MiB/tok | intercept MiB | r2 | class |")
        L.append("|---|" + "---|" * len(ctxs) + "---|---|---|---|")
        for f in fs:
            ft = f["fit"]
            L.append(f"| {f['cat']} | " + " | ".join(f"{y:.2f}" for y in f["mib"]) + " | "
                     + (f"{ft['slope_mib_per_tok']:.5f} | {ft['intercept_mib']:.2f} | {ft['r2']:.3f} | {ft['class']} |"
                        if ft else "- | - | - | - |"))
        L.append("")

    L.append("## (e) Preallocatable buffers at the longest recorded ctx (GiB)\n")
    L.append("sum = resident (weights etc. alive at generation start) + KV (prompt + new tokens) + per-category "
             "transient maxima (each category its own buffer, sized by its own peak). Lower-bound estimate for an "
             "allocator without fragmentation, next to the measured peaks.\n")
    L.append("| cfg | kv | ctx | src | resident | KV | transients | sum | peak alloc | peak rsvd | rsvd - sum |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for p in M["prealloc"]:
        tr = ", ".join(f"{k} {m2(v)}M" for k, v in sorted(p["transient"].items(), key=lambda kv: -kv[1]) if v)
        L.append(f"| {p['cfg']} | {p['kv']} | {p['ctx']} | {p['src']} | {g2(p['resident'])} | {g2(p['kv_bytes'])} | "
                 f"{tr} | {g2(p['sum'])} | {g2(p['peak_alloc'])} | {g2(p['peak_rsvd'])} | "
                 f"{g2((p['peak_rsvd'] or 0) - p['sum'])} |")
    L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--configs", nargs="+", default=["fixed8", "fixed4"], help="fixed8 | fixed4 | order:K | bits:<36>")
    p.add_argument("--kv", nargs="+", default=["bf16", "nuq4-o1"], help="bf16 (no KV quantization) or a kv_quant_sim spec")
    p.add_argument("--ctxs", type=int, nargs="+", default=[4096, 8192, 16384, 24576, 32768])
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--kvq-calib", type=Path, default=DEFAULT_CALIB)
    p.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    p.add_argument("--no-snapshot", action="store_true")
    p.add_argument("--max-entries", type=int, default=1_000_000, help="allocator history ring size")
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
