#!/usr/bin/env python3
"""Next-token KL at decode positions for KV-cache quantization (simulated) and weight demotion.

One reference: nested MatGPTQ-843 with all layers at 8 bit and exact (fp16) KV. For each context
length, --docs sequences of exactly ctx tokens (consecutive held-out Fineweb-Edu docs joined with
"\\n\\n"); prefix = first ctx-cont tokens, continuation = last cont tokens.

Per (weight config k, ctx, doc):
  1. exact prefill of the prefix through model.model into a PreallocCache; lm_head only on the last
     prefix position -> logits for continuation token 0 (in the target design this position is
     produced by the prefill pass, so KV quantization never affects it);
  2. teacher-force cont[:-1] over the cache -> logits for continuation tokens 1..cont-1
     (--forced-mode multi: one forward of all of them; single: one token per forward = decode path);
  3. KV specs (k=0: every --kvq-specs; k in --combo-ks: --combo-spec only): restore the exact prefix
     K/V, crop the cache to the prefix, quantize_cache_(cache, n_prefix), redo step 2. The
     continuation tokens' own K/V stay fp16.
Metrics vs the reference logits of the same (ctx, doc): mean KL(ref || cur) over all cont positions
("kl") and over decode positions 1.. only ("kl_dec"), mean NLL of the true tokens, top-1 agreement.

Weight config k = first k layers of demote_order (--rank-json) at 4 bit, rest 8; one model, k
ascending (demotion is one-way).

Subcommand `selfcheck`: multi vs single forced mode on one 2k doc (32 cont tokens) at all-8-bit.
"""

from __future__ import annotations

import argparse
import bisect
import gc
import glob
import json
import math
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kv_quant_sim as kvq  # noqa: E402

QUANT = REPO / "quantized"
BF16_DIR = QUANT / "Qwen3-8B-BF16"
CKPT_843 = QUANT / "Qwen3-8B-MatGPTQ-843"
PARQUET_DIR = Path("/home/r97002way/llm-data/raw/fineweb-edu/sample/10BT")
RANK_JSON = ROOT / "results" / "layer_rank_matgptq843_8to4.json"
KL_ROWS = 64  # positions per float32 log-softmax chunk
T_START = time.perf_counter()


def log(msg: str) -> None:
    print(f"[kvq-kl {datetime.now().strftime('%H:%M:%S')} +{time.perf_counter() - T_START:8.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data


class DocStream:
    """Held-out half of the Fineweb-Edu rows shuffled by seed (same row order as
    build_nested_layer_rank.heldout_samples), yielding (row, text); skips `skip` rows and empty docs."""

    def __init__(self, parquet_dir: Path, seed: int, skip: set[int]) -> None:
        import numpy as np
        import pyarrow.parquet as pq

        paths = sorted(glob.glob(str(parquet_dir / "*.parquet")))
        if not paths:
            raise SystemExit(f"[error] no *.parquet in {parquet_dir}")
        self.files = [pq.ParquetFile(p) for p in paths]
        self.starts, self.groups, off = [], [], 0
        for fi, pf in enumerate(self.files):
            for gi in range(pf.metadata.num_row_groups):
                self.starts.append(off)
                self.groups.append((fi, gi))
                off += pf.metadata.row_group(gi).num_rows
        self.lo = off // 2
        self.order = np.random.default_rng(seed).permutation(off - self.lo)
        self.pos = 0
        self.skip = skip
        self._rg: OrderedDict[tuple[int, int], Any] = OrderedDict()

    def _text(self, row: int) -> str:
        k = bisect.bisect_right(self.starts, row) - 1
        key = self.groups[k]
        col = self._rg.get(key)
        if col is None:
            fi, gi = key
            col = self.files[fi].read_row_group(gi, columns=["text"]).column("text")
            self._rg[key] = col
            if len(self._rg) > 8:
                self._rg.popitem(last=False)
        return col[row - self.starts[k]].as_py() or ""

    def next(self) -> tuple[int, str]:
        while self.pos < len(self.order):
            row = self.lo + int(self.order[self.pos])
            self.pos += 1
            if row in self.skip:
                continue
            text = self._text(row)
            if text.strip():
                return row, text
        raise SystemExit("[error] held-out doc stream exhausted")


def build_sequence(tok, stream: DocStream, ctx: int) -> tuple[list[int], list[int]]:
    texts: list[str] = []
    rows: list[int] = []
    est = 0
    while True:
        row, text = stream.next()
        texts.append(text)
        rows.append(row)
        est += len(tok(text, add_special_tokens=False)["input_ids"]) + 1
        if est >= ctx:
            ids = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
            if len(ids) >= ctx:
                return ids[:ctx], rows
            est = len(ids)


def build_sequences(tok, parquet_dir: Path, seed: int, skip: set[int], ctxs: list[int], n_docs: int):
    stream = DocStream(parquet_dir, seed, skip)
    seqs: dict[int, list[list[int]]] = {}
    rows: dict[int, list[list[int]]] = {}
    for ctx in ctxs:
        seqs[ctx], rows[ctx] = [], []
        for _ in range(n_docs):
            s, r = build_sequence(tok, stream, ctx)
            seqs[ctx].append(s)
            rows[ctx].append(r)
        log(f"data ctx={ctx}: {n_docs} sequences from {sum(len(r) for r in rows[ctx])} docs")
    return seqs, rows


# ---------------------------------------------------------------- cache helpers


def crop_cache(cache, n: int) -> None:
    for layer in cache.layers:
        if getattr(layer, "kb", None) is not None:
            if n > layer.length:
                raise RuntimeError(f"crop to {n} > length {layer.length}")
            layer.length = n
            layer.keys = layer.kb[:, :, :n]
            layer.values = layer.vb[:, :, :n]
        else:
            cur = layer.get_seq_length()
            if cur > n:
                layer.crop(n - cur)


class Backup:
    """Copy of the prefix K/V of every layer (GPU if it fits with --backup-margin-gib left, else CPU)."""

    def __init__(self, cache, n: int, where: str, margin_gib: float, dev) -> None:
        l0 = cache.layers[0]
        B, H, _, D = l0.kb.shape
        dt = l0.kb.dtype
        L = len(cache.layers)
        need = 2 * L * B * H * n * D * torch.finfo(dt).bits // 8
        if where == "auto":
            free, _ = torch.cuda.mem_get_info(dev)
            where = "gpu" if free - need > margin_gib * 2**30 else "cpu"
        self.buf = None
        if where == "gpu":
            try:
                self.buf = torch.empty((L, 2, B, H, n, D), dtype=dt, device=dev)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                where = "cpu"
        if self.buf is None:
            try:
                self.buf = torch.empty((L, 2, B, H, n, D), dtype=dt, pin_memory=True)
            except RuntimeError:
                self.buf = torch.empty((L, 2, B, H, n, D), dtype=dt)
        self.where, self.n, self.gib = where, n, need / 2**30

    def save(self, cache) -> None:
        for li, layer in enumerate(cache.layers):
            self.buf[li, 0].copy_(layer.kb[:, :, : self.n], non_blocking=True)
            self.buf[li, 1].copy_(layer.vb[:, :, : self.n], non_blocking=True)
        torch.cuda.synchronize()

    def restore(self, cache) -> None:
        for li, layer in enumerate(cache.layers):
            layer.kb[:, :, : self.n].copy_(self.buf[li, 0], non_blocking=True)
            layer.vb[:, :, : self.n].copy_(self.buf[li, 1], non_blocking=True)
        torch.cuda.synchronize()


# ---------------------------------------------------------------- forward


def prefill(model, cache, ids: torch.Tensor) -> torch.Tensor:
    """ids [n] -> fp16 logits [1, V] of the last position; cache holds the n prefix tokens."""
    h = model.model(input_ids=ids[None], past_key_values=cache, use_cache=True).last_hidden_state
    out = model.lm_head(h[0, -1:])
    del h
    return out


def forced(model, cache, inp: torch.Tensor, mode: str) -> torch.Tensor:
    """Teacher-force inp [m] over the cache -> fp16 logits [m, V] (row j predicts the token after inp[j])."""
    if inp.numel() == 0:
        return torch.empty((0, model.lm_head.out_features), dtype=torch.float16, device=inp.device)
    if mode == "multi":
        h = model.model(input_ids=inp[None], past_key_values=cache, use_cache=True).last_hidden_state[0]
        out = model.lm_head(h)
        del h
        return out
    rows = []
    for j in range(inp.numel()):
        h = model.model(input_ids=inp[j : j + 1][None], past_key_values=cache, use_cache=True).last_hidden_state
        rows.append(model.lm_head(h[0, -1:]))
    return torch.cat(rows, 0)


def cont_logits(model, cache, first: torch.Tensor, cont: torch.Tensor, mode: str) -> torch.Tensor:
    return torch.cat([first, forced(model, cache, cont[:-1], mode)], 0)


def compare(ref: torch.Tensor, cur: torch.Tensor, tgt: torch.Tensor) -> dict[str, Any]:
    """ref (any device, fp16) and cur [m, V]; tgt [m] true tokens. float32 log-softmax per KL_ROWS chunk."""
    dev = cur.device
    kls, nll, agree = [], [], []
    for s in range(0, cur.shape[0], KL_ROWS):
        lb = F.log_softmax(ref[s : s + KL_ROWS].to(dev).float(), dim=-1)
        lq = F.log_softmax(cur[s : s + KL_ROWS].float(), dim=-1)
        kls.append((lb.exp() * (lb - lq)).sum(-1).double().cpu())
        nll.append((-lq.gather(1, tgt[s : s + KL_ROWS, None])).squeeze(1).double().cpu())
        agree.append((lb.argmax(-1) == lq.argmax(-1)).double().cpu())
        del lb, lq
    kl = torch.cat(kls)
    return {
        "kl": float(kl.mean()),
        "kl_dec": float(kl[1:].mean()) if kl.numel() > 1 else float("nan"),
        "kl_max_pos": float(kl.max()),
        "nll": float(torch.cat(nll).mean()),
        "top1": float(torch.cat(agree).mean()),
    }


# ---------------------------------------------------------------- stats / output


def boot_ci(x: list[float], B: int = 10000, seed: int = 0) -> tuple[float, float]:
    import numpy as np

    if not x:
        return (float("nan"), float("nan"))
    a = np.asarray(x, dtype=float)
    if np.all(a == a[0]):
        return (float(a[0]), float(a[0]))
    m = a[np.random.default_rng(seed).integers(0, len(a), size=(B, len(a)))].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def mean(x: list[float]) -> float:
    return sum(x) / len(x) if x else float("nan")


def config_name(k: int, spec: str | None) -> str:
    w = f"w{k}"
    return w if spec is None else f"{w}+{spec}"


def write_outputs(out: Path, meta: dict[str, Any], records: list[dict[str, Any]]) -> None:
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps({"meta": meta, "records": records}, indent=1) + "\n")
    tmp.replace(out / "results.json")
    (out / "summary.md").write_text(summary_md(meta, records))


def summary_md(meta: dict[str, Any], records: list[dict[str, Any]]) -> str:
    L = meta["n_layers"]
    fp16_b = kvq.fp16_bytes_per_token(L, meta["kv_dims"])
    lines = [
        "# KV quant (simulated) vs weight demotion: next-token KL",
        "",
        f"Reference: all {L} layers 8-bit, exact fp16 KV. Forced mode: {meta['args']['forced_mode']}. "
        f"cont={meta['args']['cont']} tokens per doc; KL = mean KL(ref || cur) over all cont positions "
        "(position 0 comes from the exact prefill), KL dec = positions 1.. only. "
        "CI = bootstrap 95% over docs. wK = first K layers of demote_order at 4 bit.",
        "",
        "## Stored KV bytes per token (estimate)",
        "",
        "| spec | bytes/token | MiB/token | vs fp16 |",
        "|---|---:|---:|---:|",
        f"| fp16 | {fp16_b} | {fp16_b / 2**20:.4f} | 1.000 |",
    ]
    for spec, b in meta["bytes_per_token"].items():
        lines.append(f"| {spec} | {b:.0f} | {b / 2**20:.4f} | {b / fp16_b:.3f} |")
    ctxs = sorted({r["ctx"] for r in records})
    for ctx in ctxs:
        rs = [r for r in records if r["ctx"] == ctx]
        by: dict[str, list[dict[str, Any]]] = {}
        for r in rs:
            by.setdefault(r["config"], []).append(r)
        lines += [
            "",
            f"## ctx {ctx}",
            "",
            "| config | kind | n | KL | 95% CI | KL dec | dNLL | top-1 agree | KV MiB/tok | quant s | peak extra MiB | k relL2 | v relL2 | outlier frac |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        order = sorted(by, key=lambda c: (by[c][0]["k"], by[c][0]["spec"] is not None, c))
        for c in order:
            g = by[c]
            kl = [r["kl"] for r in g]
            lo, hi = boot_ci(kl)
            q = [r["q"] for r in g if r.get("q")]
            spec = g[0]["spec"]
            kvb = f"{kvq.bytes_per_token(spec, L, meta['kv_dims']) / 2**20:.4f}" if spec else f"{fp16_b / 2**20:.4f}"
            qs = f"{mean([x['seconds'] for x in q]):.3f}" if q else ""
            pk = f"{max(x['peak_extra_mib'] for x in q):.1f}" if q else ""
            ke = f"{mean([x['k_rel_l2'] for x in q]):.4f}" if q else ""
            ve = f"{mean([x['v_rel_l2'] for x in q]):.4f}" if q else ""
            of = f"{mean([x['outlier_frac'] for x in q]):.4f}" if q else ""
            lines.append(
                f"| {c} | {g[0]['kind']} | {len(g)} | {mean(kl):.5f} | [{lo:.5f}, {hi:.5f}] | "
                f"{mean([r['kl_dec'] for r in g]):.5f} | {mean([r['dnll'] for r in g]):+.5f} | "
                f"{mean([r['top1'] for r in g]):.4f} | {kvb} | {qs} | {pk} | {ke} | {ve} | {of} |"
            )
        combos = [c for c in order if by[c][0]["kind"] == "combo"]
        if combos:
            lines += [
                "",
                f"### ctx {ctx}: additivity (weights k + KV spec)",
                "",
                "| combo | KL(w k) | KL(spec @ w0) | sum | measured | 95% CI | measured / sum |",
                "|---|---:|---:|---:|---:|---|---:|",
            ]
            for c in combos:
                g = by[c]
                k, spec = g[0]["k"], g[0]["spec"]
                kw = mean([r["kl"] for r in by.get(config_name(k, None), [])])
                ks = mean([r["kl"] for r in by.get(config_name(0, spec), [])])
                m = mean([r["kl"] for r in g])
                lo, hi = boot_ci([r["kl"] for r in g])
                s = kw + ks
                lines.append(
                    f"| {c} | {kw:.5f} | {ks:.5f} | {s:.5f} | {m:.5f} | [{lo:.5f}, {hi:.5f}] | "
                    f"{(m / s if s else float('nan')):.3f} |"
                )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- model


def load_model(args, dev):
    from nested_linear import bit_states, load_nested_model, widths_for_ckpt

    _, widths = widths_for_ckpt(args.ckpt_dir)
    states = bit_states(widths)
    if states[:2] != [8, 4]:
        raise SystemExit(f"[error] {args.ckpt_dir}: nested states {states}, need 8 -> 4")
    tok, model, info = load_nested_model(args.bf16_dir, args.ckpt_dir, 8, str(dev), log=log)
    return tok, model, info


def set_weights(model, order: list[int], k: int, cur: list[int]) -> None:
    from nested_linear import demote_layer, layer_bits

    for L in order[:k]:
        if cur[L] == 8:
            demote_layer(model, L, 4)
            cur[L] = 4
    gc.collect()
    torch.cuda.empty_cache()
    got = layer_bits(model, len(cur))
    want = [4 if L in set(order[:k]) else 8 for L in range(len(cur))]
    if got != want:
        raise RuntimeError(f"layer bits {got} != expected {want}")


# ---------------------------------------------------------------- run


def cmd_run(args) -> int:
    from transformers import AutoTokenizer

    from kv_prealloc import PreallocCache

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    out: Path = args.out_dir or (REPO / "results" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_kvq_kl")
    out.mkdir(parents=True, exist_ok=True)
    cont = args.cont
    ctxs = list(args.ctxs)
    for ctx in ctxs:
        if ctx <= cont + 1:
            raise SystemExit(f"[error] ctx {ctx} <= cont + 1")
    specs = list(dict.fromkeys(args.kvq_specs))
    combo_ks = sorted(set(args.combo_ks))
    all_specs = list(dict.fromkeys(specs + ([args.combo_spec] if combo_ks else [])))
    for s in all_specs:
        kvq.parse_spec(s)
    ks = sorted(set([0] + list(args.weight_ks) + combo_ks))
    rank = json.loads(args.rank_json.read_text())
    order = [int(x) for x in rank["demote_order"]]
    if max(ks) > len(order):
        raise SystemExit(f"[error] k={max(ks)} > {len(order)} layers in {args.rank_json}")

    calib_path = args.kvq_calib
    skip = set(kvq.calib_rows(calib_path)) if all_specs else set()
    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir))
    log(f"out={out} ctxs={ctxs} docs={args.docs} cont={cont} ks={ks} specs={specs} combo_ks={combo_ks} "
        f"combo_spec={args.combo_spec} mode={args.forced_mode} skip_calib_rows={len(skip)}")
    seqs, rows = build_sequences(tok, args.parquet_dir, args.seed, skip, ctxs, args.docs)
    torch.save({str(c): torch.tensor(seqs[c], dtype=torch.int32) for c in ctxs}, out / "sequences.pt")

    _, model, info = load_model(args, dev)
    n_layers = int(model.config.num_hidden_layers)
    dims = int(model.config.num_key_value_heads) * int(model.config.head_dim)
    quantizers = {}
    for s in all_specs:
        quantizers[s] = kvq.load_quantizer(s, calib_path, model)
        log(f"quantizer {quantizers[s].describe()}")
    cur_bits = [8] * n_layers

    meta: dict[str, Any] = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "out_dir": str(out),
        "load_info": {k: (v if isinstance(v, (int, float, str, list)) else str(v)) for k, v in info.items()},
        "n_layers": n_layers,
        "kv_dims": dims,
        "demote_order": order,
        "weight_ks": ks,
        "kvq_specs": specs,
        "combo_ks": combo_ks,
        "combo_spec": args.combo_spec,
        "quantizers": {s: q.describe() for s, q in quantizers.items()},
        "bytes_per_token": {s: kvq.bytes_per_token(s, n_layers, dims) for s in all_specs},
        "fp16_bytes_per_token": kvq.fp16_bytes_per_token(n_layers, dims),
        "data": {
            "parquet_dir": str(args.parquet_dir),
            "seed": args.seed,
            "join": "\\n\\n",
            "rows": {str(c): rows[c] for c in ctxs},
            "calib_rows_skipped": sorted(skip),
        },
        "positions": "cont position 0 from the exact prefill's last hidden state; positions 1.. teacher-forced over the cache",
    }
    records: list[dict[str, Any]] = []
    ref: dict[tuple[int, int], torch.Tensor] = {}
    ref_nll: dict[tuple[int, int], float] = {}

    with torch.inference_mode():
        for k in ks:
            set_weights(model, order, k, cur_bits)
            k_specs = specs if k == 0 else ([args.combo_spec] if k in combo_ks else [])
            log(f"=== k={k} ({sum(1 for b in cur_bits if b == 4)} layers at 4 bit) kv specs={k_specs} "
                f"alloc={torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB")
            for ctx in ctxs:
                n_prefix = ctx - cont
                cache = PreallocCache(n_layers, ctx)
                backup = None
                t_ctx = time.perf_counter()
                for d, s in enumerate(seqs[ctx]):
                    ids = torch.tensor(s, dtype=torch.long, device=dev)
                    cont_ids = ids[n_prefix:]
                    cache.reset()
                    t0 = time.perf_counter()
                    first = prefill(model, cache, ids[:n_prefix])
                    torch.cuda.synchronize(dev)
                    t_pre = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    lg = cont_logits(model, cache, first, cont_ids, args.forced_mode)
                    torch.cuda.synchronize(dev)
                    t_fwd = time.perf_counter() - t0
                    if k == 0:
                        ref[(ctx, d)] = lg.to("cpu", torch.float16)
                    m = compare(ref[(ctx, d)], lg, cont_ids)
                    if k == 0:
                        ref_nll[(ctx, d)] = m["nll"]
                    del lg
                    rec = {"k": k, "ctx": ctx, "doc": d, "spec": None, "config": config_name(k, None),
                           "kind": "ref" if k == 0 else "weights", **m, "dnll": m["nll"] - ref_nll[(ctx, d)],
                           "prefill_s": round(t_pre, 3), "forced_s": round(t_fwd, 3), "q": None}
                    records.append(rec)
                    msg = [f"w{k} kl={m['kl']:.5f}"]
                    if k_specs:
                        if backup is None:
                            backup = Backup(cache, n_prefix, args.backup, args.backup_margin_gib, dev)
                            log(f"  ctx={ctx} prefix K/V backup {backup.gib:.2f} GiB on {backup.where}")
                        backup.save(cache)
                        for i, spec in enumerate(k_specs):
                            if i > 0:
                                backup.restore(cache)
                            crop_cache(cache, n_prefix)
                            qst = quantizers[spec].quantize_cache_(cache, n_prefix)
                            t0 = time.perf_counter()
                            lg = cont_logits(model, cache, first, cont_ids, args.forced_mode)
                            torch.cuda.synchronize(dev)
                            t_q = time.perf_counter() - t0
                            mq = compare(ref[(ctx, d)], lg, cont_ids)
                            del lg
                            records.append({"k": k, "ctx": ctx, "doc": d, "spec": spec,
                                            "config": config_name(k, spec), "kind": "kv" if k == 0 else "combo",
                                            **mq, "dnll": mq["nll"] - ref_nll[(ctx, d)],
                                            "prefill_s": round(t_pre, 3), "forced_s": round(t_q, 3), "q": qst})
                            msg.append(f"{spec} kl={mq['kl']:.5f} q={qst['seconds']:.2f}s")
                    del first, ids
                    log(f"  k={k} ctx={ctx} doc={d + 1}/{len(seqs[ctx])} prefill={t_pre:.2f}s forced={t_fwd:.2f}s | "
                        + " | ".join(msg))
                del cache, backup
                gc.collect()
                torch.cuda.empty_cache()
                write_outputs(out, meta, records)
                done = [r for r in records if r["k"] == k and r["ctx"] == ctx]
                by: dict[str, list[float]] = {}
                for r in done:
                    by.setdefault(r["config"], []).append(r["kl"])
                log(f"k={k} ctx={ctx} done in {time.perf_counter() - t_ctx:.1f}s: "
                    + ", ".join(f"{c}={mean(v):.5f}" for c, v in by.items()))
    meta["elapsed_s"] = round(time.perf_counter() - T_START, 1)
    write_outputs(out, meta, records)
    log(f"wrote {out / 'results.json'} and {out / 'summary.md'}")
    return 0


# ---------------------------------------------------------------- selfcheck


def cmd_selfcheck(args) -> int:
    from transformers import AutoTokenizer

    from kv_prealloc import PreallocCache

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    ctx, cont = args.ctx, args.cont
    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir))
    try:
        skip = set(kvq.calib_rows(args.kvq_calib))
    except FileNotFoundError:
        skip = set()
    seqs, rows = build_sequences(tok, args.parquet_dir, args.seed, skip, [ctx], 1)
    _, model, _ = load_model(args, dev)
    n_layers = int(model.config.num_hidden_layers)
    n_prefix = ctx - cont
    with torch.inference_mode():
        ids = torch.tensor(seqs[ctx][0], dtype=torch.long, device=dev)
        cont_ids = ids[n_prefix:]
        cache = PreallocCache(n_layers, ctx)
        first = prefill(model, cache, ids[:n_prefix])
        t0 = time.perf_counter()
        lm = cont_logits(model, cache, first, cont_ids, "multi")
        torch.cuda.synchronize(dev)
        t_m = time.perf_counter() - t0
        crop_cache(cache, n_prefix)
        t0 = time.perf_counter()
        ls = cont_logits(model, cache, first, cont_ids, "single")
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter() - t0
        m = compare(ls, lm, cont_ids)  # KL(single || multi)
        lps = F.log_softmax(ls.float(), dim=-1)
        lpm = F.log_softmax(lm.float(), dim=-1)
        maxdiff = float((lps - lpm).abs().max())
        maxdiff_dec = float((lps[1:] - lpm[1:]).abs().max())
    res = {
        "ctx": ctx, "cont": cont, "rows": rows[ctx][0], "config": "fixed8 (all 8-bit), exact KV",
        "kl_single_vs_multi_mean": m["kl"], "kl_single_vs_multi_dec": m["kl_dec"],
        "kl_max_pos": m["kl_max_pos"], "max_abs_logprob_diff": maxdiff, "max_abs_logprob_diff_dec": maxdiff_dec,
        "top1_agree": m["top1"], "multi_s": round(t_m, 3), "single_s": round(t_s, 3),
        "verdict": "multi ok" if m["kl"] <= 1e-4 else "multi differs (>1e-4): use --forced-mode single",
    }
    print(json.dumps(res), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------- CLI


def common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--kvq-calib", type=Path, default=kvq.DEFAULT_CALIB)
    p.add_argument("--bf16-dir", type=Path, default=BF16_DIR)
    p.add_argument("--ckpt-dir", type=Path, default=CKPT_843)
    p.add_argument("--parquet-dir", type=Path, default=PARQUET_DIR)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selfcheck":
        p = argparse.ArgumentParser(prog="kvq_kl_eval.py selfcheck", description="multi vs single forced mode")
        common(p)
        p.add_argument("--ctx", type=int, default=2048)
        p.add_argument("--cont", type=int, default=32)
        p.add_argument("--out", type=Path, default=None, help="optional JSON output")
        return cmd_selfcheck(p.parse_args(sys.argv[2:]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common(p)
    p.add_argument("--out-dir", type=Path, default=None, help="default results/<UTC ts>_kvq_kl")
    p.add_argument("--ctxs", type=int, nargs="+", default=[2048, 8192, 32768])
    p.add_argument("--docs", type=int, default=16)
    p.add_argument("--cont", type=int, default=256)
    p.add_argument("--weight-ks", type=int, nargs="+", default=[0, 6, 12, 18, 24, 30, 36])
    p.add_argument("--kvq-specs", nargs="*", default=["nuq4-o1", "u4-o1", "nuq4-o0", "nuq3-o1", "nuq2-o1", "u8-o0"])
    p.add_argument("--combo-ks", type=int, nargs="*", default=[12, 24, 36])
    p.add_argument("--combo-spec", default="nuq4-o1")
    p.add_argument("--rank-json", type=Path, default=RANK_JSON)
    p.add_argument("--forced-mode", choices=("multi", "single"), default="multi")
    p.add_argument("--backup", choices=("auto", "gpu", "cpu"), default="auto", help="where the exact prefix K/V copy lives")
    p.add_argument("--backup-margin-gib", type=float, default=4.0, help="auto: GPU backup only if this much stays free")
    return cmd_run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
