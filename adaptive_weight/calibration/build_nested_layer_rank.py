#!/usr/bin/env python3
"""Per-layer demotion sensitivity rank for a nested (MatGPTQ) checkpoint.

All 252 quantized Linears run at --base-bits. For each decoder layer L, its 7
Linears drop to the --target-bits slice of the same 8-bit master codes and we
measure mean KL(p_base || p_L) of the final logits over held-out Fineweb-Edu
tokens. Ascending KL = demote first. Also records per-layer MiB freed by the
base->target step for occupancy -> K (LayerRank.load in occupancy_ctrl.py).
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
KL_CHUNK = 256  # Token positions per log-softmax chunk (float32 [chunk, vocab] temporaries) // log-softmax 청크당 토큰 위치 수 (float32 [chunk, vocab] 임시 텐서)


def ModuleNames(layer: int) -> list[str]:
    return [f"model.layers.{layer}.{p}" for p in PROJS]


# Checkpoint // 체크포인트 로드


def ReadBitwidthOptions(ckpt_dir: Path) -> tuple[list[int], int, str]:
    """Return (bitwidth_options, master_bitwidth, source)."""
    meta = ckpt_dir / "quantization_metadata.json"
    if meta.exists():
        s = json.loads(meta.read_text()).get("settings", {})
        opts = [int(b) for b in s.get("bitwidth_options", [])]
        if opts:
            master = int(s.get("master_bitwidth", max(opts)))
            return sorted(opts), master, str(meta)
    m = re.search(r"-(\d+)$", ckpt_dir.name.rstrip("/"))
    if m:
        opts = sorted({int(c) for c in m.group(1)})
        print(
            f"[warn] no bitwidth_options in {meta}; inferred {opts} from dir name '{ckpt_dir.name}'",
            flush=True,
        )
        return opts, max(opts), f"dir name {ckpt_dir.name}"
    raise SystemExit(
        f"[error] cannot determine bitwidth options of {ckpt_dir}: "
        f"no {meta.name} with settings.bitwidth_options and no '-<digits>' dir suffix"
    )


def ValidateCkpt(ckpt_dir: Path, n_layers: int, base_bits: int, target_bits: int) -> tuple[list[int], int, str]:
    opts, master, src = ReadBitwidthOptions(ckpt_dir)
    if master != max(opts):
        raise SystemExit(f"[error] master_bitwidth {master} != max(bitwidth_options) {max(opts)} ({src})")
    if master > 8:
        raise SystemExit(f"[error] master_bitwidth {master} > 8 is not a MatGPTQ checkpoint ({src})")
    for name, b in (("--base-bits", base_bits), ("--target-bits", target_bits)):
        if b not in opts:
            raise SystemExit(
                f"[error] {name}={b} not in checkpoint bitwidth_options {opts} ({src}); "
                f"this checkpoint was not trained for a {b}-bit slice"
            )
    if target_bits >= base_bits:
        raise SystemExit(f"[error] --target-bits {target_bits} must be < --base-bits {base_bits}")
    missing = [
        n for l in range(n_layers) for n in ModuleNames(l) if not (ckpt_dir / n / "data.pt").is_file()
    ]
    if missing:
        raise SystemExit(
            f"[error] {len(missing)}/{n_layers * len(PROJS)} data.pt missing in {ckpt_dir} "
            f"(quantization unfinished?), first: {missing[0]}"
        )
    return opts, master, src


def LoadCodes(ckpt_dir: Path, name: str) -> dict[str, Any]:
    import torch

    return torch.load(ckpt_dir / name / "data.pt", map_location="cpu", weights_only=True)


def DequantWeight(dequantize, data: dict[str, Any], master: int, bits: int, device):
    """Same math as MatGPTQ load_mat_gptq_weights (src/model_utils.py:195-213), on `device`."""
    qweight = data["qweight"].to(device)
    scale = data["scale"].to(device)
    zero = data["zero"].to(device)
    perm = data.get("perm", None)
    weight = dequantize(
        qweight.view(qweight.shape[0], scale.shape[1], -1),
        scale.view(qweight.shape[0], -1, 1),
        zero.view(qweight.shape[0], -1, 1),
        master,
        bits,
    ).view_as(qweight)
    if perm is not None:
        weight = weight[:, perm.to(device).argsort()]
    return weight


def SetLayerBits(model, dequantize, codes: dict[str, dict[str, Any]], master: int, bits: int) -> None:
    import torch

    with torch.no_grad():
        for name, data in codes.items():
            lin = model.get_submodule(name)
            w = DequantWeight(dequantize, data, master, bits, lin.weight.device)
            if w.shape != lin.weight.shape:
                raise RuntimeError(f"{name}: dequant shape {tuple(w.shape)} != model {tuple(lin.weight.shape)}")
            lin.weight.data.copy_(w.to(lin.weight.dtype))
            del w


# Eval data // 평가 데이터


def HeldoutSamples(
    parquet_dir: Path, tokenizer, n_samples: int, seq_len: int, seed: int, max_docs: int = 200_000
) -> tuple[list[list[int]], list[int], int]:
    """Second half of rows (held out from calibration), shuffled by seed; first seq_len
    tokens of each document that has >= seq_len tokens. Reads only the row groups hit.
    Row order matches MatGPTQ src/data_utils.py _local_fineweb_iter(train=False)."""
    import numpy as np
    import pyarrow.parquet as pq

    paths = sorted(glob.glob(str(parquet_dir / "*.parquet")))
    if not paths:
        raise SystemExit(f"[error] no *.parquet in {parquet_dir}")
    files = [pq.ParquetFile(p) for p in paths]
    starts, groups, off = [], [], 0
    for fi, pf in enumerate(files):
        for gi in range(pf.metadata.num_row_groups):
            starts.append(off)
            groups.append((fi, gi))
            off += pf.metadata.row_group(gi).num_rows
    total = off
    lo, hi = total // 2, total
    order = np.random.default_rng(seed).permutation(hi - lo)

    seqs: list[list[int]] = []
    rows: list[int] = []
    scanned = 0
    for idx in order:
        if len(seqs) >= n_samples:
            break
        if scanned >= max_docs:
            break
        scanned += 1
        row = lo + int(idx)
        k = bisect.bisect_right(starts, row) - 1
        fi, gi = groups[k]
        col = files[fi].read_row_group(gi, columns=["text"]).column("text")
        text = col[row - starts[k]].as_py()
        del col
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])
            rows.append(row)
    if len(seqs) < n_samples:
        raise SystemExit(
            f"[error] only {len(seqs)}/{n_samples} held-out docs with >= {seq_len} tokens in {scanned} scanned"
        )
    return seqs, rows, scanned


# Forward / KL // 순전파 및 KL 계산


def ChunkLogits(model, input_ids):
    """Yield (start, fp16 logits [n, vocab]) per KL_CHUNK positions."""
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
    t = hidden.shape[0]
    for s in range(0, t, KL_CHUNK):
        yield s, model.lm_head(hidden[s : s + KL_CHUNK])
    del hidden


def RunBaseline(model, samples, base_store) -> float:
    """Fill base_store [S, T, V] fp16 with base logits; return base-model ppl on the samples."""
    import torch
    import torch.nn.functional as F

    nll_sum, n_tok = 0.0, 0
    for i, ids in enumerate(samples):
        for s, lg in ChunkLogits(model, ids):
            e = s + lg.shape[0]
            base_store[i, s:e].copy_(lg)
            tgt = ids[0, s + 1 : e + 1]
            m = tgt.shape[0]
            if m:
                lp = F.log_softmax(lg[:m].float(), dim=-1)
                nll_sum += float(-lp.gather(1, tgt.unsqueeze(1)).double().sum())
                n_tok += m
                del lp
            del lg
    return math.exp(nll_sum / max(n_tok, 1))


def RunKl(model, samples, base_store) -> list[float]:
    """Mean KL(p_base || p_cur) over positions, per sample (float32 math)."""
    import torch.nn.functional as F

    out = []
    for i, ids in enumerate(samples):
        kl_sum, n = 0.0, 0
        for s, lg in ChunkLogits(model, ids):
            e = s + lg.shape[0]
            lb = F.log_softmax(base_store[i, s:e].to(lg.device).float(), dim=-1)
            lq = F.log_softmax(lg.float(), dim=-1)
            kl = (lb.exp() * (lb - lq)).sum(-1)
            kl_sum += float(kl.double().sum())
            n += kl.shape[0]
            del lb, lq, kl, lg
        out.append(kl_sum / max(n, 1))
    return out


# Main // 메인 진입점


def BuildRank(args) -> dict[str, Any]:
    t0 = time.time()
    mg_dir = str(Path(args.matgptq_dir).resolve())
    if mg_dir not in sys.path:
        sys.path.insert(0, mg_dir)
    from src.quant_utils_matgpqt import dequantize  # MatGPTQ src/quant_utils_matgpqt.py:36 // MatGPTQ 역양자화 유틸리티

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(args.bf16_dir)
    n_layers = int(cfg.num_hidden_layers)
    opts, master, opts_src = ValidateCkpt(args.ckpt_dir, n_layers, args.base_bits, args.target_bits)
    print(f"[rank] bitwidth_options={opts} master={master} (from {opts_src})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.bf16_dir)
    seqs, rows, scanned = HeldoutSamples(args.parquet_dir, tok, args.samples, args.seq_len, args.seed)
    print(f"[data] {len(seqs)}x{args.seq_len} tokens, held-out rows {rows} ({scanned} docs scanned)", flush=True)

    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.bf16_dir,
        dtype=torch.float16,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.config.use_cache = False

    # Base weights for all quantized Linears; record numel for the MiB savings // 모든 양자화된 Linear의 기본 가중치; MiB 절감량 계산을 위해 numel 기록
    numel: dict[int, int] = {}
    for l in range(n_layers):
        codes = {n: LoadCodes(args.ckpt_dir, n) for n in ModuleNames(l)}
        numel[l] = sum(int(d["qweight"].numel()) for d in codes.values())
        SetLayerBits(model, dequantize, codes, master, args.base_bits)
        del codes
    torch.cuda.empty_cache()
    print(f"[load] {n_layers * len(PROJS)} Linears at {args.base_bits} bit, {time.time() - t0:.1f}s", flush=True)

    samples = [torch.tensor([s], dtype=torch.long, device=device) for s in seqs]
    vocab = int(model.lm_head.out_features)
    shape = (len(samples), args.seq_len, vocab)
    try:
        base_store = torch.empty(shape, dtype=torch.float16, device=device)
        store_dev = str(device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_store = torch.empty(shape, dtype=torch.float16, device="cpu")
        store_dev = "cpu"
    print(f"[base] logits store {tuple(shape)} fp16 on {store_dev} ({base_store.numel() * 2 / 2**30:.2f} GiB)", flush=True)

    with torch.inference_mode():
        base_ppl = RunBaseline(model, samples, base_store)
        print(f"[base] {args.base_bits}-bit ppl={base_ppl:.4f} elapsed={time.time() - t0:.1f}s", flush=True)
        if not math.isfinite(base_ppl):
            raise SystemExit("[error] base model ppl is not finite; check dequant / fp16 overflow")

        rows_out: list[dict[str, Any]] = []
        for l in range(n_layers):
            codes = {n: LoadCodes(args.ckpt_dir, n) for n in ModuleNames(l)}
            SetLayerBits(model, dequantize, codes, master, args.target_bits)
            per_sample = RunKl(model, samples, base_store)
            SetLayerBits(model, dequantize, codes, master, args.base_bits)
            del codes
            kl = sum(per_sample) / len(per_sample)  # Equal positions per sample = mean over all positions // 샘플당 위치 수가 같으므로 전체 위치 평균과 동일
            save_mib = numel[l] * (args.base_bits - args.target_bits) / 8 / 2**20
            rows_out.append(
                {"layer": l, "kl": kl, "kl_per_sample": per_sample, "save_mib": save_mib, "numel": numel[l]}
            )
            print(f"[kl] layer={l:2d} kl={kl:.6g} elapsed={time.time() - t0:.1f}s", flush=True)

    def SortKey(r):
        k = r["kl"]
        return (k if math.isfinite(k) else float("inf"), r["layer"])

    demote_order = [int(r["layer"]) for r in sorted(rows_out, key=SortKey)]
    save_mib = {str(r["layer"]): r["save_mib"] for r in rows_out}
    mean_save = sum(save_mib.values()) / len(save_mib) if save_mib else 0.0

    return {
        "model": {
            "ckpt_dir": str(args.ckpt_dir),
            "bf16_dir": str(args.bf16_dir),
            "bitwidth_options": opts,
            "master_bitwidth": master,
            "bitwidth_options_source": opts_src,
        },
        "metric": f"kl_logits_single_layer_{args.base_bits}to{args.target_bits}",
        "rank_rule": "ascending mean KL(p_base || p_L) over all token positions = demote first",
        "n_layers": len(demote_order),
        "demote_order": demote_order,
        "save_per_layer_mib": save_mib,
        "save_per_layer_mib_mean": mean_save,
        "base_ppl": base_ppl,
        "eval_data": {
            "parquet_dir": str(args.parquet_dir),
            "split": "second half of rows (held out from calibration), shuffled by seed",
            "selection": "first seq_len tokens of each doc with >= seq_len tokens (add_special_tokens=False)",
            "rows": rows,
            "docs_scanned": scanned,
        },
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "layers": rows_out,
        "elapsed_s": time.time() - t0,
    }


def Main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", type=Path, required=True, help="MatGPTQ save dir: <module>/data.pt")
    p.add_argument("--bf16-dir", type=Path, default=Path("/home/r97002way/quant/quantized/Qwen3-8B-BF16"))
    p.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path("/home/r97002way/llm-data/raw/fineweb-edu/sample/10BT"),
    )
    p.add_argument("--matgptq-dir", type=Path, default=Path("/home/r97002way/MatGPTQ"))
    p.add_argument("--base-bits", type=int, required=True)
    p.add_argument("--target-bits", type=int, required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    print(
        f"[rank] ckpt={args.ckpt_dir} {args.base_bits}->{args.target_bits} bit "
        f"samples={args.samples}x{args.seq_len} seed={args.seed} device={args.device}",
        flush=True,
    )
    payload = BuildRank(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[rank] metric={payload['metric']} n={payload['n_layers']} "
        f"mean_save={payload['save_per_layer_mib_mean']:.1f} MiB/layer "
        f"elapsed={payload['elapsed_s']:.1f}s",
        flush=True,
    )
    print(f"[rank] demote_order[:12]={payload['demote_order'][:12]}", flush=True)
    print(f"[wrote] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(Main())
