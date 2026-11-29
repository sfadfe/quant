#!/usr/bin/env python3
"""KL of the final logits when SETS of decoder layers drop from --base-bits to --target-bits.

Same setting as build_nested_layer_rank.py (stock HF fp16 model with dequantized MatGPTQ
weights, held-out Fineweb-Edu docs, mean KL(p_base || p_S) over all positions), but several
layers are demoted together. Docs come from the same seed/samples as --single-json, so the
single-layer per-doc KLs there give the additive prediction sum_{L in S} KL_L per doc.

Subsets: prefixes of the demote order (cheapest k), suffixes (most expensive k), and
--random-per-size random subsets per size. Only layers whose state changes between
consecutive subsets are re-dequantized. Output JSON is rewritten after every subset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_nested_layer_rank import (  # noqa: E402
    heldout_samples,
    load_codes,
    module_names,
    run_baseline,
    run_kl,
    set_layer_bits,
    validate_ckpt,
)


def mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def ckpt_bytes(ckpt_dir: Path, n_layers: int) -> int:
    return sum((ckpt_dir / n / "data.pt").stat().st_size for L in range(n_layers) for n in module_names(L))


def build_subsets(order: list[int], n_layers: int, prefix_ks, random_sizes, random_per_size, subset_seed):
    import numpy as np

    subs: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()

    def add(kind: str, layers) -> None:
        key = tuple(sorted(int(x) for x in layers))
        if key in seen:
            return
        seen.add(key)
        subs.append({"kind": kind, "layers": list(key), "k": len(key)})

    for k in sorted(set(prefix_ks)):
        if not 1 <= k <= n_layers:
            raise SystemExit(f"[error] prefix k={k} outside 1..{n_layers}")
        add("prefix", order[:k])
    for k in sorted(set(prefix_ks)):
        add("suffix", order[-k:])
    rng = np.random.default_rng(subset_seed)
    for size in random_sizes:
        if not 1 <= size <= n_layers:
            raise SystemExit(f"[error] random size {size} outside 1..{n_layers}")
        for _ in range(random_per_size):
            add("random", rng.choice(n_layers, size=size, replace=False).tolist())
    return subs


def linfit(x, y) -> dict[str, float]:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return {}
    a, b = np.polyfit(x, y, 1)
    yhat = a * x + b
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    slope0 = float((x * y).sum() / (x * x).sum())
    yhat0 = slope0 * x
    ss_res0 = float(((y - yhat0) ** 2).sum())
    return {
        "slope": float(a),
        "intercept": float(b),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "slope_through_origin": slope0,
        "r2_through_origin": 1 - ss_res0 / ss_tot if ss_tot > 0 else float("nan"),
        "n": int(len(x)),
    }


def summarize(results: list[dict[str, Any]], n_layers: int) -> dict[str, Any]:
    import numpy as np

    s: dict[str, Any] = {}
    full = [r for r in results if r["k"] == n_layers]
    if full:
        r = full[0]
        s["all_layers"] = {"measured": r["kl"], "predicted_sum": r["predicted"], "ratio": r["ratio"]}
    rnd = [r for r in results if r["kind"] == "random"]
    if rnd:
        s["random_fit"] = linfit([r["predicted"] for r in rnd], [r["kl"] for r in rnd])
        by = {}
        for size in sorted({r["k"] for r in rnd}):
            rat = np.array([r["ratio"] for r in rnd if r["k"] == size])
            by[str(size)] = {
                "n": int(len(rat)),
                "ratio_mean": float(rat.mean()),
                "ratio_min": float(rat.min()),
                "ratio_max": float(rat.max()),
                "kl_mean": float(np.mean([r["kl"] for r in rnd if r["k"] == size])),
            }
        s["random_ratio_by_size"] = by
    for kind in ("prefix", "suffix"):
        rows = [r for r in results if r["kind"] == kind]
        if rows:
            s[f"{kind}_ratio"] = {str(r["k"]): r["ratio"] for r in rows}
    allr = [r for r in results if r["kind"] in ("prefix", "suffix", "random")]
    if len(allr) >= 2:
        s["all_fit"] = linfit([r["predicted"] for r in allr], [r["kl"] for r in allr])
    return s


def write_md(path: Path, payload: dict[str, Any]) -> None:
    res = payload["subsets"]
    s = payload.get("summary", {})
    L = [f"# Layer-subset demotion KL ({payload['metric']})\n"]
    L.append(
        f"Docs: {payload['eval_data']['n_docs']} x {payload['args']['seq_len']} tokens, seed {payload['args']['seed']}; "
        f"base ppl {payload['base_ppl']:.4f}; single-layer table: `{payload['args']['single_json']}`; "
        f"order: `{payload['args']['order_json']}`.\n"
    )
    if "all_layers" in s:
        a = s["all_layers"]
        L.append(f"All {payload['n_layers']} layers: measured {a['measured']:.4e}, sum of singles {a['predicted_sum']:.4e}, ratio {a['ratio']:.3f}.\n")
    for name in ("random_fit", "all_fit"):
        if s.get(name):
            f = s[name]
            L.append(
                f"{name}: measured = {f['slope']:.4f} x predicted + {f['intercept']:.3e}, R2 {f['r2']:.4f}; "
                f"through origin slope {f['slope_through_origin']:.4f}, R2 {f['r2_through_origin']:.4f} (n={f['n']}).\n"
            )
    if s.get("random_ratio_by_size"):
        L.append("| random size | n | mean ratio | min | max | mean KL |")
        L.append("|---|---|---|---|---|---|")
        for k, v in s["random_ratio_by_size"].items():
            L.append(f"| {k} | {v['n']} | {v['ratio_mean']:.3f} | {v['ratio_min']:.3f} | {v['ratio_max']:.3f} | {v['kl_mean']:.4e} |")
        L.append("")
    L.append("| kind | k | measured KL | predicted (sum) | ratio |")
    L.append("|---|---|---|---|---|")
    for r in res:
        if r["kind"] in ("prefix", "suffix", "single_check"):
            L.append(f"| {r['kind']} | {r['k']} | {r['kl']:.4e} | {r['predicted']:.4e} | {r['ratio']:.3f} |")
    L.append("")
    path.write_text("\n".join(L) + "\n")


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--bf16-dir", type=Path, default=Path("/home/r97002way/quant/quantized/Qwen3-8B-BF16"))
    p.add_argument("--parquet-dir", type=Path, default=Path("/home/r97002way/llm-data/raw/fineweb-edu/sample/10BT"))
    p.add_argument("--matgptq-dir", type=Path, default=Path("/home/r97002way/MatGPTQ"))
    p.add_argument("--base-bits", type=int, required=True)
    p.add_argument("--target-bits", type=int, required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--single-json", type=Path, required=True, help="build_nested_layer_rank.py output on the same docs")
    p.add_argument("--order-json", type=Path, default=None, help="json with demote_order (default: --single-json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--random-sizes", type=int, nargs="*", default=[6, 12, 18, 24])
    p.add_argument("--random-per-size", type=int, default=20)
    p.add_argument("--prefix-ks", type=int, nargs="*", default=[3, 6, 7, 11, 12, 15, 18, 20, 23, 24, 29, 30, 34, 36])
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument(
        "--single-checks", type=int, default=1,
        help="re-measure this many single layers (first of the order) to check agreement with --single-json",
    )
    p.add_argument("--no-code-cache", action="store_true", help="re-read data.pt on every switch")
    args = p.parse_args()
    if args.order_json is None:
        args.order_json = args.single_json
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"{msg} elapsed={time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------ single-layer table
    single = json.loads(args.single_json.read_text())
    sa = single.get("args", {})
    for key, val in (("base_bits", args.base_bits), ("target_bits", args.target_bits), ("samples", args.samples),
                     ("seq_len", args.seq_len), ("seed", args.seed)):
        if key in sa and sa[key] != val:
            raise SystemExit(f"[error] --single-json args.{key}={sa[key]} != {val}")
    if "ckpt_dir" in sa and Path(sa["ckpt_dir"]).name != args.ckpt_dir.resolve().name:
        raise SystemExit(f"[error] --single-json ckpt_dir {sa['ckpt_dir']} != {args.ckpt_dir}")
    s_layers = {int(r["layer"]): r for r in single["layers"]}
    n_layers = int(single["n_layers"])
    single_mean = [float(s_layers[L]["kl"]) for L in range(n_layers)]
    single_ps = [[float(x) for x in s_layers[L]["kl_per_sample"]] for L in range(n_layers)]

    order_src = json.loads(args.order_json.read_text())
    order = [int(x) for x in order_src["demote_order"]]
    if sorted(order) != list(range(n_layers)):
        raise SystemExit(f"[error] demote_order in {args.order_json} is not a permutation of 0..{n_layers - 1}")

    subsets = build_subsets(order, n_layers, args.prefix_ks, args.random_sizes, args.random_per_size, args.subset_seed)
    checks = [{"kind": "single_check", "layers": [L], "k": 1} for L in order[: max(0, args.single_checks)]]
    subsets = checks + subsets
    print(f"[subset] {len(subsets)} subsets ({len(checks)} single checks); order from {args.order_json}", flush=True)

    # ------------------------------------------------ model / data
    mg_dir = str(Path(args.matgptq_dir).resolve())
    if mg_dir not in sys.path:
        sys.path.insert(0, mg_dir)
    from src.quant_utils_matgpqt import dequantize  # MatGPTQ src/quant_utils_matgpqt.py:36

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(args.bf16_dir)
    if int(cfg.num_hidden_layers) != n_layers:
        raise SystemExit(f"[error] model has {cfg.num_hidden_layers} layers, --single-json {n_layers}")
    opts, master, opts_src = validate_ckpt(args.ckpt_dir, n_layers, args.base_bits, args.target_bits)
    print(f"[subset] bitwidth_options={opts} master={master} (from {opts_src})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.bf16_dir)
    seqs, rows, scanned = heldout_samples(args.parquet_dir, tok, args.samples, args.seq_len, args.seed)
    want_rows = [int(x) for x in single["eval_data"]["rows"]]
    if rows != want_rows:
        raise SystemExit(f"[error] held-out rows {rows} != --single-json rows {want_rows}")
    for L in range(n_layers):
        if len(single_ps[L]) != len(rows):
            raise SystemExit(f"[error] layer {L}: {len(single_ps[L])} per-sample KLs vs {len(rows)} docs")
    log(f"[data] {len(seqs)}x{args.seq_len} tokens, rows match --single-json")

    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.bf16_dir, dtype=torch.float16, device_map={"": str(device)},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval()
    model.config.use_cache = False

    need = ckpt_bytes(args.ckpt_dir, n_layers)
    avail = mem_available_bytes()
    use_cache = (not args.no_code_cache) and avail > need + 8 * 2**30
    print(
        f"[codes] checkpoint {need / 2**30:.2f} GiB, MemAvailable {avail / 2**30:.1f} GiB -> "
        f"{'host-RAM cache' if use_cache else 're-read from disk per switch'}",
        flush=True,
    )
    cache: dict[int, dict[str, Any]] = {}

    def codes_of(L: int) -> dict[str, Any]:
        if L in cache:
            return cache[L]
        c = {n: load_codes(args.ckpt_dir, n) for n in module_names(L)}
        if use_cache:
            cache[L] = c
        return c

    for L in range(n_layers):
        set_layer_bits(model, dequantize, codes_of(L), master, args.base_bits)
    torch.cuda.empty_cache()
    log(f"[load] {n_layers} layers at {args.base_bits} bit")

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

    payload: dict[str, Any] = {
        "metric": f"kl_logits_layer_subset_{args.base_bits}to{args.target_bits}",
        "n_layers": n_layers,
        "demote_order": order,
        "single_layer_kl": single_mean,
        "eval_data": {"rows": rows, "n_docs": len(rows), "docs_scanned": scanned},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "subsets": [],
    }
    md_path = args.out.with_suffix(".md")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cur: set[int] = set()
    with torch.inference_mode():
        base_ppl = run_baseline(model, samples, base_store)
        payload["base_ppl"] = base_ppl
        log(f"[base] {args.base_bits}-bit ppl={base_ppl:.4f} (single-json base_ppl={single.get('base_ppl')})")
        if not math.isfinite(base_ppl):
            raise SystemExit("[error] base model ppl is not finite")

        for i, sub in enumerate(subsets):
            want = set(sub["layers"])
            to_target = sorted(want - cur)
            to_base = sorted(cur - want)
            for L in to_base:
                set_layer_bits(model, dequantize, codes_of(L), master, args.base_bits)
            for L in to_target:
                set_layer_bits(model, dequantize, codes_of(L), master, args.target_bits)
            cur = want
            per_sample = run_kl(model, samples, base_store)
            kl = sum(per_sample) / len(per_sample)
            pred_ps = [sum(single_ps[L][d] for L in sub["layers"]) for d in range(len(rows))]
            pred = sum(single_mean[L] for L in sub["layers"])
            rec = dict(sub)
            rec.update(
                {
                    "kl": kl,
                    "kl_per_sample": per_sample,
                    "predicted": pred,
                    "predicted_per_sample": pred_ps,
                    "ratio": kl / pred if pred > 0 else float("nan"),
                    "switched": len(to_target) + len(to_base),
                }
            )
            payload["subsets"].append(rec)
            payload["summary"] = summarize(payload["subsets"], n_layers)
            payload["elapsed_s"] = time.time() - t0
            atomic_write(args.out, json.dumps(payload, indent=2) + "\n")
            log(
                f"[{i + 1}/{len(subsets)}] {sub['kind']:<12s} k={sub['k']:2d} kl={kl:.5g} pred={pred:.5g} "
                f"ratio={rec['ratio']:.3f} switched={rec['switched']}"
            )

        for L in sorted(cur):
            set_layer_bits(model, dequantize, codes_of(L), master, args.base_bits)

    write_md(md_path, payload)
    s = payload["summary"]
    if "all_layers" in s:
        a = s["all_layers"]
        print(f"[summary] all {n_layers}: measured={a['measured']:.5g} sum={a['predicted_sum']:.5g} ratio={a['ratio']:.3f}")
    if s.get("random_fit"):
        f = s["random_fit"]
        print(f"[summary] random fit slope={f['slope']:.4f} intercept={f['intercept']:.3e} R2={f['r2']:.4f}")
    print(f"[wrote] {args.out} {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
