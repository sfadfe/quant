#!/usr/bin/env python3
"""Held-out perplexity for per-layer bit configs of a nested MatGPTQ checkpoint.

Loads the nested model once at 8 bit, walks the configs high -> low precision
(demotion is one-way; a config not reachable from the current state triggers a
reload at 8 bit), and computes PPL on wikitext-2-raw-v1 test: texts joined with
"\\n\\n", tokenized, first N non-overlapping windows of S tokens, mean token NLL
over all windows -> exp. fp16, sdpa (same as nested_bench.py).

  # distinct configs seen in a bench run, per checkpoint tag
  python nested_ppl.py collect --run-dir results/<stamp> --tag 843 --out cfg843.json
  # measure
  python nested_ppl.py run --ckpt quantized/Qwen3-8B-MatGPTQ-843 --configs cfg843.json --device cuda:0 --out ppl843.json
  python nested_ppl.py bf16 --device cuda:0 --out ppl_bf16.json
  # merge into <run-dir>/ppl.json + ppl.md
  python nested_ppl.py summarize --run-dir results/<stamp> --inputs ppl843.json ppl842.json --bf16 ppl_bf16.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

QUANT = Path("/home/r97002way/quant/quantized")
WIKITEXT_PARQUET_GLOB = "datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_ARROW_GLOB = "Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-test.arrow"
POLICY_TAG = {
    "fixed8": "843",
    "fixed4": "843",
    "fixed3": "843",
    "adaptive843": "843",
    "adaptive842": "842",
}


def hist_str(bits: list[int]) -> str:
    h: dict[int, int] = {}
    for b in bits:
        h[b] = h.get(b, 0) + 1
    return "/".join(f"{b}b:{n}" for b, n in sorted(h.items(), key=lambda kv: -kv[0]))


def cfg_key(bits: list[int]) -> str:
    return "".join(str(b) for b in bits)


# ---------------------------------------------------------------- data


def load_wikitext_test() -> list[str]:
    """Local cache only (no network)."""
    hf = Path.home() / ".cache" / "huggingface"
    for p in sorted((hf / "hub").glob(WIKITEXT_PARQUET_GLOB)):
        import pyarrow.parquet as pq

        return [str(x) for x in pq.read_table(str(p)).column("text").to_pylist()]
    for p in sorted((hf / "datasets").glob(WIKITEXT_ARROW_GLOB)):
        import pyarrow as pa

        with pa.memory_map(str(p)) as src:
            try:
                tbl = pa.ipc.open_stream(src).read_all()
            except pa.ArrowInvalid:
                tbl = pa.ipc.open_file(src).read_all()
        return [str(x) for x in tbl.column("text").to_pylist()]
    raise SystemExit("[error] wikitext-2-raw-v1 test not found in local HF cache; not downloading")


def make_windows(tok, n_windows: int, seqlen: int):
    import torch

    text = "\n\n".join(load_wikitext_test())
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_avail = ids.numel() // seqlen
    if n_avail < n_windows:
        raise SystemExit(f"[error] only {n_avail} windows of {seqlen} available, need {n_windows}")
    w = ids[: n_windows * seqlen].view(n_windows, seqlen).clone()
    return w, int(ids.numel())


def eval_ppl(model, windows, device) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    nll_sum = 0.0
    n_tok = 0
    per_window = []
    with torch.no_grad():
        for i in range(windows.shape[0]):
            x = windows[i : i + 1].to(device)
            logits = model(input_ids=x, use_cache=False).logits
            lp = logits[0, :-1].float()
            tgt = x[0, 1:]
            nll = F.cross_entropy(lp, tgt, reduction="sum").item()
            nll_sum += nll
            n_tok += int(tgt.numel())
            per_window.append(nll / int(tgt.numel()))
            del logits, lp, x
    torch.cuda.synchronize(device)
    mean_nll = nll_sum / n_tok
    return {
        "ppl": math.exp(mean_nll),
        "mean_nll": mean_nll,
        "n_tokens": n_tok,
        "n_windows": int(windows.shape[0]),
        "nan_windows": sum(1 for v in per_window if not math.isfinite(v)),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------- collect


def collect(run_dir: Path, tag: str) -> list[dict[str, Any]]:
    """Distinct per-layer bit configs of every policy on `tag`, with (policy, ctx) uses."""
    by_key: dict[str, dict[str, Any]] = {}
    for pol, t in POLICY_TAG.items():
        if t != tag:
            continue
        p = run_dir / f"raw_{pol}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for s in d["steps"]:
            bits = [int(b) for b in s["bits_per_layer"]]
            k = cfg_key(bits)
            if k not in by_key:
                by_key[k] = {"key": k, "hist": hist_str(bits), "bits": bits, "uses": []}
            by_key[k]["uses"].append({"policy": pol, "ctx": int(s["ctx_len"])})
    cfgs = list(by_key.values())
    cfgs.sort(key=lambda c: -sum(c["bits"]))
    return cfgs


# ---------------------------------------------------------------- run


def run(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_linear import bit_states, demote_layer, layer_bits, load_nested_model, widths_for_ckpt

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    tag, widths = widths_for_ckpt(args.ckpt)
    states = bit_states(widths)  # e.g. [8, 4, 3]
    cfgs = json.loads(Path(args.configs).read_text())
    if args.limit_configs:
        cfgs = cfgs[: args.limit_configs]
    cfgs.sort(key=lambda c: -sum(c["bits"]))

    def log(msg: str) -> None:
        print(f"[ppl {tag}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir))
    windows, n_total = make_windows(tok, args.windows, args.seqlen)
    log(f"wikitext-2 test tokens={n_total} windows={tuple(windows.shape)} configs={len(cfgs)}")

    t_all = time.perf_counter()
    model = None
    n_layers = None
    results: list[dict[str, Any]] = []
    n_loads = 0

    def dump() -> None:
        Path(args.out).write_text(
            json.dumps(
                {
                    "tag": tag,
                    "ckpt": str(args.ckpt),
                    "device": str(dev),
                    "device_name": torch.cuda.get_device_name(dev),
                    "dtype": "float16",
                    "dataset": "wikitext-2-raw-v1 test (local HF cache)",
                    "windows": args.windows,
                    "seqlen": args.seqlen,
                    "n_loads": n_loads,
                    "wall_s": round(time.perf_counter() - t_all, 1),
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )

    for c in cfgs:
        target = [int(b) for b in c["bits"]]
        cur = layer_bits(model, n_layers) if model is not None else None
        reachable = cur is not None and len(cur) == len(target) and all(
            t in states and states.index(t) >= states.index(b) for b, t in zip(cur, target)
        )
        if not reachable:
            if model is not None:
                log(f"config {c['hist']} not reachable from {hist_str(cur)}: reload")
                del model
                gc.collect()
                torch.cuda.empty_cache()
            _, model, _ = load_nested_model(args.bf16_dir, args.ckpt, states[0], str(dev), matgptq_dir=args.matgptq_dir, log=log)
            model.config.use_cache = False
            n_layers = int(model.config.num_hidden_layers)
            n_loads += 1
            cur = layer_bits(model, n_layers)
            if len(target) != n_layers:
                raise SystemExit(f"[error] config has {len(target)} layers, model has {n_layers}")
        for L in range(n_layers):
            while cur[L] != target[L]:
                nxt = states[states.index(cur[L]) + 1]
                demote_layer(model, L, nxt)
                cur[L] = nxt
        gc.collect()
        torch.cuda.empty_cache()
        got = layer_bits(model, n_layers)
        if got != target:
            raise RuntimeError(f"bits mismatch after demote: {cfg_key(got)} != {c['key']}")
        r = eval_ppl(model, windows, dev)
        r.update({"key": c["key"], "hist": c["hist"], "bits": target, "uses": c.get("uses", [])})
        results.append(r)
        log(f"{c['hist']:>16} ppl={r['ppl']:.4f} nll={r['mean_nll']:.5f} nan={r['nan_windows']} eval={r['eval_s']}s")
        dump()
    dump()
    log(f"done wall={time.perf_counter() - t_all:.1f}s loads={n_loads} -> {args.out}")
    return 0


def run_bf16(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    t_all = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir))
    windows, n_total = make_windows(tok, args.windows, args.seqlen)
    out: dict[str, Any] = {
        "model": str(args.bf16_dir),
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev),
        "dataset": "wikitext-2-raw-v1 test (local HF cache)",
        "windows": args.windows,
        "seqlen": args.seqlen,
        "results": {},
    }
    for name in args.bf16_dtypes:
        dt = {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]
        model = AutoModelForCausalLM.from_pretrained(str(args.bf16_dir), dtype=dt, attn_implementation="sdpa").to(dev)
        model.eval()
        r = eval_ppl(model, windows, dev)
        out["results"][name] = r
        print(f"[ppl bf16] weights cast to {name}: ppl={r['ppl']:.4f} nll={r['mean_nll']:.5f} eval={r['eval_s']}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        out["wall_s"] = round(time.perf_counter() - t_all, 1)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------- summarize


def summarize(args: argparse.Namespace) -> int:
    run_dir: Path = args.run_dir
    runs = [json.loads(Path(p).read_text()) for p in args.inputs]
    bf16 = json.loads(Path(args.bf16).read_text()) if args.bf16 else None

    cell: dict[tuple[str, int], dict[str, Any]] = {}
    configs = []
    for r in runs:
        for x in r["results"]:
            configs.append({"tag": r["tag"], "hist": x["hist"], "key": x["key"], "ppl": x["ppl"],
                            "mean_nll": x["mean_nll"], "uses": x["uses"]})
            for u in x["uses"]:
                cell[(u["policy"], int(u["ctx"]))] = {"ppl": x["ppl"], "hist": x["hist"], "tag": r["tag"]}
    pols = [p for p in POLICY_TAG if any(k[0] == p for k in cell)]
    ctxs = sorted({k[1] for k in cell})

    common = runs[0] if runs else {}
    payload = {
        "dataset": common.get("dataset"),
        "windows": common.get("windows"),
        "seqlen": common.get("seqlen"),
        "dtype": common.get("dtype"),
        "bf16_reference": bf16["results"] if bf16 else None,
        "table": {p: {str(c): cell[(p, c)]["ppl"] for c in ctxs if (p, c) in cell} for p in pols},
        "configs": configs,
        "runs": [{k: v for k, v in r.items() if k != "results"} for r in runs],
    }
    (run_dir / "ppl.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = [f"# Held-out PPL per bench bit config: {run_dir.name}", ""]
    md.append(
        f"wikitext-2-raw-v1 test, texts joined with `\\n\\n`, first {payload['windows']} non-overlapping "
        f"windows of {payload['seqlen']} tokens, mean token NLL -> exp. Nested models fp16 (sdpa). "
        "Each cell = PPL of the per-layer bit config that policy had at that ctx."
    )
    md.append("")
    if bf16:
        for name, r in bf16["results"].items():
            md.append(f"- BF16 reference (`Qwen3-8B-BF16`, weights loaded as {name}): PPL **{r['ppl']:.4f}**")
        md.append("")
    md += ["### PPL by ctx x policy", "", "| ctx | " + " | ".join(pols) + " |", "|---:|" + "---:|" * len(pols)]
    for c in ctxs:
        md.append(f"| {c} | " + " | ".join(f"{cell[(p, c)]['ppl']:.3f}" if (p, c) in cell else "" for p in pols) + " |")
    md.append("")
    md += ["### Bit config by ctx x policy", "", "| ctx | " + " | ".join(pols) + " |", "|---:|" + "---|" * len(pols)]
    for c in ctxs:
        md.append(f"| {c} | " + " | ".join(cell[(p, c)]["hist"] if (p, c) in cell else "" for p in pols) + " |")
    md.append("")
    md += ["### Distinct configs", "", "| ckpt | bits (count) | PPL | used by (policy@ctx) | per-layer bits (L0..L35) |",
           "|---|---|---:|---|---|"]
    for x in configs:
        uses = ", ".join(f"{u['policy']}@{u['ctx']}" for u in x["uses"])
        md.append(f"| {x['tag']} | {x['hist']} | {x['ppl']:.4f} | {uses} | `{x['key']}` |")
    md.append("")
    (run_dir / "ppl.md").write_text("\n".join(md) + "\n")
    print(f"[summary] wrote {run_dir / 'ppl.json'} {run_dir / 'ppl.md'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--run-dir", type=Path, required=True)
    c.add_argument("--tag", choices=["843", "842"], required=True)
    c.add_argument("--out", type=Path, required=True)

    for name in ("run", "bf16"):
        r = sub.add_parser(name)
        r.add_argument("--device", default="cuda:0")
        r.add_argument("--out", type=Path, required=True)
        r.add_argument("--bf16-dir", type=Path, default=QUANT / "Qwen3-8B-BF16")
        r.add_argument("--windows", type=int, default=40)
        r.add_argument("--seqlen", type=int, default=2048)
        if name == "run":
            r.add_argument("--ckpt", type=Path, required=True)
            r.add_argument("--configs", type=Path, required=True)
            r.add_argument("--limit-configs", type=int, default=0, help="first N configs (by precision) only")
            r.add_argument("--matgptq-dir", type=Path, default=Path("/home/r97002way/MatGPTQ"))
        else:
            r.add_argument("--bf16-dtypes", nargs="+", default=["float16", "bfloat16"], choices=["float16", "bfloat16"])

    s = sub.add_parser("summarize")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--bf16", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "collect":
        cfgs = collect(args.run_dir, args.tag)
        args.out.write_text(json.dumps(cfgs, indent=2) + "\n")
        for x in cfgs:
            print(f"{args.tag} {x['hist']:>16} {x['key']} uses={len(x['uses'])}")
        print(f"[collect] {len(cfgs)} distinct configs -> {args.out}")
        return 0
    if args.cmd == "run":
        return run(args)
    if args.cmd == "bf16":
        return run_bf16(args)
    return summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
