#!/usr/bin/env python3
"""GPU checks of the request-start transition (transition.py: demote + promote from a host copy).

(a) all-8 logits -> apply_state(T28) -> apply_state(all-8): every NestedLinear code() hash equals the
    original and logits are bit-identical (torch.equal) to the first all-8 logits.
(b) T28 reached by apply_state (from all-8, and via all-4 -> T28 which promotes 8 layers) gives logits
    bit-identical to a freshly loaded model put into T28 the ceiling_eval way (demote_layer per layer).
(c) per-layer promote / demote time (ms, synchronized) and bytes, over --timing-reps repetitions.
(d) --cycles x (all-8 -> T28 -> P9 -> all-8): memory_allocated / memory_reserved before, after, max.

--arena 1 puts the demotable segments in a WeightArena with transition.task_order() (P2 c G4 c P9 c ...
c T28 are prefixes) and runs (a) with the ArenaCache (KV in the arena). Logits for (b) use a DynamicCache.
Results: <out>/check.json; one PASS/FAIL line per check.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from nested_linear import (  # noqa: E402
    bit_states,
    demote_layer,
    layer_bits,
    load_nested_model,
    nested_modules,
    promote_layer,
    widths_for_ckpt,
)
from nested_longctx_eval import BF16_DIR, CKPT  # noqa: E402
from transition import apply_state, bits_str, parse_bits, take_host_copy, task_order  # noqa: E402

TEXT = (
    "The river town kept its records in a stone hall by the bridge. Each spring the clerks counted the boats, "
    "the bales of wool, and the barrels of salted fish, and wrote the numbers in long ledgers bound in leather. "
    "When the flood of the ninth year carried away the eastern mill, the ledgers were the only account of what "
    "had been lost, and the council used them to divide the repairs among the guilds. "
)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_ids(tok, ctx: int, dev) -> torch.Tensor:
    text, ids = TEXT, []
    while len(ids) < ctx:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        text += TEXT
    return torch.tensor([ids[:ctx]], dtype=torch.long, device=dev)


def reset_cache(cache) -> None:
    if cache is not None:
        for layer in cache.layers:
            layer.reset()


@torch.no_grad()
def run_logits(model, ids: torch.Tensor, n_decode: int, keep: int, cache=None) -> torch.Tensor:
    """Prefill (last `keep` positions' logits) + n_decode greedy steps; fp16 logits on CPU."""
    reset_cache(cache)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=keep)
    logits = [out.logits[0].cpu()]
    pkv = out.past_key_values
    nxt = out.logits[0, -1].argmax().view(1, 1)
    for _ in range(n_decode):
        out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        logits.append(out.logits[0, -1:].cpu())
        nxt = out.logits[0, -1].argmax().view(1, 1)
    del out, pkv
    reset_cache(cache)
    return torch.cat(logits)


def code_hashes(model) -> dict[str, str]:
    out = {}
    for name, m in nested_modules(model):
        out[name] = hashlib.sha256(m.code().cpu().numpy().tobytes()).hexdigest()
    return out


def diff_info(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    d = (a.float() - b.float()).abs()
    return {"max_abs_diff": float(d.max()), "n_diff": int((d > 0).sum()), "n": int(d.numel())}


def mem(dev) -> dict[str, int]:
    torch.cuda.synchronize(dev)
    return {"alloc": int(torch.cuda.memory_allocated(dev)), "rsvd": int(torch.cuda.memory_reserved(dev))}


def stats(xs: list[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", choices=sorted(CKPT), default="843")
    p.add_argument("--ctx", type=int, default=2048, help="prompt tokens")
    p.add_argument("--arena", type=int, choices=(0, 1), default=0)
    p.add_argument("--out", type=Path, default=None, help="default results/<now>_transition_check_arena<0|1>")
    p.add_argument("--decode", type=int, default=8, help="greedy decode steps after the prefill")
    p.add_argument("--keep", type=int, default=16, help="prefill positions whose logits are compared")
    p.add_argument("--timing-layers", type=int, default=6, help="first N layers of task_order() for (c)")
    p.add_argument("--timing-reps", type=int, default=5)
    p.add_argument("--cycles", type=int, default=50)
    args = p.parse_args()

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    out = args.out or ROOT / "results" / f"{now()}_transition_check_arena{args.arena}"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT[args.tag]
    res: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}, "checks": {}}

    def log(msg: str) -> None:
        print(msg, flush=True)

    def save() -> None:
        (out / "check.json").write_text(json.dumps(res, indent=2))

    def verdict(name: str, ok: bool, info: dict[str, Any]) -> None:
        res["checks"][name] = {"pass": bool(ok), **info}
        short = {k: v for k, v in info.items() if not isinstance(v, (dict, list))}
        print(f"[{name}] {'PASS' if ok else 'FAIL'} {short}", flush=True)
        save()

    def fail(name: str, e: BaseException) -> None:
        traceback.print_exc()
        verdict(name, False, {"error": f"{type(e).__name__}: {e}"})

    # ---------------------------------------------------------------- load
    tok, model, load_info = load_nested_model(BF16_DIR, ckpt, 8, str(dev), log=log)
    n = int(model.config.num_hidden_layers)
    order, prefix = task_order(n)
    res.update({"load_info": load_info, "task_order": order, "task_prefix": prefix})
    arena = cache = None
    if args.arena:
        from arena import WeightArena

        cfg = model.config
        head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        tok_bytes = n * 2 * int(cfg.num_key_value_heads) * head_dim * 2
        arena = WeightArena(model, n, [(order, 4)], device=dev,
                            headroom_bytes=(args.ctx + args.decode + 64) * tok_bytes, log=log)
        cache = arena.make_cache()
        res["arena"] = arena.info()
    gc.collect()
    torch.cuda.empty_cache()
    host = take_host_copy(model, log=log)
    res["host"] = host.info()
    res["mem_after_load"] = mem(dev)
    save()
    ids = make_ids(tok, args.ctx, dev)
    T28, P9 = parse_bits("T28", n), parse_bits("P9", n)
    ALL8, ALL4 = [8] * n, [4] * n

    def go(target) -> dict[str, Any]:
        return apply_state(model, target, arena=arena, host=host, cache=cache)

    # ---------------------------------------------------------------- (a)
    LT28 = None
    try:
        t0 = time.perf_counter()
        h0 = code_hashes(model)
        L8 = run_logits(model, ids, args.decode, args.keep, cache)
        L8r = run_logits(model, ids, args.decode, args.keep, cache)
        r_down = go(T28)
        LT28 = run_logits(model, ids, args.decode, args.keep, None)
        r_up = go(ALL8)
        h1 = code_hashes(model)
        L8b = run_logits(model, ids, args.decode, args.keep, cache)
        bad = sorted(k for k in h0 if h0[k] != h1.get(k))
        eq = torch.equal(L8, L8b)
        verdict("a_roundtrip", not bad and eq, {
            "codes_equal": not bad, "n_code_mismatch": len(bad), "code_mismatch": bad[:20],
            "logits_equal": eq, **diff_info(L8, L8b),
            "baseline_repeat_equal": torch.equal(L8, L8r),
            "down": r_down, "up": r_up, "seconds": round(time.perf_counter() - t0, 1),
        })
    except Exception as e:  # noqa: BLE001
        fail("a_roundtrip", e)
        L8 = None

    # ---------------------------------------------------------------- (c)
    try:
        layers = order[: args.timing_layers]
        tim = {L: {"demote_ms": [], "promote_ms": [], "bytes": None} for L in layers}
        if layer_bits(model, n) != ALL8:
            go(ALL8)
        reset_cache(cache)
        nb = host.is_pinned
        for _rep in range(args.timing_reps):
            for L in layers:  # demote in arena order
                torch.cuda.synchronize(dev)
                t = time.perf_counter()
                if arena is not None:
                    b = arena.demote_next(model, 1)["freed"]
                else:
                    b = demote_layer(model, L, 4)
                torch.cuda.synchronize(dev)
                tim[L]["demote_ms"].append((time.perf_counter() - t) * 1e3)
                tim[L]["bytes"] = int(b)
            for L in reversed(layers):  # promote in reverse
                torch.cuda.synchronize(dev)
                t = time.perf_counter()
                if arena is not None:
                    r = arena.promote_prev(model, 1, host, kv_tokens_in_use=0, non_blocking=nb)
                    if r["layers"] != [L]:
                        raise RuntimeError(f"promote_prev restored {r['layers']}, expected [{L}]")
                    b = r["restored"]
                else:
                    b = promote_layer(model, L, 8, host, non_blocking=nb)
                torch.cuda.synchronize(dev)
                tim[L]["promote_ms"].append((time.perf_counter() - t) * 1e3)
                if b != tim[L]["bytes"]:
                    raise RuntimeError(f"layer {L}: promoted {b} B != demoted {tim[L]['bytes']} B")
        per = {str(L): {"bytes": v["bytes"], "demote_ms": stats(v["demote_ms"]), "promote_ms": stats(v["promote_ms"]),
                        "promote_GBps": v["bytes"] / (statistics.fmean(v["promote_ms"]) * 1e-3) / 1e9}
               for L, v in tim.items()}
        allp = [x for v in tim.values() for x in v["promote_ms"]]
        alld = [x for v in tim.values() for x in v["demote_ms"]]
        ok = layer_bits(model, n) == ALL8
        verdict("c_timing", ok, {"host_memory": host.memory, "non_blocking": nb,
                                 "promote_ms_mean": statistics.fmean(allp), "promote_ms_max": max(allp),
                                 "demote_ms_mean": statistics.fmean(alld), "demote_ms_max": max(alld),
                                 "per_layer": per})
    except Exception as e:  # noqa: BLE001
        fail("c_timing", e)

    # ---------------------------------------------------------------- (d)
    try:
        if layer_bits(model, n) != ALL8:
            go(ALL8)
        m0 = mem(dev)
        mx = dict(m0)
        after = []
        step_s = {"T28": [], "P9": [], "all8": []}
        for _i in range(args.cycles):
            for name, tgt in (("T28", T28), ("P9", P9), ("all8", ALL8)):
                r = go(tgt)
                step_s[name].append(r["seconds"] * 1e3)
                m = mem(dev)
                mx = {k: max(mx[k], m[k]) for k in mx}
            after.append(mem(dev))
        m1 = after[-1]
        info = {
            "before": m0, "after": m1, "max": mx,
            "growth_alloc": m1["alloc"] - m0["alloc"], "growth_rsvd": m1["rsvd"] - m0["rsvd"],
            "growth_after_first_cycle": {k: m1[k] - after[0][k] for k in m1},
            "step_ms": {k: stats(v) for k, v in step_s.items() if v},
        }
        if L8 is not None:
            L8c = run_logits(model, ids, args.decode, args.keep, cache)
            info["post_cycles_logits_equal"] = torch.equal(L8, L8c)
        ok = info["growth_alloc"] == 0 and info["growth_after_first_cycle"]["rsvd"] == 0 \
            and info.get("post_cycles_logits_equal", True)
        verdict("d_cycles", ok, info)
    except Exception as e:  # noqa: BLE001
        fail("d_cycles", e)

    # ---------------------------------------------------------------- (b) part 1: via all-4 (promotes 8 layers)
    LT28_via4 = None
    try:
        go(ALL4)
        r = go(T28)
        LT28_via4 = run_logits(model, ids, args.decode, args.keep, None)
        res["b_via_all4_transition"] = r
    except Exception as e:  # noqa: BLE001
        fail("b_t28_vs_ceiling", e)

    # free, then the reference T28 the ceiling_eval way
    del model, cache, arena
    torch.cuda.synchronize(dev)
    host.close()
    gc.collect()
    torch.cuda.empty_cache()
    if "b_t28_vs_ceiling" not in res["checks"]:
        try:
            _, model, _ = load_nested_model(BF16_DIR, ckpt, 8, str(dev), log=log)
            states = bit_states(widths_for_ckpt(ckpt)[1])
            cur = layer_bits(model, n)
            for L in range(n):
                while cur[L] != T28[L]:
                    nxt = states[states.index(cur[L]) + 1]
                    demote_layer(model, L, nxt)
                    cur[L] = nxt
            gc.collect()
            torch.cuda.empty_cache()
            if layer_bits(model, n) != T28:
                raise RuntimeError(f"reference state {bits_str(layer_bits(model, n))} != T28")
            REF = run_logits(model, ids, args.decode, args.keep, None)
            e1 = LT28 is not None and torch.equal(LT28, REF)
            e2 = torch.equal(LT28_via4, REF)
            info = {"from_all8_equal": e1, "via_all4_equal": e2, "via_all4": diff_info(LT28_via4, REF)}
            if LT28 is not None:
                info["from_all8"] = diff_info(LT28, REF)
            verdict("b_t28_vs_ceiling", e1 and e2, info)
            del model
        except Exception as e:  # noqa: BLE001
            fail("b_t28_vs_ceiling", e)
    gc.collect()
    torch.cuda.empty_cache()

    passed = all(c["pass"] for c in res["checks"].values())
    res["all_pass"] = passed
    save()
    print(f"[done] {'ALL PASS' if passed else 'SOME FAIL'} -> {out / 'check.json'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
