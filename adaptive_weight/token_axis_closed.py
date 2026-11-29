#!/usr/bin/env python3
"""Closed-loop token-axis run (.autopilot/PROGRESS.md next step 7). Nested Qwen3-8B (843), KV fp16 (kvq none),
no budget / arena. Greedy generation, one token at a time through the decode path (T=1).

Per item: one all-8-bit prefill (PreallocCache, logits_to_keep=1); before every policy the cache is cropped back to
the prompt length. The first output token is the argmax of the 8-bit prefill's last position (every policy except
fixed4). Policies:
  all8    every decode token at 8 bit (reference; must equal the stored fixed8 output)
  tau<t>  every decode token first computed with all layers at 4 bit; if its top1 - top2 logit gap < t, that 4-bit
          result (logits and the KV it wrote at its position) is discarded (cache cropped to the position) and the
          token is recomputed with all layers at 8 bit, whose logits and KV are used; the next token starts at 4 bit
          again. t = 0: never recomputed (p = 0).
  fixed4  4-bit prefill (rewrites the prompt KV) + all decode tokens at 4 bit; run last per item.
Gold-forced lp_sum (vt: ceiling_eval.gold_tokens / gen_lp; hotpotqa_e: longbench_lp, answers[0] + <|im_end|>, lp_sum
over the answer tokens): gold token 0 from the prefill logits (8 bit; fixed4: 4 bit); gold tokens fed one at a time
with the same policy (4 bit, recomputed at 8 bit when the gap < t).

Bit switch: "view" (default). All segments of the 8-bit code stay in VRAM; 4-bit reads pop the lowest segment's field
list from NestedLinear._seg_fields and set n_present 3 -> 2 (its buffers stay registered), so nested_kernels /
decode_step read only the top 4 bits (mode, offset and field pointers follow n_present). 8-bit reads restore it.
No copy. --check-view compares, on a short prompt, the view's 4-bit logits with a real demotion
(transition.take_host_copy + apply_state 8 -> 4 -> 8) and the 8-bit logits before / after.

Timing (torch.cuda.synchronize before and after each part): per decode token the 4-bit compute (forward + top-2),
the 8-bit compute (recompute, or every token for all8), the switch (crop + view change to 8 and back to 4).

  python token_axis_closed.py --task vt --ctx 4096 --items 0:200 --device cuda:1 --out-dir D --taus 0,1.0,2.0
  python token_axis_closed.py --task hotpotqa_e --items 0:300 --device cuda:1 --out-dir D --taus 0,1.0,2.0

Records: D/closed_lane{lane}.jsonl, one line per (item, policy); (task, ctx, item, policy) already present in any
closed_lane*.jsonl of D is skipped (all8 is recomputed for comparisons when an item has missing policies).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, score, strip_think  # noqa: E402
from token_axis_probe import LB_DIR, VT_OLD, build_items, g5, merge_settings, now, read_old  # noqa: E402

N_LAYERS = 36
TASKS = ("vt", "hotpotqa_e")


def pname(tau: float) -> str:
    return f"tau{tau:g}"


def read_done(out: Path) -> set[tuple]:
    done = set()
    for p in out.glob("closed_lane*.jsonl"):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["task"], int(r["ctx"]), int(r["item"]), r["policy"]))
    return done


class BitView:
    """All-layer 8 <-> 4 bit read switch over NestedLinear segment lists (no copy, buffers stay in VRAM)."""

    def __init__(self, model) -> None:
        from nested_linear import nested_modules

        self.mods = [m for _n, m in nested_modules(model)]
        for m in self.mods:
            if tuple(m.widths) != (3, 1, 4):
                raise RuntimeError(f"BitView expects the 843 layout, got {m.widths}")
        self.stash: list | None = None

    def state(self) -> int:
        b = {m.bits for m in self.mods}
        if len(b) != 1:
            raise RuntimeError(f"mixed bits {b}")
        return b.pop()

    def set(self, bits: int) -> None:
        if bits == 4 and self.stash is None:
            if self.mods[0].n_present != 3:
                raise RuntimeError(f"view 8 -> 4 from {self.mods[0].bits} bits")
            self.stash = [m._seg_fields.pop() for m in self.mods]
            for m in self.mods:
                m.n_present -= 1
        elif bits == 8 and self.stash is not None:
            for m, f in zip(self.mods, self.stash):
                m._seg_fields.append(f)
                m.n_present += 1
            self.stash = None
        elif bits not in (4, 8):
            raise ValueError(bits)


class Closed:
    def __init__(self, dev, log) -> None:
        import torch

        from nested_linear import load_nested_model

        self.dev = dev
        self.log = log
        _, self.model, self.info = load_nested_model(BF16_DIR, CKPT["843"], 8, str(dev), log=log)
        self.view = BitView(self.model)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        torch.cuda.synchronize(dev)

    def sync(self) -> None:
        import torch

        torch.cuda.synchronize(self.dev)

    def fwd(self, cache, tid: int, pos: int):
        import torch

        o = self.model(input_ids=torch.tensor([[tid]], device=self.dev), past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[pos]], device=self.dev))
        lg = o.logits[0, -1].float()
        del o
        return lg

    def prefill(self, cache, ids):
        import torch

        from ceiling_eval import crop_cache

        if cache.layers[0].kb is not None:
            crop_cache(cache, 0)
        self.sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        lg = o.logits[0, -1].float()
        del o
        self.sync()
        return lg, time.perf_counter() - t0

    def step(self, cache, tid: int, pos: int, mode: str, tau: float, T: dict[str, list]):
        """One token at position pos. mode all8 / all4 / tau. Returns the logits used."""
        import torch

        from ceiling_eval import crop_cache

        with torch.no_grad():
            if mode in ("all8", "all4"):
                self.sync()
                t0 = time.perf_counter()
                lg = self.fwd(cache, tid, pos)
                v = lg.topk(2).values
                gap = float(v[0] - v[1])
                self.sync()
                T["t8" if mode == "all8" else "t4"].append(time.perf_counter() - t0)
                T["gap"].append(gap)
                return lg
            self.sync()
            t0 = time.perf_counter()
            lg = self.fwd(cache, tid, pos)
            v, ix = lg.topk(2)
            gap = float(v[0] - v[1])
            top4 = int(ix[0])
            self.sync()
            T["t4"].append(time.perf_counter() - t0)
            T["gap"].append(gap)
            if gap >= tau:
                T["recomp"].append(False)
                return lg
            del lg
            t0 = time.perf_counter()
            crop_cache(cache, pos)
            self.view.set(8)
            self.sync()
            sw = time.perf_counter() - t0
            t0 = time.perf_counter()
            lg = self.fwd(cache, tid, pos)
            top8 = int(lg.argmax())
            self.sync()
            T["t8"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            self.view.set(4)
            self.sync()
            T["tsw"].append(sw + time.perf_counter() - t0)
            T["recomp"].append(True)
            T["flip"].append(top4 != top8)
            return lg

    def generate(self, cache, n_in: int, L0, max_new: int, mode: str, tau: float) -> tuple[list[int], dict]:
        from ceiling_eval import crop_cache

        crop_cache(cache, n_in)
        T: dict[str, list] = {"t4": [], "t8": [], "tsw": [], "gap": [], "recomp": [], "flip": []}
        y = [int(L0.argmax())]
        t0 = time.perf_counter()
        while len(y) < max_new and y[-1] not in self.eos:
            lg = self.step(cache, y[-1], n_in + len(y) - 1, mode, tau, T)
            y.append(int(lg.argmax()))
            del lg
        T["wall"] = time.perf_counter() - t0
        return y, T

    def gold_lp(self, cache, n_in: int, L0, gold: list[int], mode: str, tau: float) -> tuple[list[float], dict]:
        import torch

        from ceiling_eval import crop_cache

        crop_cache(cache, n_in)
        T: dict[str, list] = {"t4": [], "t8": [], "tsw": [], "gap": [], "recomp": [], "flip": []}
        lp = [float(torch.log_softmax(L0, dim=-1)[gold[0]])]
        for j in range(len(gold) - 1):
            lg = self.step(cache, gold[j], n_in + j, mode, tau, T)
            lp.append(float(torch.log_softmax(lg, dim=-1)[gold[j + 1]]))
            del lg
        return lp, T

    def check_view(self, ids_full, n: int = 256) -> dict[str, Any]:
        """View 4-bit logits vs real demotion (prefill last position + one decode token), 8 bit before/after."""
        import torch

        from kv_prealloc import PreallocCache
        from transition import apply_state, take_host_copy

        ids = {k: v[:, :n] for k, v in ids_full.items()}
        n = int(ids["input_ids"].shape[1])

        def run():
            cache = PreallocCache(N_LAYERS, n + 4)
            with torch.no_grad():
                o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                l0 = o.logits[0, -1].float()
                l1 = self.fwd(cache, int(l0.argmax()), n)
            return torch.stack([l0, l1])

        assert self.view.state() == 8
        L8a = run()
        self.view.set(4)
        L4v = run()
        self.view.set(8)
        host = take_host_copy(self.model, to_bits=4, pin=False, log=self.log)
        r1 = apply_state(self.model, [4] * N_LAYERS, host=host)
        L4r = run()
        r2 = apply_state(self.model, [8] * N_LAYERS, host=host)
        L8b = run()
        host.close()
        del host
        gc.collect()
        self.view = BitView(self.model)
        res = {"prompt_tokens": n, "view4_vs_real4_maxabs": float((L4v - L4r).abs().max()),
               "view4_vs_real4_top1_eq": bool((L4v.argmax(-1) == L4r.argmax(-1)).all()),
               "real8_before_vs_after_maxabs": float((L8a - L8b).abs().max()),
               "view4_vs_8_maxabs": float((L4v - L8a).abs().max()),
               "real_transition_s": {"to4": round(r1["seconds"], 4), "to8": round(r2["seconds"], 4)},
               "real_transition_bytes": {"down": r1["bytes_down"], "up": r2["bytes_up"]}}
        self.log(f"[check-view] {res}")
        return res


def tsum(T: dict) -> dict[str, Any]:
    return {"n4": len(T["t4"]), "t4_s": round(sum(T["t4"]), 5), "n8": len(T["t8"]), "t8_s": round(sum(T["t8"]), 5),
            "nsw": len(T["tsw"]), "tsw_s": round(sum(T["tsw"]), 5)}


def gold_for(task: str, tok, it: dict[str, Any]) -> tuple[list[int], int, list | None, str]:
    """(forced ids, m = tokens counted in lp_sum, name token spans (vt) or None, gold text)."""
    if task == "vt":
        from ceiling_eval import gold_tokens

        text, ids, name_tok = gold_tokens(tok, "vt", it["pr"])
        return ids, len(ids), name_tok, text
    from longbench_lp import END_TOKEN

    answer = str(it["answers"][0])
    ans = [int(x) for x in tok(answer, add_special_tokens=False).input_ids]
    return ans + [int(tok.convert_tokens_to_ids(END_TOKEN))], len(ans), None, answer


def old_lp(task: str, ctx: int) -> dict[int, float]:
    """Stored fixed8 (kvq none) lp_sum by item (vt ceiling records); {} if none."""
    if task != "vt" or VT_OLD.get(ctx) is None:
        return {}
    old = read_old(sorted(VT_OLD[ctx].glob("records_lane*.jsonl")), lambda r: int(r["item"]),
                   lambda r: r["task"] == "vt" and int(r["ctx"]) == ctx and r.get("cfg_name") == "fixed8"
                   and r.get("kvq", "none") == "none")
    return {k: float(r["lp_sum"]) for k, r in old.items() if r.get("lp_sum") is not None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--ctx", type=int, default=0, help="vt prompt length (ignored for hotpotqa_e)")
    ap.add_argument("--items", required=True, help="a:b (vt item ids; hotpotqa_e: positions in the selection)")
    ap.add_argument("--device", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--taus", required=True, help="comma list of gap thresholds (logit units), e.g. 0,1.0,2.0")
    ap.add_argument("--max-new", type=int, default=None, help="default: vt settings / LongBench maxlen")
    ap.add_argument("--lane", type=int, default=None, help="records file closed_lane{lane}.jsonl (default: device index)")
    ap.add_argument("--check-view", action="store_true", help="compare view 4-bit with a real demotion first")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    if args.task != "vt":
        args.ctx = 0
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    if len(set(pname(t) for t in taus)) != len(taus):
        raise SystemExit(f"[error] duplicate taus {taus}")
    policies = ["all8"] + [pname(t) for t in taus] + ["fixed4"]
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    lane = args.lane if args.lane is not None else (dev.index or 0)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[tac lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    items, sett = build_items(args, tok)
    merge_settings(out / "settings.json", f"{args.task}|{args.ctx}", sett)
    merge_settings(out / "settings.json", "_closed", {
        "bit_switch": "view: all 8-bit segments stay in VRAM; 4-bit reads hide the lowest segment "
                      "(NestedLinear._seg_fields / n_present 3 -> 2), no copy (BitView)",
        "prefill": "all 8 bit once per item (fixed4: own 4-bit prefill), PreallocCache cropped to the prompt per policy",
        "first_token": "argmax of the prefill's last position (8 bit; fixed4: 4 bit)",
        "tau": "decode token at 4 bit; top1 - top2 logit gap (fp32 of the fp16 logits) < tau -> discard (crop KV to "
               "the position), recompute at 8 bit, use its logits and KV; next token at 4 bit",
        "all8": "every decode token at 8 bit (reference = fixed8)", "fixed4": "4-bit prefill + 4-bit decode",
        "lp": "gold forced with the same policy; vt ceiling_eval.gold_tokens, hotpotqa_e longbench_lp answers[0] + "
              "<|im_end|> (lp_sum over answer tokens)",
        "timing": "torch.cuda.synchronize before/after: t4 = 4-bit forward + top2, t8 = 8-bit forward + argmax "
                  "(all8: + top2), tsw = crop + view 4->8 + view 8->4 per recompute",
        "ckpt": str(CKPT["843"]), "kvq": "none"})
    done = read_done(out)
    todo = [(it, [p for p in policies if (args.task, args.ctx, it["item"], p) not in done]) for it in items]
    todo = [(it, need) for it, need in todo if need]
    log(f"task={args.task} ctx={args.ctx} items={args.items} n={len(items)} pending={len(todo)} policies={policies} "
        f"device={dev}")
    if not todo and not args.check_view:
        return 0
    C = Closed(dev, log)
    if args.check_view:
        ids = tok(items[0]["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(dev) for k, v in ids.items()}
        res = C.check_view(ids)
        res["t"] = now()
        (out / f"view_check_lane{lane}.json").write_text(json.dumps(res, indent=2) + "\n")
        del ids
    if not todo:
        return 0
    lp_old = old_lp(args.task, args.ctx)
    app = Appender(out / f"closed_lane{lane}.jsonl")
    errp = out / f"errors_lane{lane}.jsonl"
    from kv_prealloc import PreallocCache

    agg: dict[str, list] = {p: [0, 0, 0, 0] for p in policies}  # items, decode tokens, recomputed, eq all8
    chk = {"old_cmp": 0, "old_eq": 0}
    t_lane = time.perf_counter()
    for k, (it, need) in enumerate(todo):
        sha = hashlib.sha1(it["prompt"].encode()).hexdigest()[:16]
        t_it = time.perf_counter()
        try:
            C.view.set(8)
            ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {kk: v.to(dev) for kk, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            mx = int(it["max_new"])
            gold, m_lp, name_tok, gold_text = gold_for(args.task, tok, it)
            cache = PreallocCache(N_LAYERS, n_in + max(mx, len(gold)) + 8)
            L8, pre8 = C.prefill(cache, ids)
            res: dict[str, dict] = {}
            for p in [q for q in policies if q != "fixed4"]:
                if p != "all8" and p not in need:
                    continue
                mode, tau = ("all8", 0.0) if p == "all8" else ("tau", taus[policies.index(p) - 1])
                C.view.set(8 if mode == "all8" else 4)
                y, T = C.generate(cache, n_in, L8, mx, mode, tau)
                lp, TL = C.gold_lp(cache, n_in, L8, gold, mode, tau)
                C.view.set(8)
                res[p] = {"y": y, "T": T, "lp": lp, "TL": TL, "tau": None if mode == "all8" else tau,
                          "prefill_s": pre8}
            if "fixed4" in need:
                C.view.set(4)
                L4, pre4 = C.prefill(cache, ids)
                y, T = C.generate(cache, n_in, L4, mx, "all4", 0.0)
                lp, TL = C.gold_lp(cache, n_in, L4, gold, "all4", 0.0)
                C.view.set(8)
                res["fixed4"] = {"y": y, "T": T, "lp": lp, "TL": TL, "tau": None, "prefill_s": pre4}
                del L4
            del cache, ids, L8
        except torch.OutOfMemoryError as e:
            C.view.set(8)
            with errp.open("a") as f:
                f.write(json.dumps({"task": args.task, "ctx": args.ctx, "item": it["item"],
                                    "error": f"OOM: {str(e)[:200]}", "t": now()}) + "\n")
            log(f"OOM item {it['item']}: {str(e)[:160]}")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        y8 = res["all8"]["y"]
        out8 = tok.decode(y8, skip_special_tokens=True)
        for p in [q for q in policies if q in need]:
            r = res[p]
            y, T, lp, TL = r["y"], r["T"], r["lp"], r["TL"]
            text = tok.decode(y, skip_special_tokens=True)
            pref = 0
            while pref < min(len(y), len(y8)) and y[pref] == y8[pref]:
                pref += 1
            eq = y == y8
            n_dec = max(0, len(y) - 1)
            rec: dict[str, Any] = {"task": args.task, "ctx": args.ctx, "item": it["item"], "policy": p, "tau": r["tau"],
                                   "prompt_sha1": sha,
                                   "prompt_sha1_eq_old": None if it["old_sha1"] is None else sha == it["old_sha1"]}
            for kk in ("idx", "_id", "length", "truncated"):
                if kk in it:
                    rec[kk] = it[kk]
            rec.update({"n_in": n_in, "output": text, "y": y, "n_tok": len(y), "n_decode": n_dec,
                        "eos_end": bool(y and y[-1] in C.eos), "n_recomp": sum(T["recomp"]),
                        "p_real": (sum(T["recomp"]) / n_dec) if n_dec and p.startswith("tau") else
                        (1.0 if p == "all8" and n_dec else 0.0),
                        "n_flip": sum(T["flip"]), "eq_all8": eq, "first_diff": None if eq else pref,
                        "prefix_eq_all8": pref, "n_tok_all8": len(y8)})
            if p == "all8":
                rec["eq_old_fixed8"] = None if it["old_output"] is None else text == it["old_output"]
                if it["old_output"] is not None:
                    chk["old_cmp"] += 1
                    chk["old_eq"] += 1 if rec["eq_old_fixed8"] else 0
            o = strip_think(text)
            if args.task == "vt":
                from ceiling_eval import _f1, _prec

                sc = score("vt", it["pr"], o)
                rec.update({"score": sc["score"], "strict": sc["strict"], "n_found": sc["n_found"],
                            "n_distractor_names": sc["n_distractor_names"]})
                rec["precision"], rec["f1"] = round(_prec(rec), 6), round(_f1(rec), 6)
            else:
                import longbench_eval as lbe

                rec["score"] = lbe.score_item(args.task, o, list(it["answers"]))
                rec["f1"] = rec["score"]
            s = sum(lp[:m_lp])
            rec.update({"gold_text": gold_text, "n_gold_tok": m_lp, "lp_tok": [round(x, 4) for x in lp],
                        "lp_sum": round(s, 4), "lp_first": round(lp[0], 4),
                        "lp_n_recomp": sum(TL["recomp"]), "lp_n_flip": sum(TL["flip"]), "lp_n_decode": len(gold) - 1})
            if name_tok is not None:
                rec["lp_names"] = [round(sum(lp[t] for t in tt), 4) for tt in name_tok]
            if len(lp) > m_lp:
                rec["lp_end"] = round(lp[m_lp], 4)
            if p == "all8" and it["item"] in lp_old:
                rec["lp_sum_old_fixed8"] = lp_old[it["item"]]
            ts = tsum(T)
            ts.update({"decode_wall_s": round(T["wall"], 5), "prefill_s": round(r["prefill_s"], 5)})
            ts["lp"] = tsum(TL)
            rec["times"] = ts
            rec["gap"] = [g5(x) for x in T["gap"]]
            rec["recomp"] = T["recomp"]
            rec.update({"lane": lane, "device": str(dev), "t": now()})
            app.write(rec)
            a = agg[p]
            a[0] += 1
            a[1] += n_dec
            a[2] += rec["n_recomp"]
            a[3] += 1 if eq else 0
        if (k + 1) % 10 == 0 or k + 1 == len(todo) or k < 3:
            s = " ".join(f"{p}: p={a[2] / max(1, a[1]):.3f} eq8={a[3]}/{a[0]}" for p, a in agg.items() if a[0])
            log(f"  {k + 1}/{len(todo)} item {it['item']} n_in={n_in} n_tok8={len(y8)} "
                f"{time.perf_counter() - t_it:.1f}s | all8==old {chk['old_eq']}/{chk['old_cmp']} | {s} | "
                f"elapsed {time.perf_counter() - t_lane:.0f}s")
    log(f"lane done: {agg} {chk}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
