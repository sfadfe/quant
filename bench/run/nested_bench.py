#!/usr/bin/env python3
"""Pre-fusion L-sweep bench for nested (MatGPTQ) checkpoints with NestedLinear.

Mirrors hf_mixed_demote.py --mode lsweep: per context checkpoint L, fire the soft
occupancy trigger on projected usage (alloc + L * kv_mib_per_tok), then generate on
a filler haystack of L tokens (needle at depth 0.25; warmup 8 tokens, then
speed_repeats x decode_tokens greedy), then short_qa (512-token needle prompt,
12 new tokens, greedy). KV quantization off. One policy per process.

Records per checkpoint: task wall time (haystack generate: prefill + decode),
prefill / decode seconds, peak VRAM (max_memory_allocated / reserved), short_qa,
demote events, bits per layer. Peak allocated > budget -> over_budget.

  python nested_bench.py --policy adaptive843 --device cuda:1 --out-dir results/<stamp>
  python nested_bench.py --summarize results/<stamp>
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from hf_mixed_demote import BuildHaystack, BuildShortQa, ScoreNeedle  # noqa: E402
from occupancy_ctrl import LayerRank, OccupancyCtrl  # noqa: E402

QUANT = Path("/home/r97002way/quant/quantized")
RES = ROOT / "results"
DEFAULT_CHECKPOINTS = list(range(2048, 32768 + 1, 2048))

# Policy -> (nested tag, start bits, [(rank key, to_bits), ...]) // 정책 -> (nested 태그, 시작 비트, [(순위 키, 목표 비트), ...])
POLICIES: dict[str, tuple[str, int, list[tuple[str, int]]]] = {
    "fixed8": ("843", 8, []),
    "fixed4": ("843", 4, []),
    "fixed3": ("843", 3, []),
    "adaptive843": ("843", 8, [("rank_8to4", 4), ("rank_843_4to3", 3)]),
    "adaptive842": ("842", 8, [("rank_8to4", 4), ("rank_842_4to2", 2)]),
}


def Mib(x: float) -> float:
    return round(x / 2**20, 1)


class _TokTimer:
    """generate() streamer: put() is called with the prompt, then once per new token
    (after next_tokens.cpu(), i.e. synchronized)."""

    def __init__(self) -> None:
        self.t: list[float] = []

    def put(self, value) -> None:
        self.t.append(time.perf_counter())

    def end(self) -> None:
        pass


def TimedGenerate(model, ids: dict[str, Any], max_new: int, cache=None, kv: str = "prealloc") -> dict[str, Any]:
    import torch

    timer = _TokTimer()
    kw = {}
    if cache is not None:
        cache.reset()
        kw["past_key_values"] = cache
    elif kv == "prealloc":
        from kv_prealloc import PreallocCache

        # Per-call cache, freed on return (keeps KV out of the between-call alloc reading) // 호출별 캐시, 반환 시 해제 (호출 간 할당 측정에서 KV 제외)
        n_layers = model.config.get_text_config().num_hidden_layers
        kw["past_key_values"] = PreallocCache(n_layers, int(ids["input_ids"].shape[1]) + max_new)
    elif kv != "dynamic":
        raise ValueError(f"unknown kv cache {kv!r}")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, streamer=timer, **kw)
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    n_new = int(out.shape[1]) - int(ids["input_ids"].shape[1])
    t_first = timer.t[1] if len(timer.t) > 1 else t_end
    return {
        "out": out,
        "total_s": t_end - t0,
        "prefill_s": t_first - t0,
        "decode_s": t_end - t_first,
        "new_tokens": n_new,
    }


def BitsHist(bits: list[int]) -> dict[str, int]:
    h: dict[str, int] = {}
    for b in bits:
        h[str(b)] = h.get(str(b), 0) + 1
    return dict(sorted(h.items(), key=lambda kv: -int(kv[0])))


def RunPolicy(args: argparse.Namespace) -> int:
    import torch

    import nested_linear
    from nested_linear import DemoteLayer, LayerBits, LoadNestedModel

    policy = args.policy
    tag, start_bits, phases_spec = POLICIES[policy]
    ckpt = Path(args.ckpt_843 if tag == "843" else args.ckpt_842)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"raw_{policy}.json"
    budget_mib = args.budget_gib * 1024.0

    def Log(msg: str) -> None:
        print(f"[{policy}] {msg}", flush=True)

    t_load = time.perf_counter()
    tok, model, load_info = LoadNestedModel(
        args.bf16_dir, ckpt, start_bits, str(dev), matgptq_dir=args.matgptq_dir, log=Log
    )
    arena = arena_cache = None
    if args.arena:
        from arena import WeightArena

        arena = WeightArena(
            model,
            int(model.config.num_hidden_layers),
            [(LayerRank.Load(getattr(args, key)).demote_order, to_bits) for key, to_bits in phases_spec],
            device=dev,
            headroom_bytes=int(args.arena_kv_headroom_gib * 2**30),
            total_bytes=None if args.arena_gib is None else int(args.arena_gib * 2**30),
            log=Log,
        )
        arena_cache = arena.MakeCache()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    n_layers = int(model.config.num_hidden_layers)
    cold_alloc = torch.cuda.memory_allocated()
    cold_rsvd = torch.cuda.memory_reserved()
    load_s = time.perf_counter() - t_load
    Log(f"cold alloc={Mib(cold_alloc)} MiB rsvd={Mib(cold_rsvd)} MiB bits={BitsHist(LayerBits(model, n_layers))} load={load_s:.1f}s")

    # Soft occupancy controllers, one per demote phase, run in sequence // 강등 단계당 하나씩 순차 실행되는 소프트 점유율 제어기
    phases: list[dict[str, Any]] = []
    target_gib = None
    if phases_spec:
        target_gib = (
            float(args.target_gib)
            if args.target_gib is not None
            else cold_alloc / 2**30 + float(args.hold_headroom_gib)
        )
        prev = start_bits
        for key, to_bits in phases_spec:
            rank = LayerRank.Load(getattr(args, key))
            if sorted(rank.demote_order) != list(range(n_layers)):
                raise SystemExit(f"[error] {rank.path}: demote_order is not a permutation of {n_layers} layers")
            ctrl = OccupancyCtrl(
                budget_gib=args.budget_gib,
                k_min=args.occ_k_min,
                k_max=args.occ_k_max,
                waves=2,
                rank=rank,
                soft=True,
                target_gib=target_gib,
                min_fire_ctx=0,
                complete_wave2=False,
            )
            phases.append({"step": f"{prev}to{to_bits}", "from": prev, "to": to_bits, "ctrl": ctrl, "rank": rank})
            prev = to_bits
        Log(
            f"soft target={target_gib:.3f} GiB k=[{args.occ_k_min},{args.occ_k_max}] "
            f"kv_mib_per_tok={args.kv_mib_per_tok} phases="
            + ", ".join(f"{p['step']}<-{Path(p['rank'].path).name}" for p in phases)
        )

    meta = {
        "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "backend": "nested_" + (nested_linear.KERNEL if nested_linear.KERNEL != "fused" or nested_linear._NK else "prefusion_fallback"),
        "policy": policy,
        "ckpt_dir": str(ckpt),
        "nested_tag": tag,
        "start_bits": start_bits,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "load": load_info,
        "load_s": round(load_s, 2),
        "cold_alloc_mib": Mib(cold_alloc),
        "cold_rsvd_mib": Mib(cold_rsvd),
        "target_gib": target_gib,
        "phases": [
            {"step": p["step"], "rank_path": p["rank"].path, "rank_metric": p["rank"].metric,
             "save_mean_mib": p["rank"].save_mean_mib}
            for p in phases
        ],
        "checkpoints": list(args.checkpoints),
        "budget_gib": args.budget_gib,
        "decode_tokens": args.decode_tokens,
        "warmup_tokens": args.warmup_tokens,
        "speed_repeats": args.speed_repeats,
        "short_qa_new_tokens": args.short_qa_tokens,
        "needle_depth": args.needle_depth,
        "kv_quant": False,
        "occ_k_min": args.occ_k_min,
        "occ_k_max": args.occ_k_max,
        "kv_mib_per_tok": args.kv_mib_per_tok,
        "hold_headroom_gib": args.hold_headroom_gib,
        "arena": arena.Info() if arena is not None else None,
        "kv_cache": "arena" if arena is not None else args.kv_cache,
        "task_definition": "haystack generate: prefill ctx tokens + greedy decode_tokens new tokens; "
        "task_s = median over speed_repeats (by total); prefill_s/decode_s from that repeat",
    }

    steps: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    ended = None

    def Dump() -> None:
        payload = {
            "meta": meta,
            "ok": ended is None and len(steps) == len(args.checkpoints) and all(s["ok"] for s in steps),
            "ended": ended,
            "steps": steps,
            "demote_events": all_events,
            "final_bits_per_layer": LayerBits(model, n_layers),
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    for ctx in args.checkpoints:
        t_ck = time.perf_counter()
        events: list[dict[str, Any]] = []

        # Arena trigger (before measure, on KV capacity): demote next layers in arena order // arena 트리거 (측정 전 KV 용량 기준): arena 순서로 다음 레이어 강등
        arena_short = None
        arena_need = None
        if arena is not None:
            hay_n = len(tok(BuildHaystack(tok, ctx, args.needle_depth)[0])["input_ids"])
            sq_n = len(tok(BuildShortQa(tok))["input_ids"])
            arena_need = max(hay_n + max(args.decode_tokens, args.warmup_tokens), sq_n + args.short_qa_tokens)
            while arena.CapacityTokens < arena_need and arena.RemainingBlocks():
                k = arena.PlanK(arena_need, args.occ_k_min, args.occ_k_max)
                alloc_b = torch.cuda.memory_allocated()
                cap_b = arena.CapacityTokens
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = arena.DemoteNext(model, k)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                alloc_a = torch.cuda.memory_allocated()
                layers = r["layers"]
                ev = {
                    "ctx": ctx,
                    "step": r["step"],
                    "layers": layers,
                    "k": len(layers),
                    "seconds": round(dt, 4),
                    "need_tokens": arena_need,
                    "cap_before_tokens": cap_b,
                    "cap_after_tokens": arena.CapacityTokens,
                    "alloc_before_mib": Mib(alloc_b),
                    "alloc_after_mib": Mib(alloc_a),
                    "alloc_drop_mib": Mib(alloc_b - alloc_a),
                    "freed_bytes_reported": r["freed"],
                    "n_remaining_in_step": arena.RemainingInPhase(r["phase"]),
                }
                events.append(ev)
                all_events.append(ev)
                Log(
                    f"L={ctx} arena demote {ev['step']} k={ev['k']} layers={layers} need={arena_need} tok "
                    f"cap {cap_b}->{arena.CapacityTokens} tok freed={r['freed'] / 2**20:.1f} MiB {dt * 1000:.1f} ms"
                )
            if arena.CapacityTokens < arena_need:
                arena_short = f"arena KV capacity {arena.CapacityTokens} tokens < need {arena_need} after all demotes"

        # Trigger (before measure, on projected usage), mirrors run_hf_session // 예상 사용량 기준 측정 전 트리거, run_hf_session과 동일 구조
        while phases and arena is None:
            active = next((p for p in phases if p["ctrl"].RemainingLayers()), None)
            if active is None:
                break
            ctrl = active["ctrl"]
            alloc_b = torch.cuda.memory_allocated()
            projected_gib = (alloc_b / 2**20 + ctx * args.kv_mib_per_tok) / 1024.0
            fired = ctrl.MaybeFire(projected_gib, ctx_len=ctx)
            if fired is None:
                break
            layers = [int(x) for x in fired.get("layers") or []]
            if not layers:
                break
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            freed = 0
            for lid in layers:
                freed += DemoteLayer(model, lid, active["to"])
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            alloc_a = torch.cuda.memory_allocated()
            ev = {
                "ctx": ctx,
                "step": active["step"],
                "layers": layers,
                "k": len(layers),
                "seconds": round(dt, 4),
                "projected_gib": round(projected_gib, 3),
                "target_gib": round(target_gib, 3),
                "alloc_before_mib": Mib(alloc_b),
                "alloc_after_mib": Mib(alloc_a),
                "alloc_drop_mib": Mib(alloc_b - alloc_a),
                "alloc_drop_per_layer_mib": round((alloc_b - alloc_a) / 2**20 / len(layers), 2),
                "freed_bytes_reported": freed,
                "n_remaining_in_step": len(ctrl.RemainingLayers()),
            }
            events.append(ev)
            all_events.append(ev)
            Log(
                f"L={ctx} demote {ev['step']} k={ev['k']} layers={layers} projected={projected_gib:.2f}GiB "
                f"target={target_gib:.2f}GiB alloc {ev['alloc_before_mib']}->{ev['alloc_after_mib']} MiB "
                f"({ev['alloc_drop_per_layer_mib']} MiB/layer) {dt * 1000:.1f} ms"
            )

        bits = LayerBits(model, n_layers)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc_start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        hay, needle_pos = BuildHaystack(tok, ctx, args.needle_depth)
        ids = tok(hay, return_tensors="pt")
        ids = {k: v.to(dev) for k, v in ids.items()}
        prompt_tokens = int(ids["input_ids"].shape[1])
        step: dict[str, Any] = {
            "ctx_len": ctx,
            "prompt_tokens": prompt_tokens,
            "needle_pos": needle_pos,
            "policy": policy,
            "ok": False,
            "error": None,
            "oom": False,
            "bits_per_layer": bits,
            "bits_hist": BitsHist(bits),
            "demote_events": events,
            "demote_s": round(sum(e["seconds"] for e in events), 4),
            "alloc_start_mib": Mib(alloc_start),
        }
        if arena is not None:
            step["arena_need_tokens"] = arena_need
            step["arena_kv_capacity_tokens"] = arena.CapacityTokens
        Log(f"L={ctx} measure prompt={prompt_tokens} bits={step['bits_hist']} alloc={Mib(alloc_start)} MiB")
        try:
            if arena_short:
                raise torch.OutOfMemoryError(arena_short)
            warm_s = None
            if args.warmup_tokens > 0:
                w = TimedGenerate(model, ids, args.warmup_tokens, cache=arena_cache, kv=args.kv_cache)
                warm_s = w["total_s"]
                del w
            reps = []
            hay_answer = ""
            for _ in range(max(1, args.speed_repeats)):
                r = TimedGenerate(model, ids, args.decode_tokens, cache=arena_cache, kv=args.kv_cache)
                hay_answer = tok.decode(r["out"][0][prompt_tokens:], skip_special_tokens=True)
                del r["out"]
                reps.append({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
                del r
            med = sorted(reps, key=lambda r: r["total_s"])[len(reps) // 2]

            sq = BuildShortQa(tok)
            sids = tok(sq, return_tensors="pt")
            sids = {k: v.to(dev) for k, v in sids.items()}
            s = TimedGenerate(model, sids, args.short_qa_tokens, cache=arena_cache, kv=args.kv_cache)
            ans = tok.decode(s["out"][0][sids["input_ids"].shape[1]:], skip_special_tokens=True)
            sc = ScoreNeedle(ans)
            del s["out"]
            torch.cuda.synchronize()
            step.update(
                {
                    "ok": True,
                    "task_s": med["total_s"],
                    "prefill_s": med["prefill_s"],
                    "decode_s": med["decode_s"],
                    "decode_tokens": med["new_tokens"],
                    "decode_s_per_tok": round(med["decode_s"] / max(1, med["new_tokens"] - 1), 5),
                    "task_s_reps": [r["total_s"] for r in reps],
                    "reps": reps,
                    "warmup_s": round(warm_s, 4) if warm_s is not None else None,
                    "short_qa_hit": bool(sc["needle_exact"]),
                    "short_qa_answer": sc["needle_raw"],
                    "short_qa_s": round(s["total_s"], 4),
                    "hay_answer": hay_answer[:200],
                }
            )
        except torch.OutOfMemoryError as e:
            step["oom"] = True
            step["error"] = f"OutOfMemoryError: {str(e)[:300]}"
            ended = f"OOM at ctx={ctx}"
        except Exception as e:  # Record and end this policy // 예외를 기록하고 현재 정책 종료
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            step["error"] = msg
            if "out of memory" in str(e).lower():
                step["oom"] = True
                ended = f"OOM at ctx={ctx}"
            else:
                ended = f"error at ctx={ctx}: {msg}"
                traceback.print_exc()
        torch.cuda.synchronize()
        peak_a = torch.cuda.max_memory_allocated()
        peak_r = torch.cuda.max_memory_reserved()
        step["peak_alloc_mib"] = Mib(peak_a)
        step["peak_rsvd_mib"] = Mib(peak_r)
        step["over_budget"] = peak_a / 2**20 > budget_mib
        step["checkpoint_wall_s"] = round(time.perf_counter() - t_ck, 3)
        steps.append(step)
        if step["ok"]:
            Log(
                f"L={ctx} task={step['task_s']:.2f}s (prefill {step['prefill_s']:.2f}s + decode {step['decode_s']:.2f}s, "
                f"{step['decode_tokens']} tok) peak alloc={step['peak_alloc_mib']} rsvd={step['peak_rsvd_mib']} MiB "
                f"over_budget={step['over_budget']} qa={step['short_qa_hit']} ({step['short_qa_answer']!r}) "
                f"demote={step['demote_s']:.3f}s wall={step['checkpoint_wall_s']:.1f}s hay={step['hay_answer'][:60]!r}"
            )
        else:
            Log(f"L={ctx} FAIL {step['error']} peak alloc={step['peak_alloc_mib']} MiB")
        ids = None
        gc.collect()
        torch.cuda.empty_cache()
        Dump()
        if ended is not None:
            Log(f"ended: {ended}")
            break

    Dump()
    Log(f"wrote {out_path}")
    return 0 if ended is None else 1


# Summary // 요약


def Summarize(run_dir: Path) -> int:
    raws = sorted(run_dir.glob("raw_*.json"))
    if not raws:
        print(f"[summary] no raw_*.json in {run_dir}", flush=True)
        return 1
    order = list(POLICIES)
    data = {}
    for p in raws:
        d = json.loads(p.read_text())
        data[d["meta"]["policy"]] = d
    pols = [p for p in order if p in data] + [p for p in data if p not in order]

    rows = []
    for pol in pols:
        for s in data[pol]["steps"]:
            rows.append(
                {
                    "policy": pol,
                    "ctx": s["ctx_len"],
                    "ok": s["ok"],
                    "task_s": s.get("task_s"),
                    "prefill_s": s.get("prefill_s"),
                    "decode_s": s.get("decode_s"),
                    "decode_tokens": s.get("decode_tokens"),
                    "short_qa_s": s.get("short_qa_s"),
                    "demote_s": s.get("demote_s"),
                    "checkpoint_wall_s": s.get("checkpoint_wall_s"),
                    "peak_alloc_gib": round(s["peak_alloc_mib"] / 1024, 3),
                    "peak_rsvd_gib": round(s["peak_rsvd_mib"] / 1024, 3),
                    "over_budget": s["over_budget"],
                    "short_qa_hit": s.get("short_qa_hit"),
                    "bits_hist": "/".join(f"{b}b:{n}" for b, n in s["bits_hist"].items()),
                    "n_demote_events": len(s.get("demote_events") or []),
                    "error": s.get("error"),
                }
            )
    csv_path = run_dir / "summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ctxs = sorted({r["ctx"] for r in rows})
    by = {(r["policy"], r["ctx"]): r for r in rows}

    def Table(title: str, fn) -> list[str]:
        out = [f"### {title}", "", "| ctx | " + " | ".join(pols) + " |", "|---:|" + "---:|" * len(pols)]
        for c in ctxs:
            cells = []
            for p in pols:
                r = by.get((p, c))
                cells.append("" if r is None else fn(r))
            out.append(f"| {c} | " + " | ".join(cells) + " |")
        return out + [""]

    def Fmt(x, nd=2):
        return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    md = [f"# Nested pre-fusion L-sweep: {run_dir.name}", ""]
    md.append("over_budget (peak alloc > budget) marked with `*`. task = prefill ctx + decode; seconds.")
    md.append("")
    for pol in pols:
        m = data[pol]["meta"]
        md.append(
            f"- {pol}: ckpt={Path(m['ckpt_dir']).name} start={m['start_bits']}b cold_alloc={m['cold_alloc_mib']} MiB "
            f"target={m['target_gib'] if m['target_gib'] is None else round(m['target_gib'], 3)} GiB "
            f"ok={data[pol]['ok']} ended={data[pol]['ended']} arena={m.get('arena') is not None}"
        )
    md.append("")
    md += Table("task_s (prefill + decode)", lambda r: Fmt(r["task_s"]) if r["ok"] else "ERR")
    md += Table("prefill_s", lambda r: Fmt(r["prefill_s"]))
    md += Table("decode_s", lambda r: Fmt(r["decode_s"]))
    md += Table(
        "peak alloc GiB",
        lambda r: Fmt(r["peak_alloc_gib"], 3) + ("*" if r["over_budget"] else ""),
    )
    md += Table("peak reserved GiB", lambda r: Fmt(r["peak_rsvd_gib"], 3))
    md += Table("short_qa hit", lambda r: "" if r["short_qa_hit"] is None else ("1" if r["short_qa_hit"] else "0"))
    md += Table("bits per layer (count)", lambda r: r["bits_hist"])
    md += Table("demote_s", lambda r: Fmt(r["demote_s"], 3))
    md_path = run_dir / "summary.md"
    md_path.write_text("\n".join(md) + "\n")
    meta = {
        "backend": sorted({str(data[p]["meta"].get("backend")) for p in pols}),
        "policies": pols,
        "per_policy": {p: data[p]["meta"] for p in pols},
        "summary_written": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[summary] wrote {csv_path} {md_path}", flush=True)
    return 0


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=list(POLICIES))
    ap.add_argument("--summarize", type=Path, default=None, help="run dir: write summary.csv/.md + meta.json")
    ap.add_argument("--ckpt-843", type=Path, default=QUANT / "Qwen3-8B-MatGPTQ-843")
    ap.add_argument("--ckpt-842", type=Path, default=QUANT / "Qwen3-8B-MatGPTQ-842")
    ap.add_argument("--bf16-dir", type=Path, default=QUANT / "Qwen3-8B-BF16")
    ap.add_argument("--matgptq-dir", type=Path, default=Path("/home/r97002way/MatGPTQ"))
    ap.add_argument("--rank-8to4", type=Path, default=RES / "layer_rank_matgptq843_8to4.json",
                    help="8->4 order (also used for 842: no 842 8to4 rank exists)")
    ap.add_argument("--rank-843-4to3", type=Path, default=RES / "layer_rank_matgptq843_4to3.json")
    ap.add_argument("--rank-842-4to2", type=Path, default=RES / "layer_rank_matgptq842_4to2.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=DEFAULT_CHECKPOINTS)
    ap.add_argument("--budget-gib", type=float, default=12.0)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--warmup-tokens", type=int, default=8)
    ap.add_argument("--speed-repeats", type=int, default=3)
    ap.add_argument("--short-qa-tokens", type=int, default=12)
    ap.add_argument("--needle-depth", type=float, default=0.25)
    ap.add_argument("--hold-headroom-gib", type=float, default=0.50, help="target = cold alloc + headroom")
    ap.add_argument("--target-gib", type=float, default=None, help="absolute target override")
    ap.add_argument("--occ-k-min", type=int, default=2)
    ap.add_argument("--occ-k-max", type=int, default=6)
    ap.add_argument("--kv-mib-per-tok", type=float, default=0.23)
    ap.add_argument("--arena", action="store_true",
                    help="fixed arena for KV + demotable segments; capacity trigger replaces the soft trigger")
    ap.add_argument("--arena-gib", type=float, default=None,
                    help="arena total size (default: demotable segments + --arena-kv-headroom-gib)")
    ap.add_argument("--arena-kv-headroom-gib", type=float, default=0.5)
    ap.add_argument("--kv-cache", choices=["prealloc", "dynamic"], default="prealloc",
                    help="KV cache for non-arena runs: preallocated in-place buffers or HF DynamicCache")
    args = ap.parse_args()
    args.rank_843_low = args.rank_843_4to3
    args.rank_842_low = args.rank_842_4to2

    if args.summarize is not None:
        return Summarize(args.summarize)
    if args.policy is None:
        ap.error("--policy or --summarize required")
    if args.out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.out_dir = ROOT.parent / "results" / stamp
    return RunPolicy(args)


if __name__ == "__main__":
    raise SystemExit(Main())
