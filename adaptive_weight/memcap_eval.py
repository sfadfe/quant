#!/usr/bin/env python3
"""12 GiB verdict under a real allocator limit: success / OOM per (policy, ctx), each in a fresh process.

Each case runs in its own subprocess:
  1. torch.cuda.set_per_process_memory_fraction(cap_gib * 2**30 / total_memory, device) BEFORE the
     model load (case suffix `/capafterload`: after load + arena build instead).
  2. Model load exactly as the sweep (nested_bench.run_policy): load_nested_model(..., start_bits)
     (+ WeightArena / ArenaCache for `+arena`).
  3. The sweep path: checkpoints 2048, 4096, ... up to ctx with the sweep's demote triggers
     (soft occupancy trigger for adaptive*, arena capacity trigger for *+arena; same defaults as
     nested_bench.py: budget 12 GiB, k in [2, 6], kv_mib_per_tok 0.23, hold headroom 0.5 GiB,
     arena KV headroom 0.5 GiB). --path-mode one (default): one 64-token haystack generate at each
     intermediate checkpoint; full: warmup 8 + speed_repeats x 64 + short_qa (as the sweep); none.
     Fixed policies skip the intermediate generates (no demotion, so no state to rebuild).
  4. At ctx: sweep-style haystack generate (warmup 8 tokens, then --sweep-reps x 64 tokens).
  5. Items: niah_mk 0..n-1 and vt 0..n-1 at ctx (settings of results/20261123T041024Z_longctx_acc,
     prompts of nested_longctx_eval.Prompts, greedy generate through PreallocCache / ArenaCache as
     nested_bench.timed_generate). Arena: before each item, the arena trigger runs again for
     need = prompt + max_new (the sweep's 32768 capacity is smaller than a 32768-token item + 64).
Records: OK / OOM, OOM stage (load / path@ck / sweep / item) and phase (prefill / decode), first
message line, peak allocated / reserved (overall and per stage), process VRAM from KFD
(/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>) and DRM fdinfo (drm-memory-vram), sampled every
--sample-ms; "outside PyTorch" = KFD VRAM - torch reserved at the same sample.

The cap binds only the PyTorch caching allocator (its reserved bytes). HIP runtime / context /
code objects / scratch are outside it; they are measured, not limited.

  python memcap_eval.py run --out-dir D --device cuda:0 [--cap-gib 12] [--cases fixed4@24576 ...]
  python memcap_eval.py summarize --out-dir D
  (internal) python memcap_eval.py case --case fixed4@24576 --out-dir D --device cuda:0

Does not need the GPU alone (timing is not the point), but the card needs >= cap + ~1 GiB free,
else the device itself, not the cap, runs out (start-time free memory is recorded and flagged).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from nested_longctx_eval import BF16_DIR, CKPT, ROWS, hist_str, load_sweep_rows  # noqa: E402

SRC = REPO / "results" / "20261123T041024Z_longctx_acc"  # frozen task settings
RES = ROOT / "results"
MATGPTQ = Path("/home/r97002way/MatGPTQ")
# nested_bench.py argparse defaults (the sweep ran with these)
NB = {
    "budget_gib": 12.0, "occ_k_min": 2, "occ_k_max": 6, "kv_mib_per_tok": 0.23, "hold_headroom_gib": 0.50,
    "arena_kv_headroom_gib": 0.5, "decode_tokens": 64, "warmup_tokens": 8, "speed_repeats": 3,
    "short_qa_tokens": 12, "needle_depth": 0.25,
    "rank_8to4": RES / "layer_rank_matgptq843_8to4.json",
    "rank_843_4to3": RES / "layer_rank_matgptq843_4to3.json",
    "rank_842_4to2": RES / "layer_rank_matgptq842_4to2.json",
}
DEFAULT_CASES = ["fixed4@24576", "fixed3@32768", "adaptive843@24576", "adaptive843+arena@32768", "fixed8@16384",
                 "fixed8@24576", "fixed4@16384", "fixed4@32768"]
EXPECT = {"fixed8@24576": "OOM (control: sweep alloc 13.75 GiB)", "fixed4@16384": "OK (control)",
          "fixed4@32768": "boundary (sweep alloc 12.088 GiB)",
          # WeightArena allocates its 4.54 GiB buffer and copies segments in while the 9.01 GiB 8-bit
          # weights are still alive (~13.6 GiB transient), so a cap set before load should stop the build
          "adaptive843+arena@32768": "likely OOM at load (arena build transient ~13.6 GiB)"}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def safe(case: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.@-]", "_", case.replace("+", "_plus_").replace("/", "__"))


def parse_case(case: str) -> dict[str, Any]:
    m = re.fullmatch(r"(fixed8|fixed4|fixed3|adaptive843|adaptive842)(\+arena)?@(\d+)(/capafterload)?", case.strip())
    if not m:
        raise SystemExit(f"[error] bad case {case!r}: <fixed8|fixed4|fixed3|adaptive843|adaptive842>[+arena]@<ctx>"
                         "[/capafterload]")
    pol, arena, ctx, late = m.groups()
    if arena and not pol.startswith("adaptive"):
        raise SystemExit(f"[error] {case}: +arena only for adaptive policies (as in the sweep)")
    return {"case": case, "policy": pol, "arena": bool(arena), "ctx": int(ctx), "cap_after_load": bool(late),
            "row": pol + ("+arena" if arena else "")}


# ---------------------------------------------------------------- VRAM probes


def pdev_of(dev) -> str:
    import torch

    p = torch.cuda.get_device_properties(dev)
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def card_of(pdev: str) -> str | None:
    for c in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if "-" in c.name:
            continue
        try:
            if Path(os.path.realpath(c / "device")).name == pdev:
                return c.name
        except OSError:
            pass
    return None


def kfd_gpu_id(pdev: str) -> int | None:
    dom, bus, rest = pdev.split(":")
    slot, fn = rest.split(".")
    loc = (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(fn, 16)
    for n in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*")):
        try:
            props = dict(line.split()[:2] for line in (n / "properties").read_text().splitlines() if line.strip())
            if int(props.get("location_id", -1)) == loc and int(props.get("domain", 0)) == int(dom, 16):
                gid = int((n / "gpu_id").read_text().strip())
                if gid:
                    return gid
        except (OSError, ValueError):
            continue
    return None


def card_vram_used(card: str | None) -> int | None:
    if card is None:
        return None
    try:
        return int(Path(f"/sys/class/drm/{card}/device/mem_info_vram_used").read_text().strip())
    except (OSError, ValueError):
        return None


class VramSampler(threading.Thread):
    """Samples this process's VRAM on one GPU (KFD per-process counter, DRM fdinfo) and the torch
    reserved/allocated bytes at the same instant; keeps maxima."""

    def __init__(self, dev, interval_s: float) -> None:
        super().__init__(daemon=True)
        self.dev = dev
        self.interval = interval_s
        self.pid = os.getpid()
        self.pdev = pdev_of(dev)
        self.card = card_of(self.pdev)
        self.gpu_id = kfd_gpu_id(self.pdev)
        self.kfd_path = Path(f"/sys/class/kfd/kfd/proc/{self.pid}/vram_{self.gpu_id}") if self.gpu_id else None
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.n = 0
        self.max: dict[str, int] = {}
        self.at_max_kfd: dict[str, Any] = {}

    def kfd(self) -> int | None:
        if self.kfd_path is None:
            return None
        try:
            return int(self.kfd_path.read_text().strip())
        except (OSError, ValueError):
            return None

    def fdinfo(self) -> int | None:
        tot, seen, found = 0, set(), False
        d = f"/proc/{self.pid}/fdinfo"
        try:
            fds = os.listdir(d)
        except OSError:
            return None
        for fd in fds:
            try:
                txt = open(f"{d}/{fd}").read()
            except OSError:
                continue
            if "drm-pdev" not in txt:
                continue
            kv = {}
            for line in txt.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    kv[k.strip()] = v.strip()
            if kv.get("drm-pdev") != self.pdev:
                continue
            cid = kv.get("drm-client-id")
            if cid in seen:
                continue
            seen.add(cid)
            v = kv.get("drm-memory-vram") or kv.get("drm-resident-vram") or kv.get("drm-total-vram")
            if v is None:
                continue
            num, *unit = v.split()
            mul = {"KiB": 1024, "MiB": 2**20, "GiB": 2**30}.get(unit[0] if unit else "", 1)
            tot += int(num) * mul
            found = True
        return tot if found else None

    def sample(self) -> dict[str, int | None]:
        import torch

        r0 = int(torch.cuda.memory_reserved(self.dev))
        s = {"kfd": self.kfd(), "fdinfo": self.fdinfo(), "torch_reserved": int(torch.cuda.memory_reserved(self.dev)),
             "torch_alloc": int(torch.cuda.memory_allocated(self.dev)), "card_used": card_vram_used(self.card)}
        # outside = per-process VRAM - reserved, only when reserved did not move during the reads
        # (else an empty_cache / new segment between the reads gives a spurious value)
        if r0 == s["torch_reserved"]:
            if s["kfd"] is not None:
                s["outside_kfd"] = s["kfd"] - s["torch_reserved"]
            if s["fdinfo"] is not None:
                s["outside_fdinfo"] = s["fdinfo"] - s["torch_reserved"]
        with self.lock:
            self.n += 1
            for k, v in s.items():
                if v is not None and v > self.max.get(k, -(2**62)):
                    self.max[k] = v
                    if k == "kfd":
                        self.at_max_kfd = dict(s)
        return s

    def run(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.sample()
            except Exception:  # never kill the case from the sampler
                pass
            self.stop_ev.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        self.stop_ev.set()
        self.join(timeout=5)
        self.sample()
        with self.lock:
            return {"n_samples": self.n, "max": dict(self.max), "at_max_kfd": dict(self.at_max_kfd),
                    "pdev": self.pdev, "card": self.card, "kfd_gpu_id": self.gpu_id}


# ---------------------------------------------------------------- generation (nested_bench.timed_generate + phase)


class _Timer:
    def __init__(self) -> None:
        self.t: list[float] = []

    def put(self, value) -> None:
        self.t.append(time.perf_counter())

    def end(self) -> None:
        pass


def timed_generate_phase(model, ids: dict[str, Any], max_new: int, cache=None) -> dict[str, Any]:
    """nested_bench.timed_generate (same generate call and cache), but an exception carries
    .memcap_phase = prefill (no new token yet) / decode."""
    import torch

    from kv_prealloc import PreallocCache

    timer = _Timer()
    kw: dict[str, Any] = {}
    if cache is not None:
        cache.reset()
        kw["past_key_values"] = cache
    else:
        kw["past_key_values"] = PreallocCache(model.config.get_text_config().num_hidden_layers,
                                              int(ids["input_ids"].shape[1]) + max_new)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, streamer=timer, **kw)
        torch.cuda.synchronize()
    except BaseException as e:
        e.memcap_phase = "prefill" if len(timer.t) < 2 else "decode"  # type: ignore[attr-defined]
        e.memcap_new_tokens = max(0, len(timer.t) - 1)  # type: ignore[attr-defined]
        raise
    t_end = time.perf_counter()
    n_new = int(out.shape[1]) - int(ids["input_ids"].shape[1])
    t_first = timer.t[1] if len(timer.t) > 1 else t_end
    return {"out": out, "total_s": t_end - t0, "prefill_s": t_first - t0, "decode_s": t_end - t_first,
            "new_tokens": n_new}


def is_oom(e: BaseException) -> bool:
    import torch

    if isinstance(e, torch.OutOfMemoryError):
        return True
    s = str(e).lower()
    return "out of memory" in s or "hiperroroutofmemory" in s or "outofmemory" in s


def first_line(e: BaseException) -> str:
    s = str(e).strip().splitlines()
    return f"{type(e).__name__}: {(s[0] if s else '')[:300]}"


# ---------------------------------------------------------------- one case (child process)


def cmd_case(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from hf_mixed_demote import build_haystack, build_short_qa
    from nested_bench import POLICIES
    from nested_linear import demote_layer, layer_bits, load_nested_model
    from nested_longctx_eval import Prompts, make_record
    from occupancy_ctrl import LayerRank, OccupancyCtrl

    spec = parse_case(args.case)
    out: Path = args.out_dir
    cdir = out / "cases"
    cdir.mkdir(parents=True, exist_ok=True)
    name = safe(args.case)
    res_path = cdir / f"{name}.json"
    stage_path = cdir / f"{name}.stage"
    pol, ctx = spec["policy"], spec["ctx"]
    tag, start_bits, phases_spec = POLICIES[pol]
    ckpt = CKPT[tag]

    def log(msg: str) -> None:
        print(f"[memcap {args.case} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    res: dict[str, Any] = {"case": args.case, **spec, "tag": tag, "start_bits": start_bits, "cap_gib": args.cap_gib,
                           "device": args.device, "path_mode": args.path_mode, "sweep_reps": args.sweep_reps,
                           "n_niah": args.n_niah, "n_vt": args.n_vt, "started": now(), "ok": None,
                           "fail": None, "stages": [], "items": [], "demote_events": [], "nested_bench_defaults":
                           {k: str(v) if isinstance(v, Path) else v for k, v in NB.items()}}

    def dump() -> None:
        res_path.write_text(json.dumps(res, indent=2) + "\n")

    def set_stage(s: str) -> None:
        res["stage"] = s
        stage_path.write_text(s + "\n")

    # ---- CPU prep (prompts, haystacks) before touching the GPU
    st = json.loads((SRC / "settings.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    P = Prompts(tok, st)
    items = [("niah_mk", i) for i in range(args.n_niah)] + [("vt", i) for i in range(args.n_vt)]
    prompts = {(t, i): P.get(t, ctx, i) for t, i in items}
    ckpts = [c for c in range(2048, ctx + 1, 2048)]
    if not ckpts or ckpts[-1] != ctx:
        ckpts.append(ctx)
    hay = {c: build_haystack(tok, c, NB["needle_depth"])[0] for c in ckpts}
    hay_n = {c: len(tok(h)["input_ids"]) for c, h in hay.items()}
    sq = build_short_qa(tok)
    sq_n = len(tok(sq)["input_ids"])

    # ---- sweep reference (bits / memory of the original run)
    ref_bits = None
    ref_path: dict[int, list[int]] = {}
    if spec["row"] in ROWS:
        d, rpol, _ = ROWS[spec["row"]]
        raw = json.loads((d / f"raw_{rpol}.json").read_text())
        stp = {int(s["ctx_len"]): s for s in raw["steps"]}
        ref_path = {c: [int(b) for b in s["bits_per_layer"]] for c, s in stp.items() if s.get("bits_per_layer")}
        if ctx in stp:
            ref_bits = [int(b) for b in stp[ctx]["bits_per_layer"]]
            res["sweep_ref"] = {"dir": str(d), "peak_alloc_mib": stp[ctx]["peak_alloc_mib"],
                                "peak_rsvd_mib": stp[ctx]["peak_rsvd_mib"], "bits": hist_str(ref_bits)}

    # ---- CUDA init, cap
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)
    torch.cuda.synchronize(dev)
    total = int(torch.cuda.get_device_properties(dev).total_memory)
    free0, _ = torch.cuda.mem_get_info(dev)
    cap_b = int(args.cap_gib * 2**30)
    frac = cap_b / total
    res.update({"total_bytes": total, "fraction": frac, "free_at_start_bytes": int(free0),
                "free_lt_cap_plus_1gib": free0 < cap_b + 2**30, "torch": torch.__version__,
                "device_name": torch.cuda.get_device_name(dev),
                "env": {k: v for k, v in os.environ.items() if k.startswith(("PYTORCH_", "HIP_", "NESTED_", "HSA_"))}})
    if free0 < cap_b + 2**30:
        log(f"[warn] free VRAM {free0 / 2**30:.2f} GiB < cap + 1 GiB: a device OOM may not be the cap")
    if not spec["cap_after_load"]:
        torch.cuda.set_per_process_memory_fraction(frac, dev)
        res["cap_set_at"] = "before load"
    sampler = VramSampler(dev, args.sample_ms / 1000.0)
    base = sampler.sample()
    res["baseline_after_cuda_init"] = base
    res["probe"] = {"pdev": sampler.pdev, "card": sampler.card, "kfd_gpu_id": sampler.gpu_id,
                    "kfd_path": str(sampler.kfd_path) if sampler.kfd_path else None}
    sampler.start()
    peaks = {"alloc": 0, "rsvd": 0}

    def stage_begin(s: str) -> None:
        set_stage(s)
        torch.cuda.reset_peak_memory_stats(dev)

    def stage_end(s: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        torch.cuda.synchronize(dev)
        a, r = int(torch.cuda.max_memory_allocated(dev)), int(torch.cuda.max_memory_reserved(dev))
        peaks["alloc"], peaks["rsvd"] = max(peaks["alloc"], a), max(peaks["rsvd"], r)
        e = {"stage": s, "peak_alloc_bytes": a, "peak_rsvd_bytes": r, **(extra or {})}
        res["stages"].append(e)
        return e

    def fail(s: str, e: BaseException) -> None:
        res["ok"] = False
        res["fail"] = {"stage": s, "phase": getattr(e, "memcap_phase", None), "oom": is_oom(e),
                       "msg": first_line(e), "new_tokens_before_fail": getattr(e, "memcap_new_tokens", None)}
        log(f"FAIL at {s} ({res['fail']['phase']}): {res['fail']['msg']}")

    def finish(rc: int) -> int:
        try:
            torch.cuda.synchronize(dev)
        except Exception:
            pass
        res["peak_alloc_bytes"] = max(peaks["alloc"], int(torch.cuda.max_memory_allocated(dev)))
        res["peak_rsvd_bytes"] = max(peaks["rsvd"], int(torch.cuda.max_memory_reserved(dev)))
        res["vram"] = sampler.stop()
        res["finished"] = now()
        res["done"] = True
        dump()
        stage_path.write_text("done\n")
        log(f"ok={res['ok']} peak alloc={res['peak_alloc_bytes'] / 2**30:.3f} rsvd={res['peak_rsvd_bytes'] / 2**30:.3f} "
            f"GiB kfd max={res['vram']['max'].get('kfd', 0) / 2**30:.3f} GiB "
            f"outside max={res['vram']['max'].get('outside_kfd', 0) / 2**30:.3f} GiB")
        return rc

    def gen(ids, max_new, cache):
        r = timed_generate_phase(model, ids, max_new, cache=cache)
        text = tok.decode(r["out"][0][int(ids["input_ids"].shape[1]):], skip_special_tokens=True)
        del r["out"]
        return text, r

    def to_dev(enc):
        return {k: v.to(dev) for k, v in enc.items()}

    # ---- load (nested_bench.run_policy)
    model = arena = arena_cache = None
    stage_begin("load")
    try:
        t0 = time.perf_counter()
        _, model, load_info = load_nested_model(BF16_DIR, ckpt, start_bits, str(dev), matgptq_dir=MATGPTQ, log=log)
        if spec["arena"]:
            from arena import WeightArena

            arena = WeightArena(model, int(model.config.num_hidden_layers),
                                [(LayerRank.load(NB[key]).demote_order, to_bits) for key, to_bits in phases_spec],
                                device=dev, headroom_bytes=int(NB["arena_kv_headroom_gib"] * 2**30), total_bytes=None,
                                log=log)
            arena_cache = arena.make_cache()
            res["arena"] = arena.info()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        res["load_info"] = load_info
        stage_end("load", {"seconds": round(time.perf_counter() - t0, 2),
                           "cold_alloc_bytes": int(torch.cuda.memory_allocated(dev)),
                           "cold_rsvd_bytes": int(torch.cuda.memory_reserved(dev))})
    except BaseException as e:
        stage_end("load")
        if not isinstance(e, Exception):
            raise
        fail("load", e)
        if not is_oom(e):
            traceback.print_exc()
        return finish(0 if is_oom(e) else 1)
    if spec["cap_after_load"]:
        torch.cuda.set_per_process_memory_fraction(frac, dev)
        res["cap_set_at"] = "after load (+arena build)"
    n_layers = int(model.config.num_hidden_layers)
    cold_alloc = torch.cuda.memory_allocated(dev)

    # ---- soft occupancy controllers (run_policy)
    phases: list[dict[str, Any]] = []
    target_gib = None
    if phases_spec:
        target_gib = cold_alloc / 2**30 + float(NB["hold_headroom_gib"])
        prev = start_bits
        for key, to_bits in phases_spec:
            rank = LayerRank.load(NB[key])
            ctrl = OccupancyCtrl(budget_gib=NB["budget_gib"], k_min=NB["occ_k_min"], k_max=NB["occ_k_max"], waves=2,
                                 rank=rank, soft=True, target_gib=target_gib, min_fire_ctx=0, complete_wave2=False)
            phases.append({"step": f"{prev}to{to_bits}", "to": to_bits, "ctrl": ctrl})
            prev = to_bits
    res["target_gib"] = target_gib

    def arena_fill(need: int, ck: int) -> str | None:
        while arena.capacity_tokens < need and arena.remaining_blocks():
            k = arena.plan_k(need, NB["occ_k_min"], NB["occ_k_max"])
            cap0 = arena.capacity_tokens
            r = arena.demote_next(model, k)
            res["demote_events"].append({"ctx": ck, "kind": "arena", "step": r["step"], "layers": r["layers"],
                                         "need_tokens": need, "cap_before": cap0, "cap_after": arena.capacity_tokens})
        if arena.capacity_tokens < need:
            return f"arena KV capacity {arena.capacity_tokens} tokens < need {need} after all demotes"
        return None

    def trigger(ck: int) -> str | None:
        if arena is not None:
            need = max(hay_n[ck] + max(NB["decode_tokens"], NB["warmup_tokens"]), sq_n + NB["short_qa_tokens"])
            return arena_fill(need, ck)
        while phases:
            active = next((p for p in phases if p["ctrl"].remaining_layers()), None)
            if active is None:
                break
            ctrl = active["ctrl"]
            alloc_b = torch.cuda.memory_allocated(dev)
            projected_gib = (alloc_b / 2**20 + ck * NB["kv_mib_per_tok"]) / 1024.0
            fired = ctrl.maybe_fire(projected_gib, ctx_len=ck)
            if fired is None:
                break
            layers = [int(x) for x in fired.get("layers") or []]
            if not layers:
                break
            for lid in layers:
                demote_layer(model, lid, active["to"])
            gc.collect()
            torch.cuda.empty_cache()
            res["demote_events"].append({"ctx": ck, "kind": "soft", "step": active["step"], "layers": layers,
                                         "projected_gib": round(projected_gib, 3),
                                         "alloc_after_mib": round(torch.cuda.memory_allocated(dev) / 2**20, 1)})
        return None

    def hay_gen(ck: int, mode: str) -> dict[str, Any]:
        ids = to_dev(tok(hay[ck], return_tensors="pt"))
        info: dict[str, Any] = {"prompt_tokens": int(ids["input_ids"].shape[1])}
        if mode == "full" or mode == "sweep":
            _, w = gen(ids, NB["warmup_tokens"], arena_cache)
            info["warmup_s"] = round(w["total_s"], 4)
        reps = {"one": 1, "full": NB["speed_repeats"], "sweep": args.sweep_reps}[mode]
        info["reps"] = []
        for _ in range(reps):
            _, r = gen(ids, NB["decode_tokens"], arena_cache)
            info["reps"].append({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
        if mode == "full":
            sids = to_dev(tok(sq, return_tensors="pt"))
            _, s = gen(sids, NB["short_qa_tokens"], arena_cache)
            info["short_qa_s"] = round(s["total_s"], 4)
            del sids
        del ids
        return info

    # ---- sweep path up to ctx
    for ck in ckpts:
        s = f"path@{ck}" if ck < ctx else "sweep"
        stage_begin(s)
        try:
            short = trigger(ck)
            bits = layer_bits(model, n_layers)
            extra = {"ctx": ck, "bits": hist_str(bits)}
            if ck in ref_path:  # per-layer bits vs the sweep's step at this checkpoint (after its trigger)
                extra["bits_match_sweep"] = bits == ref_path[ck]
                res.setdefault("path_bits_match", {})[str(ck)] = extra["bits_match_sweep"]
            if short:
                raise torch.OutOfMemoryError(short)
            if ck < ctx:
                # fixed policies never demote: their path has no state to build, skip its generates
                if args.path_mode != "none" and (phases or arena is not None):
                    extra.update(hay_gen(ck, args.path_mode))
            else:
                res["bits_at_ctx"] = "".join(map(str, bits))
                res["bits_hist_at_ctx"] = hist_str(bits)
                res["bits_match_sweep"] = None if ref_bits is None else bits == ref_bits
                if ref_bits is not None and bits != ref_bits:
                    log(f"[warn] bits at ctx {ctx} {hist_str(bits)} != sweep {hist_str(ref_bits)}")
                extra.update(hay_gen(ck, "sweep"))
            stage_end(s, extra)
            log(f"{s} ok bits={extra['bits']}")
        except Exception as e:
            stage_end(s, {"ctx": ck})
            fail(s, e)
            if not is_oom(e):
                traceback.print_exc()
                return finish(1)
            break
        gc.collect()
        torch.cuda.empty_cache()
        dump()

    # ---- items (only if the path reached ctx)
    if res["ok"] is None:
        for task, i in items:
            pr = prompts[(task, i)]
            s = f"item:{task}:{i}"
            stage_begin(s)
            ids = to_dev(tok(pr["prompt"], return_tensors="pt", add_special_tokens=False))
            n_in = int(ids["input_ids"].shape[1])
            try:
                if arena is not None:
                    short = arena_fill(n_in + int(pr["max_new"]), ctx)
                    if short:
                        raise torch.OutOfMemoryError(short)
                text, r = gen(ids, int(pr["max_new"]), arena_cache)
                g = {"output": text, **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}}
                bits = layer_bits(model, n_layers)
                rec = make_record(task, ctx, tag, "".join(map(str, bits)), i, pr, g,
                                  {"hist": hist_str(bits), "case": args.case})
                e = stage_end(s, {"ok": True})
                rec.update({"peak_alloc_bytes": e["peak_alloc_bytes"], "peak_rsvd_bytes": e["peak_rsvd_bytes"]})
                res["items"].append(rec)
                log(f"{s} ok n_in={n_in} score={rec['score']:.2f} out={rec['output'][:60]!r}")
            except Exception as e:
                stage_end(s, {"ok": False})
                if not is_oom(e):
                    fail(s, e)
                    traceback.print_exc()
                    return finish(1)
                res["items"].append({"task": task, "ctx": ctx, "item": i, "prompt_tokens": n_in, "oom": True,
                                     "phase": getattr(e, "memcap_phase", None), "msg": first_line(e)})
                if res["fail"] is None:
                    fail(s, e)
            del ids
            dump()
        if res["ok"] is None:
            res["ok"] = True
    return finish(0)


# ---------------------------------------------------------------- driver


def cmd_run(args) -> int:
    out: Path = args.out_dir
    cdir = out / "cases"
    cdir.mkdir(parents=True, exist_ok=True)
    cases = args.cases or DEFAULT_CASES
    for c in cases:
        parse_case(c)
    (out / "settings.json").write_text(json.dumps(
        {"cap_gib": args.cap_gib, "device": args.device, "cases": cases, "path_mode": args.path_mode,
         "sweep_reps": args.sweep_reps, "n_niah": args.n_niah, "n_vt": args.n_vt, "sample_ms": args.sample_ms,
         "task_settings": str(SRC / "settings.json"), "written": now()}, indent=2) + "\n")
    for c in cases:
        name = safe(c)
        rp = cdir / f"{name}.json"
        if rp.exists():
            try:
                if json.loads(rp.read_text()).get("done"):
                    print(f"[memcap] skip {c} (done)", flush=True)
                    continue
            except json.JSONDecodeError:
                pass
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "case", "--case", c, "--out-dir", str(out),
               "--device", args.device, "--cap-gib", str(args.cap_gib), "--path-mode", args.path_mode,
               "--sweep-reps", str(args.sweep_reps), "--n-niah", str(args.n_niah), "--n-vt", str(args.n_vt),
               "--sample-ms", str(args.sample_ms)]
        print(f"[memcap] {datetime.now().strftime('%H:%M:%S')} start {c}", flush=True)
        t0 = time.perf_counter()
        logp = cdir / f"{name}.log"
        rc, timed_out = None, False
        with logp.open("a") as lf:
            try:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=args.case_timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        dt = time.perf_counter() - t0
        res = None
        if rp.exists():
            try:
                res = json.loads(rp.read_text())
            except json.JSONDecodeError:
                res = None
        if res is None or not res.get("done"):
            sp = cdir / f"{name}.stage"
            stage = sp.read_text().strip() if sp.exists() else "before-start"
            tail = logp.read_text().splitlines()[-15:] if logp.exists() else []
            res = dict(res or {"case": c, **parse_case(c)})
            res.update({"ok": False, "done": True, "crashed": True, "rc": rc, "timed_out": timed_out,
                        "fail": {"stage": stage, "phase": None,
                                 "oom": any("out of memory" in x.lower() for x in tail),
                                 "msg": f"process ended rc={rc} timed_out={timed_out}: " + (tail[-1][:300] if tail else "")},
                        "log_tail": tail})
            rp.write_text(json.dumps(res, indent=2) + "\n")
        res_line = {"case": c, "ok": res.get("ok"), "rc": rc, "wall_s": round(dt, 1), "fail": res.get("fail")}
        with (out / "runs.jsonl").open("a") as f:
            f.write(json.dumps({**res_line, "t": now()}) + "\n")
        print(f"[memcap] done {c} ok={res.get('ok')} rc={rc} {dt:.0f}s fail={res.get('fail')}", flush=True)
    return cmd_summarize(args)


# ---------------------------------------------------------------- summary


def cmd_summarize(args) -> int:
    out: Path = args.out_dir
    res = []
    for p in sorted((out / "cases").glob("*.json")):
        try:
            res.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            continue
    if not res:
        raise SystemExit(f"[error] no case results in {out / 'cases'}")
    order = {c: i for i, c in enumerate(DEFAULT_CASES)}
    res.sort(key=lambda r: (order.get(r["case"], 99), r["case"]))
    sweep = load_sweep_rows()

    def gib(x) -> str:
        return "—" if x is None else f"{x / 2**30:.3f}"

    cap = sorted({r.get("cap_gib") for r in res if r.get("cap_gib") is not None})
    L = [f"# Hard VRAM cap per process: {out.name}", ""]
    L.append(f"Cap: `torch.cuda.set_per_process_memory_fraction(cap_gib * 2**30 / total_memory)` with cap_gib {cap}, "
             "set before the model load unless the case says `/capafterload`. One fresh process per case.")
    L.append("")
    L.append("**What the cap covers.** It limits only the PyTorch caching allocator (its reserved bytes, i.e. "
             "segments it obtained with hipMalloc). The HIP runtime's own device memory (context, code objects, "
             "scratch/private segments, runtime queues, any hipMalloc outside torch) is not limited. That part "
             "is measured as *outside PyTorch* = per-process VRAM from KFD (`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`) "
             "minus `torch.cuda.memory_reserved()` sampled at the same instant (samples where reserved changed during "
             "the reads are not used); shown at the KFD peak and as the max over samples; *baseline* is that value right after "
             "CUDA init, before the load. The real process footprint under a 12 GiB cap is about cap + outside.")
    L.append("")
    L.append("Path: sweep checkpoints 2048..ctx with the sweep's demote triggers (adaptive: soft occupancy trigger; "
             "+arena: arena capacity trigger), then a sweep-style haystack generate at ctx (warmup 8 + 64-token "
             "decode), then the items (niah_mk / vt, frozen settings of the long-context eval, greedy, PreallocCache "
             "or ArenaCache). ok = no OOM anywhere. Sweep alloc / rsvd = the original uncapped sweep "
             "(`max_memory_allocated` / `max_memory_reserved`).")
    L.append("")
    L.append("| case | expect | result | fail stage (phase) | message | bits at ctx | = sweep bits | peak alloc GiB | "
             "peak rsvd GiB | sweep alloc / rsvd GiB | KFD peak GiB | outside PyTorch GiB at KFD peak / max (baseline) | "
             "fdinfo peak GiB | items ok | item scores |")
    L.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in res:
        f = r.get("fail") or {}
        sw = sweep.get((r.get("row", ""), int(r.get("ctx", 0))), {})
        swc = (f"{float(sw['peak_alloc_gib']):.3f} / {float(sw['peak_rsvd_gib']):.3f}" if sw.get("peak_alloc_gib")
               else "—")
        vm = (r.get("vram") or {}).get("max", {})
        base = (r.get("baseline_after_cuda_init") or {}).get("outside_kfd")
        its = [x for x in r.get("items", [])]
        okn = sum(1 for x in its if not x.get("oom"))
        sc = ", ".join(f"{x['task']}#{x['item']}={'OOM' if x.get('oom') else format(float(x['score']), '.2f')}"
                       for x in its) or "—"
        result = "OK" if r.get("ok") else ("OOM" if f.get("oom") else ("CRASH" if r.get("crashed") else "ERROR"))
        msg = (f.get("msg") or "").replace("|", "/")[:120]
        bm = r.get("bits_match_sweep")
        pm = r.get("path_bits_match") or {}
        bms = "—" if bm is None else ("yes" if bm else "NO")
        if pm:  # checkpoints compared on the way (all layers)
            bad = [c for c, v in pm.items() if not v]
            bms += f"; path {len(pm) - len(bad)}/{len(pm)} ckpts to {max(int(c) for c in pm)}" + (
                f" (NO at {','.join(bad)})" if bad else "")
        ak = (r.get("vram") or {}).get("at_max_kfd", {})
        L.append(f"| {r['case']} | {EXPECT.get(r['case'], '')} | {result} | "
                 f"{f.get('stage', '')}{' (' + f['phase'] + ')' if f.get('phase') else ''} | {msg} | "
                 f"{r.get('bits_hist_at_ctx', '—')} | {bms} | "
                 f"{gib(r.get('peak_alloc_bytes'))} | {gib(r.get('peak_rsvd_bytes'))} | {swc} | {gib(vm.get('kfd'))} | "
                 f"{gib(ak.get('outside_kfd'))} / {gib(vm.get('outside_kfd'))} ({gib(base)}) | {gib(vm.get('fdinfo'))} | "
                 f"{okn}/{len(its)} | {sc} |")
    L.append("")
    L.append("## Per stage peaks (GiB, reset at each stage start)")
    L.append("")
    L.append("| case | stage | bits | peak alloc | peak rsvd | prefill s | decode s |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for r in res:
        for s in r.get("stages", []):
            rep = (s.get("reps") or [{}])[-1]
            L.append(f"| {r['case']} | {s['stage']} | {s.get('bits', '')} | {gib(s.get('peak_alloc_bytes'))} | "
                     f"{gib(s.get('peak_rsvd_bytes'))} | {rep.get('prefill_s', '')} | {rep.get('decode_s', '')} |")
    L.append("")
    L.append("## Demote events (adaptive / arena)")
    L.append("")
    for r in res:
        ev = r.get("demote_events") or []
        if ev:
            L.append(f"- {r['case']}: " + "; ".join(f"ctx {e['ctx']} {e['kind']} {e['step']} {e['layers']}" for e in ev))
    L.append("")
    L.append("## Notes")
    L.append("")
    for r in res:
        notes = []
        if r.get("free_lt_cap_plus_1gib"):
            notes.append(f"device free at start {gib(r.get('free_at_start_bytes'))} GiB < cap + 1 GiB")
        if r.get("crashed"):
            notes.append(f"process crashed rc={r.get('rc')} timed_out={r.get('timed_out')}")
        if r.get("bits_match_sweep") is False:
            notes.append("bits at ctx differ from the sweep")
        if notes:
            L.append(f"- {r['case']}: " + "; ".join(notes))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[memcap] wrote {out / 'summary.md'} ({len(res)} cases)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--cap-gib", type=float, default=12.0)
        p.add_argument("--path-mode", choices=["one", "full", "none"], default="one",
                       help="generation at intermediate checkpoints: one 64-token haystack generate (default), "
                            "the sweep's full step (warmup + 3 reps + short_qa), or none")
        p.add_argument("--sweep-reps", type=int, default=1, help="64-token haystack repeats at ctx (after warmup 8)")
        p.add_argument("--n-niah", type=int, default=2)
        p.add_argument("--n-vt", type=int, default=2)
        p.add_argument("--sample-ms", type=float, default=20.0)

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--cases", nargs="+", default=None, help=f"default: {' '.join(DEFAULT_CASES)}")
    p.add_argument("--case-timeout", type=float, default=3600.0)
    p = sub.add_parser("case")
    common(p)
    p.add_argument("--case", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    try:
        return {"run": cmd_run, "case": cmd_case, "summarize": cmd_summarize}[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
