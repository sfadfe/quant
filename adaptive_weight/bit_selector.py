"""Bit selector (allocator part 1): at request start, pick the KV format and the layers held at 4 bit.

Rules (progress.md decisions 2, 3, 6):
  - prompt_tokens <= short_ctx (4096): KV4 and the first max(short_k, min k) layers of the order (T28 by default),
    even when memory is left over (decision 6).
  - otherwise: KV bf16 with no 4-bit layer if it fits; else KV4 and the smallest k that fits (decision 2).
  - k is the number of layers at 4 bit; they are the first k of calib["order"]. Layers not in the order
    (0, 1, 3) are never demoted; if k > len(order) is needed the request is infeasible (no 3 bit).
Memory: budget_table.need() / min_k() / trans_gib() in mode "alloc" (no second formula here). Their switches
(MAX_NEW, OUT_RESERVE, KV4, TRANSITION) are module globals; _switches() sets them for one call and restores them
(not thread-safe).

CLI:
  bit_selector.py pick --budget 10 --prompt 16384 [--max-new 64] [--out-reserve sum|max] [--kv4-outlier o1|o2]
                       [--transition-peak [lowseg|code8]]
  bit_selector.py table [--out-dir DIR]

Stream rule (decision 3 revised 11/30; select_stream(), load_stream_calib(); select() above is unchanged):
  every prefill runs all layers at 8 bit, one layer's low 4-bit segment promoted from the host copy right before the
  layer and demoted right after (prefill_stream.py mode stream); decode runs at 4 bit except m layers promoted after
  the prefill (its temporaries freed) and demoted after the decode. The budget decides the KV format and m.
  - prefill need = rest(fixed4) + kvq + KV(L + M + 8) + act(L) + seg [+ KV-quant temporary if KV4]
  - decode need  = rest(fixed4) + kvq + KV(L + M + 8) + dec_tmp(L) + m * seg
  (kvq = the resident KV4 quantizer, KVQ_RESIDENT_BYTES; rest also carries ALLOC_ROUND_BYTES)
  KV(t) = bytes/token of the KV format x t (output KV preallocated before the prefill = the old rule's "sum");
  rest, seg, act(L), dec_tmp(L) and the decode ms/token model come from the prefill_stream measurement
  (results/20261129T110536Z_prefill_stream raw_fixed4/raw_fixed8.json), see load_stream_calib().
  KV: bf16 if both needs fit with m = 0 and KV bf16, else KV4 (decision 2), else infeasible.
  m = the largest value whose decode need fits, capped by decode8_max; layers = decode8_order[:m]. Default order
  (DECODE8_ORDER): 0, 1, 3, then the 4-bit task order reversed. It is an untested assumption for decode-only use.
  bit_selector.py stream-pick --budget 10 --prompt 16384 [--max-new 64] [--decode8-max N]
  bit_selector.py stream-table [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import budget_table as bt  # noqa: E402
from transition import NEVER, TaskOrder  # noqa: E402

N_LAYERS = bt.N_LAYERS
F_STEP24 = ROOT / "results/_queue/step24.sh"
# Task order: transition.task_order() without the never-demoted layers (0, 1, 3). // 작업 순서: 강등 제외 층(0, 1, 3)을 뺀 transition.task_order()
TASK_ORDER = [li for li in TaskOrder(N_LAYERS)[0] if li not in NEVER]
NAMED = ["P2", "P9", "P13", "P17", "P20", "A26", "T28"]  # Nested prefixes, k = 2, 9, 13, 17, 20, 26, 28 // 중첩 접두사, k = 2, 9, 13, 17, 20, 26, 28


def ReadBits(path=F_STEP24):
    """name -> 36-char bits string from the `NAME=bits:...` lines of step24.sh."""
    out = {}
    for line in open(path):
        if "=bits:" in line:
            name, b = line.strip().split("=bits:")
            out[name] = b
    return out


def DeriveOrder(bits, kl_order):
    """Order from nested bit strings: each step's added layers in TASK_ORDER position (KL order if not in TASK_ORDER),
    then the remaining demotable layers (not in NEVER) in KL order. Returns (order, steps, mismatches)."""
    prev, order, steps, mism = set(), [], [], []
    pos = {li: i for i, li in enumerate(TASK_ORDER)}
    for name in NAMED:
        cur = {i for i, c in enumerate(bits[name]) if c == "4"}
        if not prev <= cur:
            mism.append(f"{name} is not a superset of the previous step (missing {sorted(prev - cur)})")
        add = sorted(cur - prev, key=lambda li: (pos.get(li, 10 ** 3), kl_order.index(li)))
        steps.append(dict(name=name, k=len(cur), added=add))
        doc = TASK_ORDER[len(order):len(order) + len(add)]
        if sorted(doc) != sorted(add):
            mism.append(f"{name}: bits add {sorted(add)}, documented order has {sorted(doc)} at positions {len(order)}..{len(order) + len(add) - 1}")
        order += add
        prev = cur
    tail = [li for li in kl_order if li not in prev and li not in NEVER]
    doc_tail = TASK_ORDER[len(order):]
    if tail != doc_tail:
        mism.append(f"tail after {NAMED[-1]}: KL order gives {tail}, transition order has {doc_tail}")
    return order + tail, steps, mism


def LoadCalib(order=None):
    """calibration: budget_table inputs (memory model) + layer order (default: TASK_ORDER from transition.task_order();
    step24.sh bits and the KL order are checked against it, differences go to order_mismatch)."""
    inp = bt.LoadInputs()
    bits = ReadBits()
    derived, steps, mism = DeriveOrder(bits, inp["order"])
    for name, s in zip(NAMED, steps):
        assert BitsOf(derived[:s["k"]]) == bits[name], name
    order = list(order) if order is not None else list(TASK_ORDER)
    assert len(set(order)) == len(order) and not set(order) & set(NEVER), "order must be unique and exclude 0, 1, 3"
    return dict(inp=inp, order=order, named_bits=bits, steps=steps, order_mismatch=mism)


def BitsOf(layers):
    s = set(layers)
    return "".join("4" if i in s else "8" for i in range(N_LAYERS))


@contextlib.contextmanager
def Switches(max_new, out_reserve, kv4, transition):
    old = bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION
    bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION = max_new, out_reserve, kv4, transition
    try:
        yield
    finally:
        bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION = old


def NeedGib(calib, prompt_tokens, k, kv, max_new_tokens, out_reserve="sum"):
    """budget_table.need() in mode alloc with the output-reserve switch set."""
    with Switches(max_new_tokens, out_reserve, bt.KV4, None):
        return bt.Need(calib["inp"], prompt_tokens, k, kv, "alloc")


def Select(budget_gib, prompt_tokens, max_new_tokens, calib, *, out_reserve="sum", kv4_outlier="o1",
           transition_peak=None, short_ctx=4096, short_k=28) -> dict:
    inp, order, l = calib["inp"], calib["order"], prompt_tokens
    kv4 = f"kv4{kv4_outlier}"
    with Switches(max_new_tokens, out_reserve, kv4, transition_peak):
        t = bt.TransGib(inp, l)
        b_res = budget_gib - t  # Every choice has k < 36 (0, 1, 3 stay 8 bit), so all must fit B - t // 모든 선택이 k < 36(0, 1, 3은 8bit 유지)이므로 전부 B - t 안에 들어가야 함
        short = l <= short_ctx
        if not short and bt.Need(inp, l, 0, "bf16", "alloc") <= b_res:
            kv, k, rule = "bf16", 0, "decision 2: KV bf16 with no 4-bit layer fits"
        else:
            kv = kv4
            k0 = bt.MinK(inp, l, kv4, "alloc", b_res)
            if short:
                k = None if k0 is None else max(short_k, k0)
                rule = f"decision 6: prompt <= {short_ctx}, KV4 + first {short_k} layers" + ("" if k is None or k == short_k else f" (memory needs {k})")
            else:
                k, rule = k0, "decision 2: KV4 + smallest k that fits"
        feasible = k is not None and k <= len(order)
        nd = bt.Need(inp, l, k, kv, "alloc") if feasible else bt.Need(inp, l, len(order), kv4, "alloc")
    layers = order[:k] if feasible else None
    bits = BitsOf(layers) if feasible else None
    name = next((n for n, b in calib["named_bits"].items() if b == bits), None) if feasible else None
    if feasible and k == 0:
        name = "fixed8"
    return dict(feasible=feasible, kv=kv if feasible else None, k=k if feasible else None, layers_4bit=layers, bits=bits,
                name=name, need_gib=nd, budget_gib=budget_gib, transition_gib=t, rule=rule if feasible else
                f"infeasible: KV4 + all {len(order)} demotable layers needs {nd:.3f} GiB > {b_res:.3f}",
                prompt_tokens=l, max_new_tokens=max_new_tokens, out_reserve=out_reserve, kv4_outlier=kv4_outlier,
                transition_peak=transition_peak)


# Stream rule (decision 3 revised 11/30) // 스트림 규칙 (결정 3, 11/30 개정)

F_PS = ROOT / "results/20261129T110536Z_prefill_stream"
# Decode-time 8-bit layers, first = kept at 8 bit first: never-demoted 0, 1, 3, then the task (demotion) order // 디코드 시 8bit 층(앞쪽부터 8bit 우선 유지): 강등 제외 0, 1, 3 다음 작업(강등) 순서의
# reversed, so the layers the old rule demotes last stay at 8 bit first; untested assumption for decode-only use // 역순이므로 기존 규칙에서 마지막에 강등되던 층이 먼저 8bit로 남음(디코드 전용 미검증 가정)
DECODE8_ORDER = list(NEVER) + list(reversed(TASK_ORDER))
PREALLOC_SLACK = 8  # PreallocCache capacity = prompt + max_new + 8 (prefill_stream.py, policy_run.py stream) // PreallocCache 용량 = prompt + max_new + 8
GIB = 2 ** 30
# KV4 quantizer kept resident by the serving path (policy_run.py stream builds it at start): k_lo, k_hi, k_c, k_s // 서빙 경로가 상주시키는 KV4 양자화기(policy_run.py stream 시작 시 생성): k_lo, k_hi, k_c, k_s
# [36, 1024] fp32 + 72 level tensors of 16 fp32 (one 512 B allocator block each), measured 626688 B at start-up // [36, 1024] fp32 + 16 fp32 레벨 텐서 72개(각 512 B allocator 블록 1개), 시작 시 626688 B 측정
KVQ_RESIDENT_BYTES = 4 * N_LAYERS * 1024 * 4 + 2 * N_LAYERS * 512
# PyTorch caching allocator: a free large-pool block is handed out whole when the remainder is <= 1 MiB (kSmallSize), // PyTorch 캐싱 할당기: 남은 크기가 1 MiB(kSmallSize) 이하이면 빈 대용량 풀 블록을 통째로 넘김
# and allocated bytes count the whole block, so the same request measured 0.1-1.4 MiB apart between processes // 할당 바이트도 블록 전체로 집계되므로 같은 요청도 프로세스마다 0.1~1.4 MiB 차이가 남
# (smoke run vs the prefill_stream records, same prompts); added to both needs, an artifact of the current // (스모크 실행 대 prefill_stream 기록, 동일 프롬프트); 양쪽 필요량에 모두 더하며 현재
# allocator (decision 5), not of the model // allocator(결정 5)의 특성이지 모델 특성이 아님
ALLOC_ROUND_BYTES = 2 * 2 ** 20


DEFAULT_KV4_TMP_MIB = 120.0  # Measured KV4 quantizer peak temporary (8k/32k, progress.md) // 측정된 KV4 양자화기 피크 임시 메모리 (8k/32k, progress.md)


def LoadStreamCalib(ps_dir=F_PS, calib=None) -> dict:
    """Memory and decode-time model of the stream path from the prefill_stream records (fixed4, fixed8, stream;
    warm-up items included for memory, counted items only for time). Per length: act = prefill peak - rest - KV,
    dec_tmp = decode peak - rest - KV (KV = model-dtype bytes x (n_in + max_new + 8)); the maximum over the items of
    the length, at the smallest n_in of the length (piecewise linear in L between lengths, linear outside)."""
    if calib is None and all(p.exists() for p in (bt.F_TS, bt.F_KVQ, bt.F_CAP, bt.F_RANK, F_STEP24)):
        calib = LoadCalib()
    if calib is not None:
        inp = calib["inp"]
        kvb = dict(inp["kv_bytes"])
        kv4_tmp_gib = max(inp["tmp_mib"].values()) / 1024
        order4 = calib["order"]
    else:
        kvb = {
            "bf16": bt.Fp16BytesPerToken(),
            "kv4o1": bt.BytesPerToken("nuq4-o1"),
            "kv4o2": bt.BytesPerToken("nuq4-o2"),
        }
        kv4_tmp_gib = DEFAULT_KV4_TMP_MIB / 1024
        order4 = list(TASK_ORDER)
    ps = Path(ps_dir)
    raw_data = {m: json.load(open(ps / f"raw_{m}.json")) for m in ("fixed4", "fixed8", "stream")}
    rest4, rest8 = raw_data["fixed4"]["meta"]["rest_alloc"] / GIB, raw_data["fixed8"]["meta"]["rest_alloc"] / GIB
    seg = (rest8 - rest4) / N_LAYERS
    act, dec, n0, ms = {}, {}, {}, {}
    for m in ("fixed4", "fixed8"):
        mx, rest = raw_data[m]["meta"]["max_new"], raw_data[m]["meta"]["rest_alloc"] / GIB
        for r in raw_data[m]["records"]:
            l, kv = r["ctx"], kvb["bf16"] * (r["n_in"] + mx + PREALLOC_SLACK) / GIB
            n0[l] = min(n0.get(l, 10 ** 9), r["n_in"])
            dec[l] = max(dec.get(l, -1.0), r["decode_peak_alloc"] / GIB - rest - kv)
            if m == "fixed4":
                act[l] = max(act.get(l, -1.0), r["prefill_peak_alloc"] / GIB - rest - kv)
            if not r["warm"] and r["decode_ms_tok"] is not None:
                ms.setdefault((m, l), []).append(r["decode_ms_tok"])
    sd = [s["prefill_peak_alloc"] / GIB - f["prefill_peak_alloc"] / GIB - seg for s in raw_data["stream"]["records"]
          for f in raw_data["fixed4"]["records"] if (f["ctx"], f["item"], f["warm"]) == (s["ctx"], s["item"], s["warm"])]
    ls = sorted(act)
    import statistics as _st
    return dict(rest4_gib=rest4, rest8_gib=rest8, seg_gib=seg, kv_bytes=kvb,
                kv4_tmp_gib=kv4_tmp_gib, kvq_resident_gib=KVQ_RESIDENT_BYTES / GIB,
                alloc_round_gib=ALLOC_ROUND_BYTES / GIB,
                lens=ls, n_in=[n0[l] for l in ls], act_gib=[act[l] for l in ls], dec_tmp_gib=[dec[l] for l in ls],
                f4_ms=[_st.fmean(ms[("fixed4", l)]) for l in ls], f8_ms=[_st.fmean(ms[("fixed8", l)]) for l in ls],
                stream_minus_fixed4_minus_seg_gib=[min(sd), max(sd)], order4=order4,
                src=dict(memory=f"{ps}/raw_fixed4.json, raw_fixed8.json (rest_alloc, prefill/decode_peak_alloc, n_in)",
                         seg="(fixed8 rest_alloc - fixed4 rest_alloc) / 36",
                         check=f"{ps}/raw_stream.json prefill peak - fixed4 prefill peak - seg (paired items)",
                         decode_ms=f"{ps} decode_ms_tok, counted items, mean per length (cuda:0)",
                         kv4_tmp="budget_table.load_inputs tmp_mib (max) or 120 MiB default", kv_bytes="kv_quant_sim.bytes_per_token"))


def LinL(scal, key, l):
    return bt.Lin(l, scal["n_in"], scal[key])


def StreamNeed(scal, l, max_new, kv, m) -> dict:
    """GiB needs of the stream path for prompt L, max new M, KV format kv ('bf16' | 'kv4o1' | 'kv4o2'), m decode
    layers at 8 bit."""
    tok = l + max_new + PREALLOC_SLACK
    kv_g = scal["kv_bytes"][kv] * tok / GIB
    tmp = 0.0 if kv == "bf16" else scal["kv4_tmp_gib"]
    act, dtmp = LinL(scal, "act_gib", l), LinL(scal, "dec_tmp_gib", l)
    rest = scal["rest4_gib"] + scal["kvq_resident_gib"] + scal["alloc_round_gib"]
    pre = rest + kv_g + act + scal["seg_gib"] + tmp
    dec = rest + kv_g + dtmp + m * scal["seg_gib"]
    return dict(prefill=pre, decode=dec, kv_gib=kv_g, kv_tokens=tok, act_gib=act, dec_tmp_gib=dtmp, kv4_tmp_gib=tmp,
                kv4_sim_extra_gib=0.0 if kv == "bf16" else (scal["kv_bytes"]["bf16"] - scal["kv_bytes"][kv]) * tok / GIB)


def StreamDecodeMs(scal, l, m, ms_per_layer=None) -> float:
    """decode ms/token: fixed4(L) + m x per-layer cost; per-layer = (fixed8(L) - fixed4(L)) / 36 measured, or
    ms_per_layer if given (the older estimate is 0.15)."""
    f4 = LinL(scal, "f4_ms", l)
    per = ms_per_layer if ms_per_layer is not None else (LinL(scal, "f8_ms", l) - f4) / N_LAYERS
    return f4 + m * per


def SelectStream(budget_gib, prompt_tokens, max_new_tokens, scal, *, kv4_outlier="o1", decode8_max=None,
                  decode8_order=None, ms_per_layer=None) -> dict:
    b, l, max_new = budget_gib, prompt_tokens, max_new_tokens
    order = list(decode8_order) if decode8_order is not None else list(DECODE8_ORDER)
    assert sorted(order) == list(range(N_LAYERS)), "decode8_order must hold all 36 layers once"
    kv4 = f"kv4{kv4_outlier}"
    kv, rule = None, None
    for cand in ("bf16", kv4):
        n = StreamNeed(scal, l, max_new, cand, 0)
        if n["prefill"] <= b and n["decode"] <= b:
            kv = cand
            rule = ("decision 2: KV bf16 fits" if cand == "bf16" else "decision 2: KV bf16 does not fit, KV4 fits")
            break
    base = dict(budget_gib=b, prompt_tokens=l, max_new_tokens=max_new, kv4_outlier=kv4_outlier, decode8_max=decode8_max,
                decode8_order=order, rule_set="stream (decision 3 revised 11/30)")
    if kv is None:
        n = StreamNeed(scal, l, max_new, kv4, 0)
        return dict(base, feasible=False, kv=None, m=None, layers_8bit=None, decode_bits=None,
                    pred_prefill_gib=n["prefill"], pred_decode_gib=n["decode"], pred_peak_gib=max(n["prefill"], n["decode"]),
                    pred_decode_ms_tok=None, terms=n,
                    rule=f"infeasible: KV4 with m = 0 needs prefill {n['prefill']:.3f} / decode {n['decode']:.3f} GiB > {b}")
    m = N_LAYERS
    while m > 0 and StreamNeed(scal, l, max_new, kv, m)["decode"] > b:
        m -= 1
    m_fit = m
    if decode8_max is not None:
        m = min(m, int(decode8_max))
    n = StreamNeed(scal, l, max_new, kv, m)
    layers = order[:m]
    s = set(layers)
    return dict(base, feasible=True, kv=kv, m=m, m_fit=m_fit, layers_8bit=layers,
                decode_bits="".join("8" if i in s else "4" for i in range(N_LAYERS)),
                pred_prefill_gib=n["prefill"], pred_decode_gib=n["decode"], pred_peak_gib=max(n["prefill"], n["decode"]),
                pred_decode_ms_tok=StreamDecodeMs(scal, l, m, ms_per_layer), terms=n,
                rule=rule + f"; m = {m}" + (f" (fits {m_fit}, capped by decode8_max {decode8_max})" if m < m_fit else " (largest that fits)"))


def RunStreamTable(scal, out_dir, budgets=(9, 10, 12), lens=(4096, 8192, 16384, 24576, 32768), max_news=(64, 512)):
    md = ["# Stream rule selection (decision 3 revised 11/30), alloc basis, CPU", "",
          "- L = prompt tokens (nominal length; real variable tracking prompts are 2-30 tokens shorter).",
          f"- rest {scal['rest4_gib']:.4f} GiB + resident KV4 quantizer {KVQ_RESIDENT_BYTES} B + allocator rounding "
          f"{ALLOC_ROUND_BYTES / 2 ** 20:g} MiB, seg {scal['seg_gib']:.5f} GiB, KV4 temporary {scal['kv4_tmp_gib']:.4f} GiB; "
          f"act / dec_tmp / decode ms points at n_in {scal['n_in']}: act {[round(x, 4) for x in scal['act_gib']]}, "
          f"dec_tmp {[round(x, 4) for x in scal['dec_tmp_gib']]}, fixed4 ms {[round(x, 2) for x in scal['f4_ms']]}, "
          f"fixed8 ms {[round(x, 2) for x in scal['f8_ms']]}.",
          f"- Sources: {scal['src']}.",
          f"- decode8 order (untested assumption): {DECODE8_ORDER}.",
          "- ms/token: fixed4(L) + m x (fixed8(L) - fixed4(L)) / 36 from the prefill_stream records; `0.15` column uses "
          "0.15 ms per layer.", "",
          "| B | M | L | KV | m | pred prefill | pred decode | pred ms/token | ms/token (0.15) |",
          "|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    rows = []
    for b in budgets:
        for m in max_news:
            for l in lens:
                r = SelectStream(b, l, m, scal)
                rows.append(r)
                if not r["feasible"]:
                    md.append(f"| {b} | {m} | {l} | infeasible | | {r['pred_prefill_gib']:.3f} | {r['pred_decode_gib']:.3f} | | |")
                    continue
                md.append(f"| {b} | {m} | {l} | {r['kv']} | {r['m']} | {r['pred_prefill_gib']:.3f} | {r['pred_decode_gib']:.3f} | "
                          f"{r['pred_decode_ms_tok']:.2f} | {StreamDecodeMs(scal, l, r['m'], 0.15):.2f} |")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stream_table.md").write_text("\n".join(md) + "\n")
    json.dump(dict(calib=scal, rows=rows), open(out_dir / "stream_table.json", "w"), indent=1)
    print("\n".join(md))
    print(f"wrote {out_dir}")
    return rows


# Unified rule (decisions 7-11, 12/01) // 통합 규칙 (결정 7~11, 12/01)

F_CALIB_TOP = HERE / "results" / "calib_top.json"
F_CALIB_TOP_FALLBACK = ROOT / "results/_queue/calib_top.json"
# Exact Fixed Base reclamation (Decision 7, Qwen3-8B H=4096, I=12288, V=151936, G=128): // 정확한 Fixed Base 회수량 (결정 7, Qwen3-8B H=4096, I=12288, V=151936, G=128):
#   FP16 lm_head (151936*4096*2) -> Nested RTN W8 (q4_hi + q4_lo + fp16 scale/zero): -602,882,048 B (-0.56148 GiB) // FP16 lm_head -> Nested RTN W8 전환: -602,882,048 B (-0.56148 GiB)
#   Decode metadata (down_scale_T 36*96*4096*2 + cnorm_orig/perm 2*36*12288*4):       +31,850,496 B (+0.02966 GiB) // 디코드 메타데이터(down_scale_T + cnorm_orig/perm): +31,850,496 B (+0.02966 GiB)
#   Net Fixed Base delta vs stock fixed4:                                            -571,031,552 B (-0.53182 GiB) // 기본 fixed4 대비 순 Fixed Base 변화량: -571,031,552 B (-0.53182 GiB)
LM_HEAD_SAVED_BYTES = (151936 * 4096 * 2) - (151936 * 2048 * 2 + 151936 * 32 * 2 * 2)
DECODE_META_BYTES = N_LAYERS * (96 * 4096 * 2 + 2 * 12288 * 4)
DECODE_SCRATCH_BYTES = 56 * (2 ** 20)  # Fixed Decode Scratch (HIP-Graph buffers 36 MiB + 34k RoPE cos/sin 17 MiB + misc) // 고정 디코드 스크래치 (HIP-Graph 버퍼 36 MiB + 34k RoPE cos/sin 17 MiB + 기타)
SEG_ATTN_BYTES = 12 * (2 ** 20)        # Per-layer Attention low-bits: q/o f3_hi (8 MiB) + k/v seg2_0 (4 MiB) // 층별 Attention 하위 비트: q/o f3_hi (8 MiB) + k/v seg2_0 (4 MiB)
SEG_MLP_BYTES = 72 * (2 ** 20)         # Per-layer MLP low-4b: gate_f3_nib + up_f3_nib + down_f3_col (72 MiB) // 층별 MLP 하위 4b: gate_f3_nib + up_f3_nib + down_f3_col (72 MiB)
# True nuq4-o1p packed bytes/token across 36 layers (fixing 2x n_vout bug + Phase 2 int32 krow_off + uint8[8] khead_cnt): // 36개 층 전체의 실제 nuq4-o1p 패킹 토큰당 바이트 (2x n_vout 버그 수정 + Phase 2 int32 krow_off + uint8[8] khead_cnt 반영):
#   per layer = 1024 (kc+vc) + 4 (vmm) + 40 (vsv+vsp, S=10) + 14 (kcnt+krow_off+khead_cnt) + 61.44 (fp32 kval + int16 kcol) = 1143.44 B // 층당 = 1024 + 4 + 40 + 14 + 61.44 = 1143.44 B
#   36 layers = 41163.84 B/tok; o2p: S=20 (80 B) + 122.88 B = 1244.88 B/layer -> 44815.68 B/tok // 36개 층 = 41163.84 B/tok; o2p: 1244.88 B/층 -> 44815.68 B/tok
KV4_TRUE_BYTES = {"kv4o1": 36 * 1143.44, "kv4o2": 36 * 1244.88}
# Phase 1 shared 1-layer fp16 expand/pack scratch (sk + sv): 2 * 8 kv_heads * 128 head_dim * 2 B = 4096 B/tok // Phase 1 공유 1층 fp16 확장/패킹 스크래치 (sk + sv): 4096 B/tok
KV4_PHASE1_SCRATCH_BPT = 2 * 8 * 128 * 2
# Phase 1 KV4 expand temporary (float32 chunk expansion + alignment slack in ArenaPackedKVCache): ~48 MiB // Phase 1 KV4 확장 임시 메모리 (ArenaPackedKVCache 내 float32 청크 확장 + 정렬 여유분): ~48 MiB
KV4_PHASE1_EXPAND_TMP_BYTES = 48 * (2 ** 20)
# Extra prefill slack (alignment + last_hidden clone + real-text KV4 pack variance headroom) // 추가 프리필 여유분 (정렬 + last_hidden 클론 + 실제 텍스트 KV4 패킹 편차 여유)
PREFILL_HEADROOM_BYTES = 76 * (2 ** 20)

# Attention length buckets shifted away from B1 grid points (8192, 20480) (Decision K1) // B1 격자점(8192, 20480)에서 이동한 Attention 길이 버킷 (결정 K1)
ATTN_BUCKETS = (("S", 10240), ("M", 22528), ("L", 1 << 30))
ATTN_BUCKET_CFG = {
    "bf16": {"S": {"nsplit": 32, "un": 2}, "M": {"nsplit": 64, "un": 2}, "L": {"nsplit": 64, "un": 2}},
    "kv4":  {"S": {"nsplit": 64, "un": 1}, "M": {"nsplit": 128, "un": 1}, "L": {"nsplit": 256, "un": 1}},
}


def SelectAttnBucket(seq_len: int) -> str:
    """Return attention length bucket ('S' | 'M' | 'L') for seq_len (Decision K1)."""
    seq = int(seq_len)
    for name, max_len in ATTN_BUCKETS:
        if seq <= max_len:
            return name
    return ATTN_BUCKETS[-1][0]


def SpannedAttnBuckets(n_in: int, max_new: int) -> list[str]:
    """Return ordered unique attention buckets covered by decode lengths [n_in + 1, n_in + max(1, max_new)]."""
    start = int(n_in) + 1
    end = int(n_in) + max(1, int(max_new))
    names = [name for name, _ in ATTN_BUCKETS]
    i0 = names.index(SelectAttnBucket(start))
    i1 = names.index(SelectAttnBucket(end))
    return names[i0 : i1 + 1]


def LoadUnifiedCalib(ps_dir=F_PS, calib_top_path=F_CALIB_TOP, calib=None) -> dict:
    """Calibration model for the unified Layer+Bit+Channel allocator (Decisions 7-11)."""
    scal = LoadStreamCalib(ps_dir=ps_dir, calib=calib)
    kvb = dict(scal["kv_bytes"])
    kvb.update(KV4_TRUE_BYTES)
    top_path = Path(calib_top_path)
    if not top_path.exists() and F_CALIB_TOP_FALLBACK.exists():
        top_path = F_CALIB_TOP_FALLBACK
    if top_path.exists():
        top_data = json.loads(top_path.read_text())
        keep_order = [int(x) for x in top_data["ranked_layers"]]
    else:
        keep_order = list(DECODE8_ORDER)
    assert sorted(keep_order) == list(range(N_LAYERS)), "keep_order must be a permutation of 0..35"
    rest4_new_gib = scal["rest4_gib"] - (LM_HEAD_SAVED_BYTES - DECODE_META_BYTES) / GIB
    return dict(
        scal,
        rest4_new_gib=rest4_new_gib,
        kv_bytes=kvb,
        decode_scratch_gib=DECODE_SCRATCH_BYTES / GIB,
        seg_attn_gib=SEG_ATTN_BYTES / GIB,
        seg_mlp_gib=SEG_MLP_BYTES / GIB,
        keep_order=keep_order,
        demote_order=list(reversed(keep_order)),
        calib_top_src=str(top_path),
    )


def UnifiedNeed(ucal: dict, l: int, m: int, kv: str, m_attn: int, m_mlp: int, *,
                 m_attn_pre: int = 0, m_mlp_pre: int = 0, phase: int = 2) -> dict:
    """Exact prefill & decode GiB needs under Decisions 7-11.
    phase=1 includes sk/sv (4096 B/tok) in Dynamic Pool for KV4; phase=2 (fused KV4 attention) sets decode sk/sv=0."""
    tok = l + m + PREALLOC_SLACK
    kv_g = ucal["kv_bytes"][kv] * tok / GIB
    is_kv4 = (kv != "bf16")
    # During prefill, KV4 always needs 1-layer sk/sv for PackHooks + pack temp (120 MiB); // 프리필 동안 KV4는 PackHooks용 1층 sk/sv와 패킹 임시 메모리(120 MiB)가 항상 필요함
    # demote-before-pack ensures 92 MiB staging and 120 MiB pack temp do not overlap. // 패킹 전 강등으로 92 MiB 스테이징과 120 MiB 패킹 임시 메모리가 겹치지 않게 함
    sk_sv_pre = (KV4_PHASE1_SCRATCH_BPT * tok / GIB) if is_kv4 else 0.0
    sk_sv_dec = (KV4_PHASE1_SCRATCH_BPT * tok / GIB) if (is_kv4 and phase == 1) else 0.0
    kv4_exp_tmp = (KV4_PHASE1_EXPAND_TMP_BYTES / GIB) if (is_kv4 and phase == 1) else 0.0
    kv4_out_g = (ucal["kv_bytes"]["bf16"] * (m + PREALLOC_SLACK) / GIB) if is_kv4 else 0.0
    # ArenaPackedKVCache allocates the full kv_slab (prompt + ok/ov + sk/sv) up front before prefill // ArenaPackedKVCache는 프리필 전에 전체 kv_slab(prompt + ok/ov + sk/sv)을 미리 할당함
    kv_pre_g = ((ucal["kv_bytes"][kv] * l / GIB) + kv4_out_g) if is_kv4 else kv_g
    kv_dec_g = kv_pre_g
    stage_or_pack = max(ucal["seg_gib"], ucal["kv4_tmp_gib"]) if is_kv4 else ucal["seg_gib"]

    act = LinL(ucal, "act_gib", l)
    base = ucal["rest4_new_gib"] + ucal["decode_scratch_gib"] + ucal["kvq_resident_gib"] + ucal["alloc_round_gib"]
    pre_res = m_attn_pre * ucal["seg_attn_gib"] + m_mlp_pre * ucal["seg_mlp_gib"]
    dec_res = m_attn * ucal["seg_attn_gib"] + m_mlp * ucal["seg_mlp_gib"]

    pre = base + kv_pre_g + sk_sv_pre + act + stage_or_pack + (PREFILL_HEADROOM_BYTES / GIB) + pre_res
    dec = base + kv_dec_g + sk_sv_dec + kv4_exp_tmp + dec_res
    return dict(
        prefill=pre,
        decode=dec,
        base_gib=base,
        kv_pre_gib=kv_pre_g,
        kv_dec_gib=kv_dec_g,
        sk_sv_pre_gib=sk_sv_pre,
        sk_sv_dec_gib=sk_sv_dec,
        act_gib=act,
        stage_or_pack_gib=stage_or_pack,
        pre_res_gib=pre_res,
        dec_res_gib=dec_res,
        kv_tokens=tok,
    )


def SelectUnified(budget_gib: float, prompt_tokens: int, max_new_tokens: int, ucal: dict, *,
                   kv4_outlier: str = "o1", phase: int = 2, keep_order: list[int] | None = None) -> dict:
    """Multi-tier selection (Decision 9 & Decision 10):
      Tier 1: KV fp16 iff both prefill (m_pre=0) and decode (all 36 Attn + 36 MLP) fit <= B; else KV4.
      Tier 2a: Keep all 36 Attn low-bits (6b/8b); pick largest m_mlp in [0..36] fitting decode <= B.
      Tier 2b: Only if m_mlp == 0 and Attn-only decode still > B, demote Attn low-bits to largest m_attn fitting <= B.
      Prefill residency (Decision 10): m_attn_pre, m_mlp_pre that fit during prefill peak without eviction.
    Returns layer_modes[36]: 0=4b-all, 1=attn68+mlp4, 2=full-3axis."""
    b, l, m = float(budget_gib), int(prompt_tokens), int(max_new_tokens)
    order = list(keep_order) if keep_order is not None else list(ucal["keep_order"])
    assert sorted(order) == list(range(N_LAYERS)), "keep_order must hold all 36 layers once"
    kv4 = f"kv4{kv4_outlier}"

    # Tier 1: KV fp16 allowed ONLY when all 36 layers fit full 3-axis (Decision 2 / Decision 9) // Tier 1: 36개 층 모두 전체 3축이 들어갈 때만 KV fp16 허용 (결정 2 / 결정 9)
    n_fp16_full = UnifiedNeed(ucal, l, m, "bf16", N_LAYERS, N_LAYERS, phase=phase)
    if n_fp16_full["prefill"] <= b and n_fp16_full["decode"] <= b:
        kv = "bf16"
        m_attn, m_mlp = N_LAYERS, N_LAYERS
        rule = "tier 1: KV fp16 fits all 36 layers (full 3-axis)"
    else:
        kv = kv4
        n0 = UnifiedNeed(ucal, l, m, kv4, 0, 0, phase=phase)
        if n0["prefill"] > b or n0["decode"] > b:
            return dict(
                feasible=False, budget_gib=b, prompt_tokens=l, max_new_tokens=m, phase=phase,
                kv=None, m_attn=0, m_mlp=0, m_attn_pre=0, m_mlp_pre=0,
                attn_bucket=None, spanned_buckets=[],
                layer_modes=[0] * N_LAYERS, keep_order=order,
                pred_prefill_gib=n0["prefill"], pred_decode_gib=n0["decode"],
                pred_peak_gib=max(n0["prefill"], n0["decode"]), terms=n0,
                rule=f"infeasible: KV4 base needs prefill {n0['prefill']:.3f} / decode {n0['decode']:.3f} GiB > {b:.3f}",
            )
        # Tier 2a: try keeping all 36 Attention low-bits first // Tier 2a: 먼저 36개 Attention 하위 비트를 모두 유지 시도
        n_attn36 = UnifiedNeed(ucal, l, m, kv4, N_LAYERS, 0, phase=phase)
        if n_attn36["decode"] <= b:
            m_attn = N_LAYERS
            m_mlp = min(N_LAYERS, max(0, int((b - n_attn36["decode"]) // ucal["seg_mlp_gib"])))
            while m_mlp > 0 and UnifiedNeed(ucal, l, m, kv4, m_attn, m_mlp, phase=phase)["decode"] > b:
                m_mlp -= 1
            rule = (f"tier 1+2a: KV4, all 36 Attn 6/8b + {m_mlp}/36 MLP refined"
                    if m_mlp < N_LAYERS else "tier 1: KV4 fits all 36 layers (full 3-axis)")
        else:
            # Tier 2b: all 36 MLP evicted, demote Attention low-bits // Tier 2b: 36개 MLP가 모두 축출되어 Attention 하위 비트를 강등
            m_mlp = 0
            m_attn = min(N_LAYERS, max(0, int((b - n0["decode"]) // ucal["seg_attn_gib"])))
            while m_attn > 0 and UnifiedNeed(ucal, l, m, kv4, m_attn, 0, phase=phase)["decode"] > b:
                m_attn -= 1
            rule = f"tier 2b: KV4, 0/36 MLP refined + {m_attn}/36 Attn 6/8b"

    # Decision 10: compute prefill-resident counts (m_attn_pre, m_mlp_pre) that fit during prefill peak // 결정 10: 프리필 피크에 수용 가능한 프리필 상주 수(m_attn_pre, m_mlp_pre) 계산
    n_pre0 = UnifiedNeed(ucal, l, m, kv, m_attn, m_mlp, m_attn_pre=0, m_mlp_pre=0, phase=phase)
    free_pre = max(0.0, b - n_pre0["prefill"])
    m_attn_pre = min(m_attn, int(free_pre // ucal["seg_attn_gib"]))
    free_pre2 = max(0.0, free_pre - m_attn_pre * ucal["seg_attn_gib"])
    m_mlp_pre = min(m_mlp, int(free_pre2 // ucal["seg_mlp_gib"]))
    while m_mlp_pre > 0 and UnifiedNeed(ucal, l, m, kv, m_attn, m_mlp, m_attn_pre=m_attn_pre, m_mlp_pre=m_mlp_pre, phase=phase)["prefill"] > b:
        m_mlp_pre -= 1
    while m_attn_pre > 0 and m_mlp_pre == 0 and UnifiedNeed(ucal, l, m, kv, m_attn, m_mlp, m_attn_pre=m_attn_pre, m_mlp_pre=0, phase=phase)["prefill"] > b:
        m_attn_pre -= 1

    terms = UnifiedNeed(ucal, l, m, kv, m_attn, m_mlp, m_attn_pre=m_attn_pre, m_mlp_pre=m_mlp_pre, phase=phase)
    attn_set = set(order[:m_attn])
    mlp_set = set(order[:m_mlp])
    layer_modes = [2 if i in mlp_set else (1 if i in attn_set else 0) for i in range(N_LAYERS)]
    return dict(
        feasible=True,
        budget_gib=b,
        prompt_tokens=l,
        max_new_tokens=m,
        phase=phase,
        kv=kv,
        m_attn=m_attn,
        m_mlp=m_mlp,
        m_attn_pre=m_attn_pre,
        m_mlp_pre=m_mlp_pre,
        attn_bucket=SelectAttnBucket(l + 1),
        spanned_buckets=SpannedAttnBuckets(l, m),
        attn_layers=order[:m_attn],
        mlp_layers=order[:m_mlp],
        layer_modes=layer_modes,
        keep_order=order,
        pred_prefill_gib=terms["prefill"],
        pred_decode_gib=terms["decode"],
        pred_peak_gib=max(terms["prefill"], terms["decode"]),
        terms=terms,
        rule=rule,
    )


def RunUnifiedTable(ucal: dict, out_dir: Path | None = None, budgets=(12, 10, 9, 8),
                      lens=(4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768), max_new: int = 64, phase: int = 1):
    md = [
        f"# Unified Allocator Selection Table (Decisions 7-11, Phase {phase}, max_new={max_new})", "",
        f"- Fixed Base (`rest4_new`): {ucal['rest4_new_gib']:.4f} GiB, Decode Scratch: {ucal['decode_scratch_gib']:.4f} GiB, "
        f"Attn low: {ucal['seg_attn_gib']*1024:.0f} MiB/L, MLP low: {ucal['seg_mlp_gib']*1024:.0f} MiB/L.",
        f"- KV bytes/tok: fp16={ucal['kv_bytes']['bf16']:.0f}, kv4o1={ucal['kv_bytes']['kv4o1']:.2f} (+sk/sv {KV4_PHASE1_SCRATCH_BPT if phase==1 else 0} B/tok decode).",
        f"- Keep order (`calib_top` decode KL): {ucal['keep_order']}", "",
        "| B (GiB) | L | KV | Attn 6/8b | MLP 3-axis | Pre (A/M) | Prefill Peak | Decode Peak | Status |",
        "|---:|---:|---|---:|---:|---|---:|---:|---|",
    ]
    rows = []
    for b in budgets:
        for l in lens:
            r = SelectUnified(b, l, max_new, ucal, phase=phase)
            rows.append(r)
            if not r["feasible"]:
                md.append(f"| {b} | {l} | infeasible | 0 | 0 | 0/0 | {r['pred_prefill_gib']:.3f} | {r['pred_decode_gib']:.3f} | OOM |")
            else:
                md.append(f"| {b} | {l} | {r['kv']} | {r['m_attn']} | {r['m_mlp']} | {r['m_attn_pre']}/{r['m_mlp_pre']} | "
                          f"{r['pred_prefill_gib']:.3f} | {r['pred_decode_gib']:.3f} | OK |")
    text = "\n".join(md) + "\n"
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "unified_table.md").write_text(text)
        (out_dir / "unified_table.json").write_text(json.dumps(dict(calib=ucal, rows=rows), indent=1) + "\n")
    print(text)
    return rows


# Measured configs (results/_queue/step24.sh mix10 / mix9), all KV4 (nuq4-o1); None = not served // 측정 설정 (results/_queue/step24.sh mix10 / mix9), 모두 KV4 (nuq4-o1); None = 미서빙
MEASURED = {
    10: {2048: "T28", 4096: "T28", 8192: "P2", 16384: "P9", 24576: "P17", 32768: "A26"},
    9: {2048: "T28", 4096: "T28", 8192: "P13", 16384: "P20", 24576: "T28", 32768: None},
}
LENS = [2048, 4096, 8192, 16384, 24576, 32768]
SETTINGS = [(64, "sum"), (1024, "sum"), (1024, "max"), (4096, "sum"), (4096, "max")]


def RunTable(calib, out_dir):
    kmeas = {s["name"]: s["k"] for s in calib["steps"]}
    md = ["# Bit selector vs measured configs (alloc, KV4 = nuq4-o1, transition peak off)", "",
          f"- Layer order ({len(calib['order'])} demotable, 0/1/3 never): {calib['order']}",
          f"- Named prefixes: " + ", ".join(f"{s['name']} k={s['k']} +{s['added']}" for s in calib["steps"]),
          f"- Order mismatches vs documented: {calib['order_mismatch'] or 'none'}",
          "- Memory: budget_table.need(mode alloc); L=2048 is linear extrapolation below the 4096 measurement.",
          "- Measured = step24.sh mix10 / mix9 configs (all KV4), measured at max_new 64; same column repeated for other settings.",
          "- need@meas = need at the measured config's k with KV4; need@sel = need at the selector's choice.", ""]
    rows = []
    for mn, orr in SETTINGS:
        md += [f"## max_new {mn}, out_reserve {orr}", "",
               "| B | L | selector | need@sel | measured | need@meas | need@meas k-1 | same |", "|---:|---:|---|---:|---|---:|---:|---|"]
        for b in (10, 9):
            for l in LENS:
                r = Select(b, l, mn, calib, out_reserve=orr)
                m = MEASURED[b][l]
                if m is None:
                    mk, nm, nm1 = None, None, None
                    same = not r["feasible"]
                else:
                    mk = kmeas[m]
                    nm = NeedGib(calib, l, mk, "kv4o1", mn, orr)
                    nm1 = NeedGib(calib, l, mk - 1, "kv4o1", mn, orr) if mk > 0 else None
                    same = r["feasible"] and r["kv"] == "kv4o1" and r["k"] == mk
                sel = (f"{r['kv']} k={r['k']}" + (f" ({r['name']})" if r["name"] else "")) if r["feasible"] else "infeasible"
                mes = f"kv4o1 k={mk} ({m})" if m else "not served"
                diff = "equal" if same else ("different: " + ", ".join(
                    x for x, c in [("kv", r["feasible"] and m and r["kv"] != "kv4o1"),
                                   ("k", r["feasible"] and m and r["k"] != mk),
                                   ("feasibility", r["feasible"] != (m is not None))] if c))
                f = lambda v: "" if v is None else f"{v:.3f}"
                md.append(f"| {b} | {l} | {sel} | {f(r['need_gib'])} | {mes} | {f(nm)} | {f(nm1)} | {diff} |")
                rows.append(dict(max_new=mn, out_reserve=orr, budget=b, L=l, selector=r, measured=m, measured_k=mk,
                                 need_measured=nm, need_measured_km1=nm1, same=same, diff=diff))
        md.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table.md").write_text("\n".join(md) + "\n")
    json.dump(dict(order=calib["order"], steps=calib["steps"], order_mismatch=calib["order_mismatch"],
                   named_bits=calib["named_bits"], rows=rows), open(out_dir / "table.json", "w"), indent=1)
    print("\n".join(md))
    print(f"wrote {out_dir}")


def Main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--budget", type=float, required=True, help="GiB, alloc basis")
    p.add_argument("--prompt", type=int, required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--out-reserve", choices=["sum", "max"], default="sum")
    p.add_argument("--kv4-outlier", choices=["o1", "o2"], default="o1")
    p.add_argument("--transition-peak", nargs="?", const="lowseg", choices=["lowseg", "code8"], default=None)
    p.add_argument("--short-ctx", type=int, default=4096)
    p.add_argument("--short-k", type=int, default=28)
    p.add_argument("--order", default=None, help="comma list of demotable layers in demotion order (default: task order)")
    t = sub.add_parser("table")
    t.add_argument("--out-dir", default=None)
    s = sub.add_parser("stream-pick")
    s.add_argument("--budget", type=float, required=True, help="GiB, alloc basis")
    s.add_argument("--prompt", type=int, required=True)
    s.add_argument("--max-new", type=int, default=64)
    s.add_argument("--kv4-outlier", choices=["o1", "o2"], default="o1")
    s.add_argument("--decode8-max", type=int, default=None)
    s.add_argument("--decode8-order", default=None, help="comma list of all 36 layers, kept at 8 bit first-first")
    s = sub.add_parser("stream-table")
    s.add_argument("--out-dir", default=None)
    u = sub.add_parser("unified-pick")
    u.add_argument("--budget", type=float, required=True, help="GiB, alloc basis")
    u.add_argument("--prompt", type=int, required=True)
    u.add_argument("--max-new", type=int, default=64)
    u.add_argument("--kv4-outlier", choices=["o1", "o2"], default="o1")
    u.add_argument("--phase", type=int, choices=[1, 2], default=1)
    ut = sub.add_parser("unified-table")
    ut.add_argument("--out-dir", default=None)
    ut.add_argument("--phase", type=int, choices=[1, 2], default=1)
    ut.add_argument("--max-new", type=int, default=64)
    a = ap.parse_args()
    if a.cmd == "unified-pick":
        r = SelectUnified(a.budget, a.prompt, a.max_new, LoadUnifiedCalib(),
                           kv4_outlier=a.kv4_outlier, phase=a.phase)
        print(json.dumps(r, indent=1))
        return
    if a.cmd == "unified-table":
        out = Path(a.out_dir) if a.out_dir else None
        RunUnifiedTable(LoadUnifiedCalib(), out, max_new=a.max_new, phase=a.phase)
        return
    if a.cmd == "stream-pick":
        r = SelectStream(a.budget, a.prompt, a.max_new, LoadStreamCalib(), kv4_outlier=a.kv4_outlier,
                          decode8_max=a.decode8_max,
                          decode8_order=[int(x) for x in a.decode8_order.split(",")] if a.decode8_order else None)
        print(json.dumps(r, indent=1))
        return
    if a.cmd == "stream-table":
        out = Path(a.out_dir) if a.out_dir else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_stream_table"
        RunStreamTable(LoadStreamCalib(), out)
        return
    if a.cmd == "pick":
        calib = LoadCalib([int(x) for x in a.order.split(",")] if a.order else None)
        r = Select(a.budget, a.prompt, a.max_new, calib, out_reserve=a.out_reserve, kv4_outlier=a.kv4_outlier,
                   transition_peak=a.transition_peak, short_ctx=a.short_ctx, short_k=a.short_k)
        print(json.dumps(r, indent=1))
    else:
        calib = LoadCalib()
        out = Path(a.out_dir) if a.out_dir else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_bit_selector"
        RunTable(calib, out)


if __name__ == "__main__":
    Main()
