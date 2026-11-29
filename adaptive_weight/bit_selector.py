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
from transition import NEVER, task_order  # noqa: E402

N_LAYERS = bt.N_LAYERS
F_STEP24 = ROOT / "results/_queue/step24.sh"
# Task order: transition.task_order() without the never-demoted layers (0, 1, 3).
TASK_ORDER = [li for li in task_order(N_LAYERS)[0] if li not in NEVER]
NAMED = ["P2", "P9", "P13", "P17", "P20", "A26", "T28"]  # nested prefixes, k = 2, 9, 13, 17, 20, 26, 28


def read_bits(path=F_STEP24):
    """name -> 36-char bits string from the `NAME=bits:...` lines of step24.sh."""
    out = {}
    for line in open(path):
        if "=bits:" in line:
            name, b = line.strip().split("=bits:")
            out[name] = b
    return out


def derive_order(bits, kl_order):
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


def load_calib(order=None):
    """calibration: budget_table inputs (memory model) + layer order (default: TASK_ORDER from transition.task_order();
    step24.sh bits and the KL order are checked against it, differences go to order_mismatch)."""
    inp = bt.load_inputs()
    bits = read_bits()
    derived, steps, mism = derive_order(bits, inp["order"])
    for name, s in zip(NAMED, steps):
        assert bits_of(derived[:s["k"]]) == bits[name], name
    order = list(order) if order is not None else list(TASK_ORDER)
    assert len(set(order)) == len(order) and not set(order) & set(NEVER), "order must be unique and exclude 0, 1, 3"
    return dict(inp=inp, order=order, named_bits=bits, steps=steps, order_mismatch=mism)


def bits_of(layers):
    s = set(layers)
    return "".join("4" if i in s else "8" for i in range(N_LAYERS))


@contextlib.contextmanager
def _switches(max_new, out_reserve, kv4, transition):
    old = bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION
    bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION = max_new, out_reserve, kv4, transition
    try:
        yield
    finally:
        bt.MAX_NEW, bt.OUT_RESERVE, bt.KV4, bt.TRANSITION = old


def need_gib(calib, prompt_tokens, k, kv, max_new_tokens, out_reserve="sum"):
    """budget_table.need() in mode alloc with the output-reserve switch set."""
    with _switches(max_new_tokens, out_reserve, bt.KV4, None):
        return bt.need(calib["inp"], prompt_tokens, k, kv, "alloc")


def select(budget_gib, prompt_tokens, max_new_tokens, calib, *, out_reserve="sum", kv4_outlier="o1",
           transition_peak=None, short_ctx=4096, short_k=28) -> dict:
    inp, order, L = calib["inp"], calib["order"], prompt_tokens
    kv4 = f"kv4{kv4_outlier}"
    with _switches(max_new_tokens, out_reserve, kv4, transition_peak):
        t = bt.trans_gib(inp, L)
        B = budget_gib - t  # every choice has k < 36 (0, 1, 3 stay 8 bit), so all must fit B - t
        short = L <= short_ctx
        if not short and bt.need(inp, L, 0, "bf16", "alloc") <= B:
            kv, k, rule = "bf16", 0, "decision 2: KV bf16 with no 4-bit layer fits"
        else:
            kv = kv4
            k0 = bt.min_k(inp, L, kv4, "alloc", B)
            if short:
                k = None if k0 is None else max(short_k, k0)
                rule = f"decision 6: prompt <= {short_ctx}, KV4 + first {short_k} layers" + ("" if k is None or k == short_k else f" (memory needs {k})")
            else:
                k, rule = k0, "decision 2: KV4 + smallest k that fits"
        feasible = k is not None and k <= len(order)
        nd = bt.need(inp, L, k, kv, "alloc") if feasible else bt.need(inp, L, len(order), kv4, "alloc")
    layers = order[:k] if feasible else None
    bits = bits_of(layers) if feasible else None
    name = next((n for n, b in calib["named_bits"].items() if b == bits), None) if feasible else None
    if feasible and k == 0:
        name = "fixed8"
    return dict(feasible=feasible, kv=kv if feasible else None, k=k if feasible else None, layers_4bit=layers, bits=bits,
                name=name, need_gib=nd, budget_gib=budget_gib, transition_gib=t, rule=rule if feasible else
                f"infeasible: KV4 + all {len(order)} demotable layers needs {nd:.3f} GiB > {B:.3f}",
                prompt_tokens=L, max_new_tokens=max_new_tokens, out_reserve=out_reserve, kv4_outlier=kv4_outlier,
                transition_peak=transition_peak)


# measured configs (results/_queue/step24.sh mix10 / mix9), all KV4 (nuq4-o1); None = not served
MEASURED = {
    10: {2048: "T28", 4096: "T28", 8192: "P2", 16384: "P9", 24576: "P17", 32768: "A26"},
    9: {2048: "T28", 4096: "T28", 8192: "P13", 16384: "P20", 24576: "T28", 32768: None},
}
LENS = [2048, 4096, 8192, 16384, 24576, 32768]
SETTINGS = [(64, "sum"), (1024, "sum"), (1024, "max"), (4096, "sum"), (4096, "max")]


def run_table(calib, out_dir):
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
        for B in (10, 9):
            for L in LENS:
                r = select(B, L, mn, calib, out_reserve=orr)
                m = MEASURED[B][L]
                if m is None:
                    mk, nm, nm1 = None, None, None
                    same = not r["feasible"]
                else:
                    mk = kmeas[m]
                    nm = need_gib(calib, L, mk, "kv4o1", mn, orr)
                    nm1 = need_gib(calib, L, mk - 1, "kv4o1", mn, orr) if mk > 0 else None
                    same = r["feasible"] and r["kv"] == "kv4o1" and r["k"] == mk
                sel = (f"{r['kv']} k={r['k']}" + (f" ({r['name']})" if r["name"] else "")) if r["feasible"] else "infeasible"
                mes = f"kv4o1 k={mk} ({m})" if m else "not served"
                diff = "equal" if same else ("different: " + ", ".join(
                    x for x, c in [("kv", r["feasible"] and m and r["kv"] != "kv4o1"),
                                   ("k", r["feasible"] and m and r["k"] != mk),
                                   ("feasibility", r["feasible"] != (m is not None))] if c))
                f = lambda v: "" if v is None else f"{v:.3f}"
                md.append(f"| {B} | {L} | {sel} | {f(r['need_gib'])} | {mes} | {f(nm)} | {f(nm1)} | {diff} |")
                rows.append(dict(max_new=mn, out_reserve=orr, budget=B, L=L, selector=r, measured=m, measured_k=mk,
                                 need_measured=nm, need_measured_km1=nm1, same=same, diff=diff))
        md.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table.md").write_text("\n".join(md) + "\n")
    json.dump(dict(order=calib["order"], steps=calib["steps"], order_mismatch=calib["order_mismatch"],
                   named_bits=calib["named_bits"], rows=rows), open(out_dir / "table.json", "w"), indent=1)
    print("\n".join(md))
    print(f"wrote {out_dir}")


def main():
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
    a = ap.parse_args()
    if a.cmd == "pick":
        calib = load_calib([int(x) for x in a.order.split(",")] if a.order else None)
        r = select(a.budget, a.prompt, a.max_new, calib, out_reserve=a.out_reserve, kv4_outlier=a.kv4_outlier,
                   transition_peak=a.transition_peak, short_ctx=a.short_ctx, short_k=a.short_k)
        print(json.dumps(r, indent=1))
    else:
        calib = load_calib()
        out = Path(a.out_dir) if a.out_dir else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_bit_selector"
        run_table(calib, out)


if __name__ == "__main__":
    main()
