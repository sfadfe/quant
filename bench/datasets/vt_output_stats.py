#!/usr/bin/env python3
"""vt output stats: per-item name counts in greedy output, compared across configs on the same items.

Parsing follows nested_longctx_eval.score (vt): a gold name counts as found if re.search(rf"\\b{n}\\b", out).
Output names = all 5-uppercase-letter tokens (\\b[A-Z]{5}\\b; vt names are 5 random uppercase letters).
CPU only. Reads records_lane*.jsonl from a ceiling run dir.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _d in (ROOT / "adaptive_weight", ROOT / "adaptive_weight" / "calibration", ROOT / "bench" / "datasets", ROOT / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from ceiling_eval import NumLayers  # noqa: E402
from ceiling_pairs import DEFAULT_RANK, ParseLabel  # noqa: E402

SRC = ROOT / "results" / "20261123T122746Z_ceiling"
CONFIGS = {  # label -> (cfg_name, kvq) // 레이블 -> (cfg_name, kvq)
    "A": ("bits:888888888888888888884888884488884888", "nuq4-o1"),
    "B": ("order:4", "nuq4-o1"),
    "fixed8": ("fixed8", "none"),
    "fixed8+nuq4-o1": ("fixed8", "nuq4-o1"),
    "fixed4": ("fixed4", "none"),
}
CTXS = [4096, 8192, 16384, 24576]
DIFFS = [("A", "fixed8"), ("B", "fixed8"), ("A", "B")]
METRICS = ["n_names", "n_uniq", "n_found", "n_nongold", "n_distractor", "empty", "new_tokens"]
NAME_RE = re.compile(r"\b[A-Z]{5}\b")


def Feats(r: dict) -> dict:
    out = r.get("output") or ""
    gold = r["gold"]
    names = NAME_RE.findall(out)
    found = [n for n in gold if re.search(rf"\b{n}\b", out)]
    assert len(found) == int(r["n_found"]), (r["cfg_name"], r["ctx"], r["item"])
    return {
        "n_names": len(names),
        "n_uniq": len(set(names)),
        "n_found": len(found),
        "n_nongold": len({n for n in names if n not in gold}),
        "n_distractor": int(r.get("n_distractor_names", 0)),
        "empty": 1.0 if not out.strip() else 0.0,
        "new_tokens": float(r["new_tokens"]) if r.get("new_tokens") is not None else None,
    }


def Boot(d: list[float], seed: int, n: int = 10_000) -> list[float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(d, dtype=np.float64)
    ms = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def Main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--config", action="append", default=[], metavar="LABEL=SPEC",
                    help="SPEC = ceiling_pairs label, e.g. fixed8+nuq4-o1, order:4+nuq4-o1, bits:<36>+nuq4-o1; "
                         "matched on record (tag, cfg bits, kvq). Default: built-in CONFIGS.")
    ap.add_argument("--diff", nargs=2, action="append", default=[], metavar=("X", "Y"),
                    help="X - Y (LABELs). Default with --config: every config - first config.")
    ap.add_argument("--tag", default="843")
    ap.add_argument("--rank-json", type=Path, default=DEFAULT_RANK)
    ap.add_argument("--items", nargs=2, type=int, default=[0, 400], metavar=("S", "E"),
                    help="item range [S, E) used when loading records.")
    ap.add_argument("--ctxs", nargs="+", type=int, default=CTXS, help="context lengths to report.")
    a = ap.parse_args()
    if a.config:
        configs, specs, want = {}, {}, {}  # want: record (tag, cfg bits, kvq) -> label // want: 레코드 (tag, cfg 비트, kvq) -> 레이블
        n_layers = NumLayers()
        for c in a.config:
            lab, sep, spec = c.partition("=")
            if not sep or not lab or not spec or lab in configs:
                raise SystemExit(f"[error] bad or duplicate --config {c!r}: LABEL=SPEC")
            g = ParseLabel(spec, a.tag, n_layers, a.rank_json)
            key = (g["tag"], g["cfg"], g["kvq"])
            if key in want:
                raise SystemExit(f"[error] --config {lab} resolves to the same records as {want[key]}")
            configs[lab], specs[lab], want[key] = (g["cfg_name"], g["kvq"]), spec, lab
        labs = list(configs)
        diffs = [tuple(d) for d in a.diff] or [(lab, labs[0]) for lab in labs[1:]]
        bad = [x for d in diffs for x in d if x not in configs]
        if bad:
            raise SystemExit(f"[error] --diff label(s) not in --config: {bad}")
        rkey = lambda r: (r.get("tag"), r.get("cfg"), r.get("kvq", "none"))  # noqa: E731
    else:
        if a.diff:
            raise SystemExit("[error] --diff needs --config")
        configs, specs, diffs = CONFIGS, None, DIFFS
        want = {v: k for k, v in CONFIGS.items()}
        rkey = lambda r: (r.get("cfg_name"), r.get("kvq", "none"))  # noqa: E731
    data: dict = {}  # (label, ctx) -> item -> feats // (레이블, ctx) -> 항목 -> 특성
    for p in sorted(a.src.glob("records_lane*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("task") != "vt" or int(r["ctx"]) not in a.ctxs or not a.items[0] <= int(r["item"]) < a.items[1]:
                continue
            lab = want.get(rkey(r))
            if lab is None:
                continue
            data.setdefault((lab, int(r["ctx"])), {})[int(r["item"])] = Feats(r)

    res: dict = {"src": str(a.src), "configs": configs, "metrics": METRICS, "ctx": {}}
    if specs:
        res["specs"], res["diffs"] = specs, diffs
    for ctx in a.ctxs:
        sets = [set(data.get((lab, ctx), {})) for lab in configs]
        items = sorted(set.intersection(*sets))
        c: dict = {"n_items": len(items), "mean": {}, "diff": {}}
        res["ctx"][ctx] = c
        if not items:
            continue
        for lab in configs:
            d = data[(lab, ctx)]
            c["mean"][lab] = {m: sum(d[i][m] for i in items) / len(items) for m in METRICS
                              if all(d[i][m] is not None for i in items)}
        for x, y in diffs:
            dx, dy = data[(x, ctx)], data[(y, ctx)]
            c["diff"][f"{x}-{y}"] = {}
            for m in METRICS:
                if any(dx[i][m] is None or dy[i][m] is None for i in items):
                    continue
                dd = [dx[i][m] - dy[i][m] for i in items]
                c["diff"][f"{x}-{y}"][m] = {"mean": sum(dd) / len(dd), "ci95": Boot(dd, ctx)}

    out = a.out or ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ") + "_vt_output_stats")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    l = ["# vt output stats", "",
         f"- Source: `{a.src}`. Items {a.items[0]}-{a.items[1] - 1} present in all {len(configs)} configs, per ctx.",
         "- A = `bits:888888888888888888884888884488884888+nuq4-o1`, B = `order:4+nuq4-o1`; fixed8/fixed4 kvq none."
         if not specs else "- " + ", ".join(f"{k} = `{v}`" for k, v in specs.items()) + ".",
         "- n_names: 5-uppercase tokens in output (with repeats); n_uniq: distinct; n_found: gold names found "
         "(same regex as nested_longctx_eval.score); n_nongold: distinct output names not in gold; "
         "n_distractor: other-chain names (record field); empty: output blank; new_tokens: generated tokens.",
         "- Diffs: same-item mean, paired bootstrap 95% CI (10k, seed = ctx).", ""]
    for ctx in a.ctxs:
        c = res["ctx"][ctx]
        if not c["n_items"]:
            l += [f"## ctx {ctx} (n = 0)", ""]
            continue
        l += [f"## ctx {ctx} (n = {c['n_items']})", "", "| config | " + " | ".join(METRICS) + " |",
              "|---|" + "---|" * len(METRICS)]
        for lab in configs:
            l.append(f"| {lab} | " + " | ".join(f"{c['mean'][lab].get(m, float('nan')):.3f}" for m in METRICS) + " |")
        l += ["", "| diff | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        for k, v in c["diff"].items():
            l.append(f"| {k} | " + " | ".join(
                f"{v[m]['mean']:+.3f} [{v[m]['ci95'][0]:+.3f}, {v[m]['ci95'][1]:+.3f}]" if m in v else "-"
                for m in METRICS) + " |")
        l.append("")
    (out / "summary.md").write_text("\n".join(l))
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(Main())
