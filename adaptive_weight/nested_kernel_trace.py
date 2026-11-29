#!/usr/bin/env python3
"""torch.profiler kernel table for one NestedLinear.forward (layer-0 gate_proj), measurement only.

  python nested_kernel_trace.py --device cuda:0 --out-dir results/prof_<stamp>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from nested_linear import SEG_WIDTHS, NestedLinear, get_dequantize  # noqa: E402

QUANT = Path("/home/r97002way/quant/quantized")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--proj", default="mlp.gate_proj")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    get_dequantize()
    lines = []
    for bits, tag in ((8, "843"), (4, "843"), (3, "843"), (2, "842")):
        data = torch.load(QUANT / f"Qwen3-8B-MatGPTQ-{tag}" / f"model.layers.0.{args.proj}" / "data.pt",
                          map_location="cpu", weights_only=True)
        nl = NestedLinear.from_data(data, SEG_WIDTHS[tag], bits, dev)
        for ntok in (1, 2048):
            x = torch.randn(1, ntok, nl.in_features, device=dev, dtype=torch.float16)
            for _ in range(5):
                nl(x)
            torch.cuda.synchronize(dev)
            n = 10
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(n):
                    nl(x)
                torch.cuda.synchronize(dev)
            ka = prof.key_averages()
            kern = [e for e in ka if e.device_type.name == "CUDA"]
            tot_us = sum(e.self_device_time_total for e in kern) / n
            n_k = sum(e.count for e in kern) / n
            lines.append(f"## {tag} bits={bits} tokens={ntok} proj={args.proj}: {n_k:.0f} kernels/forward, "
                         f"GPU kernel time {tot_us / 1e3:.3f} ms/forward")
            for e in sorted(kern, key=lambda e: -e.self_device_time_total):
                lines.append(f"  {e.self_device_time_total / n / 1e3:8.3f} ms  x{e.count / n:4.1f}  {e.key[:110]}")
            lines.append("")
            print(lines[-(len(kern) + 2)], flush=True)
        del nl
        torch.cuda.empty_cache()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p = args.out_dir / f"kernel_trace_{args.proj.replace('.', '_')}.txt"
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
