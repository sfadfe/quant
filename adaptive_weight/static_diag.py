#!/usr/bin/env python3
"""Diagnose static_prefill vs stock bit differences piece by piece on one decoder layer (GPU).

Loads the model as static_arena_check.py does, takes the vt item 0 prompt at --ctx, then:
  repeat   stock forward twice / static forward twice (last-token logits, PreallocCache)
  layer    for --layers: the stock input of that layer (captured by a pre-hook), every piece computed by stock ops
           and by the static op on the SAME stock inputs, torch.equal per piece.

  python static_diag.py --device cuda:1 --ctx 4096 --config fixed8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--config", default="fixed8")
    ap.add_argument("--tag", default="843")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--skip-repeat", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    import alloc_profile
    import nested_kernels as nk
    import static_prefill as sp
    from ceiling_eval import parse_cfg
    from kv_prealloc import PreallocCache
    from nested_longctx_eval import BF16_DIR, Prompts

    alloc_profile.TAG = args.tag
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    n_layers = int(json.loads((BF16_DIR / "config.json").read_text())["num_hidden_layers"])
    c = parse_cfg(args.config, args.tag, n_layers, alloc_profile.DEFAULT_RANK)
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    st = json.loads((alloc_profile.SRC / "settings.json").read_text())
    pr = Prompts(tok, st).get("vt", args.ctx, 0)
    ids = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    T = int(ids.shape[1])
    model, _ = alloc_profile.load_cfg_model(c, dev, lambda m: print(m, flush=True))
    print("T", T, "attn", model.config._attn_implementation, flush=True)

    def fwd():
        cache = PreallocCache(n_layers, T + 8)
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        lg = out.logits[0, -1].float().clone()
        del out, cache
        return lg

    with torch.no_grad():
        model(input_ids=ids[:, :64], use_cache=False)
    if not args.skip_repeat:
        a, b = fwd(), fwd()
        print("stock repeat equal", torch.equal(a, b), float((a - b).abs().max()), flush=True)
        sp.install(model, max_tokens=T)
        sp.ENABLED = True
        s1, s2 = fwd(), fwd()
        sp.ENABLED = False
        print("static repeat equal", torch.equal(s1, s2), "static vs stock", torch.equal(a, s1),
              float((a - s1).abs().max()), "stats", sp.stats(model), flush=True)
    else:
        sp.install(model, max_tokens=T)

    # capture stock inputs of the chosen layers
    caps = {}
    hooks = []
    for L in args.layers:
        layer = model.model.layers[L]

        def pre(mod, a_, kw, _L=L):
            caps[_L] = {"x": (a_[0] if a_ else kw["hidden_states"]).clone(),
                        "pe": tuple(t.clone() for t in kw["position_embeddings"]),
                        "mask": kw.get("attention_mask"), "pos": kw.get("position_ids")}
        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    sp.ENABLED = False
    fwd()
    for h in hooks:
        h.remove()

    stt = model._static_prefill
    mode, n = sp.mlp_mode(model.model.layers[0].mlp, T)
    stt.plan = stt.plan_for(T, mode, n)
    sp.ENABLED = True
    stt.ensure(stt.plan.total, dev)
    v = stt.view
    d = stt.dims
    H, I, nq, nkv, hd = d["H"], d["I"], d["nq"], d["nkv"], d["hd"]
    f32 = torch.float32
    print("mlp mode", mode, n, flush=True)

    def cmp(name, x, y):
        eq = torch.equal(x, y)
        print(f"  {name:28s} equal {eq}  max {float((x.float() - y.float()).abs().max()):.6g}  "
              f"stock strides {tuple(x.stride())} static {tuple(y.stride())}", flush=True)
        return eq

    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb

    with torch.no_grad():
        for L in args.layers:
            print(f"layer {L}", flush=True)
            layer = model.model.layers[L]
            a, mlp = layer.self_attn, layer.mlp
            x = caps[L]["x"]
            cos, sin = caps[L]["pe"]
            # RMSNorm 1
            n1s = layer.input_layernorm(x)
            n1 = sp._rms_into(x, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon,
                              v("S1", (1, T, H), f32), v("VAR1", (1, T, 1), f32), v("N1", (1, T, H)))
            cmp("rms1", n1s, n1)
            n1.copy_(n1s)
            n1f = n1.view(T, H)
            # projections
            qs = a.q_proj(n1s)
            q = sp._linear_into(a.q_proj, n1f, v("WQ", (nq * hd, H)), v("Q", (T, nq * hd)))
            cmp("q_proj", qs.view(T, -1), q)
            ks = a.k_proj(n1s)
            k = sp._linear_into(a.k_proj, n1f, v("WK", (nkv * hd, H)), v("K", (T, nkv * hd)))
            cmp("k_proj", ks.view(T, -1), k)
            vs = a.v_proj(n1s)
            vv = sp._linear_into(a.v_proj, n1f, v("WV", (nkv * hd, H)), v("V", (T, nkv * hd)))
            cmp("v_proj", vs.view(T, -1), vv)
            # F.linear vs mm out= on a fresh tensor
            w = nk.dequant_orig(a.q_proj)
            y1 = F.linear(n1f, w)
            y2 = torch.empty_like(y1)
            torch.mm(n1f, w.t(), out=y2)
            cmp("q F.linear vs mm(out=fresh)", y1, y2)
            y3 = torch.mm(n1f, w.t())
            cmp("q F.linear vs mm()", y1, y3)
            q.copy_(qs.view(T, -1)); k.copy_(ks.view(T, -1)); vv.copy_(vs.view(T, -1))
            # q/k norm
            q4, k4 = q.view(1, T, nq, hd), k.view(1, T, nkv, hd)
            qns = a.q_norm(qs.view(1, T, nq, hd))
            kns = a.k_norm(ks.view(1, T, nkv, hd))
            sp._rms_into(q4, a.q_norm.weight, a.q_norm.variance_epsilon, v("SQ", (1, T, nq, hd), f32),
                         v("VARQ", (1, T, nq, 1), f32), q4)
            sp._rms_into(k4, a.k_norm.weight, a.k_norm.variance_epsilon, v("SK", (1, T, nkv, hd), f32),
                         v("VARK", (1, T, nkv, 1), f32), k4)
            cmp("q_norm", qns, q4)
            cmp("k_norm", kns, k4)
            q4.copy_(qns); k4.copy_(kns)
            # RoPE
            qe, ke = apply_rotary_pos_emb(qns.transpose(1, 2), kns.transpose(1, 2), cos, sin)
            c1, s1 = cos.unsqueeze(1), sin.unsqueeze(1)
            query, key = q4.transpose(1, 2), k4.transpose(1, 2)
            sp._rope_(query, c1, s1, v("RQ", (1, T, nq, hd)).transpose(1, 2))
            sp._rope_(key, c1, s1, v("RK", (1, T, nkv, hd)).transpose(1, 2))
            cmp("rope q", qe, query)
            cmp("rope k", ke, key)
            query.copy_(qe); key.copy_(ke)
            value = vv.view(1, T, nkv, hd).transpose(1, 2)
            # SDPA through the same interface and fresh caches
            attn_if = ALL_ATTENTION_FUNCTIONS.get_interface(a.config._attn_implementation, None)
            kw = dict(dropout=0.0, scaling=a.scaling, sliding_window=a.sliding_window, position_ids=caps[L]["pos"],
                      use_cache=True)
            c_s, c_t = PreallocCache(n_layers, T + 8), PreallocCache(n_layers, T + 8)
            kS, vS = c_s.update(ke, vs.view(1, T, nkv, hd).transpose(1, 2), L)
            kT, vT = c_t.update(key, value, L)
            cmp("cache k", kS, kT)
            os_, _ = attn_if(a, qe, kS, vS, caps[L]["mask"], **kw)
            ot, _ = attn_if(a, query, kT, vT, caps[L]["mask"], **kw)
            cmp("sdpa out", os_, ot)
            print("    query strides stock", qe.stride(), "static", query.stride(), "contig", qe.is_contiguous(),
                  query.is_contiguous(), flush=True)
            qc = qe.contiguous()
            oc, _ = attn_if(a, qc, kS, vS, caps[L]["mask"], **kw)
            cmp("sdpa out (query contiguous)", os_, oc)
            # o_proj
            o2 = os_.reshape(1, T, -1).contiguous()
            Os = a.o_proj(o2)
            O = sp._linear_into(a.o_proj, o2.view(T, -1), v("WO", (H, nq * hd)), v("O", (T, H)))
            cmp("o_proj", Os.view(T, H), O)
            # residual
            hs = x + Os
            xx = x.clone()
            xx.add_(O.view(1, T, H))
            cmp("residual1", hs, xx)
            # rms2
            n2s = layer.post_attention_layernorm(hs)
            n2 = sp._rms_into(hs, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon,
                              v("S2", (1, T, H), f32), v("VAR2", (1, T, 1), f32), v("N2", (1, T, H)))
            cmp("rms2", n2s, n2)
            n2.copy_(n2s)
            # MLP
            ms = mlp(n2s)
            M = v("M", (T, H))
            n2f = n2.view(T, H)
            gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
            if mode == "chunked":
                import prefill_mlp
                wg = sp._dequant_into(gate, v("WG", (I, H)))
                wu = sp._dequant_into(up, v("WU", (I, H)))
                wd = sp._dequant_into(down, v("WD", (H, I)))
                b = prefill_mlp.bounds(T, n)
                o_gc, _ = stt.plan.off["GC"]
                o_uc, _ = stt.plan.off["UC"]
                for i in range(n):
                    s, e = b[i], b[i + 1]
                    r = e - s
                    g = stt.buf[o_gc: o_gc + r * I * 2].view(torch.float16).view(r, I)
                    u = stt.buf[o_uc: o_uc + r * I * 2].view(torch.float16).view(r, I)
                    torch.mm(n2f[s:e], wg.t(), out=g)
                    torch.mm(n2f[s:e], wu.t(), out=u)
                    F.silu(g, inplace=True)
                    g.mul_(u)
                    torch.mm(g, wd.t(), out=M[s:e])
            else:
                G = sp._linear_into(gate, n2f, v("WG", (I, H)), v("G", (T, I)))
                Gs = gate(n2s).view(T, I)
                cmp("gate", Gs, G)
                F.silu(G, inplace=True)
                As = mlp.act_fn(Gs)
                cmp("act", As, G)
                Uu = sp._linear_into(up, n2f, v("WU", (I, H)), v("UU", (T, I)))
                Us = up(n2s).view(T, I)
                cmp("up", Us, Uu)
                G.mul_(Uu)
                Ps = As * Us
                cmp("act*up", Ps, G)
                Ds = down(Ps)
                sp._linear_into(down, G, v("WD", (H, I)), M)
                cmp("down (same input)", Ds, M)
            cmp("mlp", ms.view(T, H), M)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
