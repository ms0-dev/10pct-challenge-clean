"""build_had_vp.py -- build the <=9.9% LiquidAI/LFM2-8B-A1B artifact using
1D Walsh-Hadamard + variance-preserved Gaussian Lloyd-Max quantization (no zero-point),
with per-layer mixed precision:
  layers  2-12: 512 dims @ 3-bit + 384 dims @ 2-bit (896 dims)
  layers 13-23: 128 dims @ 3-bit + 1024 dims @ 2-bit (1152 dims)
Non-experts + tied embed/head: 4-bit RTN.

Usage:
  python src/build_had_vp.py --out art_had_vp [--cal-cache /home/boxd/act_bfcl16.pt]
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qpack as Q  # noqa: E402

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal-cache", default="")
    ap.add_argument("--teach", default="exam/teach_bfcl.jsonl")
    ap.add_argument("--group", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def log(*a):
        print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

    tok = AutoTokenizer.from_pretrained(MID)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    cfg = AutoConfig.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    sd = dict(model.named_parameters())
    log("base loaded")

    moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
    E = 32
    I = moes[0][1].experts.down_proj.shape[2]

    if args.cal_cache and os.path.exists(args.cal_cache):
        act = torch.load(args.cal_cache, weights_only=True)
        log(f"loaded cached activation scores from {args.cal_cache}")
    else:
        teach = [json.loads(l) for l in open(args.teach, encoding="utf-8") if l.strip()]
        cal_items = [r for r in teach if r["expected_action"] == "call"][:16]
        cal_prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYS}] + list(it["messages"]),
            tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)
            for it in cal_items]
        act = {li: torch.zeros(E, I, dtype=torch.float64) for li, _ in moes}
        def make_hook(li, m):
            def _h(mod, args_, kwargs=None):
                x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, 2048)
                with torch.no_grad():
                    _, _, se = m.gate(x, m.expert_bias)
                    gup = m.experts.gate_up_proj
                    x32 = x.float()
                    for e in torch.unique(se).tolist():
                        rows = torch.nonzero((se == e).any(dim=1), as_tuple=True)[0]
                        if len(rows) == 0:
                            continue
                        Xe = x32[rows]
                        a = torch.nn.functional.silu(Xe @ gup[e, :I].float().T) * (Xe @ gup[e, I:].float().T)
                        act[li][e] += a.pow(2).sum(0).cpu().double()
            return _h
        hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
        with torch.no_grad():
            for p in cal_prompts:
                model(**tok(p, return_tensors="pt"))
        for h in hooks:
            h.remove()
        log("computed activation scores")

    total = 0
    manifest = {
        "model": MID,
        "fp16_bytes": FP16_BYTES,
        "method": "1D-Hadamard + variance-preserved Gaussian Lloyd-Max (no zp), per-layer mixed precision",
        "schedule": {"layers_2_12": "512@3+384@2", "layers_13_23": "128@3+1024@2"},
        "group": args.group,
        "shards": [],
    }

    def save(name, obj):
        nonlocal total
        n = Q.write_shard(os.path.join(args.out, name), obj)
        total += n
        manifest["shards"].append({"file": name, "bytes": n})
        log(f"  {name} {n/1e6:.1f}MB cum={total/1e6:.1f}MB ({total/FP16_BYTES*100:.2f}%)")

    def pack_tier(gup, dn, idx_t, bits, group):
        # idx_t: (E, Ik) sorted int64
        Ik = idx_t.shape[1]
        H = gup.shape[2]
        gg = group
        while H % gg != 0:
            gg //= 2
        gd = group
        while Ik % gd != 0:
            gd //= 2
        idx_np = idx_t.numpy().astype(np.uint16)
        cg = np.zeros((E, 2 * Ik, H), dtype=np.uint8)
        gsc = np.zeros((E, 2 * Ik, H // gg), dtype=np.float16)
        cd = np.zeros((E, H, Ik), dtype=np.uint8)
        dsc = np.zeros((E, H, Ik // gd), dtype=np.float16)
        for e in range(E):
            j = idx_t[e]
            Wg = torch.cat([gup[e, j, :], gup[e, j + I, :]], 0).contiguous()
            c, s, gg_u = Q.quant_had_lm(Wg, bits, gg)
            cg[e], gsc[e] = c.numpy(), s.numpy().astype(np.float16)
            Wd = dn[e][:, j].contiguous()
            c, s, gd_u = Q.quant_had_lm(Wd, bits, gd)
            cd[e], dsc[e] = c.numpy(), s.numpy().astype(np.float16)
        pg, ng = Q.pack_np(cg, bits)
        pd, nd = Q.pack_np(cd, bits)
        gu_entry = ("qhlm", pg, ng, gsc, bits, gg_u, idx_np, I, "gu")
        dn_entry = ("qhlm", pd, nd, dsc, bits, gd_u, idx_np, I, "dn")
        return gu_entry, dn_entry

    with torch.no_grad():
        emb = model.model.embed_tokens.weight.data
        c, s, z = Q.quant_rtn(emb, 4, 128)
        pe, ne = Q.pack_np(c.cpu().numpy(), 4)
        save("embed.pt.zst", {"model.embed_tokens.weight":
                              ("qp", pe, ne, s.cpu().numpy().astype(np.float16),
                               z.cpu().numpy().astype(np.float16), "rtn", 4, 128)})
        del c, s, z

        for li, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{li}."
            dl = {}
            for name in ["operator_norm.weight", "ffn_norm.weight"]:
                p = prefix + name
                if p in sd:
                    dl[p] = ("raw", sd[p].detach().float().half().cpu().numpy())
            if layer.is_attention_layer:
                for name in ["self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"]:
                    p = prefix + name
                    if p in sd:
                        dl[p] = ("raw", sd[p].detach().float().half().cpu().numpy())
                projs = [("self_attn.q_proj", layer.self_attn.q_proj),
                         ("self_attn.k_proj", layer.self_attn.k_proj),
                         ("self_attn.v_proj", layer.self_attn.v_proj),
                         ("self_attn.out_proj", layer.self_attn.out_proj)]
            else:
                dl[prefix + "conv.conv.weight"] = ("raw", layer.conv.conv.weight.detach().float().half().cpu().numpy())
                projs = [("conv.in_proj", layer.conv.in_proj), ("conv.out_proj", layer.conv.out_proj)]
            for name, mod in projs:
                c, s, z = Q.quant_rtn(mod.weight.data, 4, 64)
                pp, nn = Q.pack_np(c.cpu().numpy(), 4)
                dl[prefix + name + ".weight"] = ("qp", pp, nn, s.cpu().numpy().astype(np.float16),
                                                 z.cpu().numpy().astype(np.float16), "rtn", 4, 64)
            if not hasattr(layer.feed_forward, "experts"):
                for name, mod in [("w1", layer.feed_forward.w1), ("w2", layer.feed_forward.w2), ("w3", layer.feed_forward.w3)]:
                    c, s, z = Q.quant_rtn(mod.weight.data, 4, 64)
                    pp, nn = Q.pack_np(c.cpu().numpy(), 4)
                    dl[prefix + f"feed_forward.{name}.weight"] = ("qp", pp, nn, s.cpu().numpy().astype(np.float16),
                                                                  z.cpu().numpy().astype(np.float16), "rtn", 4, 64)
            else:
                moe = layer.feed_forward
                gup = moe.experts.gate_up_proj.data
                dn = moe.experts.down_proj.data
                n3, n2 = (512, 384) if li <= 12 else (128, 1024)
                K = n3 + n2
                top_idx = torch.topk(act[li], K, dim=1).indices
                gu_list, dn_list = [], []
                if n3 > 0:
                    idx3 = top_idx[:, :n3].sort(dim=1).values
                    g3, d3 = pack_tier(gup, dn, idx3, 3, args.group)
                    gu_list.append(g3)
                    dn_list.append(d3)
                if n2 > 0:
                    idx2 = top_idx[:, n3:K].sort(dim=1).values
                    g2, d2 = pack_tier(gup, dn, idx2, 2, args.group)
                    gu_list.append(g2)
                    dn_list.append(d2)
                dl[prefix + "feed_forward.experts.gate_up_proj"] = gu_list
                dl[prefix + "feed_forward.experts.down_proj"] = dn_list
                dl[prefix + "feed_forward.gate.weight"] = ("raw", moe.gate.weight.detach().float().half().cpu().numpy())
                if getattr(moe, "use_expert_bias", False):
                    dl[prefix + "feed_forward.expert_bias"] = ("raw", moe.expert_bias.detach().float().half().cpu().numpy())
            save(f"layer_{li:02d}.pt.zst", dl)
            del dl

        save("final.pt.zst", {"model.embedding_norm.weight":
                              ("raw", model.model.embedding_norm.weight.detach().float().half().cpu().numpy())})

    manifest["total_bytes"] = total
    manifest["pct_of_fp16"] = total / FP16_BYTES * 100
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    json.dump(cfg.to_dict(), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    tok.save_pretrained(os.path.join(args.out, "tokenizer"))
    log(f"TOTAL SHARDS: {total:,} B = {total/1e6:.2f} MB = {total/FP16_BYTES*100:.2f}% of fp16")
    log("DONE")


if __name__ == "__main__":
    main()
