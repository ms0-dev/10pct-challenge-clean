"""build_tcq_bcos.py -- build <=9.9% LiquidAI/LFM2-8B-A1B artifact using:
  - Tied embed/head + non-experts (attn/conv/dense): 4-bit RTN (group=128)
  - All 22 MoE layers: 2D-Hadamard + Bitshift Trellis Coded Quantization (QTIP-style TCQ, S=16)
    with 256@3-bit + 768@2-bit (1024 kept dims/expert, 2304 bit-units = 56.6 MB/layer)
    + closed-form per-output-channel BCOS scale stabilization on down_proj (0 training, 4 KB/layer).

Usage:
  python src/build_tcq_bcos.py --out /home/boxd/art_tcq_bcos --cal-cache /home/boxd/act_bfcl16.pt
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
    ap.add_argument("--n-states", type=int, default=16)
    ap.add_argument("--n3", type=int, default=256)
    ap.add_argument("--n2", type=int, default=768)
    ap.add_argument("--schedule", default="uniform", choices=["uniform", "s1"])
    ap.add_argument("--nonexp-group", type=int, default=64)
    ap.add_argument("--tcq-device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    H = 2048
    I = moes[0][1].experts.down_proj.shape[2]

    # Load or compute activation scores + collect MoE layer inputs for closed-form BCOS
    teach = [json.loads(l) for l in open(args.teach, encoding="utf-8") if l.strip()]
    cal_items = [r for r in teach if r["expected_action"] == "call"][:16]
    cal_prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)
        for it in cal_items]

    if args.cal_cache and os.path.exists(args.cal_cache):
        act = torch.load(args.cal_cache, weights_only=True)
        log(f"loaded cached activation scores from {args.cal_cache}")
    else:
        act = {li: torch.zeros(E, I, dtype=torch.float64) for li, _ in moes}

    # Collect up to 2048 calibration input tokens per MoE layer for BCOS (fast single pass)
    cal_xs = {li: [] for li, _ in moes}
    def make_hook(li, m, need_act):
        def _h(mod, args_, kwargs=None):
            x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H)
            if sum(len(t) for t in cal_xs[li]) < 2048:
                cal_xs[li].append(x.detach().float().cpu())
            if need_act:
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

    need_act = not (args.cal_cache and os.path.exists(args.cal_cache))
    hooks = [m.register_forward_pre_hook(make_hook(li, m, need_act), with_kwargs=True) for li, m in moes]
    with torch.no_grad():
        for p in cal_prompts:
            model(**tok(p, return_tensors="pt"))
    for h in hooks:
        h.remove()
    if need_act and args.cal_cache:
        torch.save(act, args.cal_cache)
        log(f"saved activation scores to {args.cal_cache}")
    cal_x = {li: torch.cat(cal_xs[li], 0)[:2048] for li, _ in moes}
    del cal_xs
    log(f"collected BCOS calibration inputs (tcq_device={args.tcq_device}, S={args.n_states})")

    total = 0
    manifest = {
        "model": MID,
        "fp16_bytes": FP16_BYTES,
        "method": f"2D-Hadamard + Bitshift TCQ (S={args.n_states}) + BCOS",
        "schedule": {"all_moe_layers": f"{args.n3}@3+{args.n2}@2"},
        "shards": [],
    }

    def save(name, obj):
        nonlocal total
        n = Q.write_shard(os.path.join(args.out, name), obj)
        total += n
        manifest["shards"].append({"file": name, "bytes": n})
        log(f"  {name} {n/1e6:.1f}MB cum={total/1e6:.1f}MB ({total/FP16_BYTES*100:.2f}%)")

    def pack_tcq_tier(gup, dn, idx_t, bits):
        Ik = idx_t.shape[1]
        idx_np = idx_t.numpy().astype(np.uint16)
        cg = np.zeros((E, 2 * Ik, H), dtype=np.uint8)
        s0g = np.zeros((E, 2 * Ik), dtype=np.uint8)
        scg = np.zeros((E, 2 * Ik), dtype=np.float16)
        cd = np.zeros((E, H, Ik), dtype=np.uint8)
        s0d = np.zeros((E, H), dtype=np.uint8)
        scd = np.zeros((E, H), dtype=np.float16)
        gup_rec = torch.zeros_like(gup, dtype=torch.float32)
        dn_rec = torch.zeros_like(dn, dtype=torch.float32)
        dev = torch.device(args.tcq_device)
        br_g = bc_g = br_d = bc_d = 256
        # Process experts in chunks of 2 on CUDA to saturate GPU while staying <3.5 GB VRAM
        step = 2 if dev.type == "cuda" else 1
        for e0 in range(0, E, step):
            e1 = min(E, e0 + step)
            # gate_up: stack [chunk, 2*Ik, H] -> [chunk*2*Ik, H]
            wgs = [torch.cat([gup[e, idx_t[e], :], gup[e, idx_t[e] + I, :]], 0) for e in range(e0, e1)]
            Wg_cat = torch.cat(wgs, 0).contiguous().to(dev)
            c, s0, sc, br_g, bc_g, rec = Q.quant_tcq(Wg_cat, bits, args.n_states, 256, 256)
            for k_i, e in enumerate(range(e0, e1)):
                sl = slice(k_i * 2 * Ik, (k_i + 1) * 2 * Ik)
                cg[e], s0g[e], scg[e] = c[sl].numpy(), s0[sl].numpy(), sc[sl].numpy().astype(np.float16)
                j = idx_t[e]
                gup_rec[e, j, :] = rec[sl][:Ik]
                gup_rec[e, j + I, :] = rec[sl][Ik:]
            del Wg_cat, c, s0, sc, rec

            # down: stack [chunk, H, Ik] -> [chunk*H, Ik]
            wds = [dn[e][:, idx_t[e]] for e in range(e0, e1)]
            Wd_cat = torch.cat(wds, 0).contiguous().to(dev)
            c, s0, sc, br_d, bc_d, rec = Q.quant_tcq(Wd_cat, bits, args.n_states, 256, 256)
            for k_i, e in enumerate(range(e0, e1)):
                sl = slice(k_i * H, (k_i + 1) * H)
                cd[e], s0d[e], scd[e] = c[sl].numpy(), s0[sl].numpy(), sc[sl].numpy().astype(np.float16)
                dn_rec[e][:, idx_t[e]] = rec[sl]
            del Wd_cat, c, s0, sc, rec
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        pg, ng = Q.pack_np(cg, bits)
        pd, nd = Q.pack_np(cd, bits)
        gu_tup = ("qtcq", pg, ng, s0g, scg, bits, args.n_states, br_g, bc_g, idx_np, I, "gu", None)
        dn_tup_base = [pd, nd, s0d, scd, bits, args.n_states, br_d, bc_d, idx_np, I, "dn"]
        return gu_tup, dn_tup_base, gup_rec, dn_rec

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
                c, s, z = Q.quant_rtn(mod.weight.data, 4, args.nonexp_group)
                pp, nn = Q.pack_np(c.cpu().numpy(), 4)
                dl[prefix + name + ".weight"] = ("qp", pp, nn, s.cpu().numpy().astype(np.float16),
                                                 z.cpu().numpy().astype(np.float16), "rtn", 4, args.nonexp_group)
            if not hasattr(layer.feed_forward, "experts"):
                for name, mod in [("w1", layer.feed_forward.w1), ("w2", layer.feed_forward.w2), ("w3", layer.feed_forward.w3)]:
                    c, s, z = Q.quant_rtn(mod.weight.data, 4, args.nonexp_group)
                    pp, nn = Q.pack_np(c.cpu().numpy(), 4)
                    dl[prefix + f"feed_forward.{name}.weight"] = ("qp", pp, nn, s.cpu().numpy().astype(np.float16),
                                                                  z.cpu().numpy().astype(np.float16), "rtn", 4, args.nonexp_group)
            else:
                moe = layer.feed_forward
                gup = moe.experts.gate_up_proj.data
                dn = moe.experts.down_proj.data
                Xc = cal_x[li]
                yc_ref = moe(Xc.unsqueeze(0).to(moe.gate.weight.dtype)).squeeze(0).float()

                if args.schedule == "s1":
                    if li <= 12:
                        n3, n2 = 512, 512
                    elif li <= 17:
                        n3, n2 = 256, 896
                    else:
                        n3, n2 = 256, 768
                else:
                    n3, n2 = args.n3, args.n2
                K = n3 + n2
                top_idx = torch.topk(act[li], K, dim=1).indices
                gu_list, dn_bases = [], []
                gup_tot = torch.zeros_like(gup, dtype=torch.float32)
                dn_tot = torch.zeros_like(dn, dtype=torch.float32)
                if n3 > 0:
                    idx3 = top_idx[:, :n3].sort(dim=1).values
                    g3, d3_b, gr3, dr3 = pack_tcq_tier(gup, dn, idx3, 3)
                    gu_list.append(g3)
                    dn_bases.append(d3_b)
                    gup_tot += gr3
                    dn_tot += dr3
                if n2 > 0:
                    idx2 = top_idx[:, n3:K].sort(dim=1).values
                    g2, d2_b, gr2, dr2 = pack_tcq_tier(gup, dn, idx2, 2)
                    gu_list.append(g2)
                    dn_bases.append(d2_b)
                    gup_tot += gr2
                    dn_tot += dr2

                # Closed-form BCOS output stabilization scale
                orig_gup, orig_dn = moe.experts.gate_up_proj.data, moe.experts.down_proj.data
                moe.experts.gate_up_proj.data = gup_tot.to(orig_gup.dtype)
                moe.experts.down_proj.data = dn_tot.to(orig_dn.dtype)
                yc_q = moe(Xc.unsqueeze(0).to(moe.gate.weight.dtype)).squeeze(0).float()
                moe.experts.gate_up_proj.data = orig_gup
                moe.experts.down_proj.data = orig_dn
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                gamma_np = gamma.numpy().astype(np.float16)
                rel_b = ((yc_q * gamma.unsqueeze(0) - yc_ref).norm() / yc_ref.norm()).item()
                log(f"  L{li:02d} BCOS mean_gamma={gamma.mean().item():.3f} cal_rel={rel_b:.4f}")

                dn_list = [tuple(["qtcq"] + db + [gamma_np]) for db in dn_bases]
                dl[prefix + "feed_forward.experts.gate_up_proj"] = gu_list
                dl[prefix + "feed_forward.experts.down_proj"] = dn_list
                dl[prefix + "feed_forward.gate.weight"] = ("raw", moe.gate.weight.detach().float().half().cpu().numpy())
                if getattr(moe, "use_expert_bias", False):
                    dl[prefix + "feed_forward.expert_bias"] = ("raw", moe.expert_bias.detach().float().half().cpu().numpy())
                del gup_tot, dn_tot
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
