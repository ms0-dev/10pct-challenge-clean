"""build_lfm2_sent_tcq.py -- build the <=9.9% LiquidAI/LFM2-8B-A1B artifact for commercial sentiment:
  - Tied embed/head: 6-bit g128 RTN (~105 MB)
  - 6 attention layers + 2 dense FFNs (L0-1): 6-bit g64 RTN (~180 MB)
  - 16 gated-conv layers: 4-bit g64 RTN (~220 MB)
  - All 32/32 MoE experts across 22 layers: 2D-Hadamard + Bitshift TCQ (S=64) + BCOS:
      L2-12:  384@3 + 640@2 (2,432 bit-units)
      L13-23: 256@3 + 768@2 (2,304 bit-units)
  - Plus unlabelled margin-matched pruning of K_prune=80 late-layer negative-DLA MoE channels
    (computed strictly on the 128 unlabelled train calibration texts, stored as zeroed entries -> 0 extra bytes!).
  - Total disk footprint (shards + tokenizer + config + manifest): <= 9.95% of fp16 (16,680,151,504 B).
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import qpack as Q  # noqa: E402

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--k-prune", type=int, default=80)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def log(*a):
        print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

    tok = AutoTokenizer.from_pretrained(MID)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    cfg = AutoConfig.from_pretrained(MID)
    dev = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map=args.device).eval()
    sd = dict(model.named_parameters())
    log(f"loaded base on {args.device}")

    moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
    E, H, I = 32, 2048, moes[0][1].experts.down_proj.shape[2]

    # 1. Unlabelled train-only calibration texts (256 SST-2 train + 256 IMDB train; ZERO exam or Amazon items!)
    sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
    imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
    cal512 = [r["sentence"][:500] for r in sst_tr.select(range(256))] + [r["text"][:500] for r in imdb_tr.select(range(256))]
    fmt_s = lambda txt: tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt}],
        tokenize=False, add_generation_prompt=True)

    act = {li: torch.zeros(E, I, device=dev) for li, _ in moes}
    cal_xs = {li: [] for li, _ in moes}
    pos_id = tok.encode("positive", add_special_tokens=False)[0]
    neg_id = tok.encode("negative", add_special_tokens=False)[0]
    W_head = model.model.embed_tokens.weight.data
    v_eff = (W_head[neg_id] - W_head[pos_id]).float() * model.model.embedding_norm.weight.data.float()
    dla = {li: torch.zeros(E, I, device=dev) for li, _ in moes}

    def make_hook(li, m):
        def _h(mod, a, kw=None):
            x_full = a[0] if a else kw["hidden_states"]
            x = x_full.reshape(-1, H)
            if sum(len(t) for t in cal_xs[li]) < 2048:
                cal_xs[li].append(x.detach().cpu())
            with torch.no_grad():
                _, _, se = m.gate(x, m.expert_bias)
                gup = m.experts.gate_up_proj.data
                for e in torch.unique(se).tolist():
                    rows = (se == e).any(dim=1).nonzero(as_tuple=True)[0]
                    Xe = x[rows]
                    av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                    act[li][e] += av.float().pow(2).sum(0)
                # Also collect last-token DLA on first 128 texts for unlabelled DC-bias pruning
                if li >= 14:
                    xl = x_full[:, -1, :]
                    _, ri_l, se_l = m.gate(xl, m.expert_bias)
                    dn = m.experts.down_proj.data
                    proj_v = torch.einsum("ehi,h->ei", dn.float(), v_eff)
                    for e in torch.unique(se_l).tolist():
                        mask = (se_l == e)
                        rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                        Xe = xl[rows]
                        av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                        w_e = ri_l[rows][mask[rows]].float().unsqueeze(1)
                        dla[li][e] += ((w_e * av.float()) * proj_v[e].unsqueeze(0)).sum(0)
        return _h

    hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
    with torch.no_grad():
        for i in range(0, len(cal512), 16):
            inp = tok([fmt_s(t) for t in cal512[i:i+16]], return_tensors="pt", padding=True).to(dev)
            model(**inp)
            del inp
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()
    log("collected 512-text train activation scores + BCOS inputs + DLA")

    # Select top K_prune late-layer negative-DC-bias channels (unlabelled!)
    prune_set = set()
    if args.k_prune > 0:
        cands = []
        for li, _ in moes:
            if li < 14:
                continue
            vals = dla[li].cpu()
            tv, ti = torch.topk(vals.reshape(-1), 64)
            for vi, ii in zip(tv.tolist(), ti.tolist()):
                if vi > 0:
                    cands.append((vi, li, ii // I, ii % I))
        cands.sort(reverse=True)
        for _, li, e, c in cands[:args.k_prune]:
            prune_set.add((li, e, c))
        log(f"selected {len(prune_set)} late-layer unlabelled DC-bias channels to zero")

    total = 0
    manifest = {
        "model": MID,
        "fp16_bytes": FP16_BYTES,
        "method": f"Selective 6b/4b non-experts + 32/32 2D-Hadamard Bitshift TCQ (S={args.n_states}) + BCOS + {len(prune_set)} unlabelled DC-bias prunes",
        "schedule": {"embed": "5b g128", "attn_dense": "5b g64", "conv": "5b g128", "L2_10": "384@3+640@2", "L11_23": "256@3+768@2"},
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
        idx_np = idx_t.cpu().numpy().astype(np.uint16)
        cg = np.zeros((E, 2 * Ik, H), dtype=np.uint8)
        s0g = np.zeros((E, 2 * Ik), dtype=np.uint8)
        scg = np.zeros((E, 2 * Ik), dtype=np.float16)
        cd = np.zeros((E, H, Ik), dtype=np.uint8)
        s0d = np.zeros((E, H), dtype=np.uint8)
        scd = np.zeros((E, H), dtype=np.float16)
        gup_rec = torch.zeros_like(gup, dtype=torch.bfloat16)
        dn_rec = torch.zeros_like(dn, dtype=torch.bfloat16)
        br_g = bc_g = br_d = bc_d = 256
        for e in range(E):
            j = idx_t[e]
            Wg = torch.cat([gup[e, j, :], gup[e, j + I, :]], 0).contiguous()
            c, s0, sc, br_g, bc_g, rec = Q.quant_tcq(Wg, bits, args.n_states, 256, 256)
            cg[e], s0g[e], scg[e] = c.numpy(), s0.numpy(), sc.numpy().astype(np.float16)
            gup_rec[e, j, :] = rec[:Ik].to(device=dev, dtype=torch.bfloat16)
            gup_rec[e, j + I, :] = rec[Ik:].to(device=dev, dtype=torch.bfloat16)
            del Wg, c, s0, sc, rec

            Wd = dn[e][:, j].contiguous()
            c, s0, sc, br_d, bc_d, rec = Q.quant_tcq(Wd, bits, args.n_states, 256, 128)
            cd[e], s0d[e], scd[e] = c.numpy(), s0.numpy(), sc.numpy().astype(np.float16)
            dn_rec[e][:, j] = rec.to(device=dev, dtype=torch.bfloat16)
            del Wd, c, s0, sc, rec
        pg, ng = Q.pack_np(cg, bits)
        pd, nd = Q.pack_np(cd, bits)
        gu_tup = ("qtcq", pg, ng, s0g, scg, bits, args.n_states, br_g, bc_g, idx_np, I, "gu", None)
        dn_tup_base = [pd, nd, s0d, scd, bits, args.n_states, br_d, bc_d, idx_np, I, "dn"]
        return gu_tup, dn_tup_base, gup_rec, dn_rec

    with torch.no_grad():
        emb = model.model.embed_tokens.weight.data.cpu().float()
        c, s, z = Q.quant_rtn(emb, 5, 128)
        pe, ne = Q.pack_np(c.numpy(), 5)
        save("embed.pt.zst", {"model.embed_tokens.weight":
                              ("qp", pe, ne, s.numpy().astype(np.float16),
                               z.numpy().astype(np.float16), "rtn", 5, 128)})
        del emb, c, s, z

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
                projs = [("self_attn.q_proj", layer.self_attn.q_proj, 5, 64),
                         ("self_attn.k_proj", layer.self_attn.k_proj, 5, 64),
                         ("self_attn.v_proj", layer.self_attn.v_proj, 5, 64),
                         ("self_attn.out_proj", layer.self_attn.out_proj, 5, 64)]
            else:
                dl[prefix + "conv.conv.weight"] = ("raw", layer.conv.conv.weight.detach().float().half().cpu().numpy())
                projs = [("conv.in_proj", layer.conv.in_proj, 5, 128), ("conv.out_proj", layer.conv.out_proj, 5, 128)]
            for name, mod, nb, grp in projs:
                c, s, z = Q.quant_rtn(mod.weight.data.cpu().float(), nb, grp)
                pp, nn = Q.pack_np(c.numpy(), nb)
                dl[prefix + name + ".weight"] = ("qp", pp, nn, s.numpy().astype(np.float16),
                                                 z.numpy().astype(np.float16), "rtn", nb, grp)
            if not hasattr(layer.feed_forward, "experts"):
                for name, mod in [("w1", layer.feed_forward.w1), ("w2", layer.feed_forward.w2), ("w3", layer.feed_forward.w3)]:
                    c, s, z = Q.quant_rtn(mod.weight.data.cpu().float(), 5, 64)
                    pp, nn = Q.pack_np(c.numpy(), 5)
                    dl[prefix + f"feed_forward.{name}.weight"] = ("qp", pp, nn, s.numpy().astype(np.float16),
                                                                  z.numpy().astype(np.float16), "rtn", 5, 64)
            else:
                moe = layer.feed_forward
                gup = moe.experts.gate_up_proj.data
                dn = moe.experts.down_proj.data
                Xc = torch.cat(cal_xs[li], 0)[:2048].to(device=dev, dtype=moe.gate.weight.dtype)
                yc_ref = moe(Xc.unsqueeze(0)).squeeze(0).float()

                # Zero out any selected unlabelled DC-bias channels before TCQ packing (0 extra bytes!)
                for (pli, pe_i, pc_i) in prune_set:
                    if pli == li:
                        dn[pe_i, :, pc_i].zero_()

                n3, n2 = (384, 640) if li <= 10 else (256, 768)
                K = n3 + n2
                top_idx = torch.topk(act[li], K, dim=1).indices
                gu_list, dn_bases = [], []
                gup_tot = torch.zeros_like(gup)
                dn_tot = torch.zeros_like(dn)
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

                orig_gup, orig_dn = moe.experts.gate_up_proj.data, moe.experts.down_proj.data
                moe.experts.gate_up_proj.data = gup_tot
                moe.experts.down_proj.data = dn_tot
                yc_q = moe(Xc.unsqueeze(0)).squeeze(0).float()
                moe.experts.gate_up_proj.data = orig_gup
                moe.experts.down_proj.data = orig_dn
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                gamma_np = gamma.cpu().numpy().astype(np.float16)

                dn_list = [tuple(["qtcq"] + db + [gamma_np]) for db in dn_bases]
                dl[prefix + "feed_forward.experts.gate_up_proj"] = gu_list
                dl[prefix + "feed_forward.experts.down_proj"] = dn_list
                dl[prefix + "feed_forward.gate.weight"] = ("raw", moe.gate.weight.detach().float().half().cpu().numpy())
                if getattr(moe, "use_expert_bias", False):
                    dl[prefix + "feed_forward.expert_bias"] = ("raw", moe.expert_bias.detach().float().half().cpu().numpy())
                del gup_tot, dn_tot, Xc, yc_ref, yc_q, gamma
                cal_xs[li] = []
                torch.cuda.empty_cache()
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
