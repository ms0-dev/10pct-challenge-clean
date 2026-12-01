"""build_artifact.py -- pack LFM2-8B-A1B into a <=10%-of-fp16 artifact.

Prunes the expert set by router mass (structure only), then 2-bit GPTQ with per-group MSE clipping,
6-bit/4-bit RTN on the non-expert paths. Calibration is unlabelled text only (cal_diverse.jsonl).

usage: build_artifact.py --out DIR [--scheme gptq|rtn] [--keep-experts 18] [--layers 24] [--eval F]
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import qpack as Q

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
CAL = "/root/work/data/cal_diverse.jsonl"
sysmsg = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
          "request and required parameters are provided; otherwise respond in plain text.")


def log(*a, **k):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", default="gptq")
    ap.add_argument("--ebits", type=int, default=2)
    ap.add_argument("--nebits", type=int, default=4)
    ap.add_argument("--embbits", type=int, default=4)
    ap.add_argument("--egroup", type=int, default=128)
    ap.add_argument("--keep-experts", type=int, default=18)
    ap.add_argument("--cal-n", type=int, default=40)
    ap.add_argument("--cal-len", type=int, default=256)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
    cfg = AutoConfig.from_pretrained(MID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda",
                                                 local_files_only=True).eval()
    sd = model.state_dict()
    cal = [json.loads(l) for l in open(CAL)][: args.cal_n]
    encs = [tok(r["text"][:1600], return_tensors="pt", truncation=True,
                max_length=args.cal_len).to("cuda") for r in cal]
    total = 0
    manifest = {"model": MID, "fp16_bytes": FP16_BYTES, "scheme": args.scheme,
                "expert_bits": args.ebits, "expert_group": args.egroup,
                "nonexpert_bits": args.nebits, "embed_bits": args.embbits,
                "keep_experts": args.keep_experts, "cal_texts": args.cal_n,
                "cal_len": args.cal_len, "shards": []}

    def save(name, obj):
        nonlocal total
        n = Q.write_shard(os.path.join(args.out, name), obj)
        total += n
        manifest["shards"].append({"file": name, "bytes": n})
        print(f"  shard {name} {n/1e6:.1f}MB cum={total/1e6:.0f}MB {time.time()-t0:.0f}s", flush=True)
        return n

    # ------------------------------------------------------------------ embeddings (tied lm_head)
    with torch.no_grad():
        emb = sd["model.embed_tokens.weight"].data
        c, s, z = Q.quant_rtn(emb, args.embbits, 128)
        eq = Q.dequant_rtn(c, s, z)
        sd["model.embed_tokens.weight"].data.copy_(eq)
        if "lm_head.weight" in sd:
            sd["lm_head.weight"].data.copy_(eq)
        save("embed.pt.zst", {"model.embed_tokens.weight": ("q", c.cpu().numpy(), s.cpu().numpy(),
                                                           z.cpu().numpy(), "rtn", args.embbits, 128)})
        del c, s, z, eq
        torch.cuda.empty_cache()

    keep_map = {}
    for li in range(args.layers):
        lay = model.model.layers[li]
        prefix = f"model.layers.{li}."
        dl = {}
        with torch.no_grad():
            for k, v in sd.items():
                if not k.startswith(prefix):
                    continue
                if k.endswith("norm.weight") or k.endswith("layernorm.weight") or k.endswith("expert_bias"):
                    dl[k] = ("raw", v.detach().to(torch.float16).cpu().numpy())
            if lay.is_attention_layer:
                names = ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
                         "self_attn.v_proj.weight", "self_attn.out_proj.weight"]
            else:
                names = ["conv.in_proj.weight", "conv.out_proj.weight"]
                dl[prefix + "conv.conv.weight"] = ("raw", sd[prefix + "conv.conv.weight"].detach()
                                                   .to(torch.float16).cpu().numpy())
            for name in names:
                k = prefix + name
                W = sd[k]
                c, s, z = Q.quant_rtn(W.data, args.nebits, 64)
                W.data.copy_(Q.dequant_rtn(c, s, z))
                dl[k] = ("q", c.cpu().numpy(), s.cpu().numpy(), z.cpu().numpy(), "rtn", args.nebits, 64)
                del c, s, z
            if li < 2:
                for name in ["w1", "w2", "w3"]:
                    k = prefix + f"feed_forward.{name}.weight"
                    W = sd[k]
                    c, s, z = Q.quant_rtn(W.data, args.nebits, 64)
                    W.data.copy_(Q.dequant_rtn(c, s, z))
                    dl[k] = ("q", c.cpu().numpy(), s.cpu().numpy(), z.cpu().numpy(), "rtn", args.nebits, 64)
                    del c, s, z
            else:
                moe = lay.feed_forward
                # ---- router mass over calibration text (input to this MoE block)
                Xs, SEs, RWs = [], [], []
                gup = moe.experts.gate_up_proj.data
                dn = moe.experts.down_proj.data
                n_ex = gup.shape[0]
                for enc in encs:
                    h = model.model.embed_tokens(enc["input_ids"])
                    pid = torch.arange(h.shape[1], device="cuda").unsqueeze(0)
                    pos = model.model.pos_emb(h, position_ids=pid)
                    for lj in range(li):
                        l2 = model.model.layers[lj]
                        if l2.is_attention_layer:
                            sl = h.shape[1]
                            cm = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device="cuda",
                                                       dtype=h.dtype), 1)
                            ho, _ = l2.self_attn(hidden_states=l2.operator_norm(h),
                                                 position_embeddings=(pos[0], pos[1]),
                                                 attention_mask=cm, position_ids=pid)
                        else:
                            ho = l2.conv(hidden_states=l2.operator_norm(h))
                        h = h + ho
                        h = h + l2.feed_forward(l2.ffn_norm(h))
                    xn = lay.ffn_norm(h).view(-1, h.shape[-1])
                    bias = getattr(moe, "expert_bias", None)
                    _, rw, se = moe.gate(xn, bias)
                    Xs.append(xn)
                    SEs.append(se)
                    RWs.append(rw)
                X = torch.cat(Xs)
                SE = torch.cat(SEs)
                RW = torch.cat(RWs).float()
                mass = torch.zeros(n_ex, device="cuda")
                mass.scatter_add_(0, SE.reshape(-1), RW.reshape(-1).float())
                K = min(args.keep_experts, n_ex)
                order = torch.argsort(mass, descending=True, stable=True)[:K]
                keep = torch.sort(order).values
                keep_map[li] = keep.cpu().tolist()
                log(f"layer {li} experts {n_ex}->{K} mass_min_kept={mass[keep].min().item():.1f} "
                    f"dropped_max={mass[[i for i in range(n_ex) if i not in keep.tolist()]].max().item():.1f}",
                    flush=True)
                idx_remap = torch.full((n_ex,), -1, device="cuda")
                idx_remap[keep] = torch.arange(K, device="cuda")
                sel = idx_remap[SE]
                msk = sel >= 0
                Xf = X.repeat_interleave(SE.shape[1], dim=0)
                Xm = Xf[msk.reshape(-1)]
                sm = sel[msk]
                rwm = RW[msk]
                Xg = Xm
                del X, Xs, SEs, RWs, SE, RW, mass
                cg = np.zeros((K, gup.shape[1], gup.shape[2]), dtype=np.uint8)
                gsc = np.zeros((K, gup.shape[1], gup.shape[2] // args.egroup), dtype=np.float16)
                gzp = np.zeros_like(gsc)
                cd = np.zeros((K, dn.shape[1], dn.shape[2]), dtype=np.uint8)
                dsc = np.zeros((K, dn.shape[1], dn.shape[2] // args.egroup), dtype=np.float16)
                dzp = np.zeros_like(dsc)
                for j in range(K):
                    e = int(keep[j].item())
                    t_idx = torch.nonzero(sm == j, as_tuple=True)[0]
                    if len(t_idx) > 64:
                        Xe = Xg[t_idx].float()
                        w = rwm[t_idx].unsqueeze(-1)
                        Xw = Xe * w.sqrt()
                        Hin = Xw.T @ Xw
                        Hin = Hin / Hin.diag().mean().clamp_min(1e-8)
                    else:
                        Xe, w = None, None
                        Hin = torch.eye(gup.shape[2], device="cuda")
                    if args.scheme == "gptq":
                        ce, se_, ze = Q.quant_gptq(gup[e], Hin, args.ebits, args.egroup)
                        Wq = Q.dequant_gptq(ce, se_, ze)
                    else:
                        ce, se_, ze = Q.quant_rtn(gup[e], args.ebits, args.egroup)
                        Wq = Q.dequant_rtn(ce, se_, ze)
                    gup[e].copy_(Wq)
                    cg[j] = ce.cpu().numpy()
                    gsc[j] = se_.cpu().numpy().astype(np.float16)
                    gzp[j] = ze.cpu().numpy().astype(np.float16)
                    del ce, se_, ze, Wq
                    if Xe is not None:
                        with torch.no_grad():
                            g_, u_ = F.linear(Xe.to(gup.dtype), gup[e]).float().chunk(2, -1)
                            Ie = (F.silu(g_) * u_) * w.sqrt()
                            Hd = Ie.T @ Ie
                            Hd = Hd / Hd.diag().mean().clamp_min(1e-8)
                        del g_, u_, Ie
                    else:
                        Hd = torch.eye(dn.shape[2], device="cuda")
                    if args.scheme == "gptq":
                        ce, se_, ze = Q.quant_gptq(dn[e], Hd, args.ebits, args.egroup)
                        Wq = Q.dequant_gptq(ce, se_, ze)
                    else:
                        ce, se_, ze = Q.quant_rtn(dn[e], args.ebits, args.egroup)
                        Wq = Q.dequant_rtn(ce, se_, ze)
                    dn[e].copy_(Wq)
                    cd[j] = ce.cpu().numpy()
                    dsc[j] = se_.cpu().numpy().astype(np.float16)
                    dzp[j] = ze.cpu().numpy().astype(np.float16)
                    del ce, se_, ze, Wq, Hin, Hd, Xe
                    torch.cuda.empty_cache()
                dl[prefix + "feed_forward.experts.gate_up_proj"] = ("q", cg, gsc, gzp, args.scheme,
                                                                    args.ebits, args.egroup)
                dl[prefix + "feed_forward.experts.down_proj"] = ("q", cd, dsc, dzp, args.scheme,
                                                                 args.ebits, args.egroup)
                gw = sd[prefix + "feed_forward.gate.weight"]
                dl[prefix + "feed_forward.gate.weight"] = ("raw", gw.detach()[keep].to(torch.float16)
                                                           .cpu().numpy())
                eb = prefix + "feed_forward.expert_bias"
                if eb in sd:
                    dl[eb] = ("raw", sd[eb].detach()[keep].to(torch.float16).cpu().numpy())
                del cg, gsc, gzp, cd, dsc, dzp, Xg, Xm, sm, rwm
                torch.cuda.empty_cache()
        save(f"layer_{li:02d}.pt.zst", dl)
        del dl
        torch.cuda.empty_cache()

    save("final.pt.zst", {"model.embedding_norm.weight":
                          ("raw", sd["model.embedding_norm.weight"].detach().to(torch.float16).cpu().numpy())})

    man = dict(manifest)
    man["total_bytes"] = total
    man["pct_of_fp16"] = total / FP16_BYTES * 100
    man["keep_map"] = keep_map
    man["num_experts"] = args.keep_experts
    json.dump(man, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    cd_ = cfg.to_dict()
    cd_["num_experts"] = args.keep_experts
    if "num_local_experts" in cd_:
        cd_["num_local_experts"] = args.keep_experts
    json.dump(cd_, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    tok.save_pretrained(os.path.join(args.out, "tokenizer"))
    tokj = os.path.getsize(os.path.join(args.out, "tokenizer", "tokenizer.json")) if os.path.exists(
        os.path.join(args.out, "tokenizer", "tokenizer.json")) else 0
    log(f"TOTAL shards {total:,} B ({total/FP16_BYTES*100:.2f}%) + tokenizer {tokj/1e6:.1f}MB", flush=True)

    if args.eval:
        import eval_run
        res = eval_run.eval_file(model, tok, args.eval, args.limit)
        json.dump(res, open(os.path.join(args.out, "eval_inline.json"), "w"))
        log("eval written", flush=True)


if __name__ == "__main__":
    main()