"""build_sparse.py -- 10%-budget artifact built on dimension sparsity instead of expert pruning.

Keeps ALL experts (so routing is unchanged), and inside every expert keeps only the intermediate
dimensions with the largest activation magnitude, measured on unlabelled/task calibration text.
Those compacted rows/columns are stored directly (no zeros), quantised by qpack.

"Less is MoE" (EMNLP 2026): capability is distributed across experts but concentrated in a few
intermediate dimensions; halving d_ff inside every expert beats removing experts at equal
compression. Measured here at 50%: 8/8 tool calls, logits 23-32 vs base 21-32.

usage: build_sparse.py --frac 0.5 --bits 2 --out DIR [--cal-n 16]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ART = "/home/boxd/artifact"
sys.path.insert(0, ART)
import qpack as Q  # noqa: E402

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--dims", type=int, default=0, help="exact kept dimensions (overrides --frac)")
ap.add_argument("--bits", type=int, default=2)
ap.add_argument("--nebits", type=int, default=4)
ap.add_argument("--embbits", type=int, default=4)
ap.add_argument("--group", type=int, default=64)
ap.add_argument("--cal-n", type=int, default=16)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
cfg = AutoConfig.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
sd = dict(model.named_parameters())
log("base loaded")

teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl")]
_call = [r for r in teach if r["expected_action"] == "call"]
_abs = [r for r in teach if r["expected_action"] == "abstain"]
_na = args.cal_n // 2
cal = _call[: args.cal_n - _na] + _abs[:_na]
CAL = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                               tools=it.get("tools") or None, tokenize=False,
                               add_generation_prompt=True) for it in cal]

moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers)
        if hasattr(l.feed_forward, "experts")]
E = 32
I = moes[0][1].experts.down_proj.shape[2]
act = {li: torch.zeros(E, I, dtype=torch.float64) for li, _ in moes}


def make_hook(li, m):
    def _h(mod, args_, kwargs=None):
        x = args_[0] if args_ else kwargs["hidden_states"]
        xf = x.reshape(-1, x.shape[-1])
        with torch.no_grad():
            _, rw, se = m.gate(xf, m.expert_bias)
            gup = m.experts.gate_up_proj
            x32 = xf.float()
            for e in torch.unique(se).tolist():
                rows = torch.nonzero((se == e).any(dim=1), as_tuple=True)[0]
                if len(rows) == 0:
                    continue
                Xe = x32[rows]
                g = Xe @ gup[e, :I, :].float().T
                u = Xe @ gup[e, I:, :].float().T
                a = torch.nn.functional.silu(g) * u
                act[li][e] += a.pow(2).sum(0).cpu().double()
    return _h


hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for p in CAL:
        model(**tok(p, return_tensors="pt"))
for h in hooks:
    h.remove()
log(f"activation scores over {len(CAL)} prompts")

Ik = int(args.dims) if args.dims else int(round(I * args.frac))
assert Ik % args.group == 0, (Ik, args.group)
assert 0 < Ik <= I
keep = {}
for li, _ in moes:
    keep[li] = torch.topk(act[li], Ik, dim=1).indices.sort(dim=1).values

total = 0
manifest = {"model": MID, "fp16_bytes": FP16_BYTES, "expert_bits": args.bits,
            "expert_group": args.group, "nonexpert_bits": args.nebits,
            "embed_bits": args.embbits, "keep_frac": args.frac, "dim_kept": Ik,
            "dim_full": I, "num_experts": E, "cal_prompts": len(CAL), "shards": []}


def save(name, obj):
    global total
    n = Q.write_shard(os.path.join(args.out, name), obj)
    total += n
    manifest["shards"].append({"file": name, "bytes": n})
    log(f"  {name} {n/1e6:.1f}MB cum={total/1e6:.0f}MB")


def qrtn_(W, bits):
    c, s, z = Q.quant_rtn(W, bits, args.group)
    return c, s, z


with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb, args.embbits, 128)
    eq = Q.dequant_rtn(c, s, z)
    model.model.embed_tokens.weight.data.copy_(eq)
    if hasattr(model, "lm_head") and model.lm_head.weight is not emb:
        model.lm_head.weight.data.copy_(eq)
    save("embed.pt.zst", {"model.embed_tokens.weight":
                          ("q", c.cpu().numpy(), s.cpu().numpy(), z.cpu().numpy(),
                           "rtn", args.embbits, 128)})
    del c, s, z, eq

for li, layer in enumerate(model.model.layers):
    prefix = f"model.layers.{li}."
    dl = {}
    with torch.no_grad():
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
            dl[prefix + "conv.conv.weight"] = ("raw",
                                               layer.conv.conv.weight.detach().float().half().cpu().numpy())
            projs = [("conv.in_proj", layer.conv.in_proj),
                     ("conv.out_proj", layer.conv.out_proj)]
        for name, mod in projs:
            c, s, z = qrtn_(mod.weight.data, args.nebits)
            mod.weight.data.copy_(Q.dequant_rtn(c, s, z))
            dl[prefix + name + ".weight"] = ("q", c.cpu().numpy(), s.cpu().numpy(),
                                             z.cpu().numpy(), "rtn", args.nebits, args.group)
        if not hasattr(layer.feed_forward, "experts"):
            for name, mod in [("w1", layer.feed_forward.w1), ("w2", layer.feed_forward.w2),
                              ("w3", layer.feed_forward.w3)]:
                c, s, z = qrtn_(mod.weight.data, args.nebits)
                mod.weight.data.copy_(Q.dequant_rtn(c, s, z))
                dl[prefix + f"feed_forward.{name}.weight"] = (
                    "q", c.cpu().numpy(), s.cpu().numpy(), z.cpu().numpy(),
                    "rtn", args.nebits, args.group)
        else:
            moe = layer.feed_forward
            gup = moe.experts.gate_up_proj.data
            dn = moe.experts.down_proj.data
            idx = keep[li].numpy().astype(np.uint16)                  # (E, Ik)
            cg = np.zeros((E, 2 * Ik, gup.shape[2]), dtype=np.uint8)
            gsc = np.zeros((E, 2 * Ik, gup.shape[2] // args.group), dtype=np.float16)
            gzp = np.zeros_like(gsc)
            cd = np.zeros((E, dn.shape[1], Ik), dtype=np.uint8)
            dsc = np.zeros((E, dn.shape[1], Ik // args.group), dtype=np.float16)
            dzp = np.zeros_like(dsc)
            for e in range(E):
                j = torch.from_numpy(idx[e].astype(np.int64))
                Wg = torch.cat([gup[e, j, :], gup[e, j + I, :]], 0).contiguous()   # (2*Ik, H)
                c, s, z = Q.quant_rtn(Wg, args.bits, args.group)
                gup[e, j, :] = Q.dequant_rtn(c, s, z)[:Ik].to(gup.dtype)
                gup[e, j + I, :] = Q.dequant_rtn(c, s, z)[Ik:].to(gup.dtype)
                cg[e], gsc[e], gzp[e] = c.numpy(), s.numpy().astype(np.float16), z.numpy().astype(np.float16)
                Wd = dn[e][:, j].contiguous()                                      # (H, Ik)
                c, s, z = Q.quant_rtn(Wd, args.bits, args.group)
                dn[e][:, j] = Q.dequant_rtn(c, s, z).to(dn.dtype)
                cd[e], dsc[e], dzp[e] = c.numpy(), s.numpy().astype(np.float16), z.numpy().astype(np.float16)
            pg, ng = Q.pack_np(cg, args.bits)
            pd, nd = Q.pack_np(cd, args.bits)
            dl[prefix + "feed_forward.experts.gate_up_proj"] = (
                "qc", pg, ng, gsc, gzp, "rtn", args.bits, args.group, idx, I)
            dl[prefix + "feed_forward.experts.down_proj"] = (
                "qc", pd, nd, dsc, dzp, "rtn", args.bits, args.group, idx, I)
            dl[prefix + "feed_forward.gate.weight"] = (
                "raw", moe.gate.weight.detach().float().half().cpu().numpy())
            if getattr(moe, "use_expert_bias", False):
                dl[prefix + "feed_forward.expert_bias"] = (
                    "raw", moe.expert_bias.detach().float().half().cpu().numpy())
            del cg, gsc, gzp, cd, dsc, dzp
    save(f"layer_{li:02d}.pt.zst", dl)
    del dl

save("final.pt.zst", {"model.embedding_norm.weight":
                      ("raw", model.model.embedding_norm.weight.detach().float().half().cpu().numpy())})

manifest["total_bytes"] = total
manifest["pct_of_fp16"] = total / FP16_BYTES * 100
json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
json.dump(cfg.to_dict(), open(os.path.join(args.out, "config.json"), "w"), indent=1)
tok.save_pretrained(os.path.join(args.out, "tokenizer"))
log(f"TOTAL {total:,} B = {total/1e6:.1f} MB = {total/FP16_BYTES*100:.2f}% of fp16")
log("done")
