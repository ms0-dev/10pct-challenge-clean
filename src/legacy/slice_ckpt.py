"""slice_ckpt.py -- SliceGPT-style hidden-dimension slicing for LFM2-8B-A1B, training-free.

Computational invariance: if Q is orthogonal and applied to the residual stream, every linear map
that reads the stream becomes W@Q and every map that writes it becomes Q^T@W. RMSNorm is invariant
(it normalises by the norm), provided its elementwise gamma is folded into the adjacent matrices.
LFM2's depthwise convs live in an internal 2048-dim space and never touch the residual, so the
rotation is valid.

Deleting the trailing (2048 - H) columns of Q is the compression. Here we only build the sliced
model and run the usual probes: does tool-calling survive? No quantisation is applied.

usage: slice_ckpt.py --hidden 1536 --out /home/boxd/sliced
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
OUT = "/home/boxd/slice_probe.json"


def log(*a):
    print(*a, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--hidden", type=int, default=1536)
ap.add_argument("--out", default="/home/boxd/sliced")
ap.add_argument("--cal-n", type=int, default=8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
teach = [__import__("json").loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl")]
cal = [r for r in teach if r["expected_action"] == "call"][: args.cal_n]
P = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                             tools=it.get("tools") or None, tokenize=False,
                             add_generation_prompt=True) for it in cal]

m = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
log("base loaded")
H = m.config.hidden_size
Nh = args.hidden
assert 0 < Nh <= H

cov = torch.zeros(H, H, dtype=torch.float64)
cnt = 0
hooks = []
for li, layer in enumerate(m.model.layers):
    def _mk():
        def _h(mod, a, kw=None):
            global cov, cnt
            x = (a[0] if a else kw["hidden_states"]).reshape(-1, H).float().double()
            cov += x.T @ x
            cnt += x.shape[0]
        return _h
    hooks.append(layer.register_forward_pre_hook(_mk(), with_kwargs=True))
with torch.no_grad():
    for p in P:
        m(**tok(p, return_tensors="pt"))
for h in hooks:
    h.remove()
cov /= max(cnt, 1)
log(f"covariance over {cnt} token-layers")

evals, evecs = torch.linalg.eigh(cov)
Q = evecs[:, torch.argsort(evals, descending=True)[:Nh]].float()      # (H, Nh)
log(f"Q {tuple(Q.shape)}, kept energy {evals.sort(descending=True).values[:Nh].sum()/evals.sum()*100:.2f}%")
torch.save(Q, os.path.join(args.out, "Q.pt"))

sd = m.state_dict()
d = os.path.join(args.out, "slices")
os.makedirs(d, exist_ok=True)


def save_chunk(name, obj):
    torch.save(obj, os.path.join(d, name))


out = {}
out["model.embed_tokens.weight"] = (sd["model.embed_tokens.weight"].float() @ Q).to(torch.bfloat16)
gamma_e = sd["model.embedding_norm.weight"].float()
head = (sd["model.embed_tokens.weight"].float() * gamma_e) @ Q
out["lm_head.weight"] = head.to(torch.bfloat16)
out["model.embedding_norm.weight"] = torch.ones(Nh, dtype=torch.bfloat16)
save_chunk("00_embed.pt", out)
del out
log("wrote embed/head chunk")

Qt = Q.T

for li in range(len(m.model.layers)):
    p = f"model.layers.{li}."
    gon = sd[p + "operator_norm.weight"].float()
    gff = sd[p + "ffn_norm.weight"].float()
    out = {}
    out[p + "operator_norm.weight"] = torch.ones(Nh, dtype=torch.bfloat16)
    out[p + "ffn_norm.weight"] = torch.ones(Nh, dtype=torch.bfloat16)

    if (p + "self_attn.q_proj.weight") in sd:
        for name in ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight"):
            out[p + name] = ((sd[p + name].float() * gon) @ Q).to(torch.bfloat16)
        out[p + "self_attn.out_proj.weight"] = (Qt @ sd[p + "self_attn.out_proj.weight"].float()).to(torch.bfloat16)
        for name in ("self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"):
            out[p + name] = sd[p + name].clone()
    else:
        Wi = sd[p + "conv.in_proj.weight"].float()          # (3H, H)
        Wo = sd[p + "conv.out_proj.weight"].float()         # (H, H)
        Wc = sd[p + "conv.conv.weight"]                     # (H, 1, 3)
        # conv internal space is forced to the hidden size, and it is not rotated, so it can only
        # be truncated: keep the internal channels whose out_proj columns matter most
        imp = Wo.norm(dim=0)
        S = torch.argsort(imp, descending=True)[:Nh].sort().values
        rows = torch.cat([S, S + H, S + 2 * H])             # keep same channels in all 3 chunks
        Wi_new = (Wi[rows] * gon.float()) @ Q               # (3Nh, Nh)
        out[p + "conv.in_proj.weight"] = Wi_new.to(torch.bfloat16)
        out[p + "conv.out_proj.weight"] = (Qt @ Wo[:, S]).to(torch.bfloat16)
        out[p + "conv.conv.weight"] = Wc[S].clone()

    if (p + "feed_forward.w1.weight") in sd:
        for name in ("feed_forward.w1.weight", "feed_forward.w3.weight"):
            out[p + name] = ((sd[p + name].float() * gff) @ Q).to(torch.bfloat16)
        out[p + "feed_forward.w2.weight"] = (Qt @ sd[p + "feed_forward.w2.weight"].float()).to(torch.bfloat16)
    else:
        gup = sd[p + "feed_forward.experts.gate_up_proj"].float()          # (E, 2I, H)
        dn = sd[p + "feed_forward.experts.down_proj"].float()              # (E, H, I)
        gw = sd[p + "feed_forward.gate.weight"].float()
        out[p + "feed_forward.experts.gate_up_proj"] = torch.einsum("eih,hj->eij", gup * gff, Q).to(torch.bfloat16)
        out[p + "feed_forward.experts.down_proj"] = torch.einsum("oh,ehj->eoj", Qt, dn).to(torch.bfloat16)
        out[p + "feed_forward.gate.weight"] = (gw * gff) @ Q
        out[p + "feed_forward.gate.weight"] = out[p + "feed_forward.gate.weight"].to(torch.bfloat16)
        if (p + "feed_forward.expert_bias") in sd:
            out[p + "feed_forward.expert_bias"] = sd[p + "feed_forward.expert_bias"].clone()
    save_chunk(f"{li+1:02d}_layer{li}.pt", out)
    del out

log("wrote all layer chunks")

cfg = AutoConfig.from_pretrained(MID)
cfg.hidden_size = Nh
cfg.tie_word_embeddings = False
if hasattr(cfg, "head_dim"):
    log(f"pinning head_dim={cfg.head_dim} (hidden {cfg.hidden_size}, heads {cfg.num_attention_heads})")
else:
    cfg.head_dim = 64
    log("set head_dim=64")
del sd
del m
m2 = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
loaded = set()
for f in sorted(os.listdir(d)):
    chunk = torch.load(os.path.join(d, f), weights_only=False)
    m2.load_state_dict(chunk, strict=False)
    loaded |= set(chunk.keys())
    del chunk
need = set(m2.state_dict().keys())
log(f"loaded {len(loaded)} tensors; model expects {len(need)}; "
    f"missing {sorted(need - loaded)[:5]} extra {sorted(loaded - need)[:5]}")
assert not (need - loaded), f"unloaded parameters: {sorted(need - loaded)[:5]}"
m2.eval()

res = []
with torch.no_grad():
    for it in cal[:8]:
        pr = tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                     tools=it.get("tools") or None, tokenize=False,
                                     add_generation_prompt=True)
        lg = m2(**tok(pr, return_tensors="pt")).logits[0, -1].float()
        r = int((torch.argsort(lg, descending=True) == 10).nonzero()[0, 0])
        enc = tok(pr, return_tensors="pt")
        g = m2.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        res.append({"rank": r, "logit": round(float(lg[10]), 2),
                    "call": "<|tool_call_start|>" in txt})
log(f"[slice {H}->{Nh}] ranks={[x['rank'] for x in res]} logits={[x['logit'] for x in res]} "
    f"calls={sum(x['call'] for x in res)}/{len(res)}")
json.dump({"hidden": Nh, "probes": res}, open(OUT, "w"), indent=1)
log("written " + OUT)
