"""sparse_vs_struct.py -- at equal STORAGE, does SparseGPT/WANDA weight sparsity beat our
structured dimension scheme?

Bits per original weight for each scheme (the quantity the 10% rule constrains):

  structured (shipped)   768/1792 dims x 3-bit                = 1.286 b/w
  2:4 sparse + 1-bit     0.5*1 + 0.5 mask bits                 = 1.0   b/w   (under budget)
  2:4 sparse + 2-bit     0.5*2 + 0.5                           = 1.5   b/w   (over budget)
  50% unstructured + 3b  0.5*3 + ~4 bits/kept index            = 3.5   b/w   (2.7x over)
  dense 2-bit, all dims  2.0                                   = 2.0   b/w   (1.6x over)

Only the first two fit. This measures the actual output error of each on a real expert.
"""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
LAYER, EXPERT = 4, 0
KEEP = 768


def q_rtn(W, bits, group=64):
    o, d = W.shape
    X = W.float().view(o, d // group, group)
    qm = (1 << bits) - 1
    lo, hi = X.amin(-1, keepdim=True), X.amax(-1, keepdim=True)
    full = (hi - lo).clamp_min(1e-8)
    best = None
    for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        sc = (full * a / qm).clamp_min(1e-8)
        zc = (-(lo + full * (1 - a) / 2) / sc).round()
        r = (torch.clamp(torch.round(X / sc + zc), 0, qm) - zc) * sc
        m = (X - r).pow(2).mean(-1, keepdim=True)
        if best is None:
            best = (sc, zc, m)
        else:
            k = m < best[2]
            best = (torch.where(k, sc, best[0]), torch.where(k, zc, best[1]),
                    torch.where(k, m, best[2]))
    sc, zc, _ = best
    codes = torch.clamp(torch.round(X / sc + zc), 0, qm)
    return ((codes - zc) * sc).view(o, d)


tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2-8B-A1B")
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl")]
cal = [r for r in teach if r["expected_action"] == "call"][:8]
P = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                             tools=it.get("tools") or None, tokenize=False,
                             add_generation_prompt=True) for it in cal]

m = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16,
                                         low_cpu_mem_usage=True).eval()
I = m.model.layers[LAYER].feed_forward.experts.down_proj.shape[2]
gup = m.model.layers[LAYER].feed_forward.experts.gate_up_proj.data[EXPERT].float()
dn = m.model.layers[LAYER].feed_forward.experts.down_proj.data[EXPERT].float()

chunks = []


def hook(mod, args, kwargs=None):
    x = (args[0] if args else kwargs["hidden_states"]).reshape(-1, 2048)
    with torch.no_grad():
        _, rw, se = mod.gate(x, mod.expert_bias)
    mask = (se == EXPERT).any(dim=1)
    if mask.any():
        chunks.append(x[mask].float().cpu())
    return None


h = m.model.layers[LAYER].feed_forward.register_forward_pre_hook(hook, with_kwargs=True)
with torch.no_grad():
    for p in P:
        m(**tok(p, return_tensors="pt"))
h.remove()
X = torch.cat(chunks)[:512]
del m
print(f"routed tokens for layer {LAYER} expert {EXPERT}: {tuple(X.shape)}", flush=True)


def forward_out(W1, W2):
    g = X @ W1[:I].T
    u = X @ W1[I:].T
    a = torch.nn.functional.silu(g) * u
    return a @ W2.T


def rel_err(W1, W2, yref):
    return float(((forward_out(W1, W2) - yref).norm() / yref.norm()).item())


yref = forward_out(gup, dn)
acts = ((torch.nn.functional.silu(X @ gup[:I].T) * (X @ gup[I:].T)).pow(2).sum(0))

res = {}

# (a) structured: keep top-KEEP dims, 3-bit, gate/up rows + down cols
score = acts
keep = torch.argsort(score, descending=True)[:KEEP].sort().values
W1s = torch.zeros_like(gup)
W2s = torch.zeros_like(dn)
W1s[keep] = q_rtn(gup[keep], 3)
W1s[keep + I] = q_rtn(gup[keep + I], 3)
W2s[:, keep] = q_rtn(dn[:, keep], 3)
res["structured_768d_3bit_1.286bpw"] = rel_err(W1s, W2s, yref)

# (b) 2:4 semi-structured by |w|*||x||, 1-bit survivors (1.0 bpw)
imp = gup.abs() * X.norm(dim=0).unsqueeze(0)          # (2I, H) crude but per-output consistent
def twofour(W, bits):
    o, d = W.shape
    Wg = W.view(o, d // 4, 4)
    idx = Wg.abs().argmax(-1, keepdim=True)
    mask = torch.zeros_like(Wg, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    # keep the two largest by |w|
    top2 = Wg.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(Wg, dtype=torch.bool)
    mask.scatter_(-1, top2, True)
    Wq = q_rtn(W, bits).view(o, d // 4, 4)
    return torch.where(mask, Wq, torch.zeros_like(Wq)).view(o, d)


for bits, tag in ((1, "2to4_1bit_1.0bpw"), (2, "2to4_2bit_1.5bpw")):
    W1x = twofour(gup, bits)
    W2x = twofour(dn, bits)
    res[tag] = rel_err(W1x, W2x, yref)

# (c) dense 2-bit all dims (2.0 bpw, over budget) for reference
res["dense_2bit_2.0bpw"] = rel_err(q_rtn(gup, 2), q_rtn(dn, 2), yref)

print(json.dumps(res, indent=1), flush=True)
json.dump(res, open("/home/boxd/sparse_vs_struct.json", "w"), indent=1)
