"""fb_seap_heads.py -- SEAP's attention-head half, combined with the expert-neuron prune.

Head score, as specified: for each attention head h in layer l,

    score(l, h) = sum_over_annotated_tokens || head_output_h(t) ||^2  *  || out_proj[:, slice_h] ||_1

where head_output_h is the slice of the concatenated attention output feeding out_proj. The
lowest-scoring heads are zeroed structurally: rows [h*64:(h+1)*64] of q_proj and the matching columns
of out_proj (existing indices only — no fitted values). Expert channels are pruned by the same SEAP
score as before, so the two halves act together.

Controls: shuffled = random heads of the same count plus a random expert-channel set; empty = no mask.

usage: fb_seap_heads.py ARTIFACT ann.json locked.json out.json [heads_per_layer] [channels_per_layer]
"""
import ast
import gc
import json
import os
import re
import sys

import torch
from transformers import AutoTokenizer

ART = sys.argv[1]
ANN = json.load(open(sys.argv[2]))
LOCK = json.load(open(sys.argv[3]))
OUT = sys.argv[4]
HPL = int(sys.argv[5]) if len(sys.argv) > 5 else 8
CPL = int(sys.argv[6]) if len(sys.argv) > 6 else 60
sys.path.insert(0, ART)
import infer as IE  # noqa: E402

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
TC = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)


def parse(txt):
    out = []
    for b in TC.findall(txt):
        try:
            tree = ast.parse(b.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    out.append(e.func.id if isinstance(e.func, ast.Name)
                               else getattr(e.func, "attr", "__attr__"))
        except Exception:
            pass
    return out


def prompt(it):
    return tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                   tools=it.get("tools") or None, tokenize=False,
                                   add_generation_prompt=True)


tok = AutoTokenizer.from_pretrained(os.path.join(ART, "tokenizer"))
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

model, _ = IE.load_model(ART, device="cpu")
E = model.model.layers[2].feed_forward.experts.gate_up_proj.shape[0]
I = model.model.layers[2].feed_forward.experts.down_proj.shape[2]
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers)
        if hasattr(l.feed_forward, "experts")]
attn = [(li, l) for li, l in enumerate(model.model.layers) if getattr(l, "is_attention_layer", False)]
HD = model.model.layers[attn[0][0]].self_attn.out_proj.weight.shape[0] // \
    (model.config.num_attention_heads or 32)
NH = (model.config.num_attention_heads or 32)
print(f"{len(attn)} attention layers, {NH} heads, head_dim {HD}", flush=True)

energy = {li: torch.zeros(E, I) for li, _ in moes}
head_energy = {li: torch.zeros(NH) for li, _ in attn}

for it in ANN:
    ids = tok(prompt(it), return_tensors="pt")
    hooks = []
    for li, moe in moes:
        def h_moe(mod, args, kwargs=None, moe=moe, li=li):
            x = (args[0] if args else kwargs["hidden_states"]).reshape(-1, 2048)
            with torch.no_grad():
                _, rw, se = moe.gate(x, moe.expert_bias)
                gup = moe.experts.gate_up_proj
                for jj in range(se.shape[1]):
                    for e in torch.unique(se[:, jj]).tolist():
                        rows = torch.nonzero(se[:, jj] == e, as_tuple=True)[0]
                        Xe = x[rows].float()
                        g = Xe @ gup[e, :I, :].float().T
                        u = Xe @ gup[e, I:, :].float().T
                        a = torch.nn.functional.silu(g) * u
                        w = rw[rows, jj].float().unsqueeze(-1)
                        energy[li][e] += (a.pow(2) * w).sum(0).cpu()
            return None
        hooks.append(moe.register_forward_pre_hook(h_moe, with_kwargs=True))
    for li, layer in attn:
        def h_attn(mod, args, kwargs=None, li=li):
            x = (args[0] if args else kwargs["input"]).reshape(-1, NH * HD)
            with torch.no_grad():
                e = x.float().pow(2).view(-1, NH, HD).sum(2).sum(0).cpu()
                head_energy[li] += e
            return None
        hooks.append(layer.self_attn.out_proj.register_forward_pre_hook(h_attn, with_kwargs=True))
    with torch.no_grad():
        model(**ids)
    for h in hooks:
        h.remove()
print("energy accumulated", flush=True)

score = {}
for li, moe in moes:
    dn = moe.experts.down_proj.data.float()
    score[li] = energy[li] * dn.abs().sum(1)

head_score = {}
for li, layer in attn:
    w1 = layer.self_attn.out_proj.weight.data.float().abs()
    per_head = w1.view(w1.shape[0], NH, HD).sum(2).sum(0)      # (NH,)
    head_score[li] = head_energy[li] * per_head

layer_ids = [li for li, _ in moes]
attn_ids = [li for li, _ in attn]
del model, moes, attn
gc.collect()


def build(kind):
    m = {"channels": {}, "heads": {}}
    g = torch.Generator().manual_seed(11)
    for li in layer_ids:
        s = score[li]
        if kind == "real":
            idx = torch.topk(-s.view(-1), min(CPL, s.numel())).indices
        else:
            idx = torch.randperm(s.numel(), generator=g)[:min(CPL, s.numel())]
        per = {}
        for f in idx.tolist():
            e, c = divmod(f, I)
            per.setdefault(str(e), []).append(int(c))
        m["channels"][str(li)] = per
    for li in attn_ids:
        s = head_score[li]
        if kind == "real":
            hs = torch.topk(-s, min(HPL, NH)).indices.tolist()
        else:
            hs = torch.randperm(NH, generator=g)[:min(HPL, NH)].tolist()
        m["heads"][str(li)] = hs
    return m


def apply(md, net):
    with torch.no_grad():
        for li_s, chans in md["channels"].items():
            li = int(li_s)
            gup = net.model.layers[li].feed_forward.experts.gate_up_proj.data
            dn = net.model.layers[li].feed_forward.experts.down_proj.data
            for e_s, cols in chans.items():
                e = int(e_s)
                idx = torch.tensor(cols, dtype=torch.long)
                gup[e, idx, :] = 0
                gup[e, idx + I, :] = 0
                dn[e, :, idx] = 0
        for li_s, heads in md["heads"].items():
            li = int(li_s)
            sa = net.model.layers[li].self_attn
            for h in heads:
                r = torch.arange(h * HD, (h + 1) * HD)
                sa.q_proj.weight.data[r, :] = 0
                sa.out_proj.weight.data[:, r] = 0


res = {}
for cond in ("real", "shuffled", "empty"):
    net, _ = IE.load_model(ART, device="cpu")
    if cond != "empty":
        apply(build(cond), net)
    ok = 0
    for it in LOCK:
        enc = tok(prompt(it), return_tensors="pt")
        with torch.no_grad():
            gg = net.generate(**enc, max_new_tokens=96, do_sample=False,
                              pad_token_id=tok.pad_token_id)
        txt = tok.decode(gg[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        p = parse(txt)
        if p and p[0] == (it.get("target_names") or [""])[0]:
            ok += 1
    res[cond] = {"locked_correct": ok, "of": len(LOCK)}
    print(f"{cond}: {ok}/{len(LOCK)}", flush=True)
    del net
    gc.collect()
    json.dump(res, open(OUT, "w"), indent=1)

print("RESULT " + json.dumps(res), flush=True)
print("MARGIN real-shuffled =", res["real"]["locked_correct"] - res["shuffled"]["locked_correct"],
      flush=True)
