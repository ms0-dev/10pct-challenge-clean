"""fb_seap.py -- SEAP-style task-specific structured pruning (training-free), as a feedback mechanism.

SEAP (AAAI 2026) scores units by activation energy times weight magnitude and prunes the lowest,
with the score for a Wanda-style variant being ||h||^2_2 * ||w||_1. Here each expert neuron channel
j of expert e is scored on the annotated items' own tokens:

    score(e, j) = sum_over_tokens( a_{e,j}^2 ) * || down[e][:, j] ||_1

and the lowest-scoring channels are zeroed (existing indices only, no fitted values).

Controls: a random channel set of identical size ("shuffled"), and no mask ("empty").

usage: fb_seap.py ARTIFACT ann.json locked.json out.json [channels_per_layer]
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
CPL = int(sys.argv[5]) if len(sys.argv) > 5 else 60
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


tok = AutoTokenizer.from_pretrained(os.path.join(ART, "tokenizer"))
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model, _ = IE.load_model(ART, device="cpu")
E = model.model.layers[2].feed_forward.experts.gate_up_proj.shape[0]
I = model.model.layers[2].feed_forward.experts.down_proj.shape[2]
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers)
        if hasattr(l.feed_forward, "experts")]


def prompt(it):
    return tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                   tools=it.get("tools") or None, tokenize=False,
                                   add_generation_prompt=True)


energy = {li: torch.zeros(E, I) for li, _ in moes}
for it in ANN:
    ids = tok(prompt(it), return_tensors="pt")
    hooks = []
    for li, moe in moes:
        def hook(mod, args, kwargs=None, moe=moe, li=li):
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
        hooks.append(moe.register_forward_pre_hook(hook, with_kwargs=True))
    with torch.no_grad():
        model(**ids)
    for h in hooks:
        h.remove()
print("energy accumulated over", len(ANN), "annotations", flush=True)

# SEAP score: activation energy x L1 norm of the channel's output weights
score = {}
layer_ids = [li for li, _ in moes]
for li, moe in moes:
    dn = moe.experts.down_proj.data.float()             # (E, H, I)
    w1 = dn.abs().sum(1)                                # (E, I)
    score[li] = energy[li] * w1
del model
del moes
gc.collect()


def mask_lowest(kind):
    m = {"channels": {}, "operator": {}}
    g = torch.Generator().manual_seed(7)
    for li in layer_ids:
        s = score[li]
        if kind == "real":
            flat = s.view(-1)
            k = min(CPL, flat.numel())
            idx = torch.topk(-flat, k).indices
        else:
            idx = torch.randperm(s.numel(), generator=g)[:min(CPL, s.numel())]
        per = {}
        for f in idx.tolist():
            e, c = divmod(f, I)
            per.setdefault(str(e), []).append(int(c))
        m["channels"][str(li)] = per
    return m


def apply(m):
    with torch.no_grad():
        for li_s, chans in m["channels"].items():
            li = int(li_s)
            gup = model2.model.layers[li].feed_forward.experts.gate_up_proj.data
            dn = model2.model.layers[li].feed_forward.experts.down_proj.data
            for e_s, cols in chans.items():
                e = int(e_s)
                idx = torch.tensor(cols, dtype=torch.long)
                gup[e, idx, :] = 0
                gup[e, idx + I, :] = 0
                dn[e, :, idx] = 0


res = {}
for cond in ("real", "shuffled", "empty"):
    model2, _ = IE.load_model(ART, device="cpu")
    if cond != "empty":
        apply(mask_lowest(cond))
    ok = 0
    for it in LOCK:
        enc = tok(prompt(it), return_tensors="pt")
        with torch.no_grad():
            gg = model2.generate(**enc, max_new_tokens=96, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        txt = tok.decode(gg[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        p = parse(txt)
        if p and p[0] == (it.get("target_names") or [""])[0]:
            ok += 1
    res[cond] = {"locked_correct": ok, "of": len(LOCK)}
    print(f"{cond}: {ok}/{len(LOCK)}", flush=True)
    del model2
    gc.collect()
    json.dump(res, open(OUT, "w"), indent=1)

print("RESULT " + json.dumps(res), flush=True)
print("MARGIN real-shuffled =", res["real"]["locked_correct"] - res["shuffled"]["locked_correct"],
      flush=True)
