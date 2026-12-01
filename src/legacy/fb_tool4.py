"""fb_tool.py -- tool-aware feedback: attribute channels by the log-odds between the CORRECT and the
EMITTED tool-name token, and prune only existing channel indices.

feedback.py judges the first token only (call vs text), which is blind to the wrong-tool-name errors
that are 81% of this artifact's teach failures. This mechanism looks at the token where the emitted
tool name diverges from the correct one and attributes each active expert channel's contribution to
that logit difference through the tied head:

    contribution(e, j) = a_{e,j} * ( down[e][:, j] . (w_correct - w_wrong) )

with a_{e,j} the post-activation value of channel j of expert e on that token. Channels with the most
negative contribution push the wrong name over the right one; they are zeroed (existing indices
only, no fitted values).

usage: fb_tool.py ARTIFACT ann.json locked.json out.json
"""
import ast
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
sys.path.insert(0, ART)
import infer as IE  # noqa: E402

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
TC = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)
PRUNE_PER_LAYER = 60
t0 = 0


def parse(txt):
    names = []
    for b in TC.findall(txt):
        try:
            tree = ast.parse(b.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    names.append(e.func.id if isinstance(e.func, ast.Name)
                                 else getattr(e.func, "attr", "__attr__"))
        except Exception:
            pass
    return names


tok = AutoTokenizer.from_pretrained(os.path.join(ART, "tokenizer"))
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model, man = IE.load_model(ART, device="cpu")
W_U = model.lm_head.weight.float()
E = model.model.layers[2].feed_forward.experts.gate_up_proj.shape[0]
I = model.model.layers[2].feed_forward.experts.down_proj.shape[2]
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers)
        if hasattr(l.feed_forward, "experts")][-4:]


def prompt(it):
    return tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                   tools=it.get("tools") or None, tokenize=False,
                                   add_generation_prompt=True)


def gen(it):
    enc = tok(prompt(it), return_tensors="pt")
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=96, do_sample=False,
                           pad_token_id=tok.pad_token_id)
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)


def attribute(it, emitted, correct):
    """Return {layer: {expert: tensor of channel contributions}} at the divergence token."""
    # find first diverging character between the emitted and the correct tool name
    n = 0
    while n < min(len(emitted), len(correct)) and emitted[n] == correct[n]:
        n += 1
    if n == len(correct):
        return None
    head_txt = prompt(it) + "<|tool_call_start|>[" + emitted[:n]
    ids = tok(head_txt, return_tensors="pt")
    t_corr_l = tok(correct[n:], add_special_tokens=False)["input_ids"]
    t_wrong_l = tok(emitted[n:], add_special_tokens=False)["input_ids"]
    if not t_corr_l or not t_wrong_l:
        return None
    t_corr, t_wrong = t_corr_l[0], t_wrong_l[0]
    if t_corr == t_wrong:
        return None
    d = (W_U[t_corr] - W_U[t_wrong])
    out = {}
    with torch.no_grad():
        for li, moe in moes:
            captured = {}

            def hook(mod, args, kwargs=None, moe=moe, li=li, captured=captured):
                x = (args[0] if args else kwargs["hidden_states"])[0, -1]
                with torch.no_grad():
                    _, rw, se = moe.gate(x.unsqueeze(0), moe.expert_bias)
                    gup = moe.experts.gate_up_proj
                    dn = moe.experts.down_proj
                    contrib = torch.zeros(E, I)
                    for j in range(se.shape[1]):
                        e = int(se[0, j])
                        g = gup[e, :I, :].float() @ x.float()
                        u = gup[e, I:, :].float() @ x.float()
                        a = (torch.nn.functional.silu(g) * u) * float(rw[0, j])
                        proj = (dn[e].float().T @ d)
                        contrib[e] += a * proj
                    captured[li] = (se[0].tolist(), contrib)
                return None

            h = moe.register_forward_pre_hook(hook, with_kwargs=True)
            model(**ids, use_cache=False)
            h.remove()
            if li in captured:
                out[li] = captured[li]
    return out


def build_mask(ann, flip=False):
    acc = {li: torch.zeros(E, I) for li, _ in moes}
    n = 0
    for it in ann:
        emitted = parse(gen(it))
        tgt = it.get("target_names") or []
        if not tgt:
            continue
        correct = tgt[0]
        wrong = emitted[0] if emitted else ""
        if not wrong or wrong == correct:
            continue
        if flip:                      # shuffled control: attribute the reverse direction
            correct, wrong = wrong, correct
        a = attribute(it, wrong, correct)
        if not a:
            continue
        for li, (sel, contrib) in a.items():
            acc[li] += contrib
        n += 1
    print(f"  attributed {n} items", flush=True)
    mask = {"channels": {}, "operator": {}}
    for li, _ in moes:
        v = acc[li]
        flat = v.view(-1)
        k = min(PRUNE_PER_LAYER, int((flat < 0).sum()))
        if k <= 0:
            continue
        idx = torch.topk(-flat, k).indices
        per = {}
        for f in idx.tolist():
            e, c = divmod(f, I)
            per.setdefault(str(e), []).append(int(c))
        mask["channels"][str(li)] = per
    return mask, n


def eval_with(m, tag):
    ok = 0
    for it in LOCK:
        enc = tok(prompt(it), return_tensors="pt")
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=96, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        pred = parse(txt)
        if pred and pred[0] == (it.get("target_names") or [""])[0]:
            ok += 1
    print(f"  {tag}: {ok}/{len(LOCK)}", flush=True)
    return ok


def _apply(m, mask):
    with torch.no_grad():
        for li_s, chans in mask["channels"].items():
            li = int(li_s)
            gup = m.model.layers[li].feed_forward.experts.gate_up_proj.data
            dn = m.model.layers[li].feed_forward.experts.down_proj.data
            for e_s, cols in chans.items():
                e = int(e_s)
                idx = torch.tensor(cols, dtype=torch.long)
                gup[e, idx, :] = 0
                gup[e, idx + I, :] = 0
                dn[e, :, idx] = 0


masks, counts = {}, {}
for cond, flip in (("real", False), ("shuffled", True)):
    p = f"/home/boxd/mask_{cond}.json"
    if os.path.exists(p):
        masks[cond] = json.load(open(p))
        counts[cond] = -1
        print(f"{cond}: mask loaded from disk", flush=True)
        continue
    masks[cond], counts[cond] = build_mask(ANN, flip=flip)
    json.dump(masks[cond], open(p, "w"))
    print(f"{cond} mask built from {counts[cond]} items", flush=True)

del model
del moes
import gc
gc.collect()

res = {}
for cond in ("real", "shuffled", "empty"):
    p = f"/home/boxd/mask_{cond}.json"
    m2, _ = IE.load_model(ART, device="cpu")
    if cond != "empty" and os.path.exists(p):
        _apply(m2, json.load(open(p)))
    ok = eval_with(m2, cond)
    res[cond] = {"items": counts.get(cond, 0), "locked_correct": ok, "of": len(LOCK)}
    del m2
    gc.collect()
    json.dump(res, open(OUT, "w"), indent=1)

print("RESULT " + json.dumps(res), flush=True)
print("MARGIN real-shuffled =", res["real"]["locked_correct"] - res["shuffled"]["locked_correct"],
      flush=True)
