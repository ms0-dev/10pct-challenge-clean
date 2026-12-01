"""razor_sel.py -- RAZOR-style reconstruction-based expert selection, training-free.

For every token and every expert e that is selected, compute the layer output with the full top-k
mixture and with e deleted (survivor renormalisation, which is exactly what a K-row gate does), and
record ||y_without_e - y||^2. Aggregate by conditional RMS over the tokens where e fired, which is
the quantity RAZOR uses to rank deletion damage. Select the K lowest-damage experts per layer.

Then mask to that set via expert_bias and read the usual 8 probes, to compare against the
router-mass selection (5/8 calls at bf16, 20 of 32) and the shipped dimension-sparse artifact.
"""
import ast
import json
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
TC = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)
TOOL_START = 10
K = 20
OUT = "/home/boxd/razor_sel.json"
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def parse_calls(txt):
    out = []
    for b in TC.findall(txt):
        try:
            tree = ast.parse(b.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    out.append({"name": e.func.id if isinstance(e.func, ast.Name)
                                else getattr(e.func, "attr", "__attr__")})
        except Exception:
            out.append({"name": "__err__"})
    return out


tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2-8B-A1B")
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl")]
call_items = [r for r in teach if r["expected_action"] == "call"][:6]
probe = call_items[:8]
P = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                             tools=it.get("tools") or None, tokenize=False,
                             add_generation_prompt=True) for it in call_items]

model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True).eval()
log("base loaded")
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers)
        if hasattr(l.feed_forward, "experts")]
E = 32
I = moes[0][1].experts.down_proj.shape[2]
dmg_sum = {li: torch.zeros(E, dtype=torch.float64) for li, _ in moes}
dmg_n = {li: torch.zeros(E, dtype=torch.float64) for li, _ in moes}


def make_hook(li, m):
    def _h(mod, args, kwargs=None):
        x = args[0] if args else kwargs["hidden_states"]
        xf = x.reshape(-1, x.shape[-1])
        with torch.no_grad():
            _, rw, se = m.gate(xf, m.expert_bias)
            gup = m.experts.gate_up_proj
            dn = m.experts.down_proj
            for t in range(0, xf.shape[0], 256):
                xb = xf[t:t + 32].float()
                w = rw[t:t + 32].float()
                s = se[t:t + 32]
                T = xb.shape[0]
                outs = []
                for j in range(s.shape[1]):
                    e = s[:, j]
                    oj = torch.zeros(T, dn.shape[1])
                    for eu in torch.unique(e).tolist():
                        rows = torch.nonzero(e == eu, as_tuple=True)[0]
                        X = xb[rows]
                        g = X @ gup[eu, :I, :].float().T
                        u = X @ gup[eu, I:, :].float().T
                        a = torch.nn.functional.silu(g) * u
                        oj[rows] = a @ dn[eu].float().T
                    outs.append((e, oj))
                y = torch.zeros(T, dn.shape[1])
                for j in range(len(outs)):
                    y = y + w[:, j:j + 1] * outs[j][1]
                for j, (e, oj) in enumerate(outs):
                    wj = w[:, j:j + 1]
                    y_wo = (y - wj * oj) / (1.0 - wj).clamp_min(1e-3)
                    d = (y_wo - y).pow(2).sum(1).double()
                    dmg_sum[li].index_add_(0, e.long(), d)
                    dmg_n[li].index_add_(0, e.long(), torch.ones_like(d))
    return _h


hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for p in P:
        model(**tok(p, return_tensors="pt"))
for h in hooks:
    h.remove()
log("RAZOR damage captured")

rms = {li: (dmg_sum[li] / dmg_n[li].clamp_min(1)).sqrt() for li, _ in moes}
keep = {li: torch.argsort(rms[li])[:K].tolist() for li, _ in moes}
log("selected by lowest conditional-RMS damage")

with torch.no_grad():
    for li, m in moes:
        b = m.expert_bias.detach().clone()
        drop = torch.ones(E, dtype=torch.bool)
        drop[torch.tensor(keep[li])] = False
        b[drop] = -1e9
        m.expert_bias.copy_(b)

ranks, logits, calls = [], [], 0
with torch.no_grad():
    for it in probe:
        p = tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                    tools=it.get("tools") or None, tokenize=False,
                                    add_generation_prompt=True)
        lg = model(**tok(p, return_tensors="pt")).logits[0, -1].float()
        ranks.append(int((torch.argsort(lg, descending=True) == TOOL_START).nonzero()[0, 0]))
        logits.append(round(float(lg[TOOL_START]), 2))
        enc = tok(p, return_tensors="pt")
        g = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        if parse_calls(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)):
            calls += 1

log(f"[RAZOR k={K} bf16] ranks={ranks} logits={logits} calls={calls}/{len(probe)}")
json.dump({"K": K, "ranks": ranks, "logits": logits, "calls": calls, "of": len(probe),
           "keep": {str(k): v for k, v in keep.items()},
           "rms": {str(k): rms[k].tolist() for k, _ in moes}},
          open(OUT, "w"), indent=1)
log("written " + OUT)
