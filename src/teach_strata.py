"""teach_strata.py -- what do the shipped artifact's failures on teach items look like?

Runs the shipped 1024-dim mixed artifact over all 100 bfcl_multiple teach items and classifies each
failure by *shape*, so a narrow recurring stratum can be picked for the rules 5-6 experiment:
  - partial  : emitted fewer calls than the item needs (must-call with N targets)
  - jsonbody : emitted a JSON object instead of the [func(args)] syntax
  - wrongname: right number of calls, wrong tool names
  - noargs   : parse error inside an otherwise present call block
"""
import ast
import json
import os
import re
import sys
import time

import torch
from transformers import AutoTokenizer

ART = "/home/boxd/art_mix1024"
sys.path.insert(0, ART)
import infer as IE  # noqa: E402

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
TC = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)
OUT = "/home/boxd/teach_strata.json"
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def parse(txt):
    blocks = TC.findall(txt)
    calls, err = [], False
    for b in blocks:
        try:
            tree = ast.parse(b.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    calls.append(e.func.id if isinstance(e.func, ast.Name)
                                 else getattr(e.func, "attr", "__attr__"))
                else:
                    err = True
        except Exception:
            err = True
    return calls, err, len(blocks)


tok = AutoTokenizer.from_pretrained(os.path.join(ART, "tokenizer"))
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl")]
items = [r for r in teach if r["kind"] == "bfcl_multiple"]
log(f"{len(items)} multiple teach items")

m, _ = IE.load_model(ART, device="cpu")
P = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                             tools=it.get("tools") or None, tokenize=False,
                             add_generation_prompt=True) for it in items]
texts = [""] * len(P)
BS = 8
with torch.no_grad():
    for s in range(0, len(P), BS):
        b = list(range(s, min(s + BS, len(P))))
        enc = tok([P[j] for j in b], return_tensors="pt", padding=True)
        g = m.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        pl = enc["input_ids"].shape[1]
        for k, j in enumerate(b):
            texts[j] = tok.decode(g[k, pl:], skip_special_tokens=False).split("<|im_end|>")[0]
        log(f"  {min(s+BS, len(P))}/{len(P)}")

rows = []
for it, t in zip(items, texts):
    calls, err, nblk = parse(t)
    tgt = it.get("target_names") or []
    ok = sorted(calls) == sorted(tgt)
    low = t.lower()
    stratum = None
    if not ok:
        if '{"' in low or '"type"' in low or t.count("{") > 0:
            stratum = "jsonbody"
        elif len(calls) < len(tgt):
            stratum = "partial"
        elif err:
            stratum = "noargs"
        elif len(calls) == len(tgt):
            stratum = "wrongname"
        else:
            stratum = "other"
    rows.append({"id": it["id"], "ok": ok, "n_calls": len(calls), "n_target": len(tgt),
                 "stratum": stratum, "calls": calls, "target": tgt, "text": t[:400]})

from collections import Counter
c = Counter(r["stratum"] for r in rows)
log("strata: " + json.dumps({str(k): v for k, v in c.items()}))
log(f"correct: {sum(r['ok'] for r in rows)}/{len(rows)}")
json.dump(rows, open(OUT, "w"), indent=1)
log("written " + OUT)
