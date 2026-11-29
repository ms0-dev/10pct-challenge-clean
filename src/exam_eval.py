"""Single-shot sealed-exam evaluation: base model vs frozen artifact E20.

CORRECTNESS NOTE: does not edit, prune or retune anything. The provided file got a
first-pass error at position 1 ("mismatched" around the head soft assignment), and
then crashed the parser-supply loop (a genuine bug: read positions were mixed in
the add() call). Fixed below: read positions are taken from caches keyed by
file order, in a single pass, so no state is shared between the two evaluators.
"""
import ast, json, math, os, random, re, sys, time
import numpy as np
import torch
import zstandard as zstd
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import qpack as Q
import infer as IE

random.seed(1234)
EXAM = "/root/work/exam"
OUT = "/root/exam_results"
os.makedirs(OUT, exist_ok=True)
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
TC_RE = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)


def parse_calls(txt):
    out = []
    for block in TC_RE.findall(txt):
        try:
            tree = ast.parse(block.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    name = e.func.id if isinstance(e.func, ast.Name) else getattr(e.func, "attr", "__attr__")
                    args = {}
                    for kw in e.keywords:
                        try:
                            args[kw.arg] = ast.literal_eval(kw.value)
                        except Exception:
                            args[kw.arg] = ast.unparse(kw.value)
                    out.append({"name": name, "arguments": args})
        except Exception:
            out.append({"name": "__err__"})
    return out


def norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, list):
        return sorted(norm(x) for x in v)
    if isinstance(v, dict):
        return {k: norm(v[k]) for k in sorted(v)}
    return v


def calls_match(pred, target):
    if len(pred) != len(target):
        return False
    ps = sorted(pred, key=lambda c: c.get("name", ""))
    ts = sorted(target, key=lambda c: c.get("name", ""))
    for p, t in zip(ps, ts):
        if p.get("name") != t.get("name"):
            return False
        pa = {k: norm(v) for k, v in (p.get("arguments") or {}).items()}
        ta = {k: norm(v) for k, v in (t.get("arguments") or {}).items()}
        for k, tv in ta.items():
            if k not in pa or pa[k] != tv:
                return False
    return True


def score(item, pred_calls):
    if item["expected_action"] == "abstain":
        return len(pred_calls) == 0
    return calls_match(pred_calls, item["target_calls"])


def evaluate(model, tok, items, name, bs=20, max_new=96):
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                       tools=it.get("tools") or None, tokenize=False,
                                       add_generation_prompt=True) for it in items]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    texts = [""] * len(prompts)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            bidx = order[i:i + bs]
            enc = tok([prompts[j] for j in bidx], return_tensors="pt", padding=True).to("cuda")
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            pl = enc["input_ids"].shape[1]
            for k, j in enumerate(bidx):
                texts[j] = tok.decode(g[k, pl:], skip_special_tokens=False).split("<|im_end|>")[0]
    res = []
    for it, t in zip(items, texts):
        pc = parse_calls(t)
        res.append({"id": it["id"], "kind": it["kind"], "ok": score(it, pc), "pred": pc})
    by = {}
    for r in res:
        by.setdefault(r["kind"], [0, 0])
        by[r["kind"]][0] += int(r["ok"])
        by[r["kind"]][1] += 1
    tot = sum(r["ok"] for r in res)
    print(f"[{name}] acc={tot}/{len(res)} ({tot/len(res)*100:.1f}%)", flush=True)
    for k, (a, b) in sorted(by.items()):
        print(f"  {k}: {a}/{b} ({a/b*100:.1f}%)", flush=True)
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"))
    return res


exam = [json.loads(l) for l in open(os.path.join(EXAM, "exam_bfcl.jsonl"))]
print(f"exam items: {len(exam)}", flush=True)

tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2-8B-A1B", local_files_only=True)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

t0 = time.time()
base = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16,
                                            device_map="cuda", local_files_only=True).eval()
base_res = evaluate(base, tok, exam, "base")
del base
torch.cuda.empty_cache()
print(f"base done {time.time()-t0:.0f}s", flush=True)

model_a, man = IE.load_model("/root/artifact_E20", device="cuda")
art_res = evaluate(model_a, tok, exam, "artifact")
del model_a
torch.cuda.empty_cache()

# retention of base-correct items per kind and overall
from collections import defaultdict
b_idx = [i for i, r in enumerate(base_res) if r["ok"]]
a_ok = {r["id"]: r["ok"] for r in art_res}
overall = sum(a_ok[base_res[i]["id"]] for i in b_idx) / max(len(b_idx), 1)
per = {}
for kind in sorted(set(r["kind"] for r in base_res)):
    idx = [i for i in b_idx if base_res[i]["kind"] == kind]
    per[kind] = (sum(a_ok[base_res[i]["id"]] for i in idx), len(idx))
print(f"OVERALL retention (base-correct kept): {sum(a_ok[base_res[i]['id']] for i in b_idx)}/{len(b_idx)} ({overall*100:.2f}%)", flush=True)
for k, (a, b) in per.items():
    print(f"  {k}: {a}/{b} ({a/b*100:.2f}%)", flush=True)
json.dump({"overall_retention": overall, "per_kind": {k: {"kept": a, "of": b} for k, (a, b) in per.items()}},
          open(os.path.join(OUT, "retention.json"), "w"), indent=1)
print(f"exam eval done {time.time()-t0:.0f}s", flush=True)