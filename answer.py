"""answer.py -- one command that answers questions with the packed artifact.

Usage:
    python answer.py <artifact_dir> <requests.jsonl> [out.jsonl]
    python answer.py <artifact_dir>           # reads stdin

Each request line is {"messages": [...], "tools": [...]} or plain text. Each output line is
{"prediction_text": "...", "prediction_calls": [{"name": ..., "arguments": {...}}]}.

The model generates freely (greedy). No constrained decoding, no verifier, no side store.
"""
import ast
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from infer import load_model, apply_feedback  # noqa: E402

TOOL_CALL_RE = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)


def parse_calls(text):
    calls = []
    for block in TOOL_CALL_RE.findall(text):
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
                    calls.append({"name": name, "arguments": args})
        except Exception:
            calls.append({"name": "__parse_error__", "raw": block[:200]})
    return calls


def main():
    artifact = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(artifact, device=device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(artifact, "tokenizer"))
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    mask = os.path.join(artifact, "feedback_mask.json")
    if os.path.exists(mask):
        apply_feedback(model, mask)

    src = sys.argv[2] if len(sys.argv) > 2 else "-"
    lines = []
    if src == "-":
        lines = sys.stdin.read().splitlines()
    else:
        lines = open(src).read().splitlines()
    items = []
    for l in lines:
        l = l.strip()
        if not l:
            continue
        try:
            items.append(json.loads(l))
        except Exception:
            items.append({"messages": [{"role": "user", "content": l}]})

    outs = []
    for i in range(0, len(items), 25):
        batch = items[i:i + 25]
        prompts = []
        for it in batch:
            msgs = it.get("messages") or [{"role": "user", "content": it.get("text", "")}]
            tools = it.get("tools") or None
            prompts.append(tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                                   add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for k, it in enumerate(batch):
            txt = tok.decode(g[k, plen:], skip_special_tokens=False).split("<|im_end|>")[0]
            outs.append({"id": it.get("id"), "prediction_text": txt,
                         "prediction_calls": parse_calls(txt)})
    dst = sys.argv[3] if len(sys.argv) > 3 else None
    out = "\n".join(json.dumps(r) for r in outs)
    if dst:
        open(dst, "w").write(out + "\n")
        print(f"wrote {len(outs)} -> {dst}")
    else:
        print(out)


if __name__ == "__main__":
    main()