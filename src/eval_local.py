"""Self-contained evaluator for an artifact on the locked exam or the teach set.

This replaces the box-side `eval_sp.py` / `exam_one.py`, which were never committed.
The scoring rule here was validated against 4,080 recorded per-item verdicts in
results/exam_s1_perlayer.json and results/exam_mix1024.json (0 mismatches):

    abstain item -> correct iff NO tool call was emitted
    call item    -> correct iff the multiset of emitted function names equals
                    the multiset of golden target_names  (arguments are ignored)

Usage
-----
    # 40-item teach screen (either kind):
    python src/eval_local.py --artifact art_t1 --data exam/teach_bfcl.jsonl \
        --kind bfcl_multiple --limit 40 --out results/t1_call.json

    python src/eval_local.py --artifact art_t1 --data exam/teach_bfcl.jsonl \
        --kind bfcl_abstain --limit 40 --out results/t1_abs.json

    # full locked exam, with retention against the stored base run:
    python src/eval_local.py --artifact art_t1 --data exam/exam_bfcl.jsonl \
        --base results/base.json --out results/exam_t1.json

The full exam takes ~1.8 h on 8 CPU cores. Installing causal_conv1d makes it much faster.
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer as IE  # noqa: E402
from scoring import parse_calls, score  # noqa: E402

SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="artifact directory")
    ap.add_argument("--data", required=True, help="jsonl dataset (exam or teach)")
    ap.add_argument("--out", required=True, help="output json path")
    ap.add_argument("--kind", default="", help="optional kind filter")
    ap.add_argument("--limit", type=int, default=0, help="optional item cap (after kind filter)")
    ap.add_argument("--base", default="", help="base result json for retention calculation")
    ap.add_argument("--batch", type=int, default=8, help="generation batch size")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    t0 = time.time()
    items = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.kind:
        items = [r for r in items if r.get("kind") == args.kind]
    if args.limit:
        items = items[:args.limit]
    print(f"[{time.time()-t0:6.0f}s] {len(items)} items from {args.data}", flush=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{time.time()-t0:6.0f}s] loading artifact on {device}", flush=True)
    model, man = IE.load_model(args.artifact, device=device)
    tok = AutoTokenizer.from_pretrained(os.path.join(args.artifact, "tokenizer"))
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)
        for it in items]

    texts = [""] * len(items)
    with torch.no_grad():
        for s in range(0, len(items), args.batch):
            b = list(range(s, min(s + args.batch, len(items))))
            enc = tok([prompts[j] for j in b], return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
            pl = enc["input_ids"].shape[1]
            for k, j in enumerate(b):
                texts[j] = tok.decode(g[k, pl:], skip_special_tokens=False).split("<|im_end|>")[0]
            if s % (args.batch * 10) == 0:
                print(f"[{time.time()-t0:6.0f}s] {min(s + args.batch, len(items))}/{len(items)}",
                      flush=True)

    rows = []
    for it, txt in zip(items, texts):
        calls = parse_calls(txt)
        rows.append({"id": it["id"], "kind": it.get("kind"), "expected": it.get("expected_action"),
                     "ok": score(it, calls), "calls": calls, "text": txt[:2000]})
    del model

    by_kind = {}
    for r in rows:
        a, b = by_kind.get(r["kind"], (0, 0))
        by_kind[r["kind"]] = (a + int(r["ok"]), b + 1)
    total = sum(int(r["ok"]) for r in rows)
    summary = {
        "artifact": args.artifact,
        "total_bytes": man.get("total_bytes") if isinstance(man, dict) else None,
        "acc": {"overall": total / max(len(rows), 1),
                "by_kind": {k: [v[0], v[1]] for k, v in by_kind.items()}},
    }
    print(f"ACC {total}/{len(rows)} = {total/max(len(rows),1)*100:.1f}%", flush=True)
    for k, (a, b) in sorted(by_kind.items()):
        print(f"  {k}: {a}/{b} ({a/b*100:.1f}%)", flush=True)

    if args.base:
        base = json.load(open(args.base, encoding="utf-8"))
        base_rows = base["items"] if isinstance(base, dict) and "items" in base else base
        base_ok = {r["id"]: r["ok"] for r in base_rows}
        art_ok = {r["id"]: r["ok"] for r in rows}
        correct = [i for i in base_ok if base_ok[i] and i in art_ok]
        kept = sum(art_ok[i] for i in correct)
        summary["base_correct"] = len(correct)
        summary["retention_overall"] = kept / max(len(correct), 1)
        per = {}
        kind_by_id = {r["id"]: r.get("kind") for r in base_rows}
        for kind in sorted({kind_by_id.get(i) for i in correct}):
            idx = [i for i in correct if kind_by_id.get(i) == kind]
            per[kind or "unknown"] = {"kept": sum(art_ok[i] for i in idx), "of": len(idx)}
        summary["retention_by_kind"] = per
        print(f"RETENTION {kept}/{len(correct)} = {kept/max(len(correct),1)*100:.2f}%", flush=True)
        for k, v in per.items():
            print(f"  {k}: {v['kept']}/{v['of']} ({v['kept']/v['of']*100:.1f}%)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"summary": summary, "items": rows}, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {args.out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
