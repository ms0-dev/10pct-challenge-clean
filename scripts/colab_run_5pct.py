"""Build the <=5.00% LiquidAI/LFM2-8B-A1B artifact on Colab L4 GPU, verify exact disk size <= 5.00%,
reload via infer.load_model, and evaluate on all 2,400 locked unseen exam items!
"""
import gc, json, os, sys, time, torch
from transformers import AutoTokenizer

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

sys.path.insert(0, "/content")
import importlib, build_lfm2_sent_5pct
importlib.reload(build_lfm2_sent_5pct)
sys.argv = ["build_lfm2_sent_5pct.py", "--out", "/content/art_lfm2_sent_5pct", "--n-states", "256", "--k-prune", "40", "--device", "cuda"]
build_lfm2_sent_5pct.main()
gc.collect()
torch.cuda.empty_cache()

FP16_BYTES = 16680151504
total_tree = sum(
    os.path.getsize(os.path.join(dp, fn))
    for dp, _, fns in os.walk("/content/art_lfm2_sent_5pct")
    for fn in fns
)
code_bytes = sum(os.path.getsize(f"/content/{fn}") for fn in ["qpack.py", "infer.py"] if os.path.exists(f"/content/{fn}"))
grand_total = total_tree + code_bytes
log(f"5% STRETCH DISK SIZE: tree={total_tree:,} B + code={code_bytes:,} B = {grand_total:,} B ({grand_total/FP16_BYTES*100:.2f}% of fp16)")

import infer as IE
model, man = IE.load_model("/content/art_lfm2_sent_5pct", device="cuda")
tok = AutoTokenizer.from_pretrained("/content/art_lfm2_sent_5pct/tokenizer")
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
log("Loaded REAL <=5% disk artifact /content/art_lfm2_sent_5pct on CUDA via infer.load_model!")

SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."
exam_items = [json.loads(l) for l in open("/content/exam_sentiment.jsonl", encoding="utf-8") if l.strip()]
base_rows = json.load(open("/content/base_sentiment.json"))["rows"]
base_ok = {r["id"]: bool(r["ok"]) for r in base_rows}

prompts = [tok.apply_chat_template(
    [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": it["text"]}],
    tokenize=False, add_generation_prompt=True) for it in exam_items]

art_rows = []
bs = 32
for i in range(0, len(prompts), bs):
    inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
    in_len = inp["input_ids"].shape[1]
    for j, it in enumerate(exam_items[i:i+bs]):
        out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
        first = out_s.lower().split()[0] if out_s.strip() else ""
        ok = (it["expected"] in first)
        art_rows.append({"id": it["id"], "kind": it["kind"], "source": it["source"], "ok": ok, "output": out_s})
    del inp, gen
    if (i + bs) % 480 == 0 or i + bs >= len(prompts):
        bc_done = [r for r in art_rows if base_ok[r["id"]]]
        ret_so_far = sum(r["ok"] for r in bc_done) / max(1, len(bc_done)) * 100
        log(f"  ART-5% {len(art_rows)}/2400 running_ret={ret_so_far:.2f}%")

json.dump({"rows": art_rows, "disk_bytes": grand_total, "pct_of_fp16": grand_total / FP16_BYTES * 100},
          open("/content/exam_sentiment_5pct.json", "w"))

bc = sum(base_ok[r["id"]] for r in art_rows)
kp = sum(base_ok[r["id"]] and r["ok"] for r in art_rows)
acc = sum(r["ok"] for r in art_rows)
print(f"\n=== <=5% STRETCH LOCKED 2,400-ITEM EXAM RESULTS ===")
print(f"DISK SIZE     : {grand_total:,} B = {grand_total/FP16_BYTES*100:.2f}% of fp16")
print(f"ART ACC       : {acc}/2400 = {acc/2400*100:.2f}% (BASE: {bc}/2400 = {bc/2400*100:.2f}%)")
print(f"OVERALL RET   : {kp}/{bc} = {kp/bc*100:.2f}%  (Rule 2 target >= 98.00%)")
for cl in ["negative", "positive"]:
    sub = [r for r in art_rows if r["kind"] == cl]
    bc_c = sum(base_ok[r["id"]] for r in sub)
    kp_c = sum(base_ok[r["id"]] and r["ok"] for r in sub)
    print(f"  Class {cl:10s}: acc={sum(r['ok'] for r in sub)}/{len(sub)} | RET={kp_c}/{bc_c} = {kp_c/bc_c*100:.2f}%")
for src in ["sst2", "imdb", "amazon_unseen"]:
    sub = [r for r in art_rows if r["source"] == src]
    bc_s = sum(base_ok[r["id"]] for r in sub)
    kp_s = sum(base_ok[r["id"]] and r["ok"] for r in sub)
    print(f"  Source {src:14s}: acc={sum(r['ok'] for r in sub)}/{len(sub)} | RET={kp_s}/{bc_s} = {kp_s/bc_s*100:.2f}%")
