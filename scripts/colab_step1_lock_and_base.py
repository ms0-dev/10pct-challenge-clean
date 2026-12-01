"""Step 1 on Colab L4 GPU:
1. Build and SHA-256 lock the 2,400-item unseen commercial sentiment exam (exam_sentiment.jsonl):
   - 800 SST-2 validation (400 pos, 400 neg) [disjoint from SST-2 train used for calibration]
   - 800 IMDB test[500:]  (400 pos, 400 neg) [disjoint from IMDB train & 100-item dev probe]
   - 800 Amazon test[500:] (400 pos, 400 neg) [100% UNSEEN commercial product review source!]
   Total: 2,400 items (>=2,000), 1,200/class (>=300), 800 unseen-source (>=500).
2. Build disjoint feedback split (teach_sentiment.jsonl) from rotten_tomatoes test (100% disjoint from exam & train).
3. Write SHA-256 lock file LOCK_SENTIMENT.json BEFORE any model evaluation.
4. Evaluate fresh BASE FP16 LiquidAI/LFM2-8B-A1B (greedy free generation) on all 2,400 locked exam items (~90s on L4!).
"""
import gc, hashlib, json, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

# 1. Build 2,400-item locked exam (zero overlap with train or dev probe!)
sst_val = load_dataset("nyu-mll/glue", "sst2", split="validation")
imdb_te = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=42)
amz_te = load_dataset("fancyzhx/amazon_polarity", split="test").shuffle(seed=42)

exam_items = []
idx_counter = 0
for src_name, ds, text_col, lab_col, start_off, per_class in [
    ("sst2", sst_val, "sentence", "label", 0, 400),
    ("imdb", imdb_te, "text", "label", 500, 400),
    ("amazon_unseen", amz_te, "content", "label", 500, 400),
]:
    for c, lab in [(0, "negative"), (1, "positive")]:
        cnt = 0
        for r in ds.select(range(start_off, len(ds))):
            if r[lab_col] == c:
                exam_items.append({
                    "id": f"sent_{idx_counter:04d}",
                    "source": src_name,
                    "kind": lab,
                    "text": r[text_col][:500],
                    "expected": lab,
                })
                idx_counter += 1
                cnt += 1
                if cnt == per_class:
                    break

assert len(exam_items) == 2400, len(exam_items)
with open("/content/exam_sentiment.jsonl", "w", encoding="utf-8") as f:
    for it in exam_items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")

exam_sha = hashlib.sha256(open("/content/exam_sentiment.jsonl", "rb").read()).hexdigest()

# 2. Build disjoint feedback pool from rotten_tomatoes test (100% disjoint from exam and train!)
rt_te = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="test").shuffle(seed=13)
teach_items = []
for i, r in enumerate(rt_te.select(range(400))):
    lab = "positive" if r["label"] == 1 else "negative"
    teach_items.append({
        "id": f"rt_{i:04d}",
        "source": "rotten_tomatoes",
        "kind": lab,
        "text": r["text"][:500],
        "expected": lab,
    })
with open("/content/teach_sentiment.jsonl", "w", encoding="utf-8") as f:
    for it in teach_items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
teach_sha = hashlib.sha256(open("/content/teach_sentiment.jsonl", "rb").read()).hexdigest()

lock_info = {
    "task": "Commercial multi-source sentiment analysis (greedy free generation)",
    "base_model": "LiquidAI/LFM2-8B-A1B",
    "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "exam_file": "exam/exam_sentiment.jsonl",
    "exam_sha256": exam_sha,
    "exam_count": len(exam_items),
    "per_class": {"positive": 1200, "negative": 1200},
    "per_source": {"sst2": 800, "imdb": 800, "amazon_unseen": 800},
    "unseen_source_count": 800,
    "teach_file": "exam/teach_sentiment.jsonl",
    "teach_sha256": teach_sha,
    "teach_count": len(teach_items),
    "calibration_sources": "SST-2 train (256 unlabelled) + IMDB train (256 unlabelled); zero exam or Amazon items",
}
json.dump(lock_info, open("/content/LOCK_SENTIMENT.json", "w"), indent=2)
log(f"LOCKED exam_sentiment.jsonl ({len(exam_items)} items, sha256={exam_sha[:16]}...)")

# 3. Reload fresh BASE FP16 and evaluate all 2,400 locked exam items!
for _v in ["model", "moes", "m", "gup", "dn", "dla", "saved"]:
    if _v in globals():
        del globals()[_v]
gc.collect()
torch.cuda.empty_cache()

MID = "LiquidAI/LFM2-8B-A1B"
tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
log("Loaded fresh BASE FP16 on CUDA")

prompts = [tok.apply_chat_template(
    [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": it["text"]}],
    tokenize=False, add_generation_prompt=True) for it in exam_items]

base_rows = []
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
        base_rows.append({"id": it["id"], "kind": it["kind"], "source": it["source"], "ok": ok, "output": out_s})
    del inp, gen
    if (i + bs) % 480 == 0 or i + bs >= len(prompts):
        acc = sum(r["ok"] for r in base_rows) / len(base_rows) * 100
        log(f"  BASE {len(base_rows)}/2400 acc={acc:.2f}%")

json.dump({"rows": base_rows}, open("/content/base_sentiment.json", "w"))
tot_ok = sum(r["ok"] for r in base_rows)
log(f"BASE FP16 FINAL: {tot_ok}/2400 = {tot_ok/2400*100:.2f}%")
for cl in ["negative", "positive"]:
    sub = [r for r in base_rows if r["kind"] == cl]
    log(f"  Class {cl:10s}: {sum(r['ok'] for r in sub)}/{len(sub)} ({sum(r['ok'] for r in sub)/len(sub)*100:.2f}%)")
for src in ["sst2", "imdb", "amazon_unseen"]:
    sub = [r for r in base_rows if r["source"] == src]
    log(f"  Source {src:14s}: {sum(r['ok'] for r in sub)}/{len(sub)} ({sum(r['ok'] for r in sub)/len(sub)*100:.2f}%)")
