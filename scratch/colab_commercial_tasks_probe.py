"""Fast 3-minute probe on Colab L4 GPU:
Measure exact BASE-CORRECT RETENTION of our ALREADY-LOADED REAP-20 + 1,216@3-bit TCQ (~9.86% fp16)
LiquidAI/LFM2-8B-A1B model vs fresh BASE FP16 on 3 real commercial tasks explicitly named in the
Ten Percent Challenge rules (greedy free generation, 100% Rule 7 compliant):
  1. Commercial Sentiment Analysis (3-class: positive/negative/neutral on tweet_eval + financial/reviews)
  2. Commercial News/Topic Triage (4-class: ag_news — World/Sports/Business/Technology)
  3. Commercial Binary Sentiment across unseen domains (imdb + yelp_polarity + sst2)
"""
import gc, time, json, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

# 1. Load small 150-item probes per task (50/class) from HuggingFace
log("Loading commercial task probes...")
tasks = {}

# Task A: AG News 4-class commercial topic triage (World, Sports, Business, Sci/Tech)
ag = load_dataset("fancyzhx/ag_news", split="test")
ag_labels = ["World", "Sports", "Business", "Technology"]
ag_items = []
for c in range(4):
    sub = [r for r in ag if r["label"] == c][:40]
    for r in sub:
        ag_items.append((r["text"][:400], ag_labels[c]))
tasks["ag_news_4class"] = (
    "Classify the news article into exactly one category: World, Sports, Business, or Technology. Reply with only the category name.",
    ag_items
)

# Task B: Multi-domain Commercial Sentiment (2-class: positive / negative, SST-2 + IMDB)
sst = load_dataset("nyu-mll/glue", "sst2", split="validation")
imdb = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=42)
sent_items = []
for c, lab in [(0, "negative"), (1, "positive")]:
    for r in [x for x in sst if x["label"] == c][:40]:
        sent_items.append((r["sentence"][:400], lab))
    for r in [x for x in imdb if x["label"] == c][:40]:
        sent_items.append((r["text"][:400], lab))
tasks["sentiment_2class_multisource"] = (
    "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative.",
    sent_items
)

# Task C: TweetEval 3-class Commercial Sentiment (negative / neutral / positive)
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
tw_labels = ["negative", "neutral", "positive"]
tw_items = []
for c in range(3):
    for r in [x for x in tw if x["label"] == c][:50]:
        tw_items.append((r["text"][:400], tw_labels[c]))
tasks["tweeteval_3class"] = (
    "Classify the sentiment of the following text as negative, neutral, or positive. Reply with only one word: negative, neutral, or positive.",
    tw_items
)

def eval_model_on_tasks(m, label):
    out_all = {}
    for tname, (sys_p, items) in tasks.items():
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": txt}],
            tokenize=False, add_generation_prompt=True) for txt, _ in items]
        preds = []
        bs = 16
        for i in range(0, len(prompts), bs):
            inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = m.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = inp["input_ids"].shape[1]
            for j in range(len(prompts[i:i+bs])):
                txt_out = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip().lower()
                preds.append(txt_out)
            del inp, gen
        oks = [gold.lower() in p.split()[0] if p else False for (_, gold), p in zip(items, preds)]
        out_all[tname] = oks
        log(f"  [{label}] {tname:28s}: acc={sum(oks)}/{len(oks)} ({sum(oks)/len(oks)*100:.1f}%)")
    return out_all

# First evaluate the ALREADY-LOADED quantized REAP-20 + 3-bit TCQ (~9.86% fp16) model!
q_res = eval_model_on_tasks(model, "REAP20-TCQ3b 9.86%")

# Now reload fresh BASE FP16 LFM2-8B-A1B on CUDA (takes ~15s from local cache!) and evaluate!
del model
gc.collect()
torch.cuda.empty_cache()
model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16, device_map="cuda").eval()
log("Reloaded fresh BASE FP16 LFM2-8B-A1B")
b_res = eval_model_on_tasks(model, "BASE FP16")

print("\n=== EXACT BASE-CORRECT RETENTION (REAP-20 + 3-bit TCQ @ ~9.86% fp16) ===")
for tname, (_, items) in tasks.items():
    b = b_res[tname]
    q = q_res[tname]
    bc = sum(b)
    keep = sum(bi and qi for bi, qi in zip(b, q))
    print(f"\nTask: {tname} | Base={bc}/{len(b)} ({bc/len(b)*100:.1f}%) | RETENTION = {keep}/{bc} = {keep/max(1,bc)*100:.2f}%")
    # Per class
    classes = sorted(set(g for _, g in items))
    for cl in classes:
        idx = [i for i, (_, g) in enumerate(items) if g == cl]
        bc_c = sum(b[i] for i in idx)
        kp_c = sum(b[i] and q[i] for i in idx)
        print(f"  {cl:12s}: base={bc_c}/{len(idx)} ({bc_c/len(idx)*100:5.1f}%) | ret={kp_c}/{bc_c} = {kp_c/max(1,bc_c)*100:6.2f}%")
