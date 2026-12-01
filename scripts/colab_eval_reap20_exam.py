"""Run the full 2,040-item locked exam (exam_bfcl.jsonl) on the in-memory REAP-20 + 1216@3b TCQ model
on Colab L4 GPU using length-sorted batching for 3x faster zero-OOM generation!
"""
import gc, json, time, torch
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

gc.collect()
torch.cuda.empty_cache()

exam = [json.loads(l) for l in open("/content/exam_bfcl.jsonl") if l.strip()]
base_raw = json.load(open("/content/base.json"))
base_rows = base_raw if isinstance(base_raw, list) else base_raw.get("rows", base_raw.get("items", []))
base_ok = {r["id"]: bool(r["ok"]) for r in base_rows}
log(f"Loaded {len(exam)} exam items, {sum(base_ok.values())} base-correct")

prompts = [fmt(it) for it in exam]
# Sort by prompt character length descending (or ascending) so batches have near-identical lengths -> zero padding waste!
order = sorted(range(len(exam)), key=lambda i: len(prompts[i]))

results = [None] * len(exam)
done = 0
i = 0
while i < len(order):
    # Adaptive batch size based on prompt length to stay safely within 22 GB VRAM
    max_len = len(prompts[order[min(i + 7, len(order) - 1)]])
    bs = 12 if max_len < 1800 else (8 if max_len < 3500 else (4 if max_len < 7000 else 2))
    batch_idx = order[i:i + bs]
    batch_p = [prompts[k] for k in batch_idx]
    inp = tok(batch_p, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
    in_len = inp["input_ids"].shape[1]
    for j, k in enumerate(batch_idx):
        it = exam[k]
        txt = tok.decode(out[j, in_len:], skip_special_tokens=False)
        calls_pred = parse_calls(txt)
        ok = bool(score(it, calls_pred))
        results[k] = {"id": it["id"], "kind": it["kind"], "ok": ok, "calls": [c["name"] for c in calls_pred], "output": txt}
    del inp, out
    done += len(batch_idx)
    i += len(batch_idx)
    if done % 256 < bs or done == len(exam):
        bc_done = [r for r in results if r is not None and base_ok[r["id"]]]
        ret_so_far = sum(r["ok"] for r in bc_done) / max(1, len(bc_done)) * 100
        log(f"{done}/{len(exam)} (bs={bs}, max_ch={max_len}) | running_ret={ret_so_far:.2f}%")

# Compute full exact retention breakdown
byk = {}
for r in results:
    k = r["kind"]
    byk.setdefault(k, [0, 0, 0, 0])  # tot, acc, base_c, kept
    byk[k][0] += 1
    byk[k][1] += int(r["ok"])
    if base_ok[r["id"]]:
        byk[k][2] += 1
        byk[k][3] += int(r["ok"])

tot_acc = sum(r["ok"] for r in results)
tot_bc = sum(v[2] for v in byk.values())
tot_keep = sum(v[3] for v in byk.values())
print(f"\nACC {tot_acc}/{len(results)} = {tot_acc/len(results)*100:.2f}%")
print(f"RETENTION {tot_keep}/{tot_bc} = {tot_keep/tot_bc*100:.2f}%")
for k in sorted(byk):
    t, a, bc, kp = byk[k]
    print(f"  {k:15s}: acc={a}/{t} ({a/t*100:5.1f}%) | ret={kp}/{bc} ({kp/bc*100:5.2f}%)")

json.dump({"rows": results}, open("/content/exam_reap20_tcq3b.json", "w"))
log("SAVED /content/exam_reap20_tcq3b.json")
