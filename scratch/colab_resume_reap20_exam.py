"""Resume exam_bfcl evaluation from in-memory `results` (only evaluating remaining None entries)."""
import gc, json, time, torch
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

gc.collect()
torch.cuda.empty_cache()

rem = [k for k in order if results[k] is None]
done = len(exam) - len(rem)
log(f"Resuming: {done}/{len(exam)} already done, {len(rem)} remaining!")

i = 0
while i < len(rem):
    max_len = len(prompts[rem[min(i + 5, len(rem) - 1)]])
    bs = 8 if max_len < 3000 else (4 if max_len < 6500 else 2)
    batch_idx = rem[i:i + bs]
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
    if done % 200 < bs or done == len(exam):
        bc_done = [r for r in results if r is not None and base_ok[r["id"]]]
        ret_so_far = sum(r["ok"] for r in bc_done) / max(1, len(bc_done)) * 100
        log(f"{done}/{len(exam)} (bs={bs}, max_ch={max_len}) | running_ret={ret_so_far:.2f}%")
        json.dump({"rows": [r for r in results if r is not None]}, open("/content/exam_reap20_tcq3b_ckpt.json", "w"))

byk = {}
for r in results:
    k = r["kind"]
    byk.setdefault(k, [0, 0, 0, 0])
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
