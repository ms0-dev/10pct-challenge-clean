import gc, json, time, torch
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

gc.collect()
torch.cuda.empty_cache()

def eval_verdicts(label):
    t1 = time.time()
    prompts = [fmt(it) for it in screen_items]
    verdicts = []
    bs = 4
    for i in range(0, len(prompts), bs):
        inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, it in enumerate(screen_items[i:i+bs]):
            txt = tok.decode(out[j, inp["input_ids"].shape[1]:], skip_special_tokens=False)
            verdicts.append(bool(score(it, parse_calls(txt))))
    return verdicts

# Restore base and get exact per-item base verdicts
for li, m in moes:
    m.expert_bias.data = orig_biases[li].clone()
base_v = eval_verdicts("BASE")
bc_call = [i for i in range(40) if base_v[i]]
bc_abs = [i for i in range(40, 80) if base_v[i]]
log(f"BASE correct: call={len(bc_call)}/40, abs={len(bc_abs)}/40, total={len(bc_call)+len(bc_abs)}/80")

for K_keep in [28, 24, 20, 16]:
    for li, m in moes:
        keep_e = torch.topk(reap_scores[li], K_keep).indices
        nb = orig_biases[li].clone()
        mask = torch.ones(E, dtype=torch.bool, device="cuda")
        mask[keep_e] = False
        nb[mask] = -1e4
        m.expert_bias.data = nb
    v = eval_verdicts(f"REAP-{K_keep}")
    rc = sum(v[i] for i in bc_call)
    ra = sum(v[i] for i in bc_abs)
    rt = rc + ra
    log(f"REAP keep={K_keep:2d}/32 RETENTION: call={rc}/{len(bc_call)} ({rc/len(bc_call)*100:.1f}%) abs={ra}/{len(bc_abs)} ({ra/len(bc_abs)*100:.1f}%) TOTAL={rt}/{len(bc_call)+len(bc_abs)} ({rt/(len(bc_call)+len(bc_abs))*100:.1f}%)")

for li, m in moes:
    m.expert_bias.data = orig_biases[li].clone()
