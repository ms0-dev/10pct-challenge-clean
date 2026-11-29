"""30-second verification on the ALREADY-LOADED 9.86% sel-6b/4b + 512act + TCQ + BCOS model:
Test pruning K_p = 150, 200, 250, 300, 400 late-layer negative-DLA MoE channels (ranked ONLY on cal512[:128])
and check both cal128 mean margin and 400-item 4-source probe retention!
"""
import time, torch

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

# Expand candidate pool to top 256 per layer L14..23
cands = []
for li, _ in moes:
    if li < 14: continue
    vals = dla[li].cpu()
    top_v, top_idx = torch.topk(vals.reshape(-1), 256)
    for v_i, idx_i in zip(top_v.tolist(), top_idx.tolist()):
        if v_i > 0:
            cands.append((v_i, li, idx_i // 1792, idx_i % 1792))
cands.sort(reverse=True)

def cal_mean_margin():
    ms = []
    for i in range(0, len(cal_p), 16):
        inp = tok(cal_p[i:i+16], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            lg = model(**inp).logits[:, -1, :]
        ms.extend((lg[:, pos_id] - lg[:, neg_id]).float().cpu().tolist())
        del inp, lg
    return sum(ms) / len(ms)

log(f"Initial cal128 mean margin: {cal_mean_margin():+.2f}")

saved = {}
for K_p in [150, 200, 260, 320, 400]:
    for _, li, e, c in cands[:K_p]:
        key = (li, e, c)
        if key not in saved:
            m = model.model.layers[li].feed_forward
            saved[key] = m.experts.down_proj.data[e, :, c].clone()
            m.experts.down_proj.data[e, :, c].zero_()
    cm = cal_mean_margin()
    report(f"prune {K_p:3d} (cal_m={cm:+.2f})", eval_sent(model, f"p{K_p}"))

for (li, e, c), orig_col in saved.items():
    model.model.layers[li].feed_forward.experts.down_proj.data[e, :, c].copy_(orig_col)
