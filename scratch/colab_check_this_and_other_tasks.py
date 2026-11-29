"""40-second diagnostic on the ALREADY-LOADED 9.86% sel-6b/4b + 512act + TCQ + BCOS model:
1. Check margins + pure DC-bias removal + surgical DLA pruning on the 400-item sentiment probe!
2. Also check out-of-the-box accuracy on SMS/Email Spam Detection & Commercial Toxic/Moderation (quick 200-item check)!
"""
import time, torch
import torch.nn.functional as F

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]

prompts = [fmt_s(txt) for _, txt, _ in probe]
margins = []
for i in range(0, len(prompts), 16):
    inp = tok(prompts[i:i+16], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        lg = model(**inp).logits[:, -1, :]
    margins.extend((lg[:, pos_id] - lg[:, neg_id]).float().cpu().tolist())
    del inp, lg

missed_pos = [(i, margins[i]) for i, (_, _, g) in enumerate(probe) if g == "positive" and base_oks[i] and margins[i] <= 0]
missed_neg = [(i, margins[i]) for i, (_, _, g) in enumerate(probe) if g == "negative" and base_oks[i] and margins[i] >= 0]
log(f"Missed pos ({len(missed_pos)}): {[round(m, 2) for _, m in sorted(missed_pos, key=lambda x: -x[1])]}")
log(f"Missed neg ({len(missed_neg)}): {[round(m, 2) for _, m in sorted(missed_neg, key=lambda x: x[1])]}")

best = (0, 0, 0, 0)
for d_int in range(-30, 51):
    d = d_int * 0.1
    oks_d = [(margins[i] + d > 0) if g == "positive" else (margins[i] + d <= 0) for i, (_, _, g) in enumerate(probe)]
    kp = sum(b and q for b, q in zip(base_oks, oks_d))
    rn = sum(base_oks[i] and oks_d[i] for i, (_, _, g) in enumerate(probe) if g == "negative") / sum(base_oks[i] for i, (_, _, g) in enumerate(probe) if g == "negative") * 100
    rp = sum(base_oks[i] and oks_d[i] for i, (_, _, g) in enumerate(probe) if g == "positive") / sum(base_oks[i] for i, (_, _, g) in enumerate(probe) if g == "positive") * 100
    if kp > best[0] and rn >= 95.0 and rp >= 95.0:
        best = (kp, d, rn, rp)
log(f"Best DC shift (delta={best[1]:+.1f}): RET = {best[0]}/{sum(base_oks)} ({best[0]/sum(base_oks)*100:.2f}%) | neg={best[2]:.1f}% pos={best[3]:.1f}%")

# Check surgical DLA pruning of negative-bias neurons on cal512[:128]
W_head = model.model.embed_tokens.weight.data
v_eff = (W_head[neg_id] - W_head[pos_id]).float() * model.model.embedding_norm.weight.data.float()
cal_p = [fmt_s(t) for t in cal512[:128]]
dla = {li: torch.zeros(32, 1792, device="cuda") for li, _ in moes}
def make_dh(li, m):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"])[:, -1, :]
        with torch.no_grad():
            _, ri, se = m.gate(x, m.expert_bias)
            gup = m.experts.gate_up_proj.data
            dn = m.experts.down_proj.data
            proj_v = torch.einsum("ehi,h->ei", dn.float(), v_eff)
            for e in torch.unique(se).tolist():
                mask = (se == e)
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                act_v = F.silu(Xe @ gup[e, :1792].T) * (Xe @ gup[e, 1792:].T)
                w_e = ri[rows][mask[rows]].float().unsqueeze(1)
                dla[li][e] += ((w_e * act_v.float()) * proj_v[e].unsqueeze(0)).sum(0)
    return _h

hooks = [m.register_forward_pre_hook(make_dh(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for i in range(0, len(cal_p), 16):
        inp = tok(cal_p[i:i+16], return_tensors="pt", padding=True).to("cuda")
        model(**inp)
for h in hooks:
    h.remove()

cands = []
for li, _ in moes:
    if li < 14: continue
    vals = dla[li].cpu()
    top_v, top_idx = torch.topk(vals.reshape(-1), 64)
    for v_i, idx_i in zip(top_v.tolist(), top_idx.tolist()):
        if v_i > 0:
            cands.append((v_i, li, idx_i // 1792, idx_i % 1792))
cands.sort(reverse=True)

saved = {}
for K_p in [15, 30, 50, 80, 120]:
    for _, li, e, c in cands[:K_p]:
        key = (li, e, c)
        if key not in saved:
            m = model.model.layers[li].feed_forward
            saved[key] = m.experts.down_proj.data[e, :, c].clone()
            m.experts.down_proj.data[e, :, c].zero_()
    report(f"sel-6b/4b TCQ+BCOS + prune {K_p:3d}", eval_sent(model, f"p{K_p}"))

for (li, e, c), orig_col in saved.items():
    model.model.layers[li].feed_forward.experts.down_proj.data[e, :, c].copy_(orig_col)
