"""30-second diagnostic on the ALREADY-LOADED 5b/5b + 32/32 TCQ-S256 (9.88%) model:
1. Check the exact logit difference logit('positive') - logit('negative') on the 400 probe items
   to see how many of the 12 missed items are pure DC bias (margin within 0.5 of 0)!
2. Test surgical forward-only DLA pruning of the top negative-DC-bias neurons on the 64 train texts
   (0 training, 0 new params, pure binary mask on existing MoE channels!)
"""
import gc, time, torch
import torch.nn.functional as F

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
log(f"Token IDs: positive={pos_id} ({tok.decode([pos_id])!r}), negative={neg_id} ({tok.decode([neg_id])!r})")

# 1. Measure margins on the 400 probe items for the currently loaded 9.88% model
prompts = [fmt_s(txt) for _, txt, _ in probe]
margins = []
bs = 16
for i in range(0, len(prompts), bs):
    inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        logits = model(**inp).logits[:, -1, :]
    m_pn = (logits[:, pos_id] - logits[:, neg_id]).float().cpu()
    margins.extend(m_pn.tolist())
    del inp, logits

# Check how many base-correct items are missed and what their margins are!
missed_pos = [(i, margins[i]) for i, (_, _, g) in enumerate(probe) if g == "positive" and base_oks[i] and margins[i] <= 0]
missed_neg = [(i, margins[i]) for i, (_, _, g) in enumerate(probe) if g == "negative" and base_oks[i] and margins[i] >= 0]
log(f"Missed pos ({len(missed_pos)}): {[round(m, 2) for _, m in sorted(missed_pos, key=lambda x: -x[1])]}")
log(f"Missed neg ({len(missed_neg)}): {[round(m, 2) for _, m in sorted(missed_neg, key=lambda x: x[1])]}")

# Check theoretical retention if a pure constant DC shift delta were removed!
best_d, best_kp, best_rn, best_rp = 0.0, 0, 0, 0
for d_int in range(-20, 41):
    d = d_int * 0.1
    oks_d = [(margins[i] + d > 0) if g == "positive" else (margins[i] + d <= 0) for i, (_, _, g) in enumerate(probe)]
    kp = sum(b and q for b, q in zip(base_oks, oks_d))
    rn = sum(base_oks[i] and oks_d[i] for i, (_, _, g) in enumerate(probe) if g == "negative") / sum(base_oks[i] for i, (_, _, g) in enumerate(probe) if g == "negative") * 100
    rp = sum(base_oks[i] and oks_d[i] for i, (_, _, g) in enumerate(probe) if g == "positive") / sum(base_oks[i] for i, (_, _, g) in enumerate(probe) if g == "positive") * 100
    if kp > best_kp:
        best_d, best_kp, best_rn, best_rp = d, kp, rn, rp
log(f"Pure DC-bias removal (delta={best_d:+.1f}): RET = {best_kp}/{sum(base_oks)} ({best_kp/sum(base_oks)*100:.2f}%) | neg={best_rn:.1f}% pos={best_rp:.1f}%")

# 2. Now test ZERO-TRAINING surgical DLA pruning of the top negative-bias MoE neurons
#    measured ONLY on the 64 train cal_texts (NEVER touching probe)!
#    Goal: find MoE neurons whose average DLA on (neg_id - pos_id) across the 64 train texts is strongly positive,
#    and prune just enough of them so the mean margin on the 64 train texts matches the balanced neutral point!
W_head = model.model.embed_tokens.weight.data  # tied head
v_dir = (W_head[neg_id] - W_head[pos_id]).float()  # direction pushing negative over positive
# Account for embedding_norm
w_norm = model.model.embedding_norm.weight.data.float()
v_eff = v_dir * w_norm  # [2048]

# Compute exact per-neuron DLA on the last token of the 64 train texts
cal_prompts = [fmt_s(t) for t in cal_texts]
dla = {li: torch.zeros(32, 1792, device="cuda") for li, _ in moes}
cnt = {li: torch.zeros(32, 1792, device="cuda") for li, _ in moes}

def make_dla_hook(li, m):
    def _h(mod, args_, kwargs=None):
        x = (args_[0] if args_ else kwargs["hidden_states"])[:, -1, :]  # [B, 2048] last token only!
        with torch.no_grad():
            _, ri, se = m.gate(x, m.expert_bias)
            gup = m.experts.gate_up_proj.data
            dn = m.experts.down_proj.data
            # proj_v[e, i] = dn[e, :, i] . v_eff
            proj_v = torch.einsum("ehi,h->ei", dn.float(), v_eff)  # [32, 1792]
            for e in torch.unique(se).tolist():
                mask = (se == e)
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                a = F.silu(Xe @ gup[e, :1792].T) * (Xe @ gup[e, 1792:].T)  # [n, 1792]
                w_e = ri[rows][mask[rows]].float().unsqueeze(1)
                contrib = (w_e * a.float()) * proj_v[e].unsqueeze(0)  # [n, 1792]
                dla[li][e] += contrib.sum(0)
                cnt[li][e] += (contrib > 0).float().sum(0)
    return _h

hooks = [m.register_forward_pre_hook(make_dla_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for i in range(0, len(cal_prompts), 16):
        inp = tok(cal_prompts[i:i+16], return_tensors="pt", padding=True).to("cuda")
        model(**inp)
for h in hooks:
    h.remove()

# Rank all (li, e, c) by positive DLA toward negative-over-positive (in late layers L14..23!)
cands = []
for li, _ in moes:
    if li < 14:
        continue
    vals = dla[li].cpu()
    top_v, top_idx = torch.topk(vals.reshape(-1), 64)
    for v_i, idx_i in zip(top_v.tolist(), top_idx.tolist()):
        if v_i > 0:
            cands.append((v_i, li, idx_i // 1792, idx_i % 1792))
cands.sort(reverse=True)
log(f"Found {len(cands)} late-layer negative-bias neuron candidates; top 5 DLA={ [round(c[0], 2) for c in cands[:5]] }")

# Test pruning top K = 5, 10, 20, 40, 80 neurons (saving & restoring original columns!)
saved = {}
for K_p in [10, 20, 40, 80, 150]:
    # Prune top K_p
    for _, li, e, c in cands[:K_p]:
        key = (li, e, c)
        if key not in saved:
            m = model.model.layers[li].feed_forward
            saved[key] = m.experts.down_proj.data[e, :, c].clone()
            m.experts.down_proj.data[e, :, c].zero_()
    # Check mean margin on 64 train texts + retention on 400 probe
    cal_m = []
    for i in range(0, len(cal_prompts), 16):
        inp = tok(cal_prompts[i:i+16], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            lg = model(**inp).logits[:, -1, :]
        cal_m.extend((lg[:, pos_id] - lg[:, neg_id]).float().cpu().tolist())
    report(f"5b/5b TCQ-S256 + prune {K_p:3d} bias neurons (cal_m={sum(cal_m)/len(cal_m):+.2f})", eval_sent(model, f"prune-{K_p}"))

# Restore
for (li, e, c), orig_col in saved.items():
    model.model.layers[li].feed_forward.experts.down_proj.data[e, :, c].copy_(orig_col)
