"""Exact-budget (<= 56.6 MB/layer = <= 9.9% fp16 total) comparison of TCQ + BCOS on LFM2-8B-A1B:
1. art_s1 baseline (L08: 512@3+384@2 g64; L18: 1152@2 g64)
2. TCQ-2b K=1152 (S=16 and S=64) + BCOS (exact 2304 bit-units = 56.6 MB/layer)
3. TCQ-mix 256@3b + 768@2b (S=16) + BCOS (exact 2304 bit-units = 56.6 MB/layer)
4. TCQ-mix 384@3b + 576@2b (S=16) + BCOS (exact 2304 bit-units = 56.6 MB/layer)
5. TCQ-1.5b K=1536 (3 bits per 2 weights, S=16, 8 branches/state) + BCOS (exact 2304 bit-units = 56.6 MB/layer)
"""
import json, math, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/boxd/10pct-challenge/src")
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

def make_tcq_lut(n_states, bits, seed=42):
    n_trans = n_states * (1 << bits)
    u = (torch.arange(n_trans, dtype=torch.float64) + 0.5) / n_trans
    q = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).float()
    g = torch.Generator().manual_seed(seed)
    lut = q[torch.randperm(n_trans, generator=g)].view(n_states, 1 << bits)
    return lut / lut.pow(2).mean().sqrt()

def make_tcq_2d_lut(n_states, bits_per_pair=3, seed=42):
    """2D trellis: consumes `bits_per_pair` bits per 2 weights (1.5 bpw for 3 bits/pair).
    Returns lut: [n_states, 1<<bits_per_pair, 2].
    Uses 2D Gaussian-distributed centroids via Box-Muller / independent quantiles on Sobol/Halton-like grid.
    """
    K = 1 << bits_per_pair
    n_trans = n_states * K
    # Generate 2D Gaussian samples via stratified golden-ratio Halton/Kronecker sequence -> exact N(0,I_2)!
    idx = torch.arange(n_trans, dtype=torch.float64)
    u1 = ((idx + 0.5) / n_trans).clamp(1e-6, 1 - 1e-6)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    u2 = (((idx * phi) % 1.0) + 0.5 / n_trans).clamp(1e-6, 1 - 1e-6)
    x1 = math.sqrt(2.0) * torch.erfinv(2.0 * u1 - 1.0)
    x2 = math.sqrt(2.0) * torch.erfinv(2.0 * u2 - 1.0)
    pts = torch.stack([x1, x2], dim=-1).float()  # [n_trans, 2]
    g = torch.Generator().manual_seed(seed)
    pts = pts[torch.randperm(n_trans, generator=g)].view(n_states, K, 2)
    pts = pts / pts.pow(2).mean().sqrt()
    return pts

def tcq_1d(X, lut, bits):
    B, T = X.shape
    S, K = lut.shape
    shift_hi = S >> bits
    s_next = torch.arange(S)
    c_in = s_next & (K - 1)
    p_idx = torch.arange(K)
    prev_s = (s_next >> bits).unsqueeze(1) + p_idx.unsqueeze(0) * shift_hi
    val = lut[prev_s, c_in.unsqueeze(1)]
    cost = torch.zeros(B, S, dtype=torch.float32)
    bp = torch.empty(T, B, S, dtype=torch.uint8)
    for t in range(T):
        xt = X[:, t].unsqueeze(1).unsqueeze(2)
        tot = cost[:, prev_s] + (xt - val.unsqueeze(0)).pow(2)
        cost, best_p = tot.min(dim=2)
        bp[t] = best_p.to(torch.uint8)
    s = cost.argmin(dim=1)
    out = torch.empty(B, T, dtype=torch.float32)
    b_ar = torch.arange(B)
    for t in range(T - 1, -1, -1):
        p = bp[t, b_ar, s].long()
        out[:, t] = val[s, p]
        s = prev_s[s, p]
    return out

def tcq_2d(X, lut, bits_per_pair=3):
    """X: [B, T] with even T. Encodes 2 weights per step with bits_per_pair bits."""
    B, T = X.shape
    assert T % 2 == 0
    Tp = T // 2
    Xp = X.view(B, Tp, 2)
    S, K, _ = lut.shape
    assert K == (1 << bits_per_pair) and S >= K
    shift_hi = S >> bits_per_pair
    s_next = torch.arange(S)
    c_in = s_next & (K - 1)
    p_idx = torch.arange(K)
    prev_s = (s_next >> bits_per_pair).unsqueeze(1) + p_idx.unsqueeze(0) * shift_hi
    val = lut[prev_s, c_in.unsqueeze(1)]  # [S, K, 2]
    cost = torch.zeros(B, S, dtype=torch.float32)
    bp = torch.empty(Tp, B, S, dtype=torch.uint8)
    for t in range(Tp):
        xt = Xp[:, t, :].unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 2]
        err = (xt - val.unsqueeze(0)).pow(2).sum(-1)  # [B, S, K]
        tot = cost[:, prev_s] + err
        cost, best_p = tot.min(dim=2)
        bp[t] = best_p.to(torch.uint8)
    s = cost.argmin(dim=1)
    out = torch.empty(B, Tp, 2, dtype=torch.float32)
    b_ar = torch.arange(B)
    for t in range(Tp - 1, -1, -1):
        p = bp[t, b_ar, s].long()
        out[:, t] = val[s, p]
        s = prev_s[s, p]
    return out.view(B, T)

def fwht2d(W, block_r=256, block_c=256):
    o, d = W.shape
    br, bc = block_r, block_c
    while o % br != 0: br //= 2
    while d % bc != 0: bc //= 2
    Y = Q.fwht(W, bc)
    Y = Q.fwht(Y.T.contiguous(), br).T.contiguous()
    return Y, br, bc

def ifwht2d(Y, br, bc):
    return Q.fwht(Q.fwht(Y.T.contiguous(), br).T.contiguous(), bc)

def quant_mat_tcq(W, bits, lut, is_2d=False):
    R, br, bc = fwht2d(W, 256, 256)
    std = R.std(dim=1, keepdim=True).clamp_min(1e-8)
    Zq = tcq_2d(R / std, lut, bits) if is_2d else tcq_1d(R / std, lut, bits)
    sc = (R * Zq).sum(dim=1, keepdim=True) / Zq.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8)
    return ifwht2d(Zq * sc, br, bc)

# Quick synthetic sanity check
torch.manual_seed(0)
Z = torch.randn(32, 512)
lut2_16 = make_tcq_lut(16, 2)
lut2_64 = make_tcq_lut(64, 2)
lut3_16 = make_tcq_lut(16, 3)
lut15_16 = make_tcq_2d_lut(16, 3)
for name, fn in [
    ("TCQ 1.5b S=16", lambda z: tcq_2d(z, lut15_16, 3)),
    ("TCQ 2.0b S=16", lambda z: tcq_1d(z, lut2_16, 2)),
    ("TCQ 2.0b S=64", lambda z: tcq_1d(z, lut2_64, 2)),
    ("TCQ 3.0b S=16", lambda z: tcq_1d(z, lut3_16, 3)),
]:
    Zq = fn(Z)
    a = (Z * Zq).sum() / Zq.pow(2).sum()
    log(f"Synthetic {name}: MSE={(Z - a*Zq).pow(2).mean().item():.4f}")

MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl") if l.strip()]
cal_items = [r for r in teach if r["expected_action"] == "call"][:16]
val_items = [r for r in teach if r["expected_action"] == "call"][16:24] + [r for r in teach if r["expected_action"] == "abstain"][:8]
fmt = lambda it: tok.apply_chat_template([{"role": "system", "content": SYS}] + list(it["messages"]),
                                         tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)
probe_layers = [8, 18]
E, H, I = 32, 2048, 1792
act = torch.load("/home/boxd/act_bfcl16.pt", weights_only=True)
cal_xs, val_xs = {li: [] for li in probe_layers}, {li: [] for li in probe_layers}
def collect(items, store):
    hooks = [model.model.layers[li].feed_forward.register_forward_pre_hook(
        lambda mod, a, kw=None, li=li: store[li].append((a[0] if a else kw["hidden_states"]).reshape(-1, H).float().cpu()),
        with_kwargs=True) for li in probe_layers]
    with torch.no_grad():
        for it in items:
            model(**tok(fmt(it), return_tensors="pt"))
    for h in hooks: h.remove()
collect(cal_items, cal_xs)
collect(val_items, val_xs)
cal_x = {li: torch.cat(cal_xs[li], 0)[:2048] for li in probe_layers}
val_x = {li: torch.cat(val_xs[li], 0)[:1024] for li in probe_layers}
log("collected activations")

def eval_tcq(li, tiers_spec, label):
    """tiers_spec: list of (n_dims, bits, lut, is_2d)"""
    m = model.model.layers[li].feed_forward
    gup = m.experts.gate_up_proj.data.float()
    dn = m.experts.down_proj.data.float()
    Xc, Xv = cal_x[li], val_x[li]
    with torch.no_grad():
        yc_ref = m(Xc.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        yv_ref = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        K_tot = sum(t[0] for t in tiers_spec)
        top_idx = torch.topk(act[li], K_tot, dim=1).indices
        gup_t = torch.zeros_like(gup)
        dn_t = torch.zeros_like(dn)
        for e in range(E):
            off = 0
            for n_d, bits, lut, is_2d in tiers_spec:
                idx = top_idx[e, off:off+n_d].sort().values
                off += n_d
                Wgu = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
                Wgu_q = quant_mat_tcq(Wgu, bits, lut, is_2d)
                gup_t[e, idx, :] = Wgu_q[:n_d]
                gup_t[e, idx + I, :] = Wgu_q[n_d:]
                Wd = dn[e][:, idx].contiguous()
                dn_t[e][:, idx] = quant_mat_tcq(Wd, bits, lut, is_2d)
        orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
        m.experts.gate_up_proj.data = gup_t.to(orig_gup.dtype)
        m.experts.down_proj.data = dn_t.to(orig_dn.dtype)
        yc_t = m(Xc.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        yv_t = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        m.experts.gate_up_proj.data = orig_gup
        m.experts.down_proj.data = orig_dn
        rel = (yv_t - yv_ref).norm() / yv_ref.norm()
        cos = F.cosine_similarity(yv_t, yv_ref, dim=-1).mean()
        gamma = ((yc_ref * yc_t).sum(0) / (yc_t.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        rel_b = (yv_t * gamma.unsqueeze(0) - yv_ref).norm() / yv_ref.norm()
        cos_b = F.cosine_similarity(yv_t * gamma.unsqueeze(0), yv_ref, dim=-1).mean()
        log(f"L{li:02d} {label:28s}: rel={rel:.4f} cos={cos:.4f} | +BCOS rel={rel_b:.4f} cos={cos_b:.4f}")

for li in probe_layers:
    eval_tcq(li, [(1152, 2, lut2_16, False)], "TCQ-2b S16 K=1152 (56.6MB)")
    eval_tcq(li, [(256, 3, lut3_16, False), (768, 2, lut2_16, False)], "TCQ 256@3+768@2 S16 (56.6MB)")
    eval_tcq(li, [(384, 3, lut3_16, False), (576, 2, lut2_16, False)], "TCQ 384@3+576@2 S16 (56.6MB)")
    eval_tcq(li, [(1536, 3, lut15_16, True)], "TCQ-1.5b S16 K=1536 (56.6MB)")

log("DONE")
