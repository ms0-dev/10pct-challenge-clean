"""Fast diagnostic on LiquidAI/LFM2-8B-A1B:
1. Measure BCOS (closed-form per-channel output scale stabilization, zero extra bytes) on art_s1.
2. Measure 2D-Hadamard + 2-bit Bitshift Trellis Coded Quantization (QTIP-style TCQ) at the EXACT art_s1 byte budget.
Uses only teach_bfcl prompts (never exam).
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

# ------------------------------------------------------------------
# 0. Quick 1-second sanity check of 2-bit Bitshift TCQ on i.i.d. N(0,1)
# ------------------------------------------------------------------
def make_tcq_lut(n_states=64, bits=2, seed=42):
    # n_states * (1<<bits) transitions, each mapped to a Gaussian quantile
    n_trans = n_states * (1 << bits)
    # Normal inverse CDF via erfinv
    u = (torch.arange(n_trans, dtype=torch.float64) + 0.5) / n_trans
    q = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).float()
    # Deterministic pseudorandom permutation so every state's 4 branches span the distribution well
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_trans, generator=g)
    lut = q[perm].view(n_states, 1 << bits)  # [S, 4]
    # Normalize variance to 1.0
    lut = lut / lut.pow(2).mean().sqrt()
    return lut

def tcq_encode_decode(X, lut, bits=2):
    """X: [B, T] float32, approximately N(0,1) per row.
    Vectorized Viterbi over B rows in parallel.
    State transition: s_next = ((s << bits) | c) & (S - 1).
    Equivalently, for each s_next, its predecessors are s_prev = (s_next >> bits) + p * (S >> bits)
    for p in 0..(1<<bits)-1, with input code c = s_next & ((1<<bits)-1)!
    """
    B, T = X.shape
    S, K = lut.shape
    assert K == (1 << bits)
    shift_hi = S >> bits
    # Precompute predecessor states and LUT values for each next_state s_next
    s_next = torch.arange(S)
    c_in = s_next & (K - 1)                              # [S]
    p_idx = torch.arange(K)                              # [K]
    # prev_state[s_next, p] = (s_next >> bits) + p * shift_hi
    prev_s = (s_next >> bits).unsqueeze(1) + p_idx.unsqueeze(0) * shift_hi  # [S, K]
    # output value for transition (prev_s[s_next, p], c_in[s_next])
    val = lut[prev_s, c_in.unsqueeze(1)]                 # [S, K]

    cost = torch.zeros(B, S, dtype=torch.float32)
    bp = torch.empty(T, B, S, dtype=torch.uint8)
    for t in range(T):
        xt = X[:, t].unsqueeze(1).unsqueeze(2)           # [B, 1, 1]
        # prev_cost: [B, S, K]
        pc = cost[:, prev_s]                             # [B, S, K]
        err = (xt - val.unsqueeze(0)).pow(2)             # [B, S, K]
        tot = pc + err
        cost, best_p = tot.min(dim=2)                    # [B, S]
        bp[t] = best_p.to(torch.uint8)

    # Backtrack
    s = cost.argmin(dim=1)                               # [B]
    out = torch.empty(B, T, dtype=torch.float32)
    b_ar = torch.arange(B)
    for t in range(T - 1, -1, -1):
        p = bp[t, b_ar, s].long()
        out[:, t] = val[s, p]
        s = prev_s[s, p]
    return out

def fwht2d(W, block_r=256, block_c=256):
    # Apply 1D FWHT along rows and cols (pads/slices to largest power of 2 <= block)
    o, d = W.shape
    br = block_r
    while o % br != 0:
        br //= 2
    bc = block_c
    while d % bc != 0:
        bc //= 2
    Y = Q.fwht(W, bc)
    Y = Q.fwht(Y.T.contiguous(), br).T.contiguous()
    return Y, br, bc

def ifwht2d(Y, br, bc):
    W = Q.fwht(Y.T.contiguous(), br).T.contiguous()
    W = Q.fwht(W, bc)
    return W

# Test TCQ on synthetic N(0,1)
torch.manual_seed(0)
Z = torch.randn(64, 512)
for S in [16, 32, 64]:
    lut = make_tcq_lut(S, bits=2)
    t1 = time.time()
    Zq = tcq_encode_decode(Z, lut, bits=2)
    mse = (Z - Zq).pow(2).mean().item()
    # Variance-preserved rescaling
    alpha = (Z * Zq).sum() / Zq.pow(2).sum()
    mse_vp = (Z - alpha * Zq).pow(2).mean().item()
    log(f"Synthetic N(0,1) 2-bit TCQ S={S:2d}: MSE={mse:.4f} (opt_scale MSE={mse_vp:.4f}, Shannon=0.0625, scalar_LM=0.1175) in {time.time()-t1:.2f}s")

# ------------------------------------------------------------------
# 1. Load LFM2-8B-A1B and probe layers L08, L18
# ------------------------------------------------------------------
MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")

tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
log("loaded base")

teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl") if l.strip()]
cal_items = [r for r in teach if r["expected_action"] == "call"][:16]
val_items = [r for r in teach if r["expected_action"] == "call"][16:24] + [r for r in teach if r["expected_action"] == "abstain"][:8]

def fmt(it):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)

cal_prompts = [fmt(it) for it in cal_items]
val_prompts = [fmt(it) for it in val_items]

probe_layers = [8, 18]
E, H, I = 32, 2048, 1792

act = torch.load("/home/boxd/act_bfcl16.pt", weights_only=True)
cal_xs = {li: [] for li in probe_layers}
val_xs = {li: [] for li in probe_layers}

def collect(prompts, store):
    def make_h(li):
        def _h(mod, args_, kwargs=None):
            x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H).float().cpu()
            store[li].append(x)
        return _h
    hooks = [model.model.layers[li].feed_forward.register_forward_pre_hook(make_h(li), with_kwargs=True) for li in probe_layers]
    with torch.no_grad():
        for p in prompts:
            model(**tok(p, return_tensors="pt"))
    for h in hooks:
        h.remove()

collect(cal_prompts, cal_xs)
collect(val_prompts, val_xs)
cal_x = {li: torch.cat(cal_xs[li], 0)[:2048] for li in probe_layers}
val_x = {li: torch.cat(val_xs[li], 0)[:1024] for li in probe_layers}
log("collected cal/val activations")

lut_tcq = make_tcq_lut(16, bits=2)

for li in probe_layers:
    m = model.model.layers[li].feed_forward
    gup = m.experts.gate_up_proj.data.float()
    dn = m.experts.down_proj.data.float()
    Xc = cal_x[li]
    Xv = val_x[li]

    with torch.no_grad():
        yc_ref = m(Xc.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        yv_ref = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()

        # --- Baseline art_s1 ---
        n3, n2 = (512, 384) if li <= 12 else (0, 1152)
        K = n3 + n2
        top_idx = torch.topk(act[li], K, dim=1).indices
        gup_q = torch.zeros_like(gup)
        dn_q = torch.zeros_like(dn)
        for e in range(E):
            tiers = []
            if n3 > 0:
                tiers.append((top_idx[e, :n3].sort().values, 3))
            if n2 > 0:
                tiers.append((top_idx[e, n3:K].sort().values, 2))
            for idx, bits in tiers:
                Wgu = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
                c, s, z = Q.quant_rtn(Wgu, bits, 64)
                Rgu = Q.dequant_rtn(c, s, z, dtype=torch.float32)
                gup_q[e, idx, :] = Rgu[:len(idx)]
                gup_q[e, idx + I, :] = Rgu[len(idx):]
                Wd = dn[e][:, idx].contiguous()
                c, s, z = Q.quant_rtn(Wd, bits, 64)
                dn_q[e][:, idx] = Q.dequant_rtn(c, s, z, dtype=torch.float32)

        orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
        m.experts.gate_up_proj.data = gup_q.to(orig_gup.dtype)
        m.experts.down_proj.data = dn_q.to(orig_dn.dtype)
        yc_q = m(Xc.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        yv_q = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()

        rel_base = (yv_q - yv_ref).norm() / yv_ref.norm()
        cos_base = F.cosine_similarity(yv_q, yv_ref, dim=-1).mean()
        norm_ratio = (yv_q.norm() / yv_ref.norm()).item()

        # --- BCOS: closed-form channel-wise scale folded into down_proj ---
        gamma = (yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)
        gamma = gamma.clamp(0.5, 2.0)
        yv_bcos = yv_q * gamma.unsqueeze(0)
        rel_bcos = (yv_bcos - yv_ref).norm() / yv_ref.norm()
        cos_bcos = F.cosine_similarity(yv_bcos, yv_ref, dim=-1).mean()

        # Also scalar global gamma
        g_glob = ((yc_ref * yc_q).sum() / yc_q.pow(2).sum()).item()
        rel_glob = (yv_q * g_glob - yv_ref).norm() / yv_ref.norm()
        log(f"L{li:02d} art_s1: rel={rel_base:.4f} cos={cos_base:.4f} | norm_ratio={norm_ratio:.3f} | +glob_scale({g_glob:.3f}) rel={rel_glob:.4f} | +BCOS rel={rel_bcos:.4f} cos={cos_bcos:.4f}")

        # --- 2D-Hadamard + 2-bit TCQ (S=64) at exact art_s1 byte budget ---
        # art_s1 byte budget per layer = 2304 bit-units + g64 scales (~2880 effective bit-units!)
        # 2-bit TCQ has ~2.01 effective bits/weight -> 2880 / 2.01 = 1432 dims! Let's test K=1408 (divisible by 128)!
        K_tcq = 1408
        top_tcq = torch.topk(act[li], K_tcq, dim=1).indices.sort(dim=1).values
        gup_t = torch.zeros_like(gup)
        dn_t = torch.zeros_like(dn)
        for e in range(E):
            idx = top_tcq[e]
            # gate_up: [2*K_tcq, 2048]
            Wgu = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
            Rgu, br, bc = fwht2d(Wgu, 256, 256)
            std = Rgu.std(dim=1, keepdim=True).clamp_min(1e-8)
            Zq = tcq_encode_decode(Rgu / std, lut_tcq, bits=2)
            # variance-preserved per-row scale
            sc = (Rgu * Zq).sum(dim=1, keepdim=True) / Zq.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8)
            Wgu_q = ifwht2d(Zq * sc, br, bc)
            gup_t[e, idx, :] = Wgu_q[:K_tcq]
            gup_t[e, idx + I, :] = Wgu_q[K_tcq:]

            # down: [2048, K_tcq]
            Wd = dn[e][:, idx].contiguous()
            Rd, br, bc = fwht2d(Wd, 256, 128)
            std = Rd.std(dim=1, keepdim=True).clamp_min(1e-8)
            Zq = tcq_encode_decode(Rd / std, lut_tcq, bits=2)
            sc = (Rd * Zq).sum(dim=1, keepdim=True) / Zq.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8)
            dn_t[e][:, idx] = ifwht2d(Zq * sc, br, bc)

        m.experts.gate_up_proj.data = gup_t.to(orig_gup.dtype)
        m.experts.down_proj.data = dn_t.to(orig_dn.dtype)
        yc_t = m(Xc.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        yv_t = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        m.experts.gate_up_proj.data = orig_gup
        m.experts.down_proj.data = orig_dn

        rel_t = (yv_t - yv_ref).norm() / yv_ref.norm()
        cos_t = F.cosine_similarity(yv_t, yv_ref, dim=-1).mean()
        gamma_t = ((yc_ref * yc_t).sum(0) / (yc_t.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        rel_tb = (yv_t * gamma_t.unsqueeze(0) - yv_ref).norm() / yv_ref.norm()
        cos_tb = F.cosine_similarity(yv_t * gamma_t.unsqueeze(0), yv_ref, dim=-1).mean()
        log(f"L{li:02d} TCQ-2b K=1408 (<=art_s1 bytes!): rel={rel_t:.4f} cos={cos_t:.4f} | +BCOS rel={rel_tb:.4f} cos={cos_tb:.4f}")

log("DONE")
