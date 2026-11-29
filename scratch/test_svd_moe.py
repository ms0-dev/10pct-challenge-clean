"""Test training-free SVD-LLM (activation-whitened within-expert SVD) and
SUB-MoE (cross-expert shared-basis SVD) on LiquidAI/LFM2-8B-A1B at the exact art_s1 byte budget.
Measures held-out MoE layer output relative L2 error and cosine on teach_bfcl prompts (never exam).
"""
import json, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/boxd/10pct-challenge/src")
import qpack as Q

MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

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

probe_layers = [2, 8, 12, 18]
E, H, I = 32, 2048, 1792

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
cal_x = {li: torch.cat(cal_xs[li], 0) for li in probe_layers}
val_x = {li: torch.cat(val_xs[li], 0)[:1024] for li in probe_layers}
log(f"collected cal ({len(cal_x[2])} toks) and val ({len(val_x[2])} toks)")

# Budget per layer in art_s1:
# 32 experts * 3 matrices * (2048 * 1792) = 352,321,536 params/layer
# art_s1 stores ~56 MB/layer = 448,000,000 bits/layer = 1.27 bits/orig-param (including scales)
# Wait: for 1 expert (3 matrices, 2048 x 1792 each):
# - Within-expert SVD rank r at 4-bit (eff ~4.5 b/p with g64 scales):
#   3 * r * (2048 + 1792) * 4.5 = 51,840 * r bits. Budget per expert = 14,000,000 bits -> r = 270!
#   At 3-bit (eff ~3.5 b/p): 40,320 * r -> r = 347!
# - Cross-expert shared basis U_shared (2048 x R) shared by all 32 experts (negligible bytes!):
#   Each expert stores V_e (R x 1792) for gate, up, down -> 3 * R * 1792 * b_eff bits/expert.
#   At 4-bit (eff 4.5 b/p): 24,192 * R = 14,000,000 -> R = 578!
#   At 3-bit (eff 3.5 b/p): 18,816 * R = 14,000,000 -> R = 744!
#   At 2-bit (eff 2.5 b/p): 13,440 * R = 14,000,000 -> R = 1041!

for li in probe_layers:
    m = model.model.layers[li].feed_forward
    gup = m.experts.gate_up_proj.data.float()  # [32, 3584, 2048]
    dn = m.experts.down_proj.data.float()      # [32, 2048, 1792]
    Xc = cal_x[li]
    Xv = val_x[li]

    with torch.no_grad():
        y_ref = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()

        # 1. Check whitened input covariance spectrum: C = X^T X / N
        C = (Xc.T @ Xc) / len(Xc)
        eigvals, eigvecs = torch.linalg.eigh(C)
        eigvals = eigvals.flip(0).clamp_min(1e-8)
        eigvecs = eigvecs.flip(1)
        cum_e = eigvals.cumsum(0) / eigvals.sum()
        log(f"L{li:02d} input X energy: top128={cum_e[127]:.3f} top256={cum_e[255]:.3f} top512={cum_e[511]:.3f} top768={cum_e[767]:.3f} top1024={cum_e[1023]:.3f}")

        # 2. Test input-subspace projection (free! U_in = top R eigenvectors of X^T X, shared across all 32 experts!)
        # Wait: for gate_proj & up_proj, projecting input X onto top-R PCs of X (U_in: [2048, R]) means
        # gate_up_proj_e @ x ≈ (gate_up_proj_e @ U_in) @ (U_in^T @ x)!
        # That's a 100% shared basis across ALL 32 experts with ZERO extra expert weights!
        # Let's check unquantized error of projecting X onto top-R PCs, AND for down_proj projecting output onto top-R PCs of Y!
        for R in [512, 768, 1024]:
            U_in = eigvecs[:, :R]  # [2048, R]
            P_in = U_in @ U_in.T   # [2048, 2048]
            # Project gate_up_proj input dimension onto U_in
            gup_p = gup @ P_in
            orig_gup = m.experts.gate_up_proj.data
            m.experts.gate_up_proj.data = gup_p.to(orig_gup.dtype)
            y_p = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
            m.experts.gate_up_proj.data = orig_gup
            rel = (y_p - y_ref).norm() / y_ref.norm()
            cos = F.cosine_similarity(y_p, y_ref, dim=-1).mean()
            log(f"  L{li:02d} shared input-PCA R={R:4d} (gate_up only, unquant): rel={rel:.4f} cos={cos:.4f}")

        # 3. Check output Y covariance spectrum (for down_proj shared output basis!)
        Yc = m(Xc[:2048].unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        Cy = (Yc.T @ Yc) / len(Yc)
        yeig, yvec = torch.linalg.eigh(Cy)
        yeig = yeig.flip(0).clamp_min(1e-8)
        yvec = yvec.flip(1)
        cum_y = yeig.cumsum(0) / yeig.sum()
        log(f"L{li:02d} output Y energy: top128={cum_y[127]:.3f} top256={cum_y[255]:.3f} top512={cum_y[511]:.3f} top768={cum_y[767]:.3f} top1024={cum_y[1023]:.3f}")

        for R in [512, 768, 1024]:
            U_out = yvec[:, :R]
            P_out = U_out @ U_out.T
            dn_p = torch.einsum("ij,ejk->eik", P_out, dn)
            orig_dn = m.experts.down_proj.data
            m.experts.down_proj.data = dn_p.to(orig_dn.dtype)
            y_p = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
            m.experts.down_proj.data = orig_dn
            rel = (y_p - y_ref).norm() / y_ref.norm()
            cos = F.cosine_similarity(y_p, y_ref, dim=-1).mean()
            log(f"  L{li:02d} shared output-PCA R={R:4d} (down only, unquant):   rel={rel:.4f} cos={cos:.4f}")

        # 4. Check BOTH input-PCA + output-PCA + 4-bit/3-bit quantization at exact art_s1 budget!
        # If R_in=768, R_out=768, and we keep K=1152 intermediate dims:
        #   gate_up: [32, 2*1152, 768] = 56.6M params
        #   down:    [32, 768, 1152]   = 28.3M params
        #   total = 84.9M params/layer -> at 4-bit (eff 4.5 b/p) = 382M bits = 47.8 MB/layer (SMALLER than art_s1's 56 MB!)
        # Or R_in=1024, R_out=1024, K=1280 at 3-bit (eff 3.5 b/p):
        #   3 * 32 * 1024 * 1280 = 125.8M params -> * 3.5 b/p = 440M bits = 55.0 MB/layer (EXACT art_s1 budget!)
        for R, K, bits in [(768, 1152, 4), (768, 1280, 4), (1024, 1280, 3), (1024, 1536, 3)]:
            U_in = eigvecs[:, :R]
            U_out = yvec[:, :R]
            # Rank intermediate dims by activation on cal_x (quick approx using all tokens)
            gup_q = torch.zeros_like(gup)
            dn_q = torch.zeros_like(dn)
            # Compute act_sq quickly
            _, _, se = m.gate(Xc[:2048].to(m.gate.weight.dtype), m.expert_bias)
            act_sq = torch.zeros(E, I)
            for e in range(E):
                rows = torch.nonzero((se == e).any(dim=1), as_tuple=True)[0]
                if len(rows) == 0:
                    act_sq[e] = gup[e, :I].norm(dim=1)
                else:
                    Xe = Xc[:2048][rows]
                    a = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                    act_sq[e] = a.pow(2).sum(0)
            top_idx = torch.topk(act_sq, K, dim=1).indices.sort(dim=1).values
            for e in range(E):
                idx = top_idx[e]
                # Project gate_up to [2K, R], quantize, project back
                Wgu_r = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0) @ U_in  # [2K, R]
                c, s, z = Q.quant_rtn(Wgu_r.contiguous(), bits, 64)
                Rgu_r = Q.dequant_rtn(c, s, z, dtype=torch.float32)
                Rgu = Rgu_r @ U_in.T
                gup_q[e, idx, :] = Rgu[:K]
                gup_q[e, idx + I, :] = Rgu[K:]
                # Project down to [R, K], quantize, project back
                Wd_r = U_out.T @ dn[e][:, idx]  # [R, K]
                c, s, z = Q.quant_rtn(Wd_r.contiguous(), bits, 64)
                Rd_r = Q.dequant_rtn(c, s, z, dtype=torch.float32)
                dn_q[e][:, idx] = U_out @ Rd_r
            orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
            m.experts.gate_up_proj.data = gup_q.to(orig_gup.dtype)
            m.experts.down_proj.data = dn_q.to(orig_dn.dtype)
            y_q = m(Xv.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
            m.experts.gate_up_proj.data = orig_gup
            m.experts.down_proj.data = orig_dn
            rel = (y_q - y_ref).norm() / y_ref.norm()
            cos = F.cosine_similarity(y_q, y_ref, dim=-1).mean()
            mb = (3 * E * R * K * (bits + 0.5) / 8 + 2 * H * R * 2) / 1e6
            log(f"  L{li:02d} SUB-MoE R={R:4d} K={K:4d} @{bits}b (~{mb:.1f}MB): rel={rel:.4f} cos={cos:.4f}")

log("DONE")
