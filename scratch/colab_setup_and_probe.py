import os, sys, time, json, math, subprocess
import torch
import torch.nn.functional as F

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

print("GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")
import transformers
print("transformers:", transformers.__version__)

# Ensure transformers supports Lfm2Moe
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("LiquidAI/LFM2-8B-A1B")
    print("LFM2 config OK:", cfg.model_type, cfg.num_hidden_layers)
except Exception as e:
    print("Need newer transformers:", e)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"])
    print("Upgraded transformers; restart kernel if needed.")
    sys.exit(0)

from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
import qpack as Q

MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
log("Loaded LFM2-8B-A1B on CUDA!")

# Prepare calibration (48 prompts from teach_bfcl) and held-out val (16 prompts from teach_bfcl)
teach = [json.loads(l) for l in open("teach_bfcl.jsonl") if l.strip()]
calls = [r for r in teach if r["expected_action"] == "call"]
absts = [r for r in teach if r["expected_action"] == "abstain"]
cal_items = calls[:24] + absts[:24]
val_items = calls[24:32] + absts[24:32]

def fmt(it):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)

probe_layers = [2, 8, 12, 18]
E, H, I = 32, 2048, 1792

cal_xs = {li: [] for li in probe_layers}
val_xs = {li: [] for li in probe_layers}

def collect(items, store):
    hooks = [model.model.layers[li].feed_forward.register_forward_pre_hook(
        lambda mod, a, kw=None, li=li: store[li].append((a[0] if a else kw["hidden_states"]).reshape(-1, H).detach().cpu()),
        with_kwargs=True) for li in probe_layers]
    with torch.no_grad():
        for it in items:
            inp = tok(fmt(it), return_tensors="pt").to("cuda")
            model(**inp)
    for h in hooks:
        h.remove()

collect(cal_items, cal_xs)
collect(val_items, val_xs)
cal_x = {li: torch.cat(cal_xs[li], 0)[:4096].cuda().float() for li in probe_layers}
val_x = {li: torch.cat(val_xs[li], 0)[:1024].cuda().float() for li in probe_layers}
log(f"Collected cal ({len(cal_x[8])} toks) and val ({len(val_x[8])} toks) on GPU")

# Helper: compute expert outputs E_e(X_sub) for functional clustering (HC-SMoE) & REAP scores
def eval_methods(li):
    m = model.model.layers[li].feed_forward
    gup = m.experts.gate_up_proj.data.float()  # [32, 3584, 2048]
    dn = m.experts.down_proj.data.float()      # [32, 2048, 1792]
    Xc = cal_x[li]
    Xv = val_x[li]
    dt = m.gate.weight.dtype

    with torch.no_grad():
        yv_ref = m(Xv.unsqueeze(0).to(dt)).squeeze(0).float()

        # ------------------------------------------------------------------
        # METHOD 1: HC-SMoE (Hierarchical Clustering Functional Expert Merging)
        # Cluster 32 experts -> K_clust merged experts (K=9 @ 4-bit = 9.82% fp16!)
        # ------------------------------------------------------------------
        Xsub = Xc[:512]
        # Compute expert outputs [32, 512, 2048] -> flatten [32, 512*2048] or sample 256 dims
        outs = []
        for e in range(E):
            a = F.silu(Xsub @ gup[e, :I].T) * (Xsub @ gup[e, I:].T)
            y = a @ dn[e].T  # [512, 2048]
            outs.append(y.reshape(-1))
        O = torch.stack(outs, 0)  # [32, 512*2048]
        # Pairwise L2 distance matrix [32, 32]
        O_norm = O / O.norm(dim=1, keepdim=True).clamp_min(1e-8)
        sim = (O_norm @ O_norm.T).cpu()

        # Compute routing frequency weights for activation-weighted merging
        rw_c, ri_c, se_c = m.gate(Xc.to(dt), m.expert_bias)
        # LFM2 gate returns (router_logits, routing_weights, selected_experts)
        freq = torch.zeros(E, device="cuda")
        reap_score = torch.zeros(E, device="cuda")
        for e in range(E):
            mask = (se_c == e)
            if mask.any():
                w_e = ri_c[mask].float()
                freq[e] = w_e.sum()
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                Xe = Xc[rows]
                a = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                ye = a @ dn[e].T
                reap_score[e] = (ri_c[rows][mask[rows]].float() * ye.norm(dim=-1)).sum()

        # Agglomerative average-linkage clustering from 32 -> K_c
        for K_c in [16, 9]:
            clusters = [[e] for e in range(E)]
            while len(clusters) > K_c:
                best_pair = None
                best_s = -1e9
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        s_ij = sim[clusters[i]][:, clusters[j]].mean().item()
                        if s_ij > best_s:
                            best_s = s_ij
                            best_pair = (i, j)
                i, j = best_pair
                clusters[i] = clusters[i] + clusters[j]
                clusters.pop(j)

            gup_m = torch.zeros_like(gup)
            dn_m = torch.zeros_like(dn)
            for cl in clusters:
                ws = freq[cl].clamp_min(1e-4)
                ws = ws / ws.sum()
                gm = sum(ws[k] * gup[e] for k, e in enumerate(cl))
                dm = sum(ws[k] * dn[e] for k, e in enumerate(cl))
                for e in cl:
                    gup_m[e] = gm
                    dn_m[e] = dm

            orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
            m.experts.gate_up_proj.data = gup_m.to(dt)
            m.experts.down_proj.data = dn_m.to(dt)
            yv_m = m(Xv.unsqueeze(0).to(dt)).squeeze(0).float()
            m.experts.gate_up_proj.data = orig_gup
            m.experts.down_proj.data = orig_dn
            rel = (yv_m - yv_ref).norm() / yv_ref.norm()
            cos = F.cosine_similarity(yv_m, yv_ref, dim=-1).mean()
            log(f"L{li:02d} HC-SMoE K={K_c:2d} (unquant merged): rel={rel:.4f} cos={cos:.4f}")

        # ------------------------------------------------------------------
        # METHOD 2: REAP (Router-weighted Expert Activation Pruning, mask router logits!)
        # Keep top 16 experts (fits at 3-bit TCQ, 100% dims = 9.90% fp16!)
        # ------------------------------------------------------------------
        for K_keep in [24, 16]:
            keep_e = torch.topk(reap_score, K_keep).indices
            keep_mask = torch.zeros(E, dtype=torch.bool, device="cuda")
            keep_mask[keep_e] = True
            orig_bias = m.expert_bias.data.clone()
            # Mask pruned experts in router via expert_bias = -1e4 (so top-4 ALWAYS picks 4 LIVE experts!)
            new_bias = orig_bias.clone()
            new_bias[~keep_mask] = -1e4
            m.expert_bias.data = new_bias
            yv_r = m(Xv.unsqueeze(0).to(dt)).squeeze(0).float()
            m.expert_bias.data = orig_bias
            rel = (yv_r - yv_ref).norm() / yv_ref.norm()
            cos = F.cosine_similarity(yv_r, yv_ref, dim=-1).mean()
            log(f"L{li:02d} REAP keep={K_keep:2d}/32 (router-renorm, unquant): rel={rel:.4f} cos={cos:.4f}")

        # ------------------------------------------------------------------
        # METHOD 3: S=256 QTIP TCQ (256@3 + 768@2) + BCOS on GPU!
        # ------------------------------------------------------------------
        act_sq = torch.zeros(E, I, device="cuda")
        for e in range(E):
            rows = (se_c == e).any(dim=1).nonzero(as_tuple=True)[0]
            if len(rows) > 0:
                Xe = Xc[rows]
                a = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                act_sq[e] = a.pow(2).sum(0)
            else:
                act_sq[e] = gup[e, :I].norm(dim=1)
        top_idx = torch.topk(act_sq, 1024, dim=1).indices
        gup_t = torch.zeros_like(gup)
        dn_t = torch.zeros_like(dn)
        for idx_sl, bits in [(top_idx[:, :256], 3), (top_idx[:, 256:1024], 2)]:
            idx_sl = idx_sl.sort(dim=1).values
            Ik = idx_sl.shape[1]
            for e0 in range(0, E, 4):
                e1 = min(E, e0 + 4)
                wgs = [torch.cat([gup[e, idx_sl[e], :], gup[e, idx_sl[e] + I, :]], 0) for e in range(e0, e1)]
                _, _, _, _, _, rec = Q.quant_tcq(torch.cat(wgs, 0).contiguous(), bits, 256, 256, 256)
                rec = rec.cuda()
                for ki, e in enumerate(range(e0, e1)):
                    sl = slice(ki * 2 * Ik, (ki + 1) * 2 * Ik)
                    gup_t[e, idx_sl[e], :] = rec[sl][:Ik]
                    gup_t[e, idx_sl[e] + I, :] = rec[sl][Ik:]
                wds = [dn[e][:, idx_sl[e]] for e in range(e0, e1)]
                _, _, _, _, _, rec = Q.quant_tcq(torch.cat(wds, 0).contiguous(), bits, 256, 256, 256)
                rec = rec.cuda()
                for ki, e in enumerate(range(e0, e1)):
                    sl = slice(ki * H, (ki + 1) * H)
                    dn_t[e][:, idx_sl[e]] = rec[sl]
        orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
        m.experts.gate_up_proj.data = gup_t.to(dt)
        m.experts.down_proj.data = dn_t.to(dt)
        yc_t = m(Xc.unsqueeze(0).to(dt)).squeeze(0).float()
        yv_t = m(Xv.unsqueeze(0).to(dt)).squeeze(0).float()
        m.experts.gate_up_proj.data = orig_gup
        m.experts.down_proj.data = orig_dn
        yc_ref = m(Xc.unsqueeze(0).to(dt)).squeeze(0).float()
        gamma = ((yc_ref * yc_t).sum(0) / (yc_t.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        rel = (yv_t - yv_ref).norm() / yv_ref.norm()
        cos = F.cosine_similarity(yv_t, yv_ref, dim=-1).mean()
        rel_b = (yv_t * gamma.unsqueeze(0) - yv_ref).norm() / yv_ref.norm()
        cos_b = F.cosine_similarity(yv_t * gamma.unsqueeze(0), yv_ref, dim=-1).mean()
        log(f"L{li:02d} TCQ-S256 256@3+768@2 (9.2%): rel={rel:.4f} cos={cos:.4f} | +BCOS rel={rel_b:.4f} cos={cos_b:.4f}")

for li in probe_layers:
    eval_methods(li)
log("ALL DONE!")
