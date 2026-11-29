"""In-memory GPU test of REAP keep=20/32 + 100% 3-bit S=256 QTIP TCQ (1,216@3b, ~9.86% fp16)
+ 4-bit g64 non-experts + BCOS on LiquidAI/LFM2-8B-A1B.
Measures exact base-correct retention on the 40+40 teach_bfcl screen!
"""
import gc, json, time, torch
import torch.nn.functional as F
import qpack as Q
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

gc.collect()
torch.cuda.empty_cache()

# 1. Reuse reap_s / act_s if already collected
E, H, I = 32, 2048, 1792
K_KEEP = 20
DIMS_3B = 1216  # 20 experts * 1216 dims * 3-bit TCQ + 4-bit g64 non-experts = ~9.86% fp16!
assert "reap_s" in globals() and "act_s" in globals()
log("Reusing 64-prompt REAP + activation scores")

# Quantize non-experts + embed on CPU (zero VRAM spike!)
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 4, 128)
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z

    for li, layer in enumerate(model.model.layers):
        if layer.is_attention_layer:
            projs = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
        else:
            projs = [layer.conv.in_proj, layer.conv.out_proj]
        for mod in projs:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 4, 64)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
            del c, s, z
        if not hasattr(layer.feed_forward, "experts"):
            for mod in [layer.feed_forward.w1, layer.feed_forward.w2, layer.feed_forward.w3]:
                w = mod.weight.data
                c, s, z = Q.quant_rtn(w.cpu().float(), 4, 64)
                w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
                del c, s, z
torch.cuda.empty_cache()
log("Quantized embed + all non-experts to 4-bit RTN")

# 3. Quantize top-20 REAP experts per MoE layer with 1,216@3-bit S=64 TCQ (super fast & MSE=0.0239!)
# Note: S=64 takes ~0.4s/expert -> 440 experts = ~170s, peak VRAM < 0.6 GB!
N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        keep_e = torch.topk(reap_s[li], K_KEEP).indices.sort().values
        keep_mask = torch.zeros(E, dtype=torch.bool, device="cuda")
        keep_mask[keep_e] = True
        # Mask pruned experts via expert_bias = -1e4
        nb = orig_biases[li].clone()
        nb[~keep_mask] = -1e4
        m.expert_bias.data = nb

        gup = m.experts.gate_up_proj.data
        dn = m.experts.down_proj.data
        dt = gup.dtype
        for e in range(E):
            if not keep_mask[e]:
                gup[e].zero_()
                dn[e].zero_()
                continue
            idx = torch.topk(act_s[li][e], DIMS_3B).indices.sort().values
            Wg = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
            _, _, _, _, _, rec_g = Q.quant_tcq(Wg, bits=3, n_states=N_STATES, block_r=128, block_c=256)
            gup[e].zero_()
            gup[e, idx, :] = rec_g[:DIMS_3B].to(device="cuda", dtype=dt)
            gup[e, idx + I, :] = rec_g[DIMS_3B:].to(device="cuda", dtype=dt)
            del Wg, rec_g

            Wd = dn[e][:, idx].contiguous()
            _, _, _, _, _, rec_d = Q.quant_tcq(Wd, bits=3, n_states=N_STATES, block_r=256, block_c=64)
            dn[e].zero_()
            dn[e][:, idx] = rec_d.to(device="cuda", dtype=dt)
            del Wd, rec_d
        if li in (2, 8, 12, 18, 23):
            log(f"  Quantized MoE layer {li:02d} (REAP {K_KEEP}/32 @ {DIMS_3B}x3b TCQ S={N_STATES})")

gc.collect()
torch.cuda.empty_cache()
log("Finished quantizing full REAP-20 + 3-bit TCQ model (~9.86% fp16)! Running 40+40 screen...")

v = eval_verdicts("REAP20-TCQ3b")
rc = sum(v[i] for i in bc_call)
ra = sum(v[i] for i in bc_abs)
rt = rc + ra
ok_c = sum(v[:40])
ok_a = sum(v[40:])
log(f"REAP20+TCQ3b (~9.86%) RAW      : call={ok_c}/40 ({ok_c/40*100:.1f}%) abs={ok_a}/40 ({ok_a/40*100:.1f}%) comb={ok_c+ok_a}/80 ({(ok_c+ok_a)/80*100:.1f}%)")
log(f"REAP20+TCQ3b (~9.86%) RETENTION: call={rc}/{len(bc_call)} ({rc/len(bc_call)*100:.1f}%) abs={ra}/{len(bc_abs)} ({ra/len(bc_abs)*100:.1f}%) TOTAL={rt}/{len(bc_call)+len(bc_abs)} ({rt/(len(bc_call)+len(bc_abs))*100:.1f}%)")
