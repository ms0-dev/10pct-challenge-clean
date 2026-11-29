"""Test the sweet spot on LiquidAI/LFM2-8B-A1B (~9.70% fp16):
  - 6-bit g128 embed (~105 MB) + 5-bit g64 non-experts (~508 MB) = ~613 MB
  - REAP-26/32 (drops only the 6 coldest experts/layer) @ 512@3 + 512@2 TCQ S=64 (~1,000 MB)
  - Total: ~1,618 MB = 9.70% of fp16!
Logs retention after each stage (non-exp only -> +REAP-26 -> +TCQ 512@3+512@2).
"""
import gc, time, torch
from transformers import AutoModelForCausalLM
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

for _v in ["model", "moes", "m", "gup", "dn"]:
    if _v in globals():
        del globals()[_v]
gc.collect()
torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16, device_map="cuda").eval()
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
E, H, I = 32, 2048, 1792

# 1. Quantize embed to 6-bit g128 and non-experts to 5-bit g64 on CPU
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 6, 128)
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z
    for li, layer in enumerate(model.model.layers):
        projs = ([layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
                 if layer.is_attention_layer else [layer.conv.in_proj, layer.conv.out_proj])
        for mod in projs:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 5, 64)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
            del c, s, z
        if not hasattr(layer.feed_forward, "experts"):
            for mod in [layer.feed_forward.w1, layer.feed_forward.w2, layer.feed_forward.w3]:
                w = mod.weight.data
                c, s, z = Q.quant_rtn(w.cpu().float(), 5, 64)
                w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
                del c, s, z
torch.cuda.empty_cache()
report("6b-emb + 5b-nonexp ONLY", eval_sent(model, "6b5b-nonexp"))

# 2. Apply REAP-26/32 mask (before quantizing experts) and check retention!
K_KEEP = 26
keep_masks = {}
with torch.no_grad():
    for li, m in moes:
        keep_e = torch.topk(reap_s[li], K_KEEP).indices.sort().values
        km = torch.zeros(E, dtype=torch.bool, device="cuda")
        km[keep_e] = True
        keep_masks[li] = km
        m.expert_bias.data[~km] = -1e4
report("6b/5b + REAP-26/32 (MoE fp16)", eval_sent(model, "6b5b-reap26"))

# 3. Quantize the 26 kept experts per layer: 512@3 + 512@2 TCQ S=64 (~1,618 MB = 9.70% fp16!)
N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        km = keep_masks[li]
        gup = m.experts.gate_up_proj.data
        dn = m.experts.down_proj.data
        dt = gup.dtype
        for e in range(E):
            if not km[e]:
                gup[e].zero_()
                dn[e].zero_()
                continue
            top = torch.topk(act_s[li][e], 1024).indices
            idx3 = top[:512].sort().values
            idx2 = top[512:1024].sort().values
            gup_e_new = torch.zeros_like(gup[e])
            dn_e_new = torch.zeros_like(dn[e])
            for idx, bits in [(idx3, 3), (idx2, 2)]:
                Ik = len(idx)
                Wg = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
                _, _, _, _, _, rec_g = Q.quant_tcq(Wg, bits=bits, n_states=N_STATES, block_r=256, block_c=256)
                gup_e_new[idx, :] = rec_g[:Ik].to(device="cuda", dtype=dt)
                gup_e_new[idx + I, :] = rec_g[Ik:].to(device="cuda", dtype=dt)
                del Wg, rec_g
                Wd = dn[e][:, idx].contiguous()
                _, _, _, _, _, rec_d = Q.quant_tcq(Wd, bits=bits, n_states=N_STATES, block_r=256, block_c=256)
                dn_e_new[:, idx] = rec_d.to(device="cuda", dtype=dt)
                del Wd, rec_d
            gup[e].copy_(gup_e_new)
            dn[e].copy_(dn_e_new)
            del gup_e_new, dn_e_new
        if li in (2, 8, 12, 18, 23):
            log(f"  Quantized L{li:02d} (REAP-26 @ 512@3+512@2 TCQ S=64)")

gc.collect()
torch.cuda.empty_cache()
report("6b/5b + REAP26 512@3+512@2 (9.70%)", eval_sent(model, "6b5b-reap26-tcq"))
