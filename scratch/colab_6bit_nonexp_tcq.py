"""Test 8-bit embed + 6-bit non-experts (virtually lossless!) + 32/32 TCQ S=64 (256@3+576@2) = ~9.79% fp16
on LiquidAI/LFM2-8B-A1B on the 400-item 4-source commercial sentiment probe!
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

# 1. Quantize embed to 8-bit g128 (~134 MB) and non-experts to 6-bit g64 (~555 MB) -> total ~689 MB
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 8, 128)
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z
    for li, layer in enumerate(model.model.layers):
        projs = ([layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
                 if layer.is_attention_layer else [layer.conv.in_proj, layer.conv.out_proj])
        for mod in projs:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 6, 64)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
            del c, s, z
        if not hasattr(layer.feed_forward, "experts"):
            for mod in [layer.feed_forward.w1, layer.feed_forward.w2, layer.feed_forward.w3]:
                w = mod.weight.data
                c, s, z = Q.quant_rtn(w.cpu().float(), 6, 64)
                w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
                del c, s, z
torch.cuda.empty_cache()
report("8b-emb + 6b-nonexp ONLY", eval_sent(model, "8b6b-nonexp"))

# 2. Quantize all 32 experts per layer: 256@3 + 576@2 TCQ S=64 (1920 bit-units = ~944 MB -> total ~1633 MB = 9.79% fp16!)
N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        gup = m.experts.gate_up_proj.data
        dn = m.experts.down_proj.data
        dt = gup.dtype
        for e in range(E):
            top = torch.topk(act_s[li][e], 832).indices
            idx3 = top[:256].sort().values
            idx2 = top[256:832].sort().values
            gup_e_new = torch.zeros_like(gup[e])
            dn_e_new = torch.zeros_like(dn[e])
            for idx, bits, br_g, bc_d in [(idx3, 3, 256, 256), (idx2, 2, 128, 64)]:
                Ik = len(idx)
                Wg = torch.cat([gup[e, idx, :], gup[e, idx + I, :]], 0).contiguous()
                _, _, _, _, _, rec_g = Q.quant_tcq(Wg, bits=bits, n_states=N_STATES, block_r=br_g, block_c=256)
                gup_e_new[idx, :] = rec_g[:Ik].to(device="cuda", dtype=dt)
                gup_e_new[idx + I, :] = rec_g[Ik:].to(device="cuda", dtype=dt)
                del Wg, rec_g
                Wd = dn[e][:, idx].contiguous()
                _, _, _, _, _, rec_d = Q.quant_tcq(Wd, bits=bits, n_states=N_STATES, block_r=256, block_c=bc_d)
                dn_e_new[:, idx] = rec_d.to(device="cuda", dtype=dt)
                del Wd, rec_d
            gup[e].copy_(gup_e_new)
            dn[e].copy_(dn_e_new)
            del gup_e_new, dn_e_new
        if li in (2, 8, 12, 18, 23):
            log(f"  Quantized L{li:02d} (32/32 @ 256@3+576@2 TCQ S=64)")

gc.collect()
torch.cuda.empty_cache()
report("8b/6b + 32/32 TCQ 256@3+576@2 (9.79%)", eval_sent(model, "8b6b-TCQ"))
