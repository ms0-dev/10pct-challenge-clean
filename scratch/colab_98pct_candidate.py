"""Test the 98%+ candidate on LiquidAI/LFM2-8B-A1B (~9.85% fp16):
  - 5-bit g128 embed (~88 MB) + 5-bit g128 non-experts (~485 MB) = ~573 MB
  - 32/32 experts (ZERO expert pruning!) @ 128@3 + 896@2 (1,024 dims, 2,176 bit-units) S=256 TCQ (~1,070 MB)
  - Total: ~1,648 MB = 9.88% of fp16!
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

# 1. Quantize embed to 5-bit g128 (~88 MB) and non-experts to 5-bit g128 (~485 MB) -> ~573 MB
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 5, 128)
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z
    for li, layer in enumerate(model.model.layers):
        projs = ([layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
                 if layer.is_attention_layer else [layer.conv.in_proj, layer.conv.out_proj])
        for mod in projs:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 5, 128)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
            del c, s, z
        if not hasattr(layer.feed_forward, "experts"):
            for mod in [layer.feed_forward.w1, layer.feed_forward.w2, layer.feed_forward.w3]:
                w = mod.weight.data
                c, s, z = Q.quant_rtn(w.cpu().float(), 5, 128)
                w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
                del c, s, z
torch.cuda.empty_cache()
report("5b-emb + 5b-nonexp g128 ONLY", eval_sent(model, "5b5b-nonexp"))

# 2. Quantize ALL 32 experts per layer: 128@3 + 896@2 (1,024 dims) TCQ S=256 (~1,070 MB -> ~1,648 MB = 9.88% fp16!)
N_STATES = 256
with torch.no_grad():
    for li, m in moes:
        gup = m.experts.gate_up_proj.data
        dn = m.experts.down_proj.data
        dt = gup.dtype
        for e in range(E):
            top = torch.topk(act_s[li][e], 1024).indices
            idx3 = top[:128].sort().values
            idx2 = top[128:1024].sort().values
            gup_e_new = torch.zeros_like(gup[e])
            dn_e_new = torch.zeros_like(dn[e])
            for idx, bits, br_g, bc_d in [(idx3, 3, 256, 128), (idx2, 2, 256, 128)]:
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
            log(f"  Quantized L{li:02d} (32/32 @ 128@3+896@2 TCQ S=256)")

gc.collect()
torch.cuda.empty_cache()
report("5b/5b + 32/32 TCQ-S256 128@3+896@2 (9.88%)", eval_sent(model, "5b5b-32tcq256"))
