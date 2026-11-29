"""3-minute surgical ablation on Colab L4 GPU to find where the 5.6% gap (94.37% -> 98%+) came from:
1. Reload fresh BASE FP16 -> check 4-bit non-experts ONLY (experts fp16) -> how much does 4-bit non-experts cost?
2. Test 32/32 experts (ZERO expert pruning!) + TCQ S=64 (384@3 + 640@2, ~9.85% fp16) WITH and WITHOUT BCOS!
3. Test REAP-24/32 + TCQ S=64 (768@3 + 384@2, ~9.85% fp16) WITH and WITHOUT BCOS!
"""
import gc, time, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

def report(label, q_oks):
    bc = sum(base_oks)
    kp = sum(b and q for b, q in zip(base_oks, q_oks))
    neg_i = [i for i, (_, _, g) in enumerate(probe) if g == "negative"]
    pos_i = [i for i, (_, _, g) in enumerate(probe) if g == "positive"]
    rn = sum(base_oks[i] and q_oks[i] for i in neg_i) / sum(base_oks[i] for i in neg_i) * 100
    rp = sum(base_oks[i] and q_oks[i] for i in pos_i) / sum(base_oks[i] for i in pos_i) * 100
    srcs = []
    for s in ["sst2", "imdb", "yelp_unseen", "amazon_unseen"]:
        si = [i for i, (sn, _, _) in enumerate(probe) if sn == s]
        rs = sum(base_oks[i] and q_oks[i] for i in si) / sum(base_oks[i] for i in si) * 100
        srcs.append(f"{s[:4]}={rs:.1f}%")
    log(f"==> {label:32s}: RET={kp}/{bc} ({kp/bc*100:.2f}%) | neg={rn:.1f}% pos={rp:.1f}% | " + " ".join(srcs))

# Free old model cleanly
for _v in ["model", "moes", "m", "gup", "dn", "cal_xs"]:
    if _v in globals():
        del globals()[_v]
gc.collect()
torch.cuda.empty_cache()

# 1. Reload fresh BASE FP16 and quantize ONLY non-experts + embed to 4-bit RTN
model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16, device_map="cuda").eval()
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
E, H, I = 32, 2048, 1792

with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 4, 128)
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z
    for li, layer in enumerate(model.model.layers):
        projs = ([layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
                 if layer.is_attention_layer else [layer.conv.in_proj, layer.conv.out_proj])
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
report("4-bit non-exp ONLY (MoE fp16)", eval_sent(model, "4b-nonexp"))

# 2. Test 32/32 experts (ZERO expert pruning!) + 384@3 + 640@2 TCQ S=64 (~9.85% fp16), NO BCOS!
# Wait: 384*3 + 640*2 = 2,432 bit-units/expert -> exact 9.85% fp16!
N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        gup = m.experts.gate_up_proj.data
        dn = m.experts.down_proj.data
        dt = gup.dtype
        for e in range(E):
            top = torch.topk(act_s[li][e], 1024).indices
            idx3 = top[:384].sort().values
            idx2 = top[384:1024].sort().values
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
            log(f"  Quantized L{li:02d} (32/32 @ 384@3+640@2 TCQ S=64)")

gc.collect()
torch.cuda.empty_cache()
report("32/32 TCQ 384@3+640@2 (9.85%)", eval_sent(model, "32/32-TCQ"))
