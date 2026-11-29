"""5-minute dev test on Colab L4 GPU:
Calibrate REAP-16 + 1,472@3-bit S=64 TCQ + BCOS (~9.62% fp16) on 64 unlabelled sentiment texts
from SST-2 train + IMDB train ONLY (zero test items, zero Yelp/Amazon unseen-source items),
then measure exact BASE-CORRECT RETENTION on 400 held-out items across 4 sources
(SST-2 val, IMDB test, UNSEEN Yelp test, UNSEEN Amazon test).
"""
import gc, time, json, torch
import torch.nn.functional as F
from datasets import load_dataset
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

# 1. Load calibration (train only: SST-2 train + IMDB train) and 400-item dev probe (4 sources, 2 unseen)
sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal_texts = [r["sentence"] for r in sst_tr.select(range(32))] + [r["text"] for r in imdb_tr.select(range(32))]

sst_val = load_dataset("nyu-mll/glue", "sst2", split="validation")
imdb_te = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=42)
yelp_te = load_dataset("fancyzhx/yelp_polarity", split="test").shuffle(seed=42)
amz_te = load_dataset("fancyzhx/amazon_polarity", split="test").shuffle(seed=42)

probe = []
for src_name, ds, text_col, lab_col in [
    ("sst2", sst_val, "sentence", "label"),
    ("imdb", imdb_te, "text", "label"),
    ("yelp_unseen", yelp_te, "text", "label"),
    ("amazon_unseen", amz_te, "content", "label"),
]:
    for c, lab in [(0, "negative"), (1, "positive")]:
        cnt = 0
        for r in ds:
            if r[lab_col] == c:
                probe.append((src_name, r[text_col][:500], lab))
                cnt += 1
                if cnt == 50:
                    break
log(f"Loaded {len(cal_texts)} train cal texts + {len(probe)} 4-source probe items")

def eval_sent(m, label):
    prompts = [fmt_s(txt) for _, txt, _ in probe]
    oks = []
    bs = 16
    for i in range(0, len(prompts), bs):
        inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = m.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, (_, _, gold) in enumerate(probe[i:i+bs]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip().lower()
            first = out_s.split()[0] if out_s else ""
            oks.append(gold in first)
        del inp, gen
    log(f"[{label}] acc={sum(oks)}/{len(oks)} ({sum(oks)/len(oks)*100:.2f}%)")
    return oks

# 2. Evaluate fresh BASE FP16 on the 400-item probe (model is already fresh BASE FP16 on CUDA!)
base_oks = eval_sent(model, "BASE FP16")

# 3. Collect REAP + per-channel activation scores + BCOS inputs on the 64 unlabelled train texts
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
E, H, I = 32, 2048, 1792
K_KEEP = 16
DIMS_3B = 1472  # 16 experts * 1472 dims * 3-bit TCQ + 4-bit g64 non-experts = ~9.62% fp16!

reap_s = {li: torch.zeros(E, device="cuda") for li, _ in moes}
act_s = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
cal_xs = {li: [] for li, _ in moes}

def make_hook(li, m):
    def _h(mod, args_, kwargs=None):
        x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 1536:
            cal_xs[li].append(x.detach().cpu())
        with torch.no_grad():
            _, ri, se = m.gate(x, m.expert_bias)
            gup = m.experts.gate_up_proj.data
            dn = m.experts.down_proj.data
            for e in torch.unique(se).tolist():
                mask = (se == e)
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                a = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                act_s[li][e] += a.float().pow(2).sum(0)
                ye = a @ dn[e].T
                w_e = ri[rows][mask[rows]].float()
                reap_s[li][e] += (w_e * ye.float().norm(dim=-1)).sum()
    return _h

hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for txt in cal_texts:
        model(**tok(fmt_s(txt), return_tensors="pt").to("cuda"))
for h in hooks:
    h.remove()
log("Collected 64-text sentiment REAP + activation + BCOS stats")

# 4. Quantize embed + non-experts to 4-bit RTN on CPU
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
log("Quantized embed + non-experts to 4-bit RTN")

# 5. Quantize top-16 REAP experts per layer @ 1,472x3b S=64 TCQ + BCOS (~9.62% fp16!)
N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        Xc = torch.cat(cal_xs[li], 0)[:1536].to(device="cuda", dtype=m.gate.weight.dtype)
        yc_ref = m(Xc.unsqueeze(0)).squeeze(0).float()

        keep_e = torch.topk(reap_s[li], K_KEEP).indices.sort().values
        keep_mask = torch.zeros(E, dtype=torch.bool, device="cuda")
        keep_mask[keep_e] = True
        m.expert_bias.data[~keep_mask] = -1e4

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

        # Closed-form BCOS per-output-channel scale
        yc_q = m(Xc.unsqueeze(0)).squeeze(0).float()
        gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        dn.mul_(gamma.view(1, -1, 1).to(dt))
        del Xc, yc_ref, yc_q, gamma
        cal_xs[li] = []
        if li in (2, 8, 12, 18, 23):
            log(f"  Quantized MoE L{li:02d} (REAP-16 @ 1472x3b TCQ + BCOS)")

gc.collect()
torch.cuda.empty_cache()

q_oks = eval_sent(model, "REAP16-TCQ3b-BCOS 9.62%")

# Print exact retention overall, per class, and per source!
bc = sum(base_oks)
kp = sum(b and q for b, q in zip(base_oks, q_oks))
print(f"\n=== OVERALL RETENTION: {kp}/{bc} = {kp/bc*100:.2f}% (Base acc: {bc}/{len(base_oks)} = {bc/len(base_oks)*100:.2f}%) ===")
for cl in ["negative", "positive"]:
    idx = [i for i, (_, _, g) in enumerate(probe) if g == cl]
    bc_c = sum(base_oks[i] for i in idx)
    kp_c = sum(base_oks[i] and q_oks[i] for i in idx)
    print(f"  Class {cl:10s}: base={bc_c}/{len(idx)} ({bc_c/len(idx)*100:5.1f}%) | ret={kp_c}/{bc_c} = {kp_c/bc_c*100:6.2f}%")
for src in ["sst2", "imdb", "yelp_unseen", "amazon_unseen"]:
    idx = [i for i, (s, _, _) in enumerate(probe) if s == src]
    bc_s = sum(base_oks[i] for i in idx)
    kp_s = sum(base_oks[i] and q_oks[i] for i in idx)
    print(f"  Source {src:14s}: base={bc_s}/{len(idx)} ({bc_s/len(idx)*100:5.1f}%) | ret={kp_s}/{bc_s} = {kp_s/bc_s*100:6.2f}%")
