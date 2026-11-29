"""Fast train-only diagnostic probe for ibm-granite/granite-3.1-3b-a800m-instruct at <=10% fp16.
Tests REAP expert pruning + 3-bit/2-bit (both Hadamard-LM and RTN) + 4-bit non-experts + BCOS
on a 100-item train-only dev split (ZERO exam items touched!).
"""
import gc, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "ibm-granite/granite-3.1-3b-a800m-instruct"
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

log("Loading Granite 3.1 3B-A800M in bf16 on CUDA...")
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()

seen_ptrs = set()
n_params = sum(p.numel() for p in model.parameters() if not (p.data_ptr() in seen_ptrs or seen_ptrs.add(p.data_ptr())))
FP16_BYTES = n_params * 2
log(f"Loaded: {n_params:,} params, fp16={FP16_BYTES/1e9:.3f} GB, 10%={0.10*FP16_BYTES/1e6:.2f} MB")

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal256 = [r["sentence"][:500] for r in sst_tr.select(range(128))] + [r["text"][:500] for r in imdb_tr.select(range(128))]
dev_items = ([{"text": r["sentence"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in sst_tr.select(range(512, 562))]
             + [{"text": r["text"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in imdb_tr.select(range(512, 562))])

def eval_dev(label=""):
    ps = [fmt_s(it["text"]) for it in dev_items]
    ok_pos = tot_pos = ok_neg = tot_neg = 0
    samples = []
    for i in range(0, len(ps), 8):
        inp = tok(ps[i:i+8], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(dev_items[i:i+8]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            if len(samples) < 5: samples.append((it["expected"][:3], out_s[:22]))
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok = (it["expected"] in first)
            if it["expected"] == "positive": tot_pos += 1; ok_pos += int(ok)
            else: tot_neg += 1; ok_neg += int(ok)
        del inp, gen
    tot = ok_pos + ok_neg
    log(f"[{label}] dev={tot}/100 | pos={ok_pos}/{tot_pos} neg={ok_neg}/{tot_neg} | {samples}")
    return tot

eval_dev("BASE FP16")

moes = [(li, l.block_sparse_moe) for li, l in enumerate(model.model.layers)]
E, twoI, H = moes[0][1].experts.gate_up_proj.shape
I = twoI // 2
TOP_K = model.config.num_experts_per_tok
log(f"MoE: {len(moes)} layers, E={E}, I={I}, H={H}, top_k={TOP_K}")

act = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
reap = {li: torch.zeros(E, device="cuda") for li, _ in moes}
cal_xs = {li: [] for li, _ in moes}

def make_hook(li, m):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"]).reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 1024: cal_xs[li].append(x.detach().cpu())
        with torch.no_grad():
            _, top_w, top_e = m.router(x)
            w_in = m.experts.gate_up_proj.data
            w_out = m.experts.down_proj.data
            for e in torch.unique(top_e).tolist():
                rows, kpos = torch.where(top_e == e)
                Xe = x[rows]
                g, u = (Xe @ w_in[e].T).chunk(2, dim=-1)
                av = F.silu(g) * u
                act[li][e] += av.float().pow(2).sum(0)
                out_e = av @ w_out[e].T
                reap[li][e] += (top_w[rows, kpos].float() * out_e.float().norm(dim=-1)).sum()
    return _h

hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for i in range(0, len(cal256), 8):
        inp = tok([fmt_s(t) for t in cal256[i:i+8]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()
torch.cuda.empty_cache()
log("Collected cal256 channel act + REAP expert scores")

orig_emb = model.model.embed_tokens.weight.data.cpu().clone()
orig_attn = [{n: getattr(l.self_attn, n).weight.data.cpu().clone() for n in ("q_proj", "k_proj", "v_proj", "o_proj")} for l in model.model.layers]
orig_moe = [(m.router.weight.data.cpu().clone(), m.experts.gate_up_proj.data.cpu().clone(), m.experts.down_proj.data.cpu().clone()) for _, m in moes]

def quant_had_gpu(W_gpu, bits, group=128):
    o, d = W_gpu.shape
    g = group
    while d % g != 0: g //= 2
    R = Q.fwht(W_gpu.float(), g).view(o, d // g, g)
    std = R.std(dim=-1, keepdim=True).clamp_min(1e-8)
    Z = R / std
    T = (Q.LM2_T if bits == 2 else Q.LM3_T).to(W_gpu.device)
    C = (Q.LM2_C_VP if bits == 2 else Q.LM3_C_VP).to(W_gpu.device)
    codes = torch.bucketize(Z, T)
    Rq = (C[codes] * std).view(o, d)
    return Q.fwht(Rq, g).to(torch.bfloat16)

def quant_rtn_gpu(W_gpu, bits, group=64):
    o, d = W_gpu.shape
    g = group
    while d % g != 0: g //= 2
    X = W_gpu.float().view(o, d // g, g)
    qm = (1 << bits) - 1
    lo, hi = X.amin(-1, keepdim=True), X.amax(-1, keepdim=True)
    full = (hi - lo).clamp_min(1e-8)
    bs_ = bz_ = bm_ = None
    for a in (0.6, 0.75, 0.85, 0.95, 1.0):
        sc = (full * a / qm).clamp_min(1e-8)
        zc = (-(lo + full * (1 - a) / 2) / sc).round()
        r = (torch.clamp(torch.round(X / sc + zc), 0, qm) - zc) * sc
        m = (X - r).pow(2).mean(-1, keepdim=True)
        if bs_ is None: bs_, bz_, bm_ = sc, zc, m
        else:
            k = m < bm_
            bs_ = torch.where(k, sc, bs_); bz_ = torch.where(k, zc, bz_); bm_ = torch.where(k, m, bm_)
    codes = torch.clamp(torch.round(X / bs_ + bz_), 0, qm)
    return ((codes - bz_) * bs_).view(o, d).to(torch.bfloat16)

def quant_non_experts(emb_bits, attn_bits, emb_g=128, attn_g=64):
    with torch.no_grad():
        model.model.embed_tokens.weight.data.copy_(quant_rtn_gpu(orig_emb.cuda(), emb_bits, emb_g))
        for li, l in enumerate(model.model.layers):
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(l.self_attn, n).weight.data.copy_(quant_rtn_gpu(orig_attn[li][n].cuda(), attn_bits, attn_g))

def call_moe(m, Xc):
    out = m(Xc.unsqueeze(0))
    return (out[0] if isinstance(out, tuple) else out).reshape(-1, Xc.shape[-1]).float()

quant_non_experts(4, 4, 128, 64)
eval_dev("4b-emb + 4b-attn + BF16-MoE")

def test_strategy(name, e_kept, k_keep, bits, mode="had", mask_router=True, use_bcos=True):
    # Physically mask pruned experts in router by adding a hook OR setting their weights to 0?
    # Better: patch router forward to mask pruned experts to -inf (exact equivalent of physically dropping those experts!)
    orig_forwards = []
    with torch.no_grad():
        for li, m in moes:
            m.router.weight.data.copy_(orig_moe[li][0].cuda())
            w_in = orig_moe[li][1].cuda()
            w_out = orig_moe[li][2].cuda()
            m.experts.gate_up_proj.data.copy_(w_in)
            m.experts.down_proj.data.copy_(w_out)
            Xc = torch.cat(cal_xs[li], 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
            yc_ref = call_moe(m, Xc)

            kept_e = torch.topk(reap[li], e_kept).indices.sort().values
            if mask_router and e_kept < E:
                pruned_mask = torch.ones(E, dtype=torch.bool, device="cuda")
                pruned_mask[kept_e] = False
                orig_forwards.append((m.router, m.router.forward))
                def _make_rf(rtr, pm):
                    def _rf(hidden_states):
                        logits = F.linear(hidden_states, rtr.weight).float()
                        logits = logits.masked_fill(pm.unsqueeze(0), -1e4)
                        top_k_logits, top_k_index = logits.topk(rtr.top_k, dim=-1)
                        top_k_weights = torch.softmax(top_k_logits, dim=-1).type_as(hidden_states)
                        return logits, top_k_weights, top_k_index
                    return _rf
                m.router.forward = _make_rf(m.router, pruned_mask)

            w_in_n = torch.zeros_like(w_in)
            w_out_n = torch.zeros_like(w_out)
            top_idx = torch.topk(act[li][kept_e], k_keep, dim=1).indices.sort(dim=1).values
            qfn = (lambda W: quant_had_gpu(W, bits, 128)) if mode == "had" else (lambda W: quant_rtn_gpu(W, bits, 64))
            for k, e in enumerate(kept_e.tolist()):
                idx = top_idx[k]
                if bits == 16:
                    w_in_n[e, idx, :] = w_in[e, idx, :]
                    w_in_n[e, idx + I, :] = w_in[e, idx + I, :]
                    w_out_n[e, :, idx] = w_out[e, :, idx]
                else:
                    Wg = torch.cat([w_in[e, idx, :], w_in[e, idx + I, :]], 0)
                    rg = qfn(Wg)
                    w_in_n[e, idx, :] = rg[:k_keep]
                    w_in_n[e, idx + I, :] = rg[k_keep:]
                    w_out_n[e, :, idx] = qfn(w_out[e, :, idx])
            m.experts.gate_up_proj.data.copy_(w_in_n)
            m.experts.down_proj.data.copy_(w_out_n)
            if use_bcos:
                yc_q = call_moe(m, Xc)
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                m.experts.down_proj.data.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
            del w_in, w_out, w_in_n, w_out_n, Xc, yc_ref
    est_moe_mb = len(moes) * e_kept * 3 * H * k_keep * bits / 8 / 1e6
    est_tot = 152.0 + est_moe_mb
    eval_dev(f"{name} (~{est_tot:.0f}MB={est_tot/(FP16_BYTES/1e6)*100:.1f}%)")
    for rtr, fwd in orig_forwards: rtr.forward = fwd
    torch.cuda.empty_cache()

# 0. Check REAP-18 BF16 (upper bound of expert pruning alone!)
test_strategy("REAP-18 512@bf16 (router-masked)", 18, 512, 16, mode="had", mask_router=True)
# 1. REAP-18, ALL 512 dims @ 3-bit (Hadamard-LM & RTN) -> ~9.9% fp16!
test_strategy("REAP-18 512@3b-had", 18, 512, 3, mode="had", mask_router=True)
test_strategy("REAP-18 512@3b-rtn", 18, 512, 3, mode="rtn", mask_router=True)
# 2. REAP-24, 384/512 dims @ 3-bit -> ~9.9% fp16!
test_strategy("REAP-24 384@3b-had", 24, 384, 3, mode="had", mask_router=True)
# 3. REAP-26, ALL 512 dims @ 2-bit -> ~9.7% fp16!
test_strategy("REAP-26 512@2b-had", 26, 512, 2, mode="had", mask_router=True)
# 4. REAP-16, ALL 512 dims @ 3-bit -> ~9.2% fp16!
test_strategy("REAP-16 512@3b-had", 16, 512, 3, mode="had", mask_router=True)
# 5. REAP-14, ALL 512 dims @ 4-bit -> ~10.0% fp16!
test_strategy("REAP-14 512@4b-rtn", 14, 512, 4, mode="rtn", mask_router=True)
