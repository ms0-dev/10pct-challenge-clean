"""Ultra-fast (30s) train-only diagnostic for Qwen/Qwen3-0.6B at <=10.0% fp16.
Uses quant_had_lm (instant GPU 1D-Hadamard Lloyd-Max) to rapidly find what bit/channel budget works!
"""
import os, sys, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "Qwen/Qwen3-0.6B"
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()

seen_ptrs = set()
n_params = sum(p.numel() for p in model.parameters() if not (p.data_ptr() in seen_ptrs or seen_ptrs.add(p.data_ptr())))
FP16_BYTES = n_params * 2
log(f"Loaded {MID}: {n_params:,} params, 10%={0.10*FP16_BYTES/1e6:.2f} MB")

# Check token IDs of positive/negative
for w in ["positive", "negative", "Positive", "Negative", " positive", " negative"]:
    log(f"tok({w!r}) = {tok.encode(w, add_special_tokens=False)}")

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)

sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal256 = [r["sentence"][:500] for r in sst_tr.select(range(128))] + [r["text"][:500] for r in imdb_tr.select(range(128))]
dev_items = ([{"text": r["sentence"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in sst_tr.select(range(512, 562))]
             + [{"text": r["text"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in imdb_tr.select(range(512, 562))])

def eval_dev(label=""):
    ps = [fmt_s(it["text"]) for it in dev_items]
    ok_pos = tot_pos = ok_neg = tot_neg = 0
    samples = []
    for i in range(0, len(ps), 32):
        inp = tok(ps[i:i+32], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(dev_items[i:i+32]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            if len(samples) < 5: samples.append((it["expected"][:3], out_s[:18]))
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok = (it["expected"] in first)
            if it["expected"] == "positive": tot_pos += 1; ok_pos += int(ok)
            else: tot_neg += 1; ok_neg += int(ok)
        del inp, gen
    tot = ok_pos + ok_neg
    log(f"[{label}] dev={tot}/100 | pos={ok_pos}/{tot_pos} neg={ok_neg}/{tot_neg} | {samples}")
    return tot

eval_dev("BASE FP16")

L, H, I, V = len(model.model.layers), model.config.hidden_size, model.config.intermediate_size, model.model.embed_tokens.weight.shape[0]
act = {li: torch.zeros(I, device="cuda") for li in range(L)}
cal_xs = {li: [] for li in range(L)}
def make_hook(li, mlp):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"]).reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 1024: cal_xs[li].append(x.detach().cpu())
        with torch.no_grad():
            act[li] += (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).float().pow(2).sum(0)
    return _h
hooks = [l.mlp.register_forward_pre_hook(make_hook(li, l.mlp), with_kwargs=True) for li, l in enumerate(model.model.layers)]
with torch.no_grad():
    for i in range(0, len(cal256), 16):
        inp = tok([fmt_s(t) for t in cal256[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()

orig_emb = model.model.embed_tokens.weight.data.cpu().clone()
orig_attn = [{n: getattr(l.self_attn, n).weight.data.cpu().clone() for n in ("q_proj", "k_proj", "v_proj", "o_proj")} for l in model.model.layers]
orig_mlp = [{n: getattr(l.mlp, n).weight.data.cpu().clone() for n in ("gate_proj", "up_proj", "down_proj")} for l in model.model.layers]

def quant_had_fast(W_gpu, bits, group=128):
    if bits == 1:
        R = Q.fwht(W_gpu.float(), group).view(W_gpu.shape[0], -1, group)
        sc = R.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        Rq = torch.where(R >= 0, sc, -sc).view(W_gpu.shape)
        return Q.fwht(Rq, group).to(torch.bfloat16)
    elif bits in (2, 3):
        # Run on GPU!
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
    else:
        c, s, z = Q.quant_rtn(W_gpu.cpu().float(), bits, group)
        return Q.dequant_rtn(c, s, z, dtype=torch.bfloat16).to(W_gpu.device)

def quant_embed(mode):
    with torch.no_grad():
        W = orig_emb.cuda()
        if mode == "2b_all":
            out = quant_had_fast(W, 2, 128)
            mb = W.numel() * 2 / 8 / 1e6 + (W.numel() // 128) * 2 / 1e6
        elif mode == "4b_32k_2b_tail":
            hi = torch.cat([torch.arange(0, 32768), torch.arange(151640, V)])
            lo = torch.arange(32768, 151640)
            out = torch.empty_like(W)
            out[hi] = quant_had_fast(W[hi], 4, 128)
            out[lo] = quant_had_fast(W[lo], 2, 128)
            mb = (hi.numel() * H * 4 + lo.numel() * H * 2) / 8 / 1e6 + (W.numel() // 128) * 2 / 1e6
        elif mode == "3b_32k_1b_tail":
            hi = torch.cat([torch.arange(0, 32768), torch.arange(151640, V)])
            lo = torch.arange(32768, 151640)
            out = torch.empty_like(W)
            out[hi] = quant_had_fast(W[hi], 3, 128)
            out[lo] = quant_had_fast(W[lo], 1, 128)
            mb = (hi.numel() * H * 3 + lo.numel() * H * 1) / 8 / 1e6 + (W.numel() // 128) * 2 / 1e6
        model.model.embed_tokens.weight.data.copy_(out)
    return mb

# Quick sensitivity check!
for em in ["2b_all", "3b_32k_1b_tail", "4b_32k_2b_tail"]:
    mb = quant_embed(em)
    eval_dev(f"EMB-ONLY {em} ({mb:.1f}MB)")

def test_cfg(name, emb_mode, attn_b, mlp_keep, mlp_b):
    emb_mb = quant_embed(emb_mode)
    attn_mb = mlp_mb = 0.0
    with torch.no_grad():
        for li, l in enumerate(model.model.layers):
            ab = attn_b(li) if callable(attn_b) else attn_b
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                W = orig_attn[li][n].cuda()
                getattr(l.self_attn, n).weight.data.copy_(quant_had_fast(W, ab, 128))
                attn_mb += W.numel() * ab / 8 / 1e6 + (W.numel() // 128) * 2 / 1e6
            wg, wu, wd = orig_mlp[li]["gate_proj"].cuda(), orig_mlp[li]["up_proj"].cuda(), orig_mlp[li]["down_proj"].cuda()
            Xc = torch.cat(cal_xs[li], 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
            yc_ref = ((F.silu(Xc @ wg.T) * (Xc @ wu.T)) @ wd.T).float()
            k = mlp_keep(li) if callable(mlp_keep) else mlp_keep
            mb_ = mlp_b(li) if callable(mlp_b) else mlp_b
            idx = torch.topk(act[li], k).indices.sort().values
            wg_n, wu_n, wd_n = torch.zeros_like(wg), torch.zeros_like(wu), torch.zeros_like(wd)
            wg_n[idx] = quant_had_fast(wg[idx], mb_, 128)
            wu_n[idx] = quant_had_fast(wu[idx], mb_, 128)
            wd_n[:, idx] = quant_had_fast(wd[:, idx], mb_, 128)
            yc_q = ((F.silu(Xc @ wg_n.T) * (Xc @ wu_n.T)) @ wd_n.T).float()
            gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
            wd_n.mul_(gamma.view(-1, 1).to(torch.bfloat16))
            l.mlp.gate_proj.weight.data.copy_(wg_n)
            l.mlp.up_proj.weight.data.copy_(wu_n)
            l.mlp.down_proj.weight.data.copy_(wd_n)
            mlp_mb += 3 * H * k * mb_ / 8 / 1e6
    tot = emb_mb + attn_mb + mlp_mb + 4.0
    eval_dev(f"{name} (~{tot:.1f}MB={tot/(FP16_BYTES/1e6)*100:.1f}%)")

# Test full-model 10% configs!
test_cfg("3b_32k_1b + attn2b + mlp2048@2b", "3b_32k_1b_tail", 2, 2048, 2)
test_cfg("3b_32k_1b + attn2b + mlp3072@1b", "3b_32k_1b_tail", 2, 3072, 1)
test_cfg("3b_32k_1b + attn3b + mlp1024@2b", "3b_32k_1b_tail", 3, 1024, 2)
test_cfg("2b_all + attn2b + mlp1536@2b", "2b_all", 2, 1536, 2)
# Also check 3-bit everywhere (upper bound reference, ~18.7% fp16)
test_cfg("UPPER-BOUND: 4b/2b + attn3b + mlp3072@3b", "4b_32k_2b_tail", 3, 3072, 3)
