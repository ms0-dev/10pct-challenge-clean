"""30-second probe for Qwen/Qwen3-0.6B at <=10.0% fp16:
Tests RTN (vs Hadamard) + ShortGPT layer-pruning (keeping best K/28 layers at 3-bit/4-bit)
with core vocab covering both 'positive' (30487) and 'negative' (42224) + special tokens!
"""
import os, sys, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import qpack as Q

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "Qwen/Qwen3-0.6B"
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
seen_ptrs = set()
n_params = sum(p.numel() for p in model.parameters() if not (p.data_ptr() in seen_ptrs or seen_ptrs.add(p.data_ptr())))
FP16_BYTES = n_params * 2

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)

sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal128 = [r["sentence"][:500] for r in sst_tr.select(range(64))] + [r["text"][:500] for r in imdb_tr.select(range(64))]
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

L, H, I, V = len(model.model.layers), model.config.hidden_size, model.config.intermediate_size, model.model.embed_tokens.weight.shape[0]

# Compute ShortGPT Block Influence (1 - cos(h_in, h_out)) per layer on cal128
bi = torch.zeros(L)
def make_bi_hook(li):
    def _h(mod, inp, out):
        h_in = inp[0].float().reshape(-1, H)
        h_out = (out[0] if isinstance(out, tuple) else out).float().reshape(-1, H)
        bi[li] += (1.0 - F.cosine_similarity(h_in, h_out, dim=-1)).mean().item()
    return _h
hooks = [l.register_forward_hook(make_bi_hook(li)) for li, l in enumerate(model.model.layers)]
with torch.no_grad():
    for i in range(0, len(cal128), 16):
        inp = tok([fmt_s(t) for t in cal128[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()
order = torch.argsort(bi, descending=True).tolist()
log("Layer Block-Influence ranking (most->least important):", [(li, round(bi[li].item(), 3)) for li in order])

def quant_rtn_gpu(W_gpu, bits, group=64):
    o, d = W_gpu.shape
    g = group
    while d % g != 0: g //= 2
    X = W_gpu.float().view(o, d // g, g)
    qm = (1 << bits) - 1
    lo, hi = X.amin(-1, keepdim=True), X.amax(-1, keepdim=True)
    full = (hi - lo).clamp_min(1e-8)
    bs_ = bz_ = bm_ = None
    for a in (0.7, 0.85, 0.95, 1.0):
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

orig_emb = model.model.embed_tokens.weight.data.cpu().clone()
orig_layers = [{n: p.data.cpu().clone() for n, p in l.named_parameters()} for l in model.model.layers]

# Test 1: 48k core (covers positive=30487 & negative=42224!) + special @ 3-bit, tail @ 1-bit (~33 MB)
def set_embed(core_n=49152, core_b=3):
    with torch.no_grad():
        W = orig_emb.cuda()
        hi = torch.cat([torch.arange(0, core_n), torch.arange(151640, V)])
        lo = torch.arange(core_n, 151640)
        out = torch.empty_like(W)
        out[hi] = quant_rtn_gpu(W[hi], core_b, 128)
        Wt = W[lo].float()
        sc = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        out[lo] = torch.where(Wt >= 0, sc, -sc).to(torch.bfloat16)
        model.model.embed_tokens.weight.data.copy_(out)
    return (hi.numel()*H*core_b/8 + hi.numel()*(H//128)*4 + lo.numel()*H/8 + lo.numel()*2) / 1e6

# Test 2: Full 28 layers @ 3-bit RTN g64 (sanity check vs Hadamard!)
emb_mb = set_embed(49152, 3)
eval_dev(f"EMB-ONLY 48k@3b+1b ({emb_mb:.1f}MB)")

def test_rtn(name, keep_layers, attn_b, mlp_b, core_n=49152, core_b=3):
    emb_mb = set_embed(core_n, core_b)
    keep_set = set(keep_layers)
    hooks_skip = []
    layer_mb = 0.0
    with torch.no_grad():
        for li, l in enumerate(model.model.layers):
            if li not in keep_set:
                # Skip layer completely (identity)! Zero bytes stored!
                def _skip(mod, inp, out):
                    h = inp[0]
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hooks_skip.append(l.register_forward_hook(_skip))
            else:
                for n, p in l.named_parameters():
                    W = orig_layers[li][n].cuda()
                    if "self_attn" in n and p.ndim == 2:
                        p.data.copy_(quant_rtn_gpu(W, attn_b, 64))
                        layer_mb += (W.numel()*attn_b/8 + (W.numel()//64)*4) / 1e6
                    elif "mlp" in n and p.ndim == 2:
                        p.data.copy_(quant_rtn_gpu(W, mlp_b, 64))
                        layer_mb += (W.numel()*mlp_b/8 + (W.numel()//64)*4) / 1e6
                    else:
                        p.data.copy_(W)
    tot = emb_mb + layer_mb + 4.0
    eval_dev(f"{name} (~{tot:.1f}MB={tot/(FP16_BYTES/1e6)*100:.1f}%)")
    for h in hooks_skip: h.remove()

# Sanity: all 28 layers @ 3b RTN (~18%)
test_rtn("SANITY all-28 @ 3b-RTN", list(range(28)), 3, 3)
# Sanity: all 28 layers @ 2b RTN (~13%)
test_rtn("SANITY all-28 @ 2b-RTN", list(range(28)), 2, 2)
# ShortGPT top-14 layers @ 3b RTN (~9.9%!)
test_rtn("ShortGPT top-14 @ 3b-RTN", order[:14], 3, 3)
# ShortGPT top-12 layers @ 4b-attn/3b-mlp (~9.9%!)
test_rtn("ShortGPT top-12 @ 4b/3b-RTN", order[:12], 4, 3)
# ShortGPT top-18 layers @ 2b-RTN (~9.5%!)
test_rtn("ShortGPT top-18 @ 2b-RTN", order[:18], 2, 2)
