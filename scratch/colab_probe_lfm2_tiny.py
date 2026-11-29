"""Blazing-fast Colab L4 (24 GB VRAM) Pareto sweep for LiquidAI/LFM2-8B-A1B from ~3.0% down to ~0.9% FP16!
All calibration and dev evaluation use ONLY train splits (ZERO locked exam items touched).
"""
import gc, os, sys, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
import qpack as Q

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

log("Loading LiquidAI/LFM2-8B-A1B in bf16 on L4 CUDA...")
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
L = len(model.model.layers)
H = model.config.hidden_size
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
moes_idx = {li for li, _ in moes}
E, _, I = moes[0][1].experts.down_proj.shape
I_dense = model.model.layers[0].feed_forward.w1.weight.shape[0]
V = model.model.embed_tokens.weight.shape[0]
pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
log(f"Loaded: L={L}, H={H}, E={E}, I_moe={I}, I_dense={I_dense}, V={V}, pos={pos_id}, neg={neg_id}")

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal256 = [r["sentence"][:500] for r in sst_tr.select(range(128))] + [r["text"][:500] for r in imdb_tr.select(range(128))]
dev_items = ([{"text": r["sentence"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in sst_tr.select(range(512, 612))]
             + [{"text": r["text"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in imdb_tr.select(range(512, 612))])

def eval_dev(label=""):
    ps = [fmt_s(it["text"]) for it in dev_items]
    ok_all = []
    for i in range(0, len(ps), 32):
        inp = tok(ps[i:i+32], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(dev_items[i:i+32]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok_all.append(it["expected"] in first)
        del inp, gen
    if label:
        log(f"[{label}] acc={sum(ok_all)}/200 ({sum(ok_all)/2:.1f}%)")
    return ok_all

base_dev_ok = eval_dev("BASE FP16")
n_base = sum(base_dev_ok)

# Collect REAP scores, MoE channel activations, dense activations, and BCOS inputs in 1 pass
reap = {li: torch.zeros(E, device="cuda") for li, _ in moes}
act_moe = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
act_dense = {li: torch.zeros(I_dense, device="cuda") for li in range(L) if li not in moes_idx}
cal_xs = {li: [] for li in range(L)}

def make_ffn_hook(li, ffn):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"]).reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 1536:
            cal_xs[li].append(x[:256].detach().cpu())
        with torch.no_grad():
            if li in moes_idx:
                _, top_w, top_e = ffn.gate(x, ffn.expert_bias)
                gup = ffn.experts.gate_up_proj.data
                dn = ffn.experts.down_proj.data
                for e in torch.unique(top_e).tolist():
                    rows, kpos = torch.where(top_e == e)
                    Xe = x[rows]
                    av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                    act_moe[li][e] += av.float().pow(2).sum(0)
                    out_e = av @ dn[e].T
                    reap[li][e] += (top_w[rows, kpos].float() * out_e.float().norm(dim=-1)).sum()
            else:
                av = F.silu(ffn.w1(x)) * ffn.w3(x)
                act_dense[li] += av.float().pow(2).sum(0)
    return _h

hooks = [l.feed_forward.register_forward_pre_hook(make_ffn_hook(li, l.feed_forward), with_kwargs=True) for li, l in enumerate(model.model.layers)]
with torch.no_grad():
    for i in range(0, len(cal256), 16):
        inp = tok([fmt_s(t) for t in cal256[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()
torch.cuda.empty_cache()
log("Collected cal256 REAP + channel act + BCOS inputs")

# Save original weights on CPU RAM (L4 VM has 53 GB RAM!)
orig_emb = model.model.embed_tokens.weight.data.cpu().clone()
orig_nonexp = []
orig_moe = {}
for li, layer in enumerate(model.model.layers):
    d = {}
    if layer.is_attention_layer:
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            d[n] = getattr(layer.self_attn, n).weight.data.cpu().clone()
    else:
        for n in ("in_proj", "out_proj"):
            d[n] = getattr(layer.conv, n).weight.data.cpu().clone()
    if li not in moes_idx:
        for n in ("w1", "w2", "w3"):
            d[n] = getattr(layer.feed_forward, n).weight.data.cpu().clone()
    else:
        ffn = layer.feed_forward
        orig_moe[li] = (ffn.gate.weight.data.cpu().clone(),
                        ffn.expert_bias.data.cpu().clone() if ffn.expert_bias is not None else None,
                        ffn.experts.gate_up_proj.data.cpu().clone(),
                        ffn.experts.down_proj.data.cpu().clone())
    orig_nonexp.append(d)
log("Saved original weights to CPU RAM")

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

def med_diff(texts):
    ds = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            inp = tok([fmt_s(t) for t in texts[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            lg = model(**inp).logits[:, -1, :].float()
            ds.append((lg[:, pos_id] - lg[:, neg_id]).cpu())
            del inp, lg
    return torch.cat(ds, 0).median().item()

def test_cfg(name, e_early, e_late, k_moe, b_moe, moe_mode="rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3):
    est_mb = 4.5  # tok + norms + config
    with torch.no_grad():
        # Embed
        W_emb = orig_emb.cuda()
        if emb_core >= V:
            model.model.embed_tokens.weight.data.copy_(quant_rtn_gpu(W_emb, emb_b, 128))
            est_mb += W_emb.numel() * (emb_b / 8 + 2.5 / 128) / 1e6 * 0.95
        else:
            hi_cut = max(emb_core, pos_id + 1, neg_id + 1)
            hi = torch.arange(0, hi_cut, device="cuda")
            lo = torch.arange(hi_cut, V, device="cuda")
            out = torch.empty_like(W_emb)
            out[hi] = quant_rtn_gpu(W_emb[hi], emb_b, 128)
            Wt = W_emb[lo].float()
            sc = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
            out[lo] = torch.where(Wt >= 0, sc, -sc).to(torch.bfloat16)
            model.model.embed_tokens.weight.data.copy_(out)
            est_mb += (hi.numel() * H * (emb_b / 8 + 2.5 / 128) + lo.numel() * H / 8 + lo.numel() * 2) / 1e6 * 0.95

        for li, layer in enumerate(model.model.layers):
            if layer.is_attention_layer:
                for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    W = orig_nonexp[li][n].cuda()
                    getattr(layer.self_attn, n).weight.data.copy_(quant_rtn_gpu(W, b_attn, 64))
                    est_mb += W.numel() * (b_attn / 8 + 2.5 / 64) / 1e6 * 0.95
            else:
                for n in ("in_proj", "out_proj"):
                    W = orig_nonexp[li][n].cuda()
                    getattr(layer.conv, n).weight.data.copy_(quant_rtn_gpu(W, b_conv, 64))
                    est_mb += W.numel() * (b_conv / 8 + 2.5 / 64) / 1e6 * 0.95

            Xc = torch.cat(cal_xs[li], 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
            ffn = layer.feed_forward
            if li not in moes_idx:
                for n in ("w1", "w2", "w3"):
                    getattr(ffn, n).weight.data.copy_(orig_nonexp[li][n].cuda())
                yc_ref = ffn(Xc).float()
                if dense_keep < I_dense:
                    idx = torch.topk(act_dense[li], dense_keep).indices.sort().values
                    w1n, w3n, w2n = torch.zeros_like(ffn.w1.weight.data), torch.zeros_like(ffn.w3.weight.data), torch.zeros_like(ffn.w2.weight.data)
                    w1n[idx] = quant_rtn_gpu(ffn.w1.weight.data[idx], b_dense, 64)
                    w3n[idx] = quant_rtn_gpu(ffn.w3.weight.data[idx], b_dense, 64)
                    w2n[:, idx] = quant_rtn_gpu(ffn.w2.weight.data[:, idx], b_dense, 64)
                    ffn.w1.weight.data.copy_(w1n); ffn.w3.weight.data.copy_(w3n); ffn.w2.weight.data.copy_(w2n)
                    est_mb += 3 * H * dense_keep * (b_dense / 8 + 2.5 / 64) / 1e6 * 0.95
                else:
                    for n in ("w1", "w2", "w3"):
                        getattr(ffn, n).weight.data.copy_(quant_rtn_gpu(getattr(ffn, n).weight.data, b_dense, 64))
                        est_mb += getattr(ffn, n).weight.numel() * (b_dense / 8 + 2.5 / 64) / 1e6 * 0.95
                yc_q = ffn(Xc).float()
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                ffn.w2.weight.data.mul_(gamma.view(-1, 1).to(torch.bfloat16))
            else:
                rw0, eb0, gup0, dn0 = orig_moe[li]
                # Temporarily restore full 32 experts to get exact yc_ref
                ffn.gate.num_experts = E
                ffn.gate.weight = torch.nn.Parameter(rw0.cuda(), requires_grad=False)
                if eb0 is not None: ffn.expert_bias = torch.nn.Parameter(eb0.cuda(), requires_grad=False)
                ffn.experts.num_experts = E
                ffn.experts.gate_up_proj = torch.nn.Parameter(gup0.cuda(), requires_grad=False)
                ffn.experts.down_proj = torch.nn.Parameter(dn0.cuda(), requires_grad=False)
                yc_ref = ffn(Xc)
                if isinstance(yc_ref, tuple): yc_ref = yc_ref[0]
                yc_ref = yc_ref.float()

                e_kept = e_early if li < 12 else e_late
                kept_e = torch.topk(reap[li], e_kept).indices.sort().values
                ffn.gate.num_experts = e_kept
                ffn.gate.weight = torch.nn.Parameter(ffn.gate.weight.data[kept_e].contiguous(), requires_grad=False)
                if eb0 is not None: ffn.expert_bias = torch.nn.Parameter(ffn.expert_bias.data[kept_e].contiguous(), requires_grad=False)
                ffn.experts.num_experts = e_kept

                gup = ffn.experts.gate_up_proj.data[kept_e].contiguous()
                dn = ffn.experts.down_proj.data[kept_e].contiguous()
                gup_n, dn_n = torch.zeros_like(gup), torch.zeros_like(dn)
                qfn = (lambda W: quant_rtn_gpu(W, b_moe, 64)) if moe_mode == "rtn" else (lambda W: quant_had_gpu(W, b_moe, 128))
                top_idx = torch.topk(act_moe[li][kept_e], k_moe, dim=1).indices.sort(dim=1).values
                for k in range(e_kept):
                    j = top_idx[k]
                    if k_moe == I:
                        gup_n[k] = qfn(gup[k]); dn_n[k] = qfn(dn[k])
                    else:
                        Wg = torch.cat([gup[k, j, :], gup[k, j + I, :]], 0)
                        rg = qfn(Wg)
                        gup_n[k, j, :] = rg[:k_moe]; gup_n[k, j + I, :] = rg[k_moe:]
                        dn_n[k, :, j] = qfn(dn[k, :, j])
                ffn.experts.gate_up_proj = torch.nn.Parameter(gup_n, requires_grad=False)
                ffn.experts.down_proj = torch.nn.Parameter(dn_n, requires_grad=False)

                yc_q = ffn(Xc)
                if isinstance(yc_q, tuple): yc_q = yc_q[0]
                yc_q = yc_q.float()
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                ffn.experts.down_proj.data.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
                bpp = b_moe + (0.31 if moe_mode == "rtn" else 0.125)
                est_mb += (e_kept * 3 * H * k_moe * bpp / 8 / 1e6) * 0.94

    # Unlabelled median-0 DC-bias centering on cal128
    d_w = (model.model.embed_tokens.weight.data[pos_id].float() - model.model.embed_tokens.weight.data[neg_id].float()) * model.model.embedding_norm.weight.data.float()
    med0 = med_diff(cal256[:128])
    best_k = 0
    if abs(med0) > 0.2:
        shift_sign = 1.0 if med0 > 0 else -1.0
        layers_dc = [li for li in sorted(moes_idx) if li >= 14]
        ch_dla = {li: torch.zeros(model.model.layers[li].feed_forward.experts.num_experts, I, device="cuda") for li in layers_dc}
        def make_dch(li, ffn):
            def _h(mod, a, kw=None):
                xl = (a[0] if a else kw["hidden_states"])[:, -1, :]
                with torch.no_grad():
                    _, rw, se = ffn.gate(xl, ffn.expert_bias)
                    gup, dn = ffn.experts.gate_up_proj.data, ffn.experts.down_proj.data
                    pv = torch.einsum("ehi,h->ei", dn.float(), d_w)
                    for e in torch.unique(se).tolist():
                        rows, kpos = torch.where(se == e)
                        Xe = xl[rows]
                        av = (F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)).float() * rw[rows, kpos].float().unsqueeze(-1)
                        ch_dla[li][e] += (av * pv[e].unsqueeze(0)).sum(0)
            return _h
        hs = [model.model.layers[li].feed_forward.register_forward_pre_hook(make_dch(li, model.model.layers[li].feed_forward), with_kwargs=True) for li in layers_dc]
        with torch.no_grad():
            for i in range(0, 128, 16):
                inp = tok([fmt_s(t) for t in cal256[i:i+16]], return_tensors="pt", padding=True).to("cuda")
                model(**inp); del inp
        for h in hs: h.remove()
        cands = []
        for li in layers_dc:
            sc = (shift_sign * ch_dla[li]).cpu()
            for e in range(sc.shape[0]):
                for ch in range(I):
                    if sc[e, ch] > 0: cands.append((float(sc[e, ch]), li, e, ch))
        cands.sort(reverse=True)
        saved = {li: model.model.layers[li].feed_forward.experts.down_proj.data.clone() for li in layers_dc}
        best_err = abs(med0)
        for k in (2, 5, 10, 15, 25, 40):
            for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li])
            for _, li, e, ch in cands[:k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
            mk = med_diff(cal256[:128])
            if abs(mk) < best_err: best_err, best_k = abs(mk), k
        for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li])
        for _, li, e, ch in cands[:best_k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0

    ok_all = eval_dev()
    n_ret = sum(1 for a, b in zip(ok_all, base_dev_ok) if a and b)
    pos_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="positive" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="positive" and b))
    neg_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="negative" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="negative" and b))
    pct = est_mb / (FP16_BYTES / 1e6) * 100.0
    log(f"[{name}] ~{est_mb:.0f}MB ({pct:.2f}%) | acc={sum(ok_all)}/200 ({sum(ok_all)/2:.1f}%) | RET={n_ret}/{n_base} ({n_ret/n_base*100:.2f}%) | pos={pos_ret*100:.1f}% neg={neg_ret*100:.1f}% | dc={best_k}")

# Sweep from ~3.0% down to ~1.0% FP16!
test_cfg("S1 ~3.0%: REAP-8/8 768@3b-rtn + 4b-nonexp",  8, 8, 768, 3, "rtn", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("S2 ~2.4%: REAP-6/6 768@3b-rtn + 4b/3b",      6, 6, 768, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=4)
test_cfg("S3 ~2.0%: REAP-6/6 512@3b-rtn + 4b/3b",      6, 6, 512, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_cfg("S4 ~1.8%: REAP-4/4 768@3b-rtn + 4b/3b",      4, 4, 768, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_cfg("S5 ~1.5%: REAP-4/4 512@3b-rtn + 3b-nonexp",  4, 4, 512, 3, "rtn", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S6 ~1.3%: REAP-4/4 512@2b-had + 3b-nonexp",  4, 4, 512, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S7 ~1.1%: REAP-4/4 384@2b-had + 3b-nonexp",  4, 4, 384, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S8 ~1.0%: REAP-4/4 256@2b-had + 3b-nonexp",  4, 4, 256, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=3072, emb_core=32768, emb_b=3)
