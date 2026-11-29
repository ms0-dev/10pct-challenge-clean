"""Layer-by-layer GPU streaming probe for ultra-small (1.3% - 3.5% FP16) LiquidAI/LFM2-8B-A1B.
Runs cleanly on 32 GB RAM + 8 GB RTX 3070:
  1. Loads LFM2-8B-A1B on CPU in bf16 (16.7 GB RAM).
  2. Streams layers one-by-one onto CUDA to collect cal256 REAP scores, channel activations, dense MLP activations,
     and BCOS inputs (cached to scratch/lfm2_cal_cache.pt).
  3. Tests ultra-small REAP (E=10, 8, 6, 4) + channel-sparse + 3b/2b + BCOS + unlabelled median-0 DC-centering
     on a 200-item train-only dev split (ZERO exam items touched!).
     Because REAP-pruned models with E<=10 fit in <=6.4 GB BF16, full evaluation runs directly on RTX 3070!
"""
import copy, gc, os, sys, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import qpack as Q

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal256 = [r["sentence"][:500] for r in sst_tr.select(range(128))] + [r["text"][:500] for r in imdb_tr.select(range(128))]
dev_items = ([{"text": r["sentence"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in sst_tr.select(range(512, 612))]
             + [{"text": r["text"][:500], "expected": "positive" if r["label"] == 1 else "negative"} for r in imdb_tr.select(range(512, 612))])

log("Loading LFM2-8B-A1B on CPU in bf16...")
cpu_model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cpu").eval()
L = len(cpu_model.model.layers)
H = cpu_model.config.hidden_size
moes_idx = [li for li, l in enumerate(cpu_model.model.layers) if hasattr(l.feed_forward, "experts")]
E, _, I = cpu_model.model.layers[moes_idx[0]].feed_forward.experts.down_proj.shape
I_dense = cpu_model.model.layers[0].feed_forward.w1.weight.shape[0]
log(f"Loaded on CPU: L={L}, H={H}, E={E}, I_moe={I}, I_dense={I_dense}, n_moe={len(moes_idx)}")

# Check token IDs of positive/negative
pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
log(f"pos_id={pos_id}, neg_id={neg_id}")

# Helper: quantize a weight tensor on GPU with asymmetric RTN or symmetric RTN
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

# 1. Layer-by-layer GPU streaming calibration on cal256 + base_dev evaluation!
cache_path = os.path.join(ROOT, "scratch", "lfm2_cal_cache.pt")
if os.path.exists(cache_path):
    cache = torch.load(cache_path, weights_only=False)
    reap, act_moe, act_dense, cal_xs, base_dev_ok = cache["reap"], cache["act_moe"], cache["act_dense"], cache["cal_xs"], cache["base_dev_ok"]
    log(f"Loaded cached cal256 stats + base_dev ({sum(base_dev_ok)}/{len(base_dev_ok)})")
else:
    log("Streaming layers through CUDA to collect cal256 REAP/act/BCOS + base_dev...")
    reap = {li: torch.zeros(E) for li in moes_idx}
    act_moe = {li: torch.zeros(E, I) for li in moes_idx}
    act_dense = {li: torch.zeros(I_dense) for li in range(L) if li not in moes_idx}
    cal_xs = {li: [] for li in range(L)}

    # Tokenize cal256 in batches of 16 and dev_items in batches of 16
    cal_batches = [tok([fmt_s(t) for t in cal256[i:i+16]], return_tensors="pt", padding=True) for i in range(0, len(cal256), 16)]
    dev_batches = [tok([fmt_s(it["text"]) for it in dev_items[i:i+16]], return_tensors="pt", padding=True) for i in range(0, len(dev_items), 16)]

    # Run embed_tokens on CPU
    with torch.no_grad():
        emb_w = cpu_model.model.embed_tokens
        cal_h = [emb_w(b["input_ids"]) for b in cal_batches]
        dev_h = [emb_w(b["input_ids"]) for b in dev_batches]

    rotary = cpu_model.model.rotary_emb.cuda()
    for li, layer in enumerate(cpu_model.model.layers):
        layer.cuda()
        with torch.no_grad():
            # Process cal256
            for bi, b in enumerate(cal_batches):
                h = cal_h[bi].cuda()
                attn_mask = b["attention_mask"].cuda()
                B_sz, S_len, _ = h.shape
                pos_ids = torch.arange(S_len, device="cuda").unsqueeze(0).expand(B_sz, -1)
                pos_emb = rotary(h, pos_ids)
                # Forward through operator (conv or attn) to capture exact FFN input!
                residual = h
                h_norm = layer.operator_norm(h)
                if layer.is_attention_layer:
                    # Build causal mask for attention
                    causal = torch.triu(torch.full((S_len, S_len), float("-inf"), device="cuda", dtype=h.dtype), diagonal=1)
                    pad_m = (1.0 - attn_mask.to(h.dtype)) * float("-inf")
                    mask4d = causal.unsqueeze(0).unsqueeze(0) + pad_m[:, None, None, :]
                    op_out = layer.self_attn(hidden_states=h_norm, position_embeddings=pos_emb, attention_mask=mask4d)[0]
                else:
                    op_out = layer.conv(h_norm, attention_mask=attn_mask)
                h_mid = residual + op_out
                x_ffn = layer.ffn_norm(h_mid)
                x_flat = x_ffn.reshape(-1, H)
                if sum(len(t) for t in cal_xs[li]) < 1536:
                    cal_xs[li].append(x_flat[:256].detach().cpu())

                ffn = layer.feed_forward
                if li in moes_idx:
                    _, top_w, top_e = ffn.gate(x_flat, ffn.expert_bias)
                    gup = ffn.experts.gate_up_proj.data
                    dn = ffn.experts.down_proj.data
                    for e in torch.unique(top_e).tolist():
                        rows, kpos = torch.where(top_e == e)
                        Xe = x_flat[rows]
                        av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                        act_moe[li][e] += av.float().pow(2).sum(0).cpu()
                        out_e = av @ dn[e].T
                        reap[li][e] += (top_w[rows, kpos].float() * out_e.float().norm(dim=-1)).sum().cpu()
                else:
                    av = F.silu(ffn.w1(x_flat)) * ffn.w3(x_flat)
                    act_dense[li] += av.float().pow(2).sum(0).cpu()

                ffn_out = ffn(x_ffn)
                if isinstance(ffn_out, tuple): ffn_out = ffn_out[0]
                cal_h[bi] = (h_mid + ffn_out).cpu()
                del h, h_norm, op_out, h_mid, x_ffn, ffn_out

            # Process dev_items (1-step logit classification matches greedy first token!)
            for bi, b in enumerate(dev_batches):
                h = dev_h[bi].cuda()
                attn_mask = b["attention_mask"].cuda()
                B_sz, S_len, _ = h.shape
                pos_ids = torch.arange(S_len, device="cuda").unsqueeze(0).expand(B_sz, -1)
                pos_emb = rotary(h, pos_ids)
                residual = h
                h_norm = layer.operator_norm(h)
                if layer.is_attention_layer:
                    causal = torch.triu(torch.full((S_len, S_len), float("-inf"), device="cuda", dtype=h.dtype), diagonal=1)
                    pad_m = (1.0 - attn_mask.to(h.dtype)) * float("-inf")
                    mask4d = causal.unsqueeze(0).unsqueeze(0) + pad_m[:, None, None, :]
                    op_out = layer.self_attn(hidden_states=h_norm, position_embeddings=pos_emb, attention_mask=mask4d)[0]
                else:
                    op_out = layer.conv(h_norm, attention_mask=attn_mask)
                h_mid = residual + op_out
                ffn_out = layer.feed_forward(layer.ffn_norm(h_mid))
                if isinstance(ffn_out, tuple): ffn_out = ffn_out[0]
                dev_h[bi] = (h_mid + ffn_out).cpu()
                del h, h_norm, op_out, h_mid, ffn_out
        layer.cpu()
        torch.cuda.empty_cache()
        if (li + 1) % 6 == 0:
            log(f"  Streamed layer {li+1}/{L}")

    # Compute base_dev_ok from final dev_h
    with torch.no_grad():
        norm_w = cpu_model.model.embedding_norm
        lm_w = cpu_model.model.embed_tokens.weight.data
        base_dev_ok = []
        idx_it = 0
        for h_b in dev_h:
            last_h = norm_w(h_b[:, -1, :])
            logits = F.linear(last_h, lm_w)
            top1 = logits.argmax(dim=-1).tolist()
            for tid in top1:
                w = tok.decode([tid]).strip().lower()
                base_dev_ok.append(dev_items[idx_it]["expected"] in w)
                idx_it += 1
    log(f"BASE FP16 dev: {sum(base_dev_ok)}/{len(base_dev_ok)} ({sum(base_dev_ok)/len(base_dev_ok)*100:.1f}%)")
    torch.save({"reap": reap, "act_moe": act_moe, "act_dense": act_dense, "cal_xs": cal_xs, "base_dev_ok": base_dev_ok}, cache_path)
    del cal_h, dev_h
    gc.collect()

# 2. Build & evaluate ultra-small REAP candidates directly on GPU (all fit in <6.5 GB VRAM!)
def test_tiny(name, e_early, e_late, k_moe, b_moe, moe_mode="rtn", b_nonexp=4, dense_keep=None, emb_core=32768, emb_b=3):
    """Build a physically REAP-pruned LFM2-8B-A1B copy on GPU and evaluate on 200-item dev split!"""
    # Build lightweight model by copying config and replacing MoE params with physically smaller [e_kept, ...]
    m = copy.deepcopy(cpu_model)
    est_mb = 4.0  # tok + norms + config
    with torch.no_grad():
        # Embed: mixed precision (0..emb_core + special @ emb_b, tail @ 1b)
        W_emb = m.model.embed_tokens.weight.data.cuda()
        V = W_emb.shape[0]
        if emb_core >= V:
            W_emb.copy_(quant_rtn_gpu(W_emb, emb_b, 128))
            est_mb += W_emb.numel() * emb_b / 8 / 1e6 + (W_emb.numel() // 128) * 2 / 1e6
        else:
            hi = torch.arange(0, emb_core, device="cuda")
            lo = torch.arange(emb_core, V, device="cuda")
            # Ensure pos_id and neg_id are in hi!
            out = torch.empty_like(W_emb)
            out[hi] = quant_rtn_gpu(W_emb[hi], emb_b, 128)
            Wt = W_emb[lo].float()
            sc = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
            out[lo] = torch.where(Wt >= 0, sc, -sc).to(torch.bfloat16)
            W_emb.copy_(out)
            est_mb += (hi.numel() * H * emb_b / 8 + lo.numel() * H / 8 + hi.numel() * (H // 128) * 2 + lo.numel() * 2) / 1e6
        m.model.embed_tokens.weight.data = W_emb.cpu()
        del W_emb

        for li, layer in enumerate(m.model.layers):
            layer.cuda()
            # Non-experts (attn or conv)
            if layer.is_attention_layer:
                projs = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj]
            else:
                projs = [layer.conv.in_proj, layer.conv.out_proj]
            for mod in projs:
                mod.weight.data.copy_(quant_rtn_gpu(mod.weight.data, b_nonexp, 64))
                est_mb += (mod.weight.numel() * b_nonexp / 8 + (mod.weight.numel() // 64) * 2.5) / 1e6

            Xc = torch.cat(cal_xs[li], 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
            ffn = layer.feed_forward
            if li not in moes_idx:
                # Dense FFN (L0, L1)
                yc_ref = ffn(Xc).float()
                if dense_keep is not None and dense_keep < I_dense:
                    idx = torch.topk(act_dense[li].cuda(), dense_keep).indices.sort().values
                    w1_n = torch.zeros_like(ffn.w1.weight.data)
                    w3_n = torch.zeros_like(ffn.w3.weight.data)
                    w2_n = torch.zeros_like(ffn.w2.weight.data)
                    w1_n[idx] = quant_rtn_gpu(ffn.w1.weight.data[idx], b_nonexp, 64)
                    w3_n[idx] = quant_rtn_gpu(ffn.w3.weight.data[idx], b_nonexp, 64)
                    w2_n[:, idx] = quant_rtn_gpu(ffn.w2.weight.data[:, idx], b_nonexp, 64)
                    ffn.w1.weight.data.copy_(w1_n); ffn.w3.weight.data.copy_(w3_n); ffn.w2.weight.data.copy_(w2_n)
                    est_mb += 3 * H * dense_keep * (b_nonexp / 8 + 2.5 / 64) / 1e6
                else:
                    for mod in (ffn.w1, ffn.w2, ffn.w3):
                        mod.weight.data.copy_(quant_rtn_gpu(mod.weight.data, b_nonexp, 64))
                        est_mb += mod.weight.numel() * (b_nonexp / 8 + 2.5 / 64) / 1e6
                yc_q = ffn(Xc).float()
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                ffn.w2.weight.data.mul_(gamma.view(-1, 1).to(torch.bfloat16))
            else:
                # MoE layer: physical REAP + channel sparsity + quant + BCOS!
                yc_ref = ffn(Xc)
                if isinstance(yc_ref, tuple): yc_ref = yc_ref[0]
                yc_ref = yc_ref.float()

                e_kept = e_early if li < 12 else e_late
                kept_e = torch.topk(reap[li].cuda(), e_kept).indices.sort().values
                # Physically slice gate, expert_bias, and experts!
                ffn.gate.weight = torch.nn.Parameter(ffn.gate.weight.data[kept_e].contiguous(), requires_grad=False)
                ffn.gate.num_experts = e_kept
                if hasattr(ffn, "expert_bias") and ffn.expert_bias is not None:
                    ffn.expert_bias = torch.nn.Parameter(ffn.expert_bias.data[kept_e].contiguous(), requires_grad=False)
                ffn.experts.num_experts = e_kept

                gup = ffn.experts.gate_up_proj.data[kept_e].contiguous()  # [e_kept, 2*I, H]
                dn = ffn.experts.down_proj.data[kept_e].contiguous()      # [e_kept, H, I]
                gup_n = torch.zeros_like(gup)
                dn_n = torch.zeros_like(dn)

                qfn = (lambda W: quant_rtn_gpu(W, b_moe, 64)) if moe_mode == "rtn" else (lambda W: quant_had_gpu(W, b_moe, 128))
                top_idx = torch.topk(act_moe[li][kept_e.cpu()].cuda(), k_moe, dim=1).indices.sort(dim=1).values
                for k in range(e_kept):
                    j = top_idx[k]
                    if k_moe == I:
                        gup_n[k] = qfn(gup[k])
                        dn_n[k] = qfn(dn[k])
                    else:
                        Wg = torch.cat([gup[k, j, :], gup[k, j + I, :]], 0)
                        rg = qfn(Wg)
                        gup_n[k, j, :] = rg[:k_moe]
                        gup_n[k, j + I, :] = rg[k_moe:]
                        dn_n[k, :, j] = qfn(dn[k, :, j])
                ffn.experts.gate_up_proj = torch.nn.Parameter(gup_n, requires_grad=False)
                ffn.experts.down_proj = torch.nn.Parameter(dn_n, requires_grad=False)

                yc_q = ffn(Xc)
                if isinstance(yc_q, tuple): yc_q = yc_q[0]
                yc_q = yc_q.float()
                gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
                ffn.experts.down_proj.data.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
                # Estimate compressed disk bytes (codes + scales, ~0.94x zstd)
                bpp = b_moe + (0.31 if moe_mode == "rtn" else 0.125)
                est_mb += (e_kept * 3 * H * k_moe * bpp / 8 / 1e6) * 0.94
            layer.cpu()
            del Xc
        torch.cuda.empty_cache()

    # Move the physically REAP-pruned model (<=6 GB BF16!) onto RTX 3070 GPU!
    m.cuda().eval()

    # Unlabelled median-0 DC-bias centering on cal128 (zero labels/exam!)
    d_w = (m.model.embed_tokens.weight.data[pos_id].float() - m.model.embed_tokens.weight.data[neg_id].float()) * m.model.embedding_norm.weight.data.float()
    def med_diff(texts):
        ds = []
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                inp = tok([fmt_s(t) for t in texts[i:i+16]], return_tensors="pt", padding=True).to("cuda")
                lg = m(**inp).logits[:, -1, :].float()
                ds.append((lg[:, pos_id] - lg[:, neg_id]).cpu())
                del inp, lg
        v = torch.cat(ds, 0)
        return v.median().item()

    med0 = med_diff(cal256[:128])
    best_k = 0
    if abs(med0) > 0.2:
        shift_sign = 1.0 if med0 > 0 else -1.0
        layers_dc = [li for li in moes_idx if li >= 14]
        ch_dla = {li: torch.zeros(m.model.layers[li].feed_forward.experts.num_experts, I, device="cuda") for li in layers_dc}
        def make_dch(li, ffn):
            def _h(mod, a, kw=None):
                xl = (a[0] if a else kw["hidden_states"])[:, -1, :]
                with torch.no_grad():
                    _, rw, se = ffn.gate(xl, ffn.expert_bias)
                    gup = ffn.experts.gate_up_proj.data
                    dn = ffn.experts.down_proj.data
                    pv = torch.einsum("ehi,h->ei", dn.float(), d_w)
                    for e in torch.unique(se).tolist():
                        rows, kpos = torch.where(se == e)
                        Xe = xl[rows]
                        av = (F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)).float() * rw[rows, kpos].float().unsqueeze(-1)
                        ch_dla[li][e] += (av * pv[e].unsqueeze(0)).sum(0)
            return _h
        hs = [m.model.layers[li].feed_forward.register_forward_pre_hook(make_dch(li, m.model.layers[li].feed_forward), with_kwargs=True) for li in layers_dc]
        with torch.no_grad():
            for i in range(0, 128, 16):
                inp = tok([fmt_s(t) for t in cal256[i:i+16]], return_tensors="pt", padding=True).to("cuda")
                m(**inp); del inp
        for h in hs: h.remove()
        cands = []
        for li in layers_dc:
            sc = (shift_sign * ch_dla[li]).cpu()
            for e in range(sc.shape[0]):
                for ch in range(I):
                    if sc[e, ch] > 0: cands.append((float(sc[e, ch]), li, e, ch))
        cands.sort(reverse=True)
        saved = {li: m.model.layers[li].feed_forward.experts.down_proj.data.clone() for li in layers_dc}
        best_err = abs(med0)
        for k in (5, 10, 20, 35, 50):
            for li in layers_dc: m.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li])
            for _, li, e, ch in cands[:k]: m.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
            mk = med_diff(cal256[:128])
            if abs(mk) < best_err: best_err, best_k = abs(mk), k
        for li in layers_dc: m.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li])
        for _, li, e, ch in cands[:best_k]: m.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0

    # Evaluate on 200-item train-only dev split with real greedy generation!
    ps = [fmt_s(it["text"]) for it in dev_items]
    ok_all = []
    for i in range(0, len(ps), 32):
        inp = tok(ps[i:i+32], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = m.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(dev_items[i:i+32]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok_all.append(it["expected"] in first)
        del inp, gen
    n_base = sum(base_dev_ok)
    n_ret = sum(1 for a, b in zip(ok_all, base_dev_ok) if a and b)
    pos_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="positive" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="positive" and b))
    neg_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="negative" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="negative" and b))
    pct = est_mb / (FP16_BYTES / 1e6) * 100.0
    log(f"[{name}] ~{est_mb:.0f}MB ({pct:.2f}%) | acc={sum(ok_all)}/200 ({sum(ok_all)/2:.1f}%) | RET={n_ret}/{n_base} ({n_ret/n_base*100:.2f}%) | pos={pos_ret*100:.1f}% neg={neg_ret*100:.1f}% | dc={best_k}")
    del m
    gc.collect(); torch.cuda.empty_cache()

# Pareto frontier sweep from ~3.0% down to ~1.3% FP16!
test_tiny("A ~3.0%: REAP-8/8 768@3b-rtn + 4b-nonexp",    8, 8, 768, 3, "rtn", b_nonexp=4, dense_keep=None, emb_core=65536, emb_b=4)
test_tiny("B ~2.2%: REAP-6/6 768@2b-had + 4b-nonexp",    6, 6, 768, 2, "had", b_nonexp=4, dense_keep=6144, emb_core=32768, emb_b=4)
test_tiny("C ~2.0%: REAP-6/6 512@3b-rtn + 3b-nonexp",    6, 6, 512, 3, "rtn", b_nonexp=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_tiny("D ~1.8%: REAP-4/4 768@3b-rtn + 3b-nonexp",    4, 4, 768, 3, "rtn", b_nonexp=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_tiny("E ~1.5%: REAP-4/4 512@3b-rtn + 3b-nonexp",    4, 4, 512, 3, "rtn", b_nonexp=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_tiny("F ~1.3%: REAP-4/4 512@2b-had + 3b-nonexp",    4, 4, 512, 2, "had", b_nonexp=3, dense_keep=4096, emb_core=32768, emb_b=3)
