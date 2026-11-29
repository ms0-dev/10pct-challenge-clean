"""Reuses already-loaded model & stats in Colab L4 kernel to sweep 3.0% -> 1.0% FP16 in ~60s!"""
def call_ffn(ffn, Xc):
    out = ffn(Xc.unsqueeze(0))
    return (out[0] if isinstance(out, tuple) else out).reshape(-1, Xc.shape[-1]).float()

def test_cfg(name, e_early, e_late, k_moe, b_moe, moe_mode="rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3):
    est_mb = 4.5  # tok + norms + config
    with torch.no_grad():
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
                ffn.gate.num_experts = E
                ffn.gate.weight = torch.nn.Parameter(rw0.cuda(), requires_grad=False)
                if eb0 is not None: ffn.expert_bias = torch.nn.Parameter(eb0.cuda(), requires_grad=False)
                ffn.experts.num_experts = E
                ffn.experts.gate_up_proj = torch.nn.Parameter(gup0.cuda(), requires_grad=False)
                ffn.experts.down_proj = torch.nn.Parameter(dn0.cuda(), requires_grad=False)
                yc_ref = call_ffn(ffn, Xc)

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

                yc_q = call_ffn(ffn, Xc)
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

test_cfg("S1 ~3.0%: REAP-8/8 768@3b-rtn + 4b-nonexp",  8, 8, 768, 3, "rtn", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("S2 ~2.4%: REAP-6/6 768@3b-rtn + 4b/3b",      6, 6, 768, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=4)
test_cfg("S3 ~2.0%: REAP-6/6 512@3b-rtn + 4b/3b",      6, 6, 512, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_cfg("S4 ~1.8%: REAP-4/4 768@3b-rtn + 4b/3b",      4, 4, 768, 3, "rtn", b_attn=4, b_conv=3, b_dense=3, dense_keep=6144, emb_core=32768, emb_b=3)
test_cfg("S5 ~1.5%: REAP-4/4 512@3b-rtn + 3b-nonexp",  4, 4, 512, 3, "rtn", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S6 ~1.3%: REAP-4/4 512@2b-had + 3b-nonexp",  4, 4, 512, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S7 ~1.1%: REAP-4/4 384@2b-had + 3b-nonexp",  4, 4, 384, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=4096, emb_core=32768, emb_b=3)
test_cfg("S8 ~1.0%: REAP-4/4 256@2b-had + 3b-nonexp",  4, 4, 256, 2, "had", b_attn=3, b_conv=3, b_dense=3, dense_keep=3072, emb_core=32768, emb_b=3)
