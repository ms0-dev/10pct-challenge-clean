"""Find the SMALLEST LiquidAI/LFM2-8B-A1B configuration that hits >=98.0% overall retention!
Key discovery from ablation: 4-bit non-experts alone dropped retention to 96.47%, so keeping
5-bit non-experts (~310 MB = 1.86% FP16) + 2D-Hadamard Bitshift TCQ (S=64, zero group-scale overhead!)
+ REAP + BCOS + unlabelled DC-centering unlocks >=98% retention way below 10%!
"""
import gc, sys, torch
sys.last_traceback = sys.last_value = sys.last_type = None
if hasattr(sys, "last_exc"): sys.last_exc = None
gc.collect(); torch.cuda.empty_cache()

def quant_nonexp(b_emb=5, b_attn=5, b_conv=5, b_dense=5):
    est = 4.5
    with torch.no_grad():
        c, s, z = Q.quant_rtn(orig_emb.float(), b_emb, 128)
        model.model.embed_tokens.weight.data.copy_(Q.dequant_rtn(c, s, z, dtype=torch.bfloat16).cuda())
        est += orig_emb.numel() * (b_emb / 8 + 2.5 / 128) / 1e6 * 0.96
        del c, s, z
        for li, layer in enumerate(model.model.layers):
            if layer.is_attention_layer:
                for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    W = orig_nonexp[li][n].cuda()
                    getattr(layer.self_attn, n).weight.data.copy_(quant_rtn_gpu(W, b_attn, 64))
                    est += W.numel() * (b_attn / 8 + 2.5 / 64) / 1e6 * 0.96
                    del W
            else:
                for n in ("in_proj", "out_proj"):
                    W = orig_nonexp[li][n].cuda()
                    getattr(layer.conv, n).weight.data.copy_(quant_rtn_gpu(W, b_conv, 128))
                    est += W.numel() * (b_conv / 8 + 2.5 / 128) / 1e6 * 0.96
                    del W
            if li not in moes_idx:
                for n in ("w1", "w2", "w3"):
                    W = orig_nonexp[li][n].cuda()
                    getattr(layer.feed_forward, n).weight.data.copy_(quant_rtn_gpu(W, b_dense, 64))
                    est += W.numel() * (b_dense / 8 + 2.5 / 64) / 1e6 * 0.96
                    del W
    torch.cuda.empty_cache()
    return est

# Skip full-32 SANITY eval (keeps VRAM <10 GB during REAP sweep!)
def test_tcq_tiny(name, e_kept, k3, k2, b_conv=5, n_states=64):
    # Free old MoE tensors first so VRAM stays low!
    for li in sorted(moes_idx):
        ffn = model.model.layers[li].feed_forward
        ffn.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        ffn.experts.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    gc.collect(); torch.cuda.empty_cache()

    est_mb = quant_nonexp(5, 5, b_conv, 5)
    with torch.no_grad():
        for li in sorted(moes_idx):
            ffn = model.model.layers[li].feed_forward
            rw0, eb0, gup0, dn0 = orig_moe[li]
            ffn.gate.num_experts = E
            ffn.gate.weight = torch.nn.Parameter(rw0.cuda(), requires_grad=False)
            if eb0 is not None: ffn.expert_bias = torch.nn.Parameter(eb0.cuda(), requires_grad=False)
            ffn.experts.num_experts = E
            ffn.experts.gate_up_proj = torch.nn.Parameter(gup0.cuda(), requires_grad=False)
            ffn.experts.down_proj = torch.nn.Parameter(dn0.cuda(), requires_grad=False)

            Xc = torch.cat(cal_xs[li], 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
            yc_ref = call_ffn(ffn, Xc)

            if e_kept < E:
                kept_e = torch.topk(reap[li], e_kept).indices.sort().values
                ffn.gate.num_experts = e_kept
                ffn.gate.weight = torch.nn.Parameter(ffn.gate.weight.data[kept_e].contiguous(), requires_grad=False)
                if ffn.expert_bias is not None:
                    ffn.expert_bias = torch.nn.Parameter(ffn.expert_bias.data[kept_e].contiguous(), requires_grad=False)
                ffn.experts.num_experts = e_kept
                gup = ffn.experts.gate_up_proj.data[kept_e].contiguous()
                dn = ffn.experts.down_proj.data[kept_e].contiguous()
                act_k = act_moe[li][kept_e]
            else:
                gup = ffn.experts.gate_up_proj.data
                dn = ffn.experts.down_proj.data
                act_k = act_moe[li]

            gup_n, dn_n = torch.zeros_like(gup), torch.zeros_like(dn)
            top_idx = torch.topk(act_k, k3 + k2, dim=1).indices
            tiers = []
            if k3 > 0: tiers.append((top_idx[:, :k3].sort(dim=1).values, 3))
            if k2 > 0: tiers.append((top_idx[:, k3:k3+k2].sort(dim=1).values, 2))
            for idx_t, bits in tiers:
                Ik = idx_t.shape[1]
                br_g = 128 if (2 * Ik) % 128 == 0 else 64
                bc_d = 64 if Ik % 64 == 0 else 32
                # Batch experts together for fast GPU Viterbi!
                Wgs = [torch.cat([gup[k, idx_t[k], :], gup[k, idx_t[k] + I, :]], 0) for k in range(e_kept)]
                Wg = torch.cat(Wgs, 0).contiguous()
                _, _, _, _, _, rg = Q.quant_tcq(Wg, bits, n_states, br_g, 256)
                rg = rg.reshape(e_kept, 2 * Ik, H).to(device="cuda", dtype=torch.bfloat16)
                for k in range(e_kept):
                    gup_n[k, idx_t[k], :] = rg[k, :Ik]
                    gup_n[k, idx_t[k] + I, :] = rg[k, Ik:]
                del Wgs, Wg, rg

                Wds = [dn[k, :, idx_t[k]] for k in range(e_kept)]
                Wd = torch.cat(Wds, 0).contiguous()
                _, _, _, _, _, rd = Q.quant_tcq(Wd, bits, n_states, 256, bc_d)
                rd = rd.reshape(e_kept, H, Ik).to(device="cuda", dtype=torch.bfloat16)
                for k in range(e_kept):
                    dn_n[k, :, idx_t[k]] = rd[k]
                del Wds, Wd, rd
                est_mb += (e_kept * 3 * H * Ik * bits / 8 / 1e6) * 0.99

            ffn.experts.gate_up_proj = torch.nn.Parameter(gup_n, requires_grad=False)
            ffn.experts.down_proj = torch.nn.Parameter(dn_n, requires_grad=False)
            yc_q = call_ffn(ffn, Xc)
            gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
            ffn.experts.down_proj.data.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
            del Xc, yc_ref, yc_q
    torch.cuda.empty_cache()

    # Unlabelled median-0 DC-bias centering on cal128 (zero labels/exam!)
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
        # Save on CPU so we never OOM VRAM!
        saved = {li: model.model.layers[li].feed_forward.experts.down_proj.data.cpu().clone() for li in layers_dc}
        best_err = abs(med0)
        for k in (5, 10, 20, 30, 40):
            for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li].cuda())
            for _, li, e, ch in cands[:k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
            mk = med_diff(cal256[:128])
            if abs(mk) < best_err: best_err, best_k = abs(mk), k
        for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li].cuda())
        for _, li, e, ch in cands[:best_k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
        del saved

    pct = est_mb / (FP16_BYTES / 1e6) * 100.0
    report(f"{name} (~{est_mb:.0f}MB={pct:.2f}%, dc={best_k})")
    gc.collect(); torch.cuda.empty_cache()

# Sweep 5-bit non-exp + S=64 TCQ from ~5.6% down to ~2.7%!
test_tcq_tiny("T1 ~5.6%: REAP-20 640@2b TCQ + 5b-nonexp",  20,   0, 640, b_conv=5, n_states=64)
test_tcq_tiny("T2 ~5.1%: REAP-16 512@3b TCQ + 5b-nonexp",  16, 512,   0, b_conv=5, n_states=64)
test_tcq_tiny("T3 ~4.2%: REAP-16 512@2b TCQ + 5b-nonexp",  16,   0, 512, b_conv=5, n_states=64)
test_tcq_tiny("T4 ~3.4%: REAP-16 384@2b TCQ + 5b/4b",      16,   0, 384, b_conv=4, n_states=64)
test_tcq_tiny("T5 ~3.0%: REAP-12 384@2b TCQ + 5b/4b",      12,   0, 384, b_conv=4, n_states=64)
test_tcq_tiny("T6 ~2.6%: REAP-10 384@2b TCQ + 5b/4b",      10,   0, 384, b_conv=4, n_states=64)
