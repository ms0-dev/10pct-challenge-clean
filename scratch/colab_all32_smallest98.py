"""Test ALL-32 experts + 5-bit non-experts + 2D-Hadamard TCQ (S=64) + BCOS + unlabelled DC-centering
from 4.4% up to 7.0% FP16 on Colab L4 (using bs=16 in eval_dev so ALL-32 never OOMs!).
"""
import gc, sys, torch
sys.last_traceback = sys.last_value = sys.last_type = None
if hasattr(sys, "last_exc"): sys.last_exc = None
gc.collect(); torch.cuda.empty_cache()

def eval_dev_bs16():
    ps = [fmt_s(it["text"]) for it in dev_items]
    ok_all = []
    for i in range(0, len(ps), 16):
        inp = tok(ps[i:i+16], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(dev_items[i:i+16]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok_all.append(it["expected"] in first)
        del inp, gen
    return ok_all

def test_all32(name, k3_early, k2_early, k3_late, k2_late, b_emb=5, b_attn=5, b_conv=5, b_dense=5, n_states=64):
    for li in sorted(moes_idx):
        ffn = model.model.layers[li].feed_forward
        ffn.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        ffn.experts.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    gc.collect(); torch.cuda.empty_cache()

    est_mb = quant_nonexp(b_emb, b_attn, b_conv, b_dense)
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

            k3, k2 = (k3_early, k2_early) if li <= 10 else (k3_late, k2_late)
            gup, dn = ffn.experts.gate_up_proj.data, ffn.experts.down_proj.data
            gup_n, dn_n = torch.zeros_like(gup), torch.zeros_like(dn)
            top_idx = torch.topk(act_moe[li], k3 + k2, dim=1).indices
            tiers = []
            if k3 > 0: tiers.append((top_idx[:, :k3].sort(dim=1).values, 3))
            if k2 > 0: tiers.append((top_idx[:, k3:k3+k2].sort(dim=1).values, 2))
            for idx_t, bits in tiers:
                Ik = idx_t.shape[1]
                br_g = 128 if (2 * Ik) % 128 == 0 else 64
                bc_d = 64 if Ik % 64 == 0 else 32
                for e0 in range(0, E, 4):
                    e1 = min(E, e0 + 4)
                    Wgs = [torch.cat([gup[e, idx_t[e], :], gup[e, idx_t[e] + I, :]], 0) for e in range(e0, e1)]
                    Wg = torch.cat(Wgs, 0).contiguous()
                    _, _, _, _, _, rg = Q.quant_tcq(Wg, bits, n_states, br_g, 256)
                    rg = rg.reshape(e1 - e0, 2 * Ik, H).to(device="cuda", dtype=torch.bfloat16)
                    for k, e in enumerate(range(e0, e1)):
                        gup_n[e, idx_t[e], :] = rg[k, :Ik]
                        gup_n[e, idx_t[e] + I, :] = rg[k, Ik:]
                    del Wgs, Wg, rg

                    Wds = [dn[e, :, idx_t[e]] for e in range(e0, e1)]
                    Wd = torch.cat(Wds, 0).contiguous()
                    _, _, _, _, _, rd = Q.quant_tcq(Wd, bits, n_states, 256, bc_d)
                    rd = rd.reshape(e1 - e0, H, Ik).to(device="cuda", dtype=torch.bfloat16)
                    for k, e in enumerate(range(e0, e1)):
                        dn_n[e, :, idx_t[e]] = rd[k]
                    del Wds, Wd, rd
                est_mb += (E * 3 * H * Ik * bits / 8 / 1e6) * 0.99

            ffn.experts.gate_up_proj = torch.nn.Parameter(gup_n, requires_grad=False)
            ffn.experts.down_proj = torch.nn.Parameter(dn_n, requires_grad=False)
            yc_q = call_ffn(ffn, Xc)
            gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
            ffn.experts.down_proj.data.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
            del Xc, yc_ref, yc_q, gup, dn
    gc.collect(); torch.cuda.empty_cache()

    # Unlabelled median-0 DC-bias centering on cal128
    d_w = (model.model.embed_tokens.weight.data[pos_id].float() - model.model.embed_tokens.weight.data[neg_id].float()) * model.model.embedding_norm.weight.data.float()
    med0 = med_diff(cal256[:128])
    best_k = 0
    if abs(med0) > 0.2:
        shift_sign = 1.0 if med0 > 0 else -1.0
        layers_dc = [li for li in sorted(moes_idx) if li >= 14]
        ch_dla = {li: torch.zeros(E, I, device="cuda") for li in layers_dc}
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
            for e in range(E):
                for ch in range(I):
                    if sc[e, ch] > 0: cands.append((float(sc[e, ch]), li, e, ch))
        cands.sort(reverse=True)
        saved = {li: model.model.layers[li].feed_forward.experts.down_proj.data.cpu().clone() for li in layers_dc}
        best_err = abs(med0)
        for k in (10, 20, 30, 40, 60):
            for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li].cuda())
            for _, li, e, ch in cands[:k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
            mk = med_diff(cal256[:128])
            if abs(mk) < best_err: best_err, best_k = abs(mk), k
        for li in layers_dc: model.model.layers[li].feed_forward.experts.down_proj.data.copy_(saved[li].cuda())
        for _, li, e, ch in cands[:best_k]: model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
        del saved

    ok_all = eval_dev_bs16()
    n_ret = sum(1 for a, b in zip(ok_all, base_dev_ok) if a and b)
    pos_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="positive" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="positive" and b))
    neg_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="negative" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="negative" and b))
    pct = est_mb / (FP16_BYTES / 1e6) * 100.0
    log(f"[{name}] ~{est_mb:.0f}MB ({pct:.2f}%) | acc={sum(ok_all)}/200 ({sum(ok_all)/2:.1f}%) | RET={n_ret}/{n_base} ({n_ret/n_base*100:.2f}%) | pos={pos_ret*100:.1f}% neg={neg_ret*100:.1f}% | dc={best_k}")
    gc.collect(); torch.cuda.empty_cache()

# Sweep ALL-32 + 5-bit non-experts from 4.5% -> 7.0% FP16!
test_all32("A1 ~4.5%: 5b-nonexp + ALL-32 384@2b TCQ",             0, 384, 0, 384)
test_all32("A2 ~5.3%: 5b-nonexp + ALL-32 512@2b TCQ",             0, 512, 0, 512)
test_all32("A3 ~6.1%: 5b-nonexp + ALL-32 640@2b TCQ",             0, 640, 0, 640)
test_all32("A4 ~6.9%: 5b-nonexp + ALL-32 128@3+576@2 / 640@2",  128, 576, 0, 640)
