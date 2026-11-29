"""60-second ablation on Colab L4:
1. Non-expert sensitivity (embed / conv / dense / attn)
2. REAP BF16 ceiling (E=16, 12, 10, 8, 6)
3. Best candidates in 2.5% - 6.0% range to hit >=98.0% overall retention!
"""
def restore_full():
    with torch.no_grad():
        model.model.embed_tokens.weight.data.copy_(orig_emb.cuda())
        for li, layer in enumerate(model.model.layers):
            if layer.is_attention_layer:
                for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    getattr(layer.self_attn, n).weight.data.copy_(orig_nonexp[li][n].cuda())
            else:
                for n in ("in_proj", "out_proj"):
                    getattr(layer.conv, n).weight.data.copy_(orig_nonexp[li][n].cuda())
            ffn = layer.feed_forward
            if li not in moes_idx:
                for n in ("w1", "w2", "w3"):
                    getattr(ffn, n).weight.data.copy_(orig_nonexp[li][n].cuda())
            else:
                rw0, eb0, gup0, dn0 = orig_moe[li]
                ffn.gate.num_experts = E
                ffn.gate.weight = torch.nn.Parameter(rw0.cuda(), requires_grad=False)
                if eb0 is not None: ffn.expert_bias = torch.nn.Parameter(eb0.cuda(), requires_grad=False)
                ffn.experts.num_experts = E
                ffn.experts.gate_up_proj = torch.nn.Parameter(gup0.cuda(), requires_grad=False)
                ffn.experts.down_proj = torch.nn.Parameter(dn0.cuda(), requires_grad=False)

def report(label):
    ok_all = eval_dev()
    n_ret = sum(1 for a, b in zip(ok_all, base_dev_ok) if a and b)
    pos_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="positive" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="positive" and b))
    neg_ret = sum(1 for a, b, it in zip(ok_all, base_dev_ok, dev_items) if it["expected"]=="negative" and a and b) / max(1, sum(1 for b, it in zip(base_dev_ok, dev_items) if it["expected"]=="negative" and b))
    log(f"[{label}] acc={sum(ok_all)}/200 ({sum(ok_all)/2:.1f}%) | RET={n_ret}/{n_base} ({n_ret/n_base*100:.2f}%) | pos={pos_ret*100:.1f}% neg={neg_ret*100:.1f}%")

# 1. REAP BF16 ceiling (non-experts untouched BF16!)
for ek in (16, 12, 10, 8, 6):
    restore_full()
    with torch.no_grad():
        for li in sorted(moes_idx):
            ffn = model.model.layers[li].feed_forward
            kept_e = torch.topk(reap[li], ek).indices.sort().values
            ffn.gate.num_experts = ek
            ffn.gate.weight = torch.nn.Parameter(ffn.gate.weight.data[kept_e].contiguous(), requires_grad=False)
            if ffn.expert_bias is not None:
                ffn.expert_bias = torch.nn.Parameter(ffn.expert_bias.data[kept_e].contiguous(), requires_grad=False)
            ffn.experts.num_experts = ek
            ffn.experts.gate_up_proj = torch.nn.Parameter(ffn.experts.gate_up_proj.data[kept_e].contiguous(), requires_grad=False)
            ffn.experts.down_proj = torch.nn.Parameter(ffn.experts.down_proj.data[kept_e].contiguous(), requires_grad=False)
    report(f"REAP-{ek} BF16 CEILING")

# 2. Non-experts sensitivity (MoE untouched BF16!)
restore_full()
with torch.no_grad():
    model.model.embed_tokens.weight.data.copy_(quant_rtn_gpu(orig_emb.cuda(), 4, 128))
    for li, layer in enumerate(model.model.layers):
        if layer.is_attention_layer:
            for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                getattr(layer.self_attn, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 4, 64))
        else:
            for n in ("in_proj", "out_proj"):
                getattr(layer.conv, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 4, 64))
        if li not in moes_idx:
            for n in ("w1", "w2", "w3"):
                getattr(layer.feed_forward, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 4, 64))
report("NON-EXP 4b-all + BF16-MoE")

restore_full()
with torch.no_grad():
    # Mixed 32k@4b+1b embed + 4b attn + 3b conv + 3b dense
    W = orig_emb.cuda()
    hi = torch.arange(0, 32768, device="cuda"); lo = torch.arange(32768, V, device="cuda")
    out = torch.empty_like(W); out[hi] = quant_rtn_gpu(W[hi], 4, 128)
    Wt = W[lo].float(); sc = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    out[lo] = torch.where(Wt >= 0, sc, -sc).to(torch.bfloat16)
    model.model.embed_tokens.weight.data.copy_(out)
    for li, layer in enumerate(model.model.layers):
        if layer.is_attention_layer:
            for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                getattr(layer.self_attn, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 4, 64))
        else:
            for n in ("in_proj", "out_proj"):
                getattr(layer.conv, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 3, 64))
        if li not in moes_idx:
            for n in ("w1", "w2", "w3"):
                getattr(layer.feed_forward, n).weight.data.copy_(quant_rtn_gpu(orig_nonexp[li][n].cuda(), 3, 64))
report("NON-EXP 32k@4b+1b + 4b-attn + 3b-conv/dense + BF16-MoE")

# 3. Also test 4-bit non-exp + REAP-12/16/20 & All-32 in 3.5%-6.0% range!
test_cfg("C1 ~5.5%: REAP-16/14 640@3b-rtn + 4b-nonexp", 16, 14, 640, 3, "rtn", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("C2 ~4.5%: REAP-14/12 512@3b-rtn + 4b-nonexp", 14, 12, 512, 3, "rtn", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("C3 ~3.8%: REAP-12/10 512@3b-rtn + 4b-nonexp", 12, 10, 512, 3, "rtn", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("C4 ~3.2%: REAP-16/14 384@2b-had + 4b-nonexp", 16, 14, 384, 2, "had", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("C5 ~2.8%: REAP-12/10 384@2b-had + 4b-nonexp", 12, 10, 384, 2, "had", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
test_cfg("C6 ~4.0%: ALL-32 384@2b-had + 4b-nonexp",    32, 32, 384, 2, "had", b_attn=4, b_conv=4, b_dense=4, dense_keep=I_dense, emb_core=65536, emb_b=4)
