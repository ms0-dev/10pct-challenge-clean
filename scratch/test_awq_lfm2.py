"""Fast diagnostic on LiquidAI/LFM2-8B-A1B:
Test exact-equivalence AWQ scaling (input-side via ffn_norm + intermediate-side via up_proj/down_proj)
and activation-rank grouping of down_proj columns, under the exact art_s1 budget (L2-12: 512@3+384@2, L13-23: 1152@2).
Measures held-out MoE layer output relative L2 error on teach prompts (never exam).
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/boxd/10pct-challenge/src")
import qpack as Q

MID = "LiquidAI/LFM2-8B-A1B"
SYS = ("You are a helpful assistant with access to tools. Call a tool when it matches the user's "
       "request and required parameters are provided; otherwise respond in plain text.")

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
log("loaded base model")

teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl") if l.strip()]
cal_items = [r for r in teach if r["expected_action"] == "call"][:16]
val_items = [r for r in teach if r["expected_action"] == "call"][16:24] + [r for r in teach if r["expected_action"] == "abstain"][:8]

def fmt(it):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)

cal_prompts = [fmt(it) for it in cal_items]
val_prompts = [fmt(it) for it in val_items]

moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
E = 32
I = moes[0][1].experts.down_proj.shape[2]
H = 2048

# 1. Collect calibration stats: input RMS (after ffn_norm) and intermediate activation RMS
in_sq = {li: torch.zeros(H, dtype=torch.float64) for li, _ in moes}
in_cnt = {li: 0 for li, _ in moes}
act_sq = {li: torch.zeros(E, I, dtype=torch.float64) for li, _ in moes}
act_cnt = {li: torch.zeros(E, dtype=torch.float64) for li, _ in moes}

def make_cal_hook(li, m):
    def _h(mod, args_, kwargs=None):
        x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H).float()
        in_sq[li] += x.pow(2).sum(0).cpu().double()
        in_cnt[li] += x.shape[0]
        _, _, se = m.gate(x.to(m.gate.weight.dtype), m.expert_bias)
        gup = m.experts.gate_up_proj
        for e in torch.unique(se).tolist():
            rows = torch.nonzero((se == e).any(dim=1), as_tuple=True)[0]
            if len(rows) == 0:
                continue
            Xe = x[rows]
            a = F.silu(Xe @ gup[e, :I].float().T) * (Xe @ gup[e, I:].float().T)
            act_sq[li][e] += a.pow(2).sum(0).cpu().double()
            act_cnt[li][e] += len(rows)
    return _h

hooks = [m.register_forward_pre_hook(make_cal_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for p in cal_prompts:
        model(**tok(p, return_tensors="pt"))
for h in hooks:
    h.remove()
log("collected calibration stats")

# 2. Capture held-out inputs on 4 representative layers: L2, L8, L12, L18
probe_layers = [2, 8, 12, 18]
val_xs = {li: [] for li in probe_layers}
def make_val_hook(li):
    def _h(mod, args_, kwargs=None):
        x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H).float().cpu()
        val_xs[li].append(x)
    return _h

hooks = [model.model.layers[li].feed_forward.register_forward_pre_hook(make_val_hook(li), with_kwargs=True) for li in probe_layers]
with torch.no_grad():
    for p in val_prompts:
        model(**tok(p, return_tensors="pt"))
for h in hooks:
    h.remove()
val_x = {li: torch.cat(val_xs[li], 0)[:1024] for li in probe_layers}
log("collected val inputs on probe layers")

def eval_layer_quant(li, sort_by_act=False, alpha_in=0.0, alpha_mid=0.0, group=64):
    m = model.model.layers[li].feed_forward
    gup = m.experts.gate_up_proj.data.float()
    dn = m.experts.down_proj.data.float()
    X = val_x[li]
    with torch.no_grad():
        rw, ri, se = m.gate(X.to(m.gate.weight.dtype), m.expert_bias)
        # Note: routing weights/indices are exact because gate.weight is fp16 raw!
        # Compute exact fp32 output
        y_ref = torch.zeros_like(X)
        # LFM2 routing: topk_weights (N, k), topk_idx (N, k)
        # Let's just run m.forward directly for exact reference!
        y_ref = m(X.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()

        n3, n2 = (512, 384) if li <= 12 else (0, 1152)
        K = n3 + n2
        score = act_sq[li]  # [E, I]
        top_idx = torch.topk(score, K, dim=1).indices  # sorted by score desc

        # Input AWQ scale
        x_rms = (in_sq[li] / max(1, in_cnt[li])).sqrt().clamp_min(1e-4).float()
        s_in = (x_rms / x_rms.mean()).pow(alpha_in) if alpha_in > 0 else torch.ones(H)

        # Quantize & reconstruct gup and dn
        gup_q = torch.zeros_like(gup)
        dn_q = torch.zeros_like(dn)
        for e in range(E):
            a_rms = (act_sq[li][e] / act_cnt[li][e].clamp_min(1.0)).sqrt().clamp_min(1e-4).float()
            tiers = []
            if n3 > 0:
                idx3 = top_idx[e, :n3]
                if not sort_by_act:
                    idx3 = idx3.sort().values
                tiers.append((idx3, 3))
            if n2 > 0:
                idx2 = top_idx[e, n3:K]
                if not sort_by_act:
                    idx2 = idx2.sort().values
                tiers.append((idx2, 2))
            for idx, bits in tiers:
                # intermediate AWQ scale for up_proj / down_proj
                if alpha_mid > 0:
                    am = a_rms[idx]
                    s_mid = (am / am.mean()).pow(alpha_mid)
                else:
                    s_mid = torch.ones(len(idx))

                # Gate and Up: scale columns by s_in; divide Up rows by s_mid (exact with down_proj *= s_mid)
                Wg = gup[e, idx, :] * s_in.unsqueeze(0)
                Wu = (gup[e, idx + I, :] * s_in.unsqueeze(0)) / s_mid.unsqueeze(1)
                Wgu = torch.cat([Wg, Wu], 0).contiguous()
                c, s, z = Q.quant_rtn(Wgu, bits, group)
                Rgu = Q.dequant_rtn(c, s, z, dtype=torch.float32)
                n_k = len(idx)
                gup_q[e, idx, :] = Rgu[:n_k] / s_in.unsqueeze(0)
                gup_q[e, idx + I, :] = (Rgu[n_k:] * s_mid.unsqueeze(1)) / s_in.unsqueeze(0)

                # Down: scale columns by s_mid
                Wd = dn[e][:, idx] * s_mid.unsqueeze(0)
                c, s, z = Q.quant_rtn(Wd.contiguous(), bits, group)
                Rd = Q.dequant_rtn(c, s, z, dtype=torch.float32)
                dn_q[e][:, idx] = Rd / s_mid.unsqueeze(0)

        # Evaluate quantized MoE forward
        orig_gup, orig_dn = m.experts.gate_up_proj.data, m.experts.down_proj.data
        m.experts.gate_up_proj.data = gup_q.to(orig_gup.dtype)
        m.experts.down_proj.data = dn_q.to(orig_dn.dtype)
        y_q = m(X.unsqueeze(0).to(m.gate.weight.dtype)).squeeze(0).float()
        m.experts.gate_up_proj.data = orig_gup
        m.experts.down_proj.data = orig_dn

        rel = (y_q - y_ref).norm() / y_ref.norm().clamp_min(1e-8)
        cos = F.cosine_similarity(y_q, y_ref, dim=-1).mean()
        return rel.item(), cos.item()

configs = [
    ("baseline (art_s1)",      False, 0.0, 0.0),
    ("act_sort only",          True,  0.0, 0.0),
    ("mid_awq 0.5",            False, 0.0, 0.5),
    ("act_sort + mid_awq 0.5", True,  0.0, 0.5),
    ("in_awq 0.5",             False, 0.5, 0.0),
    ("in_awq 0.75",            False, 0.75, 0.0),
    ("both 0.5 + act_sort",    True,  0.5, 0.5),
    ("both 0.75/0.5 + sort",   True,  0.75, 0.5),
    ("both 0.5/0.75 + sort",   True,  0.5, 0.75),
]

print(f"{'config':24s} | " + " | ".join(f"L{li:02d} rel/cos" for li in probe_layers) + " | mean_rel")
for name, sba, ain, amid in configs:
    rels, cells = [], []
    for li in probe_layers:
        r, c = eval_layer_quant(li, sba, ain, amid)
        rels.append(r)
        cells.append(f"{r:.4f}/{c:.4f}")
    print(f"{name:24s} | " + " | ".join(cells) + f" | {sum(rels)/len(rels):.4f}", flush=True)
log("DONE")
