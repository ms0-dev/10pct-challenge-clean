import gc, json, time, torch
import torch.nn.functional as F
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

for _v in ["cal_x", "val_x", "cal_xs", "val_xs", "O", "gup_t", "dn_t", "gup_m", "dn_m"]:
    if _v in globals():
        del globals()[_v]
gc.collect()
torch.cuda.empty_cache()
log(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

teach = [json.loads(l) for l in open("/content/teach_bfcl.jsonl") if l.strip()]
calls = [r for r in teach if r["expected_action"] == "call"]
absts = [r for r in teach if r["expected_action"] == "abstain"]
cal_items = calls[:24] + absts[:24]
screen_items = calls[:40] + absts[:40]

def fmt(it):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS}] + list(it["messages"]),
        tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True)

def run_screen(label):
    t1 = time.time()
    prompts = [fmt(it) for it in screen_items]
    ok_c = ok_a = 0
    bs = 4
    for i in range(0, len(prompts), bs):
        inp = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, it in enumerate(screen_items[i:i+bs]):
            txt = tok.decode(out[j, inp["input_ids"].shape[1]:], skip_special_tokens=False)
            ok = score(it, parse_calls(txt))
            if it["kind"] == "bfcl_abstain":
                ok_a += int(ok)
            else:
                ok_c += int(ok)
    log(f"SCREEN {label:28s}: call={ok_c}/40 ({ok_c/40*100:.1f}%) abs={ok_a}/40 ({ok_a/40*100:.1f}%) comb={ok_c+ok_a}/80 ({(ok_c+ok_a)/80*100:.1f}%) [{time.time()-t1:.1f}s]")
    return ok_c, ok_a

# 0. Base FP16 screen on L4 GPU (takes ~25s!)
run_screen("BASE FP16")

# 1. Collect REAP scores across all 22 MoE layers on cal_items (takes ~10s!)
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
E, H, I = 32, 2048, 1792
reap_scores = {li: torch.zeros(E, device="cuda") for li, _ in moes}
orig_biases = {li: m.expert_bias.data.clone() for li, m in moes}

def make_reap_hook(li, m):
    def _h(mod, args_, kwargs=None):
        x = (args_[0] if args_ else kwargs["hidden_states"]).reshape(-1, H)
        with torch.no_grad():
            _, ri, se = m.gate(x, m.expert_bias)
            gup = m.experts.gate_up_proj.data
            dn = m.experts.down_proj.data
            for e in torch.unique(se).tolist():
                mask = (se == e)
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                a = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                ye = a @ dn[e].T
                w_e = ri[rows][mask[rows]].float()
                reap_scores[li][e] += (w_e * ye.float().norm(dim=-1)).sum()
    return _h

hooks = [m.register_forward_pre_hook(make_reap_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for it in cal_items:
        model(**tok(fmt(it), return_tensors="pt").to("cuda"))
for h in hooks:
    h.remove()
log("Collected REAP scores across all 22 MoE layers")

# 2. Test unquantized REAP end-to-end on 40+40 teach screen!
for K_keep in [28, 24, 20, 16]:
    for li, m in moes:
        keep_e = torch.topk(reap_scores[li], K_keep).indices
        nb = orig_biases[li].clone()
        mask = torch.ones(E, dtype=torch.bool, device="cuda")
        mask[keep_e] = False
        nb[mask] = -1e4
        m.expert_bias.data = nb
    run_screen(f"REAP keep={K_keep}/32 (bf16)")

# Restore biases
for li, m in moes:
    m.expert_bias.data = orig_biases[li].clone()
log("DONE REAP SWEEP!")
