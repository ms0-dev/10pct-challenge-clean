"""45-second test of 2-bit Hadamard-GPTQ (Hessian error compensation) + BCOS on Qwen/Qwen3-0.6B at <=10% fp16."""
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

# Collect Hessians X^T X for every linear layer sequentially (layer-by-layer error-propagated GPTQ!)
# First quantize embed to 48k@3b + tail@1b (~33.9 MB, already proved 78/100!)
with torch.no_grad():
    W = model.model.embed_tokens.weight.data
    hi = torch.cat([torch.arange(0, 49152), torch.arange(151640, V)])
    lo = torch.arange(49152, 151640)
    out = torch.empty_like(W)
    c, s, z = Q.quant_rtn(W[hi].cpu().float(), 3, 128)
    out[hi] = Q.dequant_rtn(c, s, z, dtype=torch.bfloat16).cuda()
    Wt = W[lo].float()
    sc = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    out[lo] = torch.where(Wt >= 0, sc, -sc).to(torch.bfloat16)
    W.copy_(out)
    del out, c, s, z

# Test sequential 2-bit Hadamard-GPTQ across all 28 layers (first with 100% MLP channels to see if 2-bit GPTQ even works!)
log("Running sequential 2-bit Hadamard-GPTQ across 28 layers...")
# Capture input Hessians via hooks per layer
for li, layer in enumerate(model.model.layers):
    mods = [
        ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
        ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
        ("g", layer.mlp.gate_proj), ("u", layer.mlp.up_proj), ("d", layer.mlp.down_proj),
    ]
    Hs = {k: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device="cuda") for k, m in mods}
    def make_h(k):
        def _f(mod, inp):
            x = inp[0].float().reshape(-1, mod.in_features)
            Hs[k].addmm_(x.T, x)
        return _f
    hs = [m.register_forward_pre_hook(make_h(k)) for k, m in mods]
    with torch.no_grad():
        for i in range(0, len(cal128), 16):
            inp = tok([fmt_s(t) for t in cal128[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            model(**inp); del inp
    for h in hs: h.remove()
    with torch.no_grad():
        for k, m in mods:
            blk = 256 if m.in_features % 256 == 0 else 128
            c, s, z = Q.quant_gptq(m.weight.data, Hs[k], bits=2, group=128, block=blk, use_had=True)
            m.weight.data.copy_(Q.dequant_gptq(c, s, z, dtype=torch.bfloat16, block=blk, use_had=True))
    del Hs
    if (li + 1) % 7 == 0:
        log(f"  GPTQ layer {li+1}/28 done")

eval_dev("Qwen3-0.6B 2-bit Hadamard-GPTQ (100% MLP, ~12.5%)")
