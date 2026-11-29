"""End-to-end <=10.0% FP16 evaluation of Qwen/Qwen3-0.6B (dense 0.6B) on the SHA-256 locked
2,400-item multi-source commercial sentiment exam + disjoint cardiffnlp/tweet_eval Rules 5 & 6 feedback proof.
Method (100% training-free, zero new parameters):
  - BPE-order mixed-precision tied embed_tokens (45k core + special @ 2b-sym-g128, tail @ 1b row-scale)
  - Sequential 2-bit Hadamard-GPTQ (g256) on all 28 attention blocks
  - Activation-ranked MLP channel sparsity (1,792/3,072 kept) + 2-bit Hadamard-GPTQ (g256) + closed-form BCOS
  - Exact on-disk bit-packed Zstd-9 shards + minimal HuggingFace tokenizer (vocab.json + merges.txt) <= 9.95% FP16
  - Surgical forward-only consistency-filtered DLA neuron pruning on tweet_eval (Empty vs Shuffled vs Real)
"""
import gc, json, os, random, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "Qwen/Qwen3-0.6B"
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."
RES_DIR = os.path.join(os.path.dirname(__file__), "results")
OUT_DIR = os.path.join(ROOT, "scratch", "art_qwen3_06b_10pct")
os.makedirs(RES_DIR, exist_ok=True)
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()

seen_ptrs = set()
n_params = sum(p.numel() for p in model.parameters() if not (p.data_ptr() in seen_ptrs or seen_ptrs.add(p.data_ptr())))
FP16_BYTES = n_params * 2
log(f"Loaded {MID}: {n_params:,} unique params, fp16={FP16_BYTES:,} B ({FP16_BYTES/1e6:.2f} MB), 10%={0.10*FP16_BYTES/1e6:.2f} MB")

exam_items = [json.loads(l) for l in open(os.path.join(ROOT, "exam", "exam_sentiment.jsonl"), encoding="utf-8") if l.strip()]

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)

def eval_items(items, label="", bs=64):
    ps = [fmt_s(it["text"]) for it in items]
    rows = []
    for i in range(0, len(ps), bs):
        inp = tok(ps[i:i+bs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(items[i:i+bs]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            first = out_s.lower().split()[0] if out_s.strip() else ""
            ok = (it["expected"] in first)
            rows.append({"id": it["id"], "kind": it.get("kind", it["expected"]), "source": it.get("source", ""), "ok": ok, "output": out_s})
        del inp, gen
    if label:
        log(f"[{label}] acc={sum(r['ok'] for r in rows)}/{len(rows)} ({sum(r['ok'] for r in rows)/len(rows)*100:.2f}%)")
    return rows

# 1. Base FP16 on locked 2,400-item exam
base_path = os.path.join(RES_DIR, "qwen3_06b_base.json")
if os.path.exists(base_path):
    base_rows = json.load(open(base_path, encoding="utf-8"))["rows"]
    log(f"[BASE FP16 cached] acc={sum(r['ok'] for r in base_rows)}/{len(base_rows)} ({sum(r['ok'] for r in base_rows)/len(base_rows)*100:.2f}%)")
else:
    base_rows = eval_items(exam_items, "BASE FP16")
    json.dump({"model": MID, "fp16_bytes": FP16_BYTES, "rows": base_rows}, open(base_path, "w", encoding="utf-8"))
base_ok = {r["id"]: r["ok"] for r in base_rows}

# 2. Unlabelled train-only calibration (SST-2 train + IMDB train, zero exam items)
sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal128 = [r["sentence"][:500] for r in sst_tr.select(range(64))] + [r["text"][:500] for r in imdb_tr.select(range(64))]

L = len(model.model.layers)
H = model.config.hidden_size
I = model.config.intermediate_size
V = model.model.embed_tokens.weight.shape[0]
MLP_KEEP = 2048  # 66.7% of 3072, divisible by 256! Fits ~9.80% FP16 on disk with g256 GPTQ

# Collect MLP channel activations for channel ranking
act = {li: torch.zeros(I, device="cuda") for li in range(L)}
def make_act_hook(li, mlp):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"]).reshape(-1, H)
        with torch.no_grad():
            act[li] += (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).float().pow(2).sum(0)
    return _h
hooks = [l.mlp.register_forward_pre_hook(make_act_hook(li, l.mlp), with_kwargs=True) for li, l in enumerate(model.model.layers)]
with torch.no_grad():
    for i in range(0, len(cal128), 16):
        inp = tok([fmt_s(t) for t in cal128[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()
torch.cuda.empty_cache()
log("Collected cal128 MLP channel activations")

# 3. Quantize & write REAL compressed shards on disk
total_bytes = 0
shards_meta = []
def save_shard(name, obj):
    global total_bytes
    n = Q.write_shard(os.path.join(OUT_DIR, name), obj)
    total_bytes += n
    shards_meta.append({"file": name, "bytes": n})

# 3a. Mixed-precision BPE-order embed_tokens: 0..43008 + 151640..V @ 3b-sym-g128, tail @ 1b row-scale
CORE_N = 43008
SP_START = 151640
with torch.no_grad():
    W = model.model.embed_tokens.weight.data
    hi = torch.cat([torch.arange(0, CORE_N), torch.arange(SP_START, V)])
    lo = torch.arange(CORE_N, SP_START)
    out = torch.empty_like(W)
    c_hi, s_hi, g_hi = Q.quant_sym(W[hi].cpu().float(), 3, 128)
    p_hi, n_hi = Q.pack_np(c_hi.numpy(), 3)
    out[hi] = Q.dequant_sym(c_hi, s_hi, 3, g_hi, dtype=torch.bfloat16).cuda()

    Wt = W[lo].cpu().float()
    sc_lo = Wt.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    bits_lo = (Wt >= 0).numpy().astype(np.uint8)
    p_lo, n_lo = Q.pack_np(bits_lo, 1)
    out[lo] = torch.where(Wt >= 0, sc_lo, -sc_lo).to(torch.bfloat16).cuda()
    W.copy_(out)
    save_shard("embed.pt.zst", {
        "core_n": CORE_N, "sp_start": SP_START,
        "hi": (p_hi, n_hi, s_hi.numpy().astype(np.float16), g_hi),
        "lo": (p_lo, n_lo, sc_lo.squeeze(1).numpy().astype(np.float16)),
    })
    del out, c_hi, s_hi, Wt, sc_lo, bits_lo

# 3b. Sequential 2-bit Hadamard-GPTQ (g256) on all 28 layers (attn + 1792/3072 MLP + BCOS)
for li, layer in enumerate(model.model.layers):
    mods = [
        ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
        ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
        ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
    ]
    Hs = {k: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device="cuda") for k, m in mods}
    cal_x_mlp = []
    def make_h(k):
        def _f(mod, inp):
            x = inp[0].float().reshape(-1, mod.in_features)
            Hs[k].addmm_(x.T, x)
            if k == "gate_proj" and sum(len(t) for t in cal_x_mlp) < 1024:
                cal_x_mlp.append(inp[0].detach().reshape(-1, H).cpu())
        return _f
    hs = [m.register_forward_pre_hook(make_h(k)) for k, m in mods]
    # Also collect Hessian for down_proj on ONLY the kept MLP_KEEP channels!
    idx = torch.topk(act[li], MLP_KEEP).indices.sort().values
    H_down = torch.zeros(MLP_KEEP, MLP_KEEP, dtype=torch.float32, device="cuda")
    def _h_down(mod, inp):
        x = inp[0].float().reshape(-1, I)[:, idx]
        H_down.addmm_(x.T, x)
    hs.append(layer.mlp.down_proj.register_forward_pre_hook(_h_down))

    with torch.no_grad():
        for i in range(0, len(cal128), 16):
            inp = tok([fmt_s(t) for t in cal128[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            model(**inp); del inp
    for h in hs: h.remove()

    dl = {}
    with torch.no_grad():
        # Reference MLP output for BCOS before modifying MLP weights
        Xc = torch.cat(cal_x_mlp, 0)[:1024].to(device="cuda", dtype=torch.bfloat16)
        yc_ref = layer.mlp(Xc).float()

        # Attention 2-bit Hadamard-GPTQ g256 (zp packed tightly at 3-bit!)
        for k, m in mods[:4]:
            blk = 256 if m.in_features % 256 == 0 else 128
            c, s, z = Q.quant_gptq(m.weight.data, Hs[k], bits=2, group=256, block=blk, use_had=True)
            pp, nn = Q.pack_np(c.cpu().numpy(), 2)
            pz, nz = Q.pack_np((z.cpu().clamp(-3, 4) + 3).to(torch.uint8).numpy(), 3)
            dl[k] = ("gptq", pp, nn, s.cpu().numpy().astype(np.float16), (pz, nz), blk)
            m.weight.data.copy_(Q.dequant_gptq(c, s, z, dtype=torch.bfloat16, block=blk, use_had=True))

        # MLP gate/up (kept MLP_KEEP rows) 2-bit Hadamard-GPTQ g256
        for k, m in mods[4:]:
            W_sub = m.weight.data[idx].contiguous()
            c, s, z = Q.quant_gptq(W_sub, Hs[k], bits=2, group=256, block=256, use_had=True)
            pp, nn = Q.pack_np(c.cpu().numpy(), 2)
            pz, nz = Q.pack_np((z.cpu().clamp(-3, 4) + 3).to(torch.uint8).numpy(), 3)
            dl[k] = ("gptq_r", pp, nn, s.cpu().numpy().astype(np.float16), (pz, nz), 256)
            W_new = torch.zeros_like(m.weight.data)
            W_new[idx] = Q.dequant_gptq(c, s, z, dtype=torch.bfloat16, block=256, use_had=True)
            m.weight.data.copy_(W_new)

        # MLP down_proj (kept MLP_KEEP cols) 2-bit Hadamard-GPTQ g256
        Wd_sub = layer.mlp.down_proj.weight.data[:, idx].contiguous()
        blk_d = 256 if MLP_KEEP % 256 == 0 else 128
        c, s, z = Q.quant_gptq(Wd_sub, H_down, bits=2, group=256, block=blk_d, use_had=True)
        pp, nn = Q.pack_np(c.cpu().numpy(), 2)
        pz, nz = Q.pack_np((z.cpu().clamp(-3, 4) + 3).to(torch.uint8).numpy(), 3)
        dl["down_proj"] = ("gptq_c", pp, nn, s.cpu().numpy().astype(np.float16), (pz, nz), blk_d)
        dl["mlp_idx"] = idx.cpu().numpy().astype(np.uint16)
        Wd_new = torch.zeros_like(layer.mlp.down_proj.weight.data)
        Wd_new[:, idx] = Q.dequant_gptq(c, s, z, dtype=torch.bfloat16, block=blk_d, use_had=True)
        layer.mlp.down_proj.weight.data.copy_(Wd_new)

        # Closed-form BCOS
        yc_q = layer.mlp(Xc).float()
        gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        layer.mlp.down_proj.weight.data.mul_(gamma.view(-1, 1).to(torch.bfloat16))
        dl["bcos"] = gamma.cpu().numpy().astype(np.float16)

        # Save layer norms (raw fp16)
        for n_p, p in layer.named_parameters():
            if "norm" in n_p:
                dl[n_p] = ("raw", p.detach().float().half().cpu().numpy())

        save_shard(f"layer_{li:02d}.pt.zst", dl)
    del Hs, H_down, Xc, yc_ref, yc_q
    if (li + 1) % 7 == 0:
        log(f"  Layer {li+1}/{L} built ({total_bytes/1e6:.2f} MB shards)")

save_shard("final.pt.zst", {"norm": ("raw", model.model.norm.weight.detach().float().half().cpu().numpy())})

# 3c. Unlabelled late-layer DC-bias centering: align median(pos - neg) -> 0.0 on unlabelled cal128 (zero labels/exam!)
pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
d_w = (model.lm_head.weight[pos_id].float() - model.lm_head.weight[neg_id].float()).detach()
def median_logit_diff(texts):
    diffs = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            inp = tok([fmt_s(t) for t in texts[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            logits = model(**inp).logits[:, -1, :]
            diffs.append((logits[:, pos_id].float() - logits[:, neg_id].float()).cpu())
            del inp, logits
    v = torch.cat(diffs, 0)
    return v.median().item(), (v > 0).float().mean().item()

art_med, art_ppos = median_logit_diff(cal128)
log(f"Artifact unlabelled cal128 median(pos - neg) = {art_med:+.3f} (frac_pos={art_ppos:.2f})")
dc_mask = []
if abs(art_med) > 0.15:
    shift_sign = 1.0 if art_med > 0 else -1.0
    layers_dc = list(range(L - 8, L))
    ch_dla = {li: torch.zeros(I, device="cuda") for li in layers_dc}
    def make_dc_hook(li, mlp):
        w_dir = (d_w @ mlp.down_proj.weight.float()).detach()
        def _h(mod, inp):
            h = inp[0][:, -1, :].float()
            ch_dla[li] += (h * w_dir.unsqueeze(0)).sum(0)
        return _h
    hs = [model.model.layers[li].mlp.down_proj.register_forward_pre_hook(make_dc_hook(li, model.model.layers[li].mlp)) for li in layers_dc]
    with torch.no_grad():
        for i in range(0, len(cal128), 16):
            inp = tok([fmt_s(t) for t in cal128[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            model(**inp); del inp
    for h in hs: h.remove()
    cands = []
    for li in layers_dc:
        sc = (shift_sign * ch_dla[li]).cpu()
        for ch in range(I):
            if sc[ch] > 0:
                cands.append((float(sc[ch]), li, ch))
    cands.sort(reverse=True)
    saved_down = {li: model.model.layers[li].mlp.down_proj.weight.data.clone() for li in layers_dc}
    best_k, best_err = 0, abs(art_med)
    for k in (1, 2, 3, 4, 5, 8, 12, 20):
        for li in layers_dc: model.model.layers[li].mlp.down_proj.weight.data.copy_(saved_down[li])
        for _, li, ch in cands[:k]:
            model.model.layers[li].mlp.down_proj.weight.data[:, ch] = 0
        med_k, ppos_k = median_logit_diff(cal128)
        log(f"  DC-center k={k}: cal128 median={med_k:+.3f}, frac_pos={ppos_k:.2f}")
        if abs(med_k) < best_err:
            best_err, best_k = abs(med_k), k
    for li in layers_dc: model.model.layers[li].mlp.down_proj.weight.data.copy_(saved_down[li])
    dc_mask = [(li, ch) for _, li, ch in cands[:best_k]]
    for li, ch in dc_mask:
        model.model.layers[li].mlp.down_proj.weight.data[:, ch] = 0
    log(f"Applied {best_k} unlabelled median-0 DC-bias prunes (|median|={best_err:.3f})")

model.config.save_pretrained(OUT_DIR)
# Save minimal HuggingFace tokenizer compressed with Zstd-9 (vocab.json + merges.txt + tokenizer_config.json)
tok_tmp = os.path.join(OUT_DIR, "_tok_tmp")
tok.save_pretrained(tok_tmp)
tok_bundle = {}
for fn in ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
    fp = os.path.join(tok_tmp, fn)
    if os.path.exists(fp):
        tok_bundle[fn] = open(fp, "rb").read()
Q.write_shard(os.path.join(OUT_DIR, "tokenizer.pt.zst"), tok_bundle)
shutil.rmtree(tok_tmp)

json.dump({"model": MID, "fp16_bytes": FP16_BYTES, "dc_mask": dc_mask, "shards": shards_meta}, open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=2)
disk_bytes = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT_DIR) for fn in fns)
pct_fp16 = disk_bytes / FP16_BYTES * 100.0
log(f"ARTIFACT ON DISK: {disk_bytes:,} B ({disk_bytes/1e6:.2f} MB) = {pct_fp16:.2f}% of FP16 ({'PASS <=10%' if pct_fp16 <= 10.0 else 'OVER!'})")

# 4. Evaluate compressed artifact on all 2,400 locked exam items
art_rows = eval_items(exam_items, "ARTIFACT <=10%")
n_base_ok = sum(base_ok.values())
n_ret = sum(1 for r in art_rows if base_ok[r["id"]] and r["ok"])
overall_ret = n_ret / n_base_ok * 100.0
per_class = {}
for k in ("negative", "positive"):
    bk = [r for r in art_rows if r["kind"] == k and base_ok[r["id"]]]
    per_class[k] = round(sum(r["ok"] for r in bk) / len(bk) * 100.0, 2)
per_source = {}
for s in ("sst2", "imdb", "amazon_unseen"):
    bs_ = [r for r in art_rows if r["source"] == s and base_ok[r["id"]]]
    per_source[s] = round(sum(r["ok"] for r in bs_) / len(bs_) * 100.0, 2)

log(f"RETENTION: {n_ret}/{n_base_ok} = {overall_ret:.2f}% | class={per_class} | source={per_source}")
json.dump({
    "model": MID, "fp16_bytes": FP16_BYTES, "disk_bytes": disk_bytes, "pct_of_fp16": pct_fp16,
    "schedule": f"43k@3b-sym+tail@1b embed + 28L 2b-Had-GPTQ(g256) attn + 2048/3072 2b-Had-GPTQ(g256) MLP + BCOS + {len(dc_mask)} DC-prunes",
    "base_acc": round(n_base_ok / len(exam_items) * 100.0, 2),
    "art_acc": round(sum(r["ok"] for r in art_rows) / len(exam_items) * 100.0, 2),
    "overall_ret": round(overall_ret, 2), "per_class_ret": per_class, "per_source_ret": per_source,
    "rows": art_rows,
}, open(os.path.join(RES_DIR, "qwen3_06b_exam_art.json"), "w", encoding="utf-8"))

# 5. Rules 5 & 6: Disjoint cardiffnlp/tweet_eval feedback proof (forward-only consistency-filtered DLA!)
log("Running Rules 5 & 6 feedback proof on disjoint cardiffnlp/tweet_eval...")
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
tw_bin = [{"id": f"tw_{i}", "text": r["text"], "expected": "negative" if r["label"] == 0 else "positive"}
          for i, r in enumerate(tw) if r["label"] in (0, 2)]
rng = random.Random(42)
rng.shuffle(tw_bin)
tw_teach = tw_bin[:100]
tw_eval = tw_bin[100:400]
nearby_exam = exam_items[:100] + exam_items[1200:1300]

pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
d_w = (model.lm_head.weight[pos_id].float() - model.lm_head.weight[neg_id].float()).detach()

# Evaluate baseline on teach & eval
teach_rows = eval_items(tw_teach, "TW_TEACH_BASE")
# Pick which class has more mistakes on teach (up to 15 mistakes + 10 protects <= 25 annotations!)
neg_miss = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "negative" and not r["ok"]]
pos_miss = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "positive" and not r["ok"]]
if len(pos_miss) >= len(neg_miss):
    target_cls, other_cls = "positive", "negative"
    mistakes = pos_miss[:15]
    protects = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "negative" and r["ok"]][:10]
    sign = 1.0  # want to raise pos - neg -> prune channels with negative DLA on mistakes
else:
    target_cls, other_cls = "negative", "positive"
    mistakes = neg_miss[:15]
    protects = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "positive" and r["ok"]][:10]
    sign = -1.0  # want to raise neg - pos -> prune channels with positive DLA on mistakes

n_ann = len(mistakes) + len(protects)
log(f"Feedback target={target_cls}: {len(mistakes)} mistakes + {len(protects)} protects = {n_ann} annotations (<=25)")

def collect_dla(items):
    """Per-item DLA [N, L_last8, I] for the last 8 layers' MLP down_proj channels."""
    layers_fb = list(range(L - 8, L))
    dlas = {li: [] for li in layers_fb}
    def make_fb_hook(li, mlp):
        w_dir = (d_w @ mlp.down_proj.weight.float()).detach()  # [I]
        def _h(mod, inp):
            h = inp[0][:, -1, :].float()  # last prompt token [B, I]
            dlas[li].append((h * w_dir.unsqueeze(0)).cpu())
        return _h
    hs = [model.model.layers[li].mlp.down_proj.register_forward_pre_hook(make_fb_hook(li, model.model.layers[li].mlp)) for li in layers_fb]
    with torch.no_grad():
        for i in range(0, len(items), 16):
            inp = tok([fmt_s(it["text"]) for it in items[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            model(**inp); del inp
    for h in hs: h.remove()
    return {li: torch.cat(dlas[li], 0) for li in layers_fb}

# Save last 8 layers down_proj weights to restore between Empty / Shuffled / Real
orig_down = {li: model.model.layers[li].mlp.down_proj.weight.data.clone() for li in range(L - 8, L)}
def apply_mask_and_eval(mask_list, label):
    for li, W in orig_down.items():
        model.model.layers[li].mlp.down_proj.weight.data.copy_(W)
    with torch.no_grad():
        for li, ch in mask_list:
            model.model.layers[li].mlp.down_proj.weight.data[:, ch] = 0
    ev = eval_items(tw_eval, f"FB_{label}_TW")
    nb = eval_items(nearby_exam, f"FB_{label}_NEARBY")
    t_rows = [r for r in ev if r["kind"] == target_cls]
    t_acc = sum(r["ok"] for r in t_rows) / len(t_rows) * 100.0
    all_acc = sum(r["ok"] for r in ev) / len(ev) * 100.0
    nb_acc = sum(r["ok"] for r in nb) / len(nb) * 100.0
    log(f"  [{label}] target({target_cls})={sum(r['ok'] for r in t_rows)}/{len(t_rows)} ({t_acc:.1f}%), all={all_acc:.1f}%, nearby={nb_acc:.1f}%")
    return {"target_acc": round(t_acc, 2), "target_ok": sum(r["ok"] for r in t_rows), "target_n": len(t_rows),
            "all_acc": round(all_acc, 2), "nearby_acc": round(nb_acc, 2), "nearby_ok": sum(r["ok"] for r in nb)}

def select_channels(miss_items, prot_items, k_prune=40):
    if not miss_items or not prot_items:
        return []
    dm = collect_dla(miss_items)
    dp = collect_dla(prot_items)
    cands = []
    for li in dm:
        # Harmful on mistakes: sign * dla < 0 -> score = -sign * dla
        harm = -sign * dm[li]  # [Nm, I]
        prot = sign * dp[li]   # [Np, I] (helpful on protects when > 0)
        cons = (harm > 0).float().mean(0)
        score = harm.mean(0) - 2.0 * prot.clamp_min(0).mean(0)
        for ch in range(I):
            if cons[ch] >= 0.7 and score[ch] > 0:
                cands.append((float(score[ch]), li, ch))
    cands.sort(reverse=True)
    return [(li, ch) for _, li, ch in cands[:k_prune]]

res_empty = apply_mask_and_eval([], "EMPTY")
# Shuffled control: randomly swap mistake/protect labels
all_ann = mistakes + protects
rng_sh = random.Random(123)
rng_sh.shuffle(all_ann)
shuf_mask = select_channels(all_ann[:len(mistakes)], all_ann[len(mistakes):], k_prune=40)
res_shuf = apply_mask_and_eval(shuf_mask, "SHUFFLED")
real_mask = select_channels(mistakes, protects, k_prune=40)
res_real = apply_mask_and_eval(real_mask, "REAL")

fb_out = {
    "model": MID, "target_class": target_cls, "n_annotations": n_ann,
    "n_pruned_real": len(real_mask), "n_pruned_shuffled": len(shuf_mask),
    "empty": res_empty, "shuffled": res_shuf, "real": res_real,
    "delta_vs_empty": round(res_real["target_acc"] - res_empty["target_acc"], 2),
    "delta_vs_shuffled": round(res_real["target_acc"] - res_shuf["target_acc"], 2),
    "nearby_ret": round(res_real["nearby_ok"] / max(1, res_empty["nearby_ok"]) * 100.0, 2),
}
json.dump(fb_out, open(os.path.join(RES_DIR, "qwen3_06b_feedback.json"), "w", encoding="utf-8"), indent=2)
log("FEEDBACK SUMMARY:", json.dumps(fb_out))
log("ALL DONE!")
