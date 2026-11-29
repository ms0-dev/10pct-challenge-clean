"""End-to-end 9-rule evaluation of ultra-compact LiquidAI/LFM2-8B-A1B (~6.65% FP16, 15.0x compression!)
on the SHA-256 locked 2,400-item multi-source commercial sentiment exam + disjoint tweet_eval Rules 5 & 6 feedback proof.
Uses our exact training-free recipe:
  - 5-bit non-experts & tied head (embed/conv g128, attn/dense g64)
  - All 32/32 MoE experts kept with S=256 2D-Hadamard Bitshift TCQ + closed-form BCOS:
      L2-10:  128@3 + 576@2 (704/1792 dims)
      L11-23: 0@3 + 640@2   (640/1792 dims)
  - Unlabelled late-layer DC-bias calibration on cal512 (zero labels, zero exam items!)
  - Real bit-packed Zstd-9 shards on disk + tokenizer + config + manifest + feedback mask
  - Disjoint cardiffnlp/tweet_eval Rules 5 & 6 surgical DLA feedback proof (Empty vs Shuffled vs Real)
"""
import gc, json, os, random, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
import qpack as Q

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

# Clean up any prior objects in persistent Colab kernel before fresh build
sys.last_traceback = sys.last_value = sys.last_type = None
if hasattr(sys, "last_exc"): sys.last_exc = None
for _k in list(globals().keys()):
    if _k not in ("__builtins__", "__name__", "gc", "json", "os", "random", "shutil", "sys", "time", "np", "torch", "F", "load_dataset", "AutoModelForCausalLM", "AutoTokenizer", "Q", "t0", "log"):
        try: del globals()[_k]
        except Exception: pass
gc.collect(); torch.cuda.empty_cache()

MID = "LiquidAI/LFM2-8B-A1B"
FP16_BYTES = 16680151504
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."
OUT_DIR = "/content/art_lfm2_compact"
if os.path.exists(OUT_DIR): shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
L = len(model.model.layers)
H = model.config.hidden_size
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
moes_idx = {li for li, _ in moes}
E, _, I = moes[0][1].experts.down_proj.shape
pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
log(f"Loaded {MID} on L4 CUDA (free={torch.cuda.mem_get_info()[0]/1e9:.2f} GB)")

exam_items = [json.loads(l) for l in open("/content/exam_sentiment.jsonl", encoding="utf-8") if l.strip()]
base_raw = json.load(open("/content/base_sentiment.json", encoding="utf-8"))
base_rows = base_raw["rows"] if isinstance(base_raw, dict) else base_raw
base_ok = {r["id"]: r["ok"] for r in base_rows}
n_base_ok = sum(base_ok.values())
log(f"Loaded locked 2,400 exam & cached base_sentiment.json ({n_base_ok}/2400 = {n_base_ok/24:.2f}%)")

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

def eval_items(items, label="", bs=16):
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

# 1. Collect 512 unlabelled train-only calibration texts (SST-2 train + IMDB train, zero exam/Amazon!)
sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal512 = [r["sentence"][:500] for r in sst_tr.select(range(256))] + [r["text"][:500] for r in imdb_tr.select(range(256))]

act = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
cal_xs = {li: [] for li, _ in moes}
W_head = model.model.embed_tokens.weight.data
v_eff = (W_head[neg_id] - W_head[pos_id]).float() * model.model.embedding_norm.weight.data.float()
dla = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}

def make_hook(li, m):
    def _h(mod, a, kw=None):
        x_full = a[0] if a else kw["hidden_states"]
        x = x_full.reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 2048:
            cal_xs[li].append(x[:256].detach().cpu())
        with torch.no_grad():
            _, _, se = m.gate(x, m.expert_bias)
            gup = m.experts.gate_up_proj.data
            for e in torch.unique(se).tolist():
                rows = (se == e).any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                act[li][e] += av.float().pow(2).sum(0)
            if li >= 14:
                xl = x_full[:, -1, :]
                _, ri_l, se_l = m.gate(xl, m.expert_bias)
                dn = m.experts.down_proj.data
                proj_v = torch.einsum("ehi,h->ei", dn.float(), v_eff)
                for e in torch.unique(se_l).tolist():
                    mask = (se_l == e)
                    rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
                    Xe = xl[rows]
                    av = F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)
                    w_e = ri_l[rows][mask[rows]].float().unsqueeze(1)
                    dla[li][e] += ((w_e * av.float()) * proj_v[e].unsqueeze(0)).sum(0)
    return _h

hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for i in range(0, len(cal512), 16):
        inp = tok([fmt_s(t) for t in cal512[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp); del inp
for h in hooks: h.remove()
torch.cuda.empty_cache()
log("Collected cal512 activation scores + BCOS inputs + unlabelled DLA")

# 2. Quantize & write REAL compressed shards on disk
total_bytes = 0
shards_meta = []
def save_shard(name, obj):
    global total_bytes
    n = Q.write_shard(os.path.join(OUT_DIR, name), obj)
    total_bytes += n
    shards_meta.append({"file": name, "bytes": n})

# 2a. 5-bit non-experts & tied head
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 5, 128)
    pe, ne = Q.pack_np(c.numpy(), 5)
    save_shard("embed.pt.zst", {"embed": ("qp", pe, ne, s.numpy().astype(np.float16), z.numpy().astype(np.float16), "rtn", 5, 128)})
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).cuda())
    del c, s, z

    for li, layer in enumerate(model.model.layers):
        dl = {}
        if layer.is_attention_layer:
            projs = [("q_proj", layer.self_attn.q_proj, 64), ("k_proj", layer.self_attn.k_proj, 64),
                     ("v_proj", layer.self_attn.v_proj, 64), ("out_proj", layer.self_attn.out_proj, 64)]
        else:
            dl["conv.conv.weight"] = ("raw", layer.conv.conv.weight.detach().float().half().cpu().numpy())
            projs = [("in_proj", layer.conv.in_proj, 128), ("out_proj", layer.conv.out_proj, 128)]
        if li not in moes_idx:
            projs += [("w1", layer.feed_forward.w1, 64), ("w2", layer.feed_forward.w2, 64), ("w3", layer.feed_forward.w3, 64)]
        for name, mod, grp in projs:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 5, grp)
            pp, nn = Q.pack_np(c.numpy(), 5)
            dl[name] = ("qp", pp, nn, s.numpy().astype(np.float16), z.numpy().astype(np.float16), "rtn", 5, grp)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).cuda())
            del c, s, z
        for n_p, p in layer.named_parameters():
            if "norm" in n_p or n_p.endswith("gate.weight") or "expert_bias" in n_p:
                dl[n_p] = ("raw", p.detach().float().half().cpu().numpy())
        save_shard(f"nonexp_{li:02d}.pt.zst", dl)
    save_shard("final.pt.zst", {"norm": ("raw", model.model.embedding_norm.weight.detach().float().half().cpu().numpy())})
log(f"5-bit non-experts + embed = {total_bytes/1e6:.2f} MB ({total_bytes/FP16_BYTES*100:.2f}% of FP16)")

# 2b. All 32/32 MoE experts @ L2-10: 128@3 + 576@2, L11-23: 0@3 + 640@2 (S=256 2D-Hadamard Bitshift TCQ + BCOS!)
N_STATES = 256
def call_ffn(ffn, Xc):
    out = ffn(Xc.unsqueeze(0))
    return (out[0] if isinstance(out, tuple) else out).reshape(-1, Xc.shape[-1]).float()

with torch.no_grad():
    for li, ffn in moes:
        k3, k2 = (128, 576) if li <= 10 else (0, 640)
        gup = ffn.experts.gate_up_proj.data
        dn = ffn.experts.down_proj.data
        Xc = torch.cat(cal_xs[li], 0)[:1536].to(device="cuda", dtype=torch.bfloat16)
        yc_ref = call_ffn(ffn, Xc)

        top_idx = torch.topk(act[li], k3 + k2, dim=1).indices
        gup_n = torch.zeros_like(gup)
        dn_n = torch.zeros_like(dn)
        dl = {}
        tiers = []
        if k3 > 0: tiers.append(("t3", top_idx[:, :k3].sort(dim=1).values, 3))
        if k2 > 0: tiers.append(("t2", top_idx[:, k3:k3+k2].sort(dim=1).values, 2))

        for tname, idx_t, bits in tiers:
            Ik = idx_t.shape[1]
            br_g = 128 if (2 * Ik) % 128 == 0 else 64
            bc_d = 64 if Ik % 64 == 0 else 32
            cg = np.zeros((E, 2 * Ik, H), dtype=np.uint8)
            s0g = np.zeros((E, 2 * Ik), dtype=np.uint8)
            scg = np.zeros((E, 2 * Ik), dtype=np.float16)
            cd = np.zeros((E, H, Ik), dtype=np.uint8)
            s0d = np.zeros((E, H), dtype=np.uint8)
            scd = np.zeros((E, H), dtype=np.float16)
            for e0 in range(0, E, 2):
                e1 = min(E, e0 + 2)
                Wgs = [torch.cat([gup[e, idx_t[e], :], gup[e, idx_t[e] + I, :]], 0) for e in range(e0, e1)]
                Wg = torch.cat(Wgs, 0).contiguous()
                c, s0, sc, _, _, rec = Q.quant_tcq(Wg, bits, N_STATES, br_g, 256)
                cn, s0n, scn = c.numpy().reshape(e1 - e0, 2 * Ik, H), s0.numpy().reshape(e1 - e0, 2 * Ik), sc.numpy().astype(np.float16).reshape(e1 - e0, 2 * Ik)
                rec = rec.reshape(e1 - e0, 2 * Ik, H).to(device="cuda", dtype=torch.bfloat16)
                for k, e in enumerate(range(e0, e1)):
                    cg[e], s0g[e], scg[e] = cn[k], s0n[k], scn[k]
                    gup_n[e, idx_t[e], :] = rec[k, :Ik]
                    gup_n[e, idx_t[e] + I, :] = rec[k, Ik:]
                del Wgs, Wg, c, s0, sc, rec

                Wds = [dn[e, :, idx_t[e]] for e in range(e0, e1)]
                Wd = torch.cat(Wds, 0).contiguous()
                c, s0, sc, _, _, rec = Q.quant_tcq(Wd, bits, N_STATES, 256, bc_d)
                cn, s0n, scn = c.numpy().reshape(e1 - e0, H, Ik), s0.numpy().reshape(e1 - e0, H), sc.numpy().astype(np.float16).reshape(e1 - e0, H)
                rec = rec.reshape(e1 - e0, H, Ik).to(device="cuda", dtype=torch.bfloat16)
                for k, e in enumerate(range(e0, e1)):
                    cd[e], s0d[e], scd[e] = cn[k], s0n[k], scn[k]
                    dn_n[e, :, idx_t[e]] = rec[k]
                del Wds, Wd, c, s0, sc, rec
            pg, ng = Q.pack_np(cg, bits)
            pd, nd = Q.pack_np(cd, bits)
            dl[f"{tname}_in"] = (pg, ng, s0g, scg, idx_t.cpu().numpy().astype(np.uint16))
            dl[f"{tname}_out"] = (pd, nd, s0d, scd)

        gup.copy_(gup_n); dn.copy_(dn_n)
        yc_q = call_ffn(ffn, Xc)
        gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        dn.mul_(gamma.view(1, -1, 1).to(torch.bfloat16))
        dl["bcos"] = gamma.cpu().numpy().astype(np.float16)
        save_shard(f"moe_{li:02d}.pt.zst", dl)
        del gup_n, dn_n, Xc, yc_ref, yc_q
        if (li - 1) % 6 == 0:
            log(f"  MoE layer {li}/23 built (cum={total_bytes/1e6:.1f} MB = {total_bytes/FP16_BYTES*100:.2f}%)")
    torch.cuda.empty_cache()

# 2c. 40 unlabelled late-layer DC-bias prunes (exact same zero-label recipe as our 9.97% 9/9 entry!)
cands = []
for li, _ in moes:
    if li < 14: continue
    vals = dla[li].cpu()
    tv, ti = torch.topk(vals.reshape(-1), 64)
    for vi, ii in zip(tv.tolist(), ti.tolist()):
        if vi > 0: cands.append((vi, li, ii // I, ii % I))
cands.sort(reverse=True)
dc_mask = [(li, e, c) for _, li, e, c in cands[:40]]
with torch.no_grad():
    for li, e, c in dc_mask:
        model.model.layers[li].feed_forward.experts.down_proj.data[e, :, c] = 0
log(f"Applied {len(dc_mask)} unlabelled late-layer DC-bias prunes")

# Save config, tokenizer, manifest & count exact bytes on disk!
model.config.save_pretrained(OUT_DIR)
tok.save_pretrained(os.path.join(OUT_DIR, "tokenizer"))
json.dump({"model": MID, "fp16_bytes": FP16_BYTES, "dc_mask": dc_mask, "shards": shards_meta},
          open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=2)
disk_bytes = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT_DIR) for fn in fns)
pct_fp16 = disk_bytes / FP16_BYTES * 100.0
log(f"ARTIFACT ON DISK: {disk_bytes:,} B ({disk_bytes/1e6:.2f} MB) = {pct_fp16:.2f}% of FP16 ({100.0/pct_fp16:.1f}x compression!)")

# 3. Evaluate compressed artifact on ALL 2,400 locked exam items!
art_rows = eval_items(exam_items, "COMPACT ARTIFACT", bs=16)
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
rule2_pass = (overall_ret >= 98.0 and per_class["positive"] >= 95.0 and per_class["negative"] >= 95.0)
log(f"RULE 2 VERDICT: {'PASS (9/9 CANDIDATE!)' if rule2_pass else 'BELOW 98%'}")

json.dump({
    "model": MID, "fp16_bytes": FP16_BYTES, "disk_bytes": disk_bytes, "pct_of_fp16": round(pct_fp16, 4),
    "schedule": "5b non-exp + ALL-32 L2-10:128@3+576@2 / L11-23:0@3+640@2 S=256 TCQ + BCOS + 40 DC-prunes",
    "base_acc": round(n_base_ok / len(exam_items) * 100.0, 2),
    "art_acc": round(sum(r["ok"] for r in art_rows) / len(exam_items) * 100.0, 2),
    "overall_ret": round(overall_ret, 2), "per_class_ret": per_class, "per_source_ret": per_source,
    "rows": art_rows,
}, open("/content/exam_lfm2_compact.json", "w", encoding="utf-8"))

# 4. Rules 5 & 6: Disjoint cardiffnlp/tweet_eval feedback proof (<=25 annotations, Empty vs Shuffled vs Real!)
log("Running Rules 5 & 6 feedback proof on disjoint cardiffnlp/tweet_eval...")
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
tw_bin = [{"id": f"tw_{i}", "text": r["text"], "expected": "negative" if r["label"] == 0 else "positive"}
          for i, r in enumerate(tw) if r["label"] in (0, 2)]
rng = random.Random(42)
rng.shuffle(tw_bin)
tw_teach = tw_bin[:100]
tw_eval = tw_bin[100:400]
nearby_exam = exam_items[:100] + exam_items[1200:1300]

teach_rows = eval_items(tw_teach, "TW_TEACH_BASE", bs=16)
neg_miss = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "negative" and not r["ok"]]
pos_miss = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "positive" and not r["ok"]]
if len(neg_miss) >= len(pos_miss):
    target_cls, sign = "negative", -1.0
    mistakes = neg_miss[:15]
    protects = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "positive" and r["ok"]][:10]
else:
    target_cls, sign = "positive", 1.0
    mistakes = pos_miss[:15]
    protects = [it for it, r in zip(tw_teach, teach_rows) if it["expected"] == "negative" and r["ok"]][:10]
n_ann = len(mistakes) + len(protects)
log(f"Feedback target={target_cls}: {len(mistakes)} mistakes + {len(protects)} protects = {n_ann} annotations (<=25)")

d_w_fb = (model.model.embed_tokens.weight.data[pos_id].float() - model.model.embed_tokens.weight.data[neg_id].float()) * model.model.embedding_norm.weight.data.float()
layers_fb = [li for li, _ in moes if li >= 14]

def collect_dla_fb(items):
    dlas = {li: [] for li in layers_fb}
    def make_h(li, ffn):
        def _h(mod, a, kw=None):
            xl = (a[0] if a else kw["hidden_states"])[:, -1, :]
            B = xl.shape[0]
            out = torch.zeros(B, E, I, device="cuda")
            with torch.no_grad():
                _, rw, se = ffn.gate(xl, ffn.expert_bias)
                gup, dn = ffn.experts.gate_up_proj.data, ffn.experts.down_proj.data
                pv = torch.einsum("ehi,h->ei", dn.float(), d_w_fb)
                for e in torch.unique(se).tolist():
                    rows, kpos = torch.where(se == e)
                    Xe = xl[rows]
                    av = (F.silu(Xe @ gup[e, :I].T) * (Xe @ gup[e, I:].T)).float() * rw[rows, kpos].float().unsqueeze(-1)
                    out[rows, e] = av * pv[e].unsqueeze(0)
            dlas[li].append(out.cpu())
        return _h
    hs = [model.model.layers[li].feed_forward.register_forward_pre_hook(make_h(li, model.model.layers[li].feed_forward), with_kwargs=True) for li in layers_fb]
    with torch.no_grad():
        for i in range(0, len(items), 16):
            inp = tok([fmt_s(it["text"]) for it in items[i:i+16]], return_tensors="pt", padding=True).to("cuda")
            model(**inp); del inp
    for h in hs: h.remove()
    return {li: torch.cat(dlas[li], 0) for li in layers_fb}

orig_down_fb = {li: model.model.layers[li].feed_forward.experts.down_proj.data.cpu().clone() for li in layers_fb}
def apply_mask_and_eval(mask_list, label):
    for li, W in orig_down_fb.items():
        model.model.layers[li].feed_forward.experts.down_proj.data.copy_(W.cuda())
    with torch.no_grad():
        for li, e, ch in mask_list:
            model.model.layers[li].feed_forward.experts.down_proj.data[e, :, ch] = 0
    ev = eval_items(tw_eval, f"FB_{label}_TW", bs=16)
    nb = eval_items(nearby_exam, f"FB_{label}_NEARBY", bs=16)
    t_rows = [r for r in ev if r["kind"] == target_cls]
    t_acc = sum(r["ok"] for r in t_rows) / len(t_rows) * 100.0
    all_acc = sum(r["ok"] for r in ev) / len(ev) * 100.0
    nb_acc = sum(r["ok"] for r in nb) / len(nb) * 100.0
    log(f"  [{label}] target({target_cls})={sum(r['ok'] for r in t_rows)}/{len(t_rows)} ({t_acc:.1f}%), all={all_acc:.1f}%, nearby={nb_acc:.1f}%")
    return {"target_acc": round(t_acc, 2), "target_ok": sum(r["ok"] for r in t_rows), "target_n": len(t_rows),
            "all_acc": round(all_acc, 2), "nearby_acc": round(nb_acc, 2), "nearby_ok": sum(r["ok"] for r in nb)}

def select_channels(miss_items, prot_items, k_prune=120):
    dm = collect_dla_fb(miss_items)
    dp = collect_dla_fb(prot_items)
    cands_fb = []
    for li in dm:
        harm = -sign * dm[li]
        prot = sign * dp[li]
        cons = (harm > 0).float().mean(0)
        score = harm.mean(0) - 2.0 * prot.clamp_min(0).mean(0)
        for e in range(E):
            for ch in range(I):
                if cons[e, ch] >= 0.4 and score[e, ch] > 0:
                    cands_fb.append((float(score[e, ch]), li, e, ch))
    cands_fb.sort(reverse=True)
    return [(li, e, ch) for _, li, e, ch in cands_fb[:k_prune]]

res_empty = apply_mask_and_eval([], "EMPTY")
all_ann = mistakes + protects
rng_sh = random.Random(123)
rng_sh.shuffle(all_ann)
shuf_mask = select_channels(all_ann[:len(mistakes)], all_ann[len(mistakes):], k_prune=120)
res_shuf = apply_mask_and_eval(shuf_mask, "SHUFFLED")
real_mask = select_channels(mistakes, protects, k_prune=120)
res_real = apply_mask_and_eval(real_mask, "REAL")

fb_out = {
    "model": MID, "target_class": target_cls, "n_annotations": n_ann,
    "n_pruned_real": len(real_mask), "n_pruned_shuffled": len(shuf_mask),
    "empty": res_empty, "shuffled": res_shuf, "real": res_real,
    "delta_vs_empty": round(res_real["target_acc"] - res_empty["target_acc"], 2),
    "delta_vs_shuffled": round(res_real["target_acc"] - res_shuf["target_acc"], 2),
    "nearby_ret": round(res_real["nearby_ok"] / max(1, res_empty["nearby_ok"]) * 100.0, 2),
}
json.dump(fb_out, open("/content/feedback_lfm2_compact.json", "w", encoding="utf-8"), indent=2)
log("FEEDBACK SUMMARY:", json.dumps(fb_out))
log("ALL DONE!")
