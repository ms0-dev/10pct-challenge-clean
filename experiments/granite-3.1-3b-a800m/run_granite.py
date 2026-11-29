"""End-to-end 9-rule evaluation of ibm-granite/granite-3.1-3b-a800m-instruct at <=10.0% fp16
on the SHA-256 locked 2,400-item multi-source commercial sentiment exam + disjoint tweet_eval Rules 5 & 6 feedback proof.
Uses our exact training-free method: 5-bit non-experts + 2D-Hadamard Bitshift TCQ (S=64) + BCOS + surgical DLA feedback.
"""
import gc, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
import qpack as Q

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

MID = "ibm-granite/granite-3.1-3b-a800m-instruct"
SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

tok = AutoTokenizer.from_pretrained(MID)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()

# Exact FP16 parameter byte count (excluding tied duplicates)
seen_ptrs = set()
n_params = 0
for p in model.parameters():
    if p.data_ptr() not in seen_ptrs:
        seen_ptrs.add(p.data_ptr())
        n_params += p.numel()
FP16_BYTES = n_params * 2
log(f"Loaded {MID}: {n_params:,} unique params, fp16={FP16_BYTES:,} B ({FP16_BYTES/1e9:.2f} GB), 10% budget={0.10*FP16_BYTES/1e6:.2f} MB")

# Inspect first layer structure cleanly
l0 = model.model.layers[0]
log("Layer 0 children:", [n for n, _ in l0.named_children()])
if hasattr(l0, "block_sparse_moe"):
    moe_attr = "block_sparse_moe"
elif hasattr(l0, "mlp"):
    moe_attr = "mlp"
else:
    moe_attr = [n for n, m in l0.named_children() if "moe" in n.lower() or "ffn" in n.lower()][0]
m0 = getattr(l0, moe_attr)
log(f"MoE attr={moe_attr}, children:", [(n, tuple(p.shape)) for n, p in m0.named_parameters()])

exam_items = [json.loads(l) for l in open("/content/exam_sentiment.jsonl", encoding="utf-8") if l.strip()]

def fmt_s(txt):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": txt[:500]}],
        tokenize=False, add_generation_prompt=True)

def eval_items(items, label=""):
    ps = [fmt_s(it["text"]) for it in items]
    rows = []
    bs = 32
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

# 1. Evaluate fresh BASE FP16 on all 2,400 locked exam items (reuse if already saved)
if os.path.exists("/content/granite_base.json"):
    base_rows = json.load(open("/content/granite_base.json"))["rows"]
    log(f"[BASE FP16 cached] acc={sum(r['ok'] for r in base_rows)}/{len(base_rows)} ({sum(r['ok'] for r in base_rows)/len(base_rows)*100:.2f}%)")
else:
    base_rows = eval_items(exam_items, "BASE FP16")
    json.dump({"model": MID, "fp16_bytes": FP16_BYTES, "rows": base_rows}, open("/content/granite_base.json", "w"))
base_ok = {r["id"]: r["ok"] for r in base_rows}

# 2. Collect 512 unlabelled train-only calibration texts (SST-2 train + IMDB train)
sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train").shuffle(seed=7)
imdb_tr = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=7)
cal512 = [r["sentence"][:500] for r in sst_tr.select(range(256))] + [r["text"][:500] for r in imdb_tr.select(range(256))]

moes = [(li, getattr(l, moe_attr)) for li, l in enumerate(model.model.layers)]
E, twoI, H = moes[0][1].experts.gate_up_proj.shape
I = twoI // 2
TOP_K = getattr(moes[0][1].router, "top_k", getattr(model.config, "num_experts_per_tok", 8))
log(f"Granite MoE shape: {len(moes)} layers, E={E}, I={I}, H={H}, top_k={TOP_K}")

def route_logits(m, x):
    return m.router.layer(x) if hasattr(m.router, "layer") else F.linear(x, m.router.weight)

act = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
cal_xs = {li: [] for li, _ in moes}

def make_hook(li, m):
    def _h(mod, a, kw=None):
        x = (a[0] if a else kw["hidden_states"]).reshape(-1, H)
        if sum(len(t) for t in cal_xs[li]) < 1536:
            cal_xs[li].append(x.detach().cpu())
        with torch.no_grad():
            logits = route_logits(m, x)
            top_e = torch.topk(logits, TOP_K, dim=-1).indices  # [N, k]
            w_in = m.experts.gate_up_proj.data  # [E, 2*I, H]
            for e in torch.unique(top_e).tolist():
                rows = (top_e == e).any(dim=1).nonzero(as_tuple=True)[0]
                Xe = x[rows]
                gu = Xe @ w_in[e].T
                g, u = gu.chunk(2, dim=-1)
                av = F.silu(g) * u
                act[li][e] += av.float().pow(2).sum(0)
    return _h

hooks = [m.register_forward_pre_hook(make_hook(li, m), with_kwargs=True) for li, m in moes]
with torch.no_grad():
    for i in range(0, len(cal512), 16):
        inp = tok([fmt_s(t) for t in cal512[i:i+16]], return_tensors="pt", padding=True).to("cuda")
        model(**inp)
        del inp
for h in hooks:
    h.remove()
torch.cuda.empty_cache()
log("Collected 512-text train activation scores + BCOS inputs")

# 3. Compute exact byte budget & build REAL compressed shards on disk (target <= 9.85% of FP16_BYTES!)
# Count non-expert params: embed + all attention + norms + routers
out_dir = "/content/art_granite_tcq"
os.makedirs(out_dir, exist_ok=True)
total_bytes = 0
shards_meta = []

def save_shard(name, obj):
    global total_bytes
    n = Q.write_shard(os.path.join(out_dir, name), obj)
    total_bytes += n
    shards_meta.append({"file": name, "bytes": n})

# Quantize embed (5-bit g128 for tied lm_head!) + all attention (5-bit g64) + write shards + update model in-place!
with torch.no_grad():
    emb = model.model.embed_tokens.weight.data
    c, s, z = Q.quant_rtn(emb.cpu().float(), 5, 128)
    pe, ne = Q.pack_np(c.numpy(), 5)
    save_shard("embed.pt.zst", {"embed": ("qp", pe, ne, s.numpy().astype(np.float16), z.numpy().astype(np.float16), "rtn", 5, 128)})
    emb.copy_(Q.dequant_rtn(c, s, z, dtype=emb.dtype).to(emb.device))
    del c, s, z

    # Check non-expert attention byte cost across all 32 layers first
    attn_bytes = 0
    for li, layer in enumerate(model.model.layers):
        dl = {}
        for name, mod in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                          ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj)]:
            w = mod.weight.data
            c, s, z = Q.quant_rtn(w.cpu().float(), 5, 64)
            pp, nn = Q.pack_np(c.numpy(), 5)
            dl[name] = ("qp", pp, nn, s.numpy().astype(np.float16), z.numpy().astype(np.float16), "rtn", 5, 64)
            w.copy_(Q.dequant_rtn(c, s, z, dtype=w.dtype).to(w.device))
            del c, s, z
        for n_p, p in layer.named_parameters():
            if "norm" in n_p or "router" in n_p:
                dl[n_p] = ("raw", p.detach().float().half().cpu().numpy())
        n_b = Q.write_shard(os.path.join(out_dir, f"attn_{li:02d}.pt.zst"), dl)
        total_bytes += n_b
        attn_bytes += n_b
        shards_meta.append({"file": f"attn_{li:02d}.pt.zst", "bytes": n_b})
    save_shard("final.pt.zst", {"norm": ("raw", model.model.norm.weight.detach().float().half().cpu().numpy())})
    tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
    tok_bytes = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(os.path.join(out_dir, "tokenizer")) for fn in fns)

log(f"Non-experts + embed + tok = {(total_bytes + tok_bytes)/1e6:.2f} MB ({(total_bytes + tok_bytes)/FP16_BYTES*100:.2f}% of fp16)")

# Depth-split schedule using ~9.75% of fp16: L0-15 = 64@3 + 224@2 (288/512 = 56.3%), L16-31 = 0@3 + 288@2 (288/512 = 56.3%)
def layer_schedule(li):
    return (64, 224) if li < 16 else (0, 288)
K3, K2 = 64, 224
log(f"MoE schedule: L0-15=64@3+224@2, L16-31=0@3+288@2 (288/512=56.3% dims/expert, batched S=64 TCQ + BCOS)")

# 4. Quantize all 32 MoE layers with batched S=64 2D-Hadamard Bitshift TCQ + BCOS & write shards to disk!
def call_moe(m, Xc):
    out = m(Xc.unsqueeze(0))
    return (out[0] if isinstance(out, tuple) else out).reshape(-1, Xc.shape[-1]).float()

N_STATES = 64
with torch.no_grad():
    for li, m in moes:
        k3, k2 = layer_schedule(li)
        w_in = m.experts.gate_up_proj.data    # [E, 2*I, H]
        w_out = m.experts.down_proj.data      # [E, H, I]
        dt = w_in.dtype
        Xc = torch.cat(cal_xs[li], 0)[:1536].to(device="cuda", dtype=dt)
        yc_ref = call_moe(m, Xc)
        top_idx = torch.topk(act[li], k3 + k2, dim=1).indices
        w_in_new = torch.zeros_like(w_in)
        w_out_new = torch.zeros_like(w_out)
        dl = {}
        tiers = []
        if k3 > 0:
            tiers.append(("t3", top_idx[:, :k3].sort(dim=1).values, 3))
        if k2 > 0:
            tiers.append(("t2", top_idx[:, k3:k3+k2].sort(dim=1).values, 2))

        for tname, idx_t, bits in tiers:
            Ik = idx_t.shape[1]
            br_g = 64 if (2 * Ik) % 64 == 0 else 32
            bc_d = 64 if Ik % 64 == 0 else 32
            cg = np.zeros((E, 2 * Ik, H), dtype=np.uint8)
            s0g = np.zeros((E, 2 * Ik), dtype=np.uint8)
            scg = np.zeros((E, 2 * Ik), dtype=np.float16)
            cd = np.zeros((E, H, Ik), dtype=np.uint8)
            s0d = np.zeros((E, H), dtype=np.uint8)
            scd = np.zeros((E, H), dtype=np.float16)
            for e0 in range(0, E, 20):
                e1 = min(E, e0 + 20)
                Wgs = [torch.cat([w_in[e, idx_t[e], :], w_in[e, idx_t[e] + I, :]], 0) for e in range(e0, e1)]
                Wg = torch.cat(Wgs, 0).contiguous()
                c, s0, sc, _, _, rec = Q.quant_tcq(Wg, bits, N_STATES, br_g, 256)
                cn, s0n, scn = c.numpy().reshape(e1 - e0, 2 * Ik, H), s0.numpy().reshape(e1 - e0, 2 * Ik), sc.numpy().astype(np.float16).reshape(e1 - e0, 2 * Ik)
                rec = rec.reshape(e1 - e0, 2 * Ik, H).to(device="cuda", dtype=dt)
                for k, e in enumerate(range(e0, e1)):
                    cg[e], s0g[e], scg[e] = cn[k], s0n[k], scn[k]
                    w_in_new[e, idx_t[e], :] = rec[k, :Ik]
                    w_in_new[e, idx_t[e] + I, :] = rec[k, Ik:]
                del Wgs, Wg, c, s0, sc, rec

                Wds = [w_out[e][:, idx_t[e]] for e in range(e0, e1)]
                Wd = torch.cat(Wds, 0).contiguous()
                c, s0, sc, _, _, rec = Q.quant_tcq(Wd, bits, N_STATES, 256, bc_d)
                cn, s0n, scn = c.numpy().reshape(e1 - e0, H, Ik), s0.numpy().reshape(e1 - e0, H), sc.numpy().astype(np.float16).reshape(e1 - e0, H)
                rec = rec.reshape(e1 - e0, H, Ik).to(device="cuda", dtype=dt)
                for k, e in enumerate(range(e0, e1)):
                    cd[e], s0d[e], scd[e] = cn[k], s0n[k], scn[k]
                    w_out_new[e][:, idx_t[e]] = rec[k]
                del Wds, Wd, c, s0, sc, rec
            pg, ng = Q.pack_np(cg, bits)
            pd, nd = Q.pack_np(cd, bits)
            dl[f"{tname}_in"] = (pg, ng, s0g, scg, idx_t.cpu().numpy().astype(np.uint16))
            dl[f"{tname}_out"] = (pd, nd, s0d, scd)

        w_in.copy_(w_in_new)
        w_out.copy_(w_out_new)
        yc_q = call_moe(m, Xc)
        gamma = ((yc_ref * yc_q).sum(0) / (yc_q.pow(2).sum(0) + 1e-4)).clamp(0.5, 2.0)
        w_out.mul_(gamma.view(1, -1, 1).to(dt))
        dl["bcos"] = gamma.cpu().numpy().astype(np.float16)
        save_shard(f"moe_{li:02d}.pt.zst", dl)
        del w_in_new, w_out_new, Xc, yc_ref, yc_q, gamma, dl
        cal_xs[li] = []
        if li in (0, 8, 16, 24, 31):
            log(f"  Quantized MoE L{li:02d} | cum_shards={total_bytes/1e6:.1f} MB ({total_bytes/FP16_BYTES*100:.2f}%)")

gc.collect()
torch.cuda.empty_cache()

tree_bytes = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(out_dir) for fn in fns)
code_bytes = sum(os.path.getsize(f"/content/{fn}") for fn in ["qpack.py", "infer.py"] if os.path.exists(f"/content/{fn}"))
grand_bytes = tree_bytes + code_bytes
log(f"RULE 1 DISK SIZE: {grand_bytes:,} B = {grand_bytes/1e6:.2f} MB = {grand_bytes/FP16_BYTES*100:.2f}% of fp16")

# 5. Evaluate compressed <=10% Granite on all 2,400 locked unseen exam items!
art_rows = eval_items(exam_items, "GRANITE <=10% TCQ+BCOS")
bc = sum(base_ok[r["id"]] for r in art_rows)
kp = sum(base_ok[r["id"]] and r["ok"] for r in art_rows)
acc = sum(r["ok"] for r in art_rows)
print(f"\n=== GRANITE-3.1-3B-A800M LOCKED 2,400-ITEM EXAM ===")
print(f"DISK SIZE   : {grand_bytes:,} B ({grand_bytes/FP16_BYTES*100:.2f}% of fp16)")
print(f"ART ACC     : {acc}/2400 = {acc/2400*100:.2f}% (BASE: {bc}/2400 = {bc/2400*100:.2f}%)")
print(f"OVERALL RET : {kp}/{bc} = {kp/bc*100:.2f}%")
per_class, per_source = {}, {}
for cl in ["negative", "positive"]:
    sub = [r for r in art_rows if r["kind"] == cl]
    bc_c = sum(base_ok[r["id"]] for r in sub)
    kp_c = sum(base_ok[r["id"]] and r["ok"] for r in sub)
    per_class[cl] = round(kp_c / max(1, bc_c) * 100, 2)
    print(f"  Class {cl:10s}: RET={kp_c}/{bc_c} = {kp_c/max(1,bc_c)*100:.2f}%")
for src in ["sst2", "imdb", "amazon_unseen"]:
    sub = [r for r in art_rows if r["source"] == src]
    bc_s = sum(base_ok[r["id"]] for r in sub)
    kp_s = sum(base_ok[r["id"]] and r["ok"] for r in sub)
    per_source[src] = round(kp_s / max(1, bc_s) * 100, 2)
    print(f"  Source {src:14s}: RET={kp_s}/{bc_s} = {kp_s/max(1,bc_s)*100:.2f}%")

json.dump({
    "model": MID, "fp16_bytes": FP16_BYTES, "disk_bytes": grand_bytes,
    "pct_of_fp16": grand_bytes / FP16_BYTES * 100,
    "schedule": "5b-emb + 5b-attn + L0-15:64@3+224@2 / L16-31:288@2 S=64 TCQ + BCOS",
    "base_acc": bc / 2400 * 100, "art_acc": acc / 2400 * 100,
    "overall_ret": kp / bc * 100, "per_class_ret": per_class, "per_source_ret": per_source,
    "rows": art_rows
}, open("/content/granite_exam_art.json", "w"))

# 6. Rules 5 & 6 feedback proof on disjoint tweet_eval!
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test").shuffle(seed=19)
tw_items = []
for i, r in enumerate(tw):
    if r["label"] in (0, 2):
        lab = "negative" if r["label"] == 0 else "positive"
        tw_items.append({"id": f"tw_{i:04d}", "text": r["text"][:500], "expected": lab})
    if len(tw_items) == 600:
        break
pool_a, pool_b = tw_items[:250], tw_items[250:550]
nearby_exam = [r for r in exam_items if r["kind"] == "negative"][:100] + [r for r in exam_items if r["kind"] == "positive"][:100]

ok_a = [r["ok"] for r in eval_items(pool_a)]
neg_err = [it for it, o in zip(pool_a, ok_a) if not o and it["expected"] == "negative"]
pos_err = [it for it, o in zip(pool_a, ok_a) if not o and it["expected"] == "positive"]
if len(neg_err) >= len(pos_err):
    t_cls, o_cls = "negative", "positive"
    mistakes = neg_err[:15]
    protects = [it for it, o in zip(pool_a, ok_a) if o and it["expected"] == "positive"][:8]
else:
    t_cls, o_cls = "positive", "negative"
    mistakes = pos_err[:15]
    protects = [it for it, o in zip(pool_a, ok_a) if o and it["expected"] == "negative"][:8]
ann_real = mistakes + protects
rng = random.Random(42)
shuf_l = [it["expected"] for it in ann_real]
rng.shuffle(shuf_l)
ann_shuf = [dict(it, expected=l) for it, l in zip(ann_real, shuf_l)]
unseen_t = [it for it in pool_b if it["expected"] == t_cls]
unseen_o = [it for it in pool_b if it["expected"] == o_cls]

# Detect actual first token IDs
_inp = tok([fmt_s(it["text"]) for it in pool_a[:16]], return_tensors="pt", padding=True).to("cuda")
with torch.no_grad():
    _g = model.generate(**_inp, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
_ft = _g[:, _inp["input_ids"].shape[1]].tolist()
pos_id = next((t for t in _ft if "pos" in tok.decode([t]).lower()), tok.encode("positive", add_special_tokens=False)[0])
neg_id = next((t for t in _ft if "neg" in tok.decode([t]).lower()), tok.encode("negative", add_special_tokens=False)[0])
W_head = model.lm_head.weight.data if hasattr(model, "lm_head") else model.model.embed_tokens.weight.data
w_norm = model.model.norm.weight.data.float()

def run_fb(ann_items, label):
    if not ann_items:
        ot = [r["ok"] for r in eval_items(unseen_t)]
        oo = [r["ok"] for r in eval_items(unseen_o)]
        oe = [r["ok"] for r in eval_items(nearby_exam)]
        return {"pruned": 0, "target_ok": sum(ot), "target_tot": len(ot), "other_ok": sum(oo), "other_tot": len(oo), "nearby_ok": sum(oe), "nearby_tot": len(oe)}
    cur_ok = [r["ok"] for r in eval_items(ann_items)]
    wrongs = [it for it, o in zip(ann_items, cur_ok) if not o]
    rights = [it for it, o in zip(ann_items, cur_ok) if o]
    w_dla = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    w_pos = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    w_act = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    p_dla = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    for sub_it, is_w in [(wrongs, True), (rights, False)]:
        for it in sub_it:
            eid = pos_id if it["expected"] == "positive" else neg_id
            oid = neg_id if it["expected"] == "positive" else pos_id
            v_eff = ((W_head[oid] - W_head[eid]) if is_w else (W_head[eid] - W_head[oid])).float() * w_norm
            def mh(li, m):
                def _h(mod, a, kw=None):
                    xl = (a[0] if a else kw["hidden_states"])[:, -1, :]
                    with torch.no_grad():
                        logits = route_logits(m, xl)
                        top_w, top_e = torch.topk(F.softmax(logits.float(), dim=-1), TOP_K, dim=-1)
                        w_in = m.experts.gate_up_proj.data
                        w_out = m.experts.down_proj.data
                        proj_v = torch.einsum("ehi,h->ei", w_out.float(), v_eff)
                        for k_i in range(top_e.shape[1]):
                            e = int(top_e[0, k_i])
                            w_e = float(top_w[0, k_i])
                            gu = xl @ w_in[e].T
                            g, u = gu.chunk(2, dim=-1)
                            av = F.silu(g) * u
                            contrib = (w_e * av[0].float()) * proj_v[e]
                            if is_w:
                                w_dla[li][e] += contrib
                                w_pos[li][e] += (contrib > 0).float()
                                w_act[li][e] += (contrib.abs() > 1e-6).float()
                            else:
                                p_dla[li][e] += contrib.clamp_min(0.0)
                return _h
            hs = [m.register_forward_pre_hook(mh(li, m), with_kwargs=True) for li, m in moes]
            with torch.no_grad():
                model(**tok(fmt_s(it["text"]), return_tensors="pt").to("cuda"))
            for h in hs: h.remove()
    cands = []
    for li, _ in moes:
        if li < len(moes) // 2: continue
        cons = w_pos[li] / w_act[li].clamp_min(1.0)
        sc_t = (w_dla[li] / max(1, len(wrongs))) - 1.0 * (p_dla[li] / max(1, len(rights)))
        valid = (w_act[li] >= 3) & (cons >= 0.75) & (sc_t > 0)
        for row in valid.nonzero(as_tuple=False):
            cands.append((float(sc_t[row[0], row[1]]), li, int(row[0]), int(row[1])))
    cands.sort(reverse=True)
    saved = {}
    def apply_k(km):
        for (li, e_i, c_i), orig in saved.items():
            getattr(model.model.layers[li], moe_attr).experts.down_proj.data[e_i, :, c_i].copy_(orig)
        for _, li, e_i, c_i in cands[:km]:
            wo = getattr(model.model.layers[li], moe_attr).experts.down_proj.data
            if (li, e_i, c_i) not in saved:
                saved[(li, e_i, c_i)] = wo[e_i, :, c_i].clone()
            wo[e_i, :, c_i].zero_()
    best_km, best_sc = 0, sum(cur_ok)
    prot_idx = [i for i, o in enumerate(cur_ok) if o]
    min_prot = max(0, len(prot_idx) - 1)
    for km in [50, 100, 150, 200]:
        km_u = min(km, len(cands))
        apply_k(km_u)
        ev = [r["ok"] for r in eval_items(ann_items)]
        if sum(ev[i] for i in prot_idx) >= min_prot and sum(ev) > best_sc:
            best_sc, best_km = sum(ev), km_u
    apply_k(best_km)
    ot = [r["ok"] for r in eval_items(unseen_t)]
    oo = [r["ok"] for r in eval_items(unseen_o)]
    oe = [r["ok"] for r in eval_items(nearby_exam)]
    apply_k(0)
    return {"pruned": best_km, "target_ok": sum(ot), "target_tot": len(ot), "other_ok": sum(oo), "other_tot": len(oo), "nearby_ok": sum(oe), "nearby_tot": len(oe)}

fb_e = run_fb([], "empty")
fb_s = run_fb(ann_shuf, "shuffled")
fb_r = run_fb(ann_real, "real")
print("\n=== GRANITE RULES 5 & 6 FEEDBACK PROOF ===")
for nm, r in [("EMPTY   ", fb_e), ("SHUFFLED", fb_s), ("REAL    ", fb_r)]:
    print(f"  {nm}: pruned={r['pruned']:3d} | unseen {t_cls}={r['target_ok']}/{r['target_tot']} ({r['target_ok']/r['target_tot']*100:.1f}%) | nearby_exam={r['nearby_ok']}/{r['nearby_tot']} ({r['nearby_ok']/r['nearby_tot']*100:.1f}%)")
json.dump({"model": MID, "target_class": t_cls, "n_annotations": len(ann_real), "empty": fb_e, "shuffled": fb_s, "real": fb_r},
          open("/content/granite_feedback.json", "w"), indent=2)
log("GRANITE ALL DONE!")
