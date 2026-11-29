"""Step 4 on Colab L4 GPU (Rules 5 & 6 feedback proof on REAL disk-loaded 9.97% art_lfm2_sent_tcq):
Real commercial feedback scenario: user deploys the 9.97% sentiment model on social-media posts
(cardiffnlp/tweet_eval sentiment, 100% disjoint from the 2,400-item review exam), annotates <= 25
real mistakes + protects from tweet_eval[:250], and tests on locked unseen tweet_eval[250:550]
PLUS 200 nearby items from exam_sentiment.jsonl (to prove zero regression on nearby exam items!).
Compares Empty vs Shuffled vs Real feedback via surgical consistency-filtered forward-only DLA pruning.
"""
import json, random, time, torch
import torch.nn.functional as F
from datasets import load_dataset

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

SYS_SENT = "Classify the sentiment of the following review as positive or negative. Reply with only one word: positive or negative."

# Load tweet_eval sentiment test (label 0=negative, 2=positive; skip neutral=1)
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test").shuffle(seed=19)
tw_items = []
for i, r in enumerate(tw):
    if r["label"] in (0, 2):
        lab = "negative" if r["label"] == 0 else "positive"
        tw_items.append({"id": f"tw_{i:04d}", "text": r["text"][:500], "expected": lab})
    if len(tw_items) == 600:
        break

pool_a = tw_items[:250]   # annotation source
pool_b = tw_items[250:550]  # locked unseen test set (300 items!)

# Also 200 nearby exam items (100 neg + 100 pos from exam_sentiment.jsonl)
exam_all = [json.loads(l) for l in open("/content/exam_sentiment.jsonl", encoding="utf-8") if l.strip()]
nearby_exam = [r for r in exam_all if r["kind"] == "negative"][:100] + [r for r in exam_all if r["kind"] == "positive"][:100]

def fmt_t(it):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYS_SENT}, {"role": "user", "content": it["text"]}],
        tokenize=False, add_generation_prompt=True)

def eval_list(items):
    ps = [fmt_t(it) for it in items]
    oks = []
    for i in range(0, len(ps), 32):
        inp = tok(ps[i:i+32], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for j, it in enumerate(items[i:i+32]):
            out_s = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip().lower()
            first = out_s.split()[0] if out_s else ""
            oks.append(it["expected"] in first)
        del inp, gen
    return oks

ok_a = eval_list(pool_a)
ok_b = eval_list(pool_b)
neg_err_a = [it for it, o in zip(pool_a, ok_a) if not o and it["expected"] == "negative"]
pos_err_a = [it for it, o in zip(pool_a, ok_a) if not o and it["expected"] == "positive"]
log(f"tweet_eval pool_a mistakes: neg_missed={len(neg_err_a)}, pos_missed={len(pos_err_a)}")

if len(neg_err_a) >= len(pos_err_a):
    target_cls, other_cls = "negative", "positive"
    mistakes = neg_err_a[:17]
    protects = [it for it, o in zip(pool_a, ok_a) if o and it["expected"] == "positive"][:8]
else:
    target_cls, other_cls = "positive", "negative"
    mistakes = pos_err_a[:17]
    protects = [it for it, o in zip(pool_a, ok_a) if o and it["expected"] == "negative"][:8]

ann_real = mistakes + protects
assert len(ann_real) <= 25
unseen_target = [it for it in pool_b if it["expected"] == target_cls]
unseen_other = [it for it in pool_b if it["expected"] == other_cls]
log(f"Teaching {target_cls}: {len(mistakes)} mistakes + {len(protects)} protects = {len(ann_real)} annotations (<=25)")
log(f"Locked unseen tweet_eval: {len(unseen_target)} {target_cls} + {len(unseen_other)} {other_cls} + 200 nearby exam items")

rng = random.Random(42)
shuf_labels = [it["expected"] for it in ann_real]
rng.shuffle(shuf_labels)
ann_shuf = [dict(it, expected=lab) for it, lab in zip(ann_real, shuf_labels)]

pos_id = tok.encode("positive", add_special_tokens=False)[0]
neg_id = tok.encode("negative", add_special_tokens=False)[0]
moes = [(li, l.feed_forward) for li, l in enumerate(model.model.layers) if hasattr(l.feed_forward, "experts")]
W_head = model.model.embed_tokens.weight.data
w_norm = model.model.embedding_norm.weight.data.float()

def run_dla_feedback(ann_items, label):
    if not ann_items:
        ot = eval_list(unseen_target)
        oo = eval_list(unseen_other)
        oe = eval_list(nearby_exam)
        return {"pruned_moe": 0, "pruned_op": 0,
                "target_ok": sum(ot), "target_tot": len(ot),
                "other_ok": sum(oo), "other_tot": len(oo),
                "nearby_exam_ok": sum(oe), "nearby_exam_tot": len(oe)}

    cur_ok = eval_list(ann_items)
    wrongs = [it for it, o in zip(ann_items, cur_ok) if not o]
    rights = [it for it, o in zip(ann_items, cur_ok) if o]
    E, I = 32, 1792
    w_dla = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    w_pos = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    w_act = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}
    p_dla = {li: torch.zeros(E, I, device="cuda") for li, _ in moes}

    for items_sub, is_w in [(wrongs, True), (rights, False)]:
        for it in items_sub:
            exp_id = pos_id if it["expected"] == "positive" else neg_id
            oth_id = neg_id if it["expected"] == "positive" else pos_id
            v_eff = ((W_head[oth_id] - W_head[exp_id]) if is_w else (W_head[exp_id] - W_head[oth_id])).float() * w_norm
            def make_h(li, m):
                def _h(mod, a, kw=None):
                    xl = (a[0] if a else kw["hidden_states"])[:, -1, :]
                    with torch.no_grad():
                        _, ri, se = m.gate(xl, m.expert_bias)
                        gup = m.experts.gate_up_proj.data
                        dn = m.experts.down_proj.data
                        proj_v = torch.einsum("ehi,h->ei", dn.float(), v_eff)
                        for e in torch.unique(se).tolist():
                            mask = (se == e)
                            av = F.silu(xl @ gup[e, :I].T) * (xl @ gup[e, I:].T)
                            w_e = ri[mask].float().sum()
                            contrib = (w_e * av[0].float()) * proj_v[e]
                            if is_w:
                                w_dla[li][e] += contrib
                                w_pos[li][e] += (contrib > 0).float()
                                w_act[li][e] += (contrib.abs() > 1e-6).float()
                            else:
                                p_dla[li][e] += contrib.clamp_min(0.0)
                return _h
            hs = [m.register_forward_pre_hook(make_h(li, m), with_kwargs=True) for li, m in moes]
            with torch.no_grad():
                model(**tok(fmt_t(it), return_tensors="pt").to("cuda"))
            for h in hs:
                h.remove()

    # Consistency >= 0.75 + protect penalty LAM=1.0 on L12..23
    cands = []
    for li, _ in moes:
        if li < 12:
            continue
        cons = w_pos[li] / w_act[li].clamp_min(1.0)
        sc_t = (w_dla[li] / max(1, len(wrongs))) - 1.0 * (p_dla[li] / max(1, len(rights)))
        valid = (w_act[li] >= 3) & (cons >= 0.75) & (sc_t > 0)
        for row in valid.nonzero(as_tuple=False):
            e_i, c_i = int(row[0]), int(row[1])
            cands.append((float(sc_t[e_i, c_i]), li, e_i, c_i))
    cands.sort(reverse=True)
    log(f"  [{label}] wrongs={len(wrongs)} rights={len(rights)} cands={len(cands)}")

    saved = {}
    def apply_k(km):
        for (li, e_i, c_i), orig in saved.items():
            model.model.layers[li].feed_forward.experts.down_proj.data[e_i, :, c_i].copy_(orig)
        for _, li, e_i, c_i in cands[:km]:
            dn = model.model.layers[li].feed_forward.experts.down_proj.data
            if (li, e_i, c_i) not in saved:
                saved[(li, e_i, c_i)] = dn[e_i, :, c_i].clone()
            dn[e_i, :, c_i].zero_()

    best_km, best_sc = 0, sum(cur_ok)
    prot_idx = [i for i, o in enumerate(cur_ok) if o]
    min_prot = max(0, len(prot_idx) - 1)
    for km in [50, 100, 150, 200]:
        km_u = min(km, len(cands))
        apply_k(km_u)
        ev = eval_list(ann_items)
        sc = sum(ev)
        pr_ok = sum(ev[i] for i in prot_idx)
        log(f"    [{label}] km={km_u:4d}: ann={sc}/{len(ann_items)} prot={pr_ok}/{len(prot_idx)}")
        if pr_ok >= min_prot and sc > best_sc:
            best_sc = sc
            best_km = km_u

    apply_k(best_km)
    ot = eval_list(unseen_target)
    oo = eval_list(unseen_other)
    oe = eval_list(nearby_exam)
    # Save real feedback mask JSON if real!
    if label == "real" and best_km > 0:
        mask_out = {"channels": [[li, e_i, c_i] for _, li, e_i, c_i in cands[:best_km]], "operator": []}
        json.dump(mask_out, open("/content/art_lfm2_sent_tcq/feedback_mask.json", "w"))
    apply_k(0)
    return {"pruned_moe": best_km, "pruned_op": 0, "ann_before": sum(cur_ok), "ann_after": best_sc,
            "target_ok": sum(ot), "target_tot": len(ot),
            "other_ok": sum(oo), "other_tot": len(oo),
            "nearby_exam_ok": sum(oe), "nearby_exam_tot": len(oe)}

res_empty = run_dla_feedback([], "empty")
res_shuf = run_dla_feedback(ann_shuf, "shuffled")
res_real = run_dla_feedback(ann_real, "real")

print("\n=== RULES 5 & 6 FEEDBACK PROOF (art_lfm2_sent_tcq 9.97% fp16, disjoint tweet_eval) ===")
for name, r in [("EMPTY   ", res_empty), ("SHUFFLED", res_shuf), ("REAL    ", res_real)]:
    tp = r["target_ok"] / r["target_tot"] * 100
    op = r["other_ok"] / r["other_tot"] * 100
    ep = r["nearby_exam_ok"] / r["nearby_exam_tot"] * 100
    print(f"  {name}: pruned={r['pruned_moe']:4d} | unseen {target_cls:8s}={r['target_ok']:3d}/{r['target_tot']} ({tp:5.1f}%) | unseen {other_cls:8s}={r['other_ok']:3d}/{r['other_tot']} ({op:5.1f}%) | nearby_exam={r['nearby_exam_ok']}/{r['nearby_exam_tot']} ({ep:5.1f}%)")

out_fb = {"source": "cardiffnlp/tweet_eval (sentiment, disjoint from exam)",
          "target_class": target_cls, "nearby_class": other_cls, "n_annotations": len(ann_real),
          "empty": res_empty, "shuffled": res_shuf, "real": res_real}
json.dump(out_fb, open("/content/feedback_sentiment_dla.json", "w"), indent=2)
log("SAVED /content/feedback_sentiment_dla.json")
