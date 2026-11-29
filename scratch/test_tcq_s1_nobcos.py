"""8-minute ablation on /home/boxd/art_tcq_s1:
Test 40+40 teach_bfcl screen (max_new=96) with BCOS gamma stripped (gamma=1.0),
without rebuilding a single TCQ weight!
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/home/boxd")
sys.path.insert(0, "/home/boxd/10pct-challenge/src")
import infer as IE
import qpack as Q
from eval_local import SYS
from scoring import parse_calls, score

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

art = "/home/boxd/art_tcq_s1"
tok = AutoTokenizer.from_pretrained(os.path.join(art, "tokenizer"))
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token

# Load model normally, then undo per-layer BCOS gamma on down_proj in-place!
model, man = IE.load_model(art, device="cpu")
with torch.no_grad():
    for sh in man["shards"]:
        if not sh["file"].startswith("layer_"):
            continue
        li = int(sh["file"].split("_")[1].split(".")[0])
        if not hasattr(model.model.layers[li].feed_forward, "experts"):
            continue
        d = Q.read_shard(os.path.join(art, sh["file"]))
        key = f"model.layers.{li}.feed_forward.experts.down_proj"
        gamma_np = d[key][0][-1]
        if gamma_np is not None:
            g = torch.from_numpy(gamma_np).float().view(1, -1, 1)
            dn = model.model.layers[li].feed_forward.experts.down_proj
            dn.data = (dn.data.float() / g).to(dn.dtype)
log("loaded art_tcq_s1 and stripped BCOS gamma")

teach = [json.loads(l) for l in open("/home/boxd/exam/teach_bfcl.jsonl") if l.strip()]
items = [r for r in teach if r["kind"] != "bfcl_abstain"][:40] + [r for r in teach if r["kind"] == "bfcl_abstain"][:40]

prompts = [tok.apply_chat_template(
    [{"role": "system", "content": SYS}] + list(it["messages"]),
    tools=it.get("tools") or None, tokenize=False, add_generation_prompt=True) for it in items]

ok_call = ok_abs = 0
bs = 16
for i in range(0, len(items), bs):
    batch_p = prompts[i:i+bs]
    inp = tok(batch_p, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
    for j, it in enumerate(items[i:i+bs]):
        txt = tok.decode(out[j, inp["input_ids"].shape[1]:], skip_special_tokens=False)
        ok = score(it, parse_calls(txt))
        if it["kind"] == "bfcl_abstain":
            ok_abs += int(ok)
        else:
            ok_call += int(ok)
    log(f"{min(i+bs, len(items))}/{len(items)} call={ok_call} abs={ok_abs}")

log(f"FINAL art_tcq_s1 NO-BCOS 40+40: call={ok_call}/40 ({ok_call/40*100:.1f}%) abstain={ok_abs}/40 ({ok_abs/40*100:.1f}%) combined={ok_call+ok_abs}/80 ({(ok_call+ok_abs)/80*100:.1f}%)")
