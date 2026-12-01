"""feedback.py -- learn from <=25 annotated items with ZERO weight training.

    python feedback.py <artifact_dir> <annotations.jsonl>

Accepted annotation rows (at most 25):

    {"text": "...", "label": "positive"}                       # label / free-text feedback
    {"messages": [...], "tools": [...], "gold": "tool_call"}   # tool-use feedback
    {"messages": [...], "tools": [...], "gold": "abstain"}

Method (surgical consistency-filtered pruning -- nothing is fitted, nothing is stored):

  1. Forward-pass every annotated item and locate the first divergent token between the
     model's greedy prediction and the annotated target (or `<|tool_call_start|>` vs
     runner-up for tool-use call/abstain feedback).
  2. Direct logit attribution (forward-only, zero gradients): each active MoE expert
     neuron and each operator output channel contributes `act * (column . dv)` to the
     wrong-minus-target log-odds through the exact RMSNorm Jacobian.
  3. Consistency filter + protection: only prune channels that *consistently* push wrong
     over target across mistakes (active-aware sign consistency >= 0.75 for MoE experts,
     >= 0.70 for operators), penalised by how much they support already-correct items.
  4. Small iterative rounds with rollback/early stopping on `(annotated_correct, margin)`.

The cumulative binary mask (existing expert channel indices + operator columns) is written
to `feedback_mask.json` next to `manifest.json`; `answer.py` applies it on load. No weight
value is written, no tensor is added, no annotation text is kept, and nothing enters the prompt.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from infer import load_model, apply_feedback  # noqa: E402

MAX_ANNOT = 25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROUNDS = int(os.environ.get("FB_ROUNDS", 7))
PER_ROUND_EXP = int(os.environ.get("FB_EXP", 300))
PER_ROUND_OP = int(os.environ.get("FB_OP", 12))
LAM = float(os.environ.get("FB_LAM", 12.0))
MIN_LAYER = int(os.environ.get("FB_MIN_LAYER", 10))

SYS_TOOLS = ("You are a helpful assistant with access to tools. Call a tool when it matches the "
             "user's request and required parameters are provided; otherwise respond in plain text.")
SYS_LABEL = ("You are a helpful assistant. Follow the user's instruction and answer with the "
             "requested label only.")


def build_prompt(tok, item):
    msgs = item.get("messages") or [{"role": "user", "content": item.get("text", "")}]
    tools = item.get("tools") or None
    sysmsg = item.get("system") or (SYS_TOOLS if tools else SYS_LABEL)
    return tok.apply_chat_template([{"role": "system", "content": sysmsg}] + list(msgs),
                                   tools=tools, tokenize=False, add_generation_prompt=True)


def _supervise_tool(tc_id, logits, item):
    pred = int(logits.argmax())
    gold = str(item.get("gold", item.get("expected_action", "abstain"))).strip().lower()
    if gold in ("tool_call", "call", "tool"):
        return (pred != tc_id), tc_id, pred
    if pred == tc_id:
        runner = int(torch.topk(logits, 2).indices[1])
        return True, runner, pred
    return False, pred, pred


@torch.no_grad()
def _find_step_and_ids(model, tok, prompt, item, tc_id, device):
    """Return (is_bad, input_ids_tensor, target_tok, wrong_tok)."""
    p_ids = tok.encode(prompt, add_special_tokens=False)
    if "label" in item:
        g_ids = tok.encode(str(item["label"]), add_special_tokens=False)
        if not g_ids:
            return False, torch.tensor([p_ids], device=device), 0, 0
        full_ids = p_ids + g_ids[:-1]
        inp = torch.tensor([full_ids], device=device)
        logits = model(input_ids=inp, use_cache=False).logits[0]
        start = len(p_ids) - 1
        for step, gt in enumerate(g_ids):
            pos = start + step
            pred = int(logits[pos].argmax())
            if pred != gt:
                return True, torch.tensor([full_ids[:pos + 1]], device=device), gt, pred
        top2 = torch.topk(logits[start], 2).indices.tolist()
        return False, torch.tensor([p_ids], device=device), top2[0], top2[1]
    inp = torch.tensor([p_ids], device=device)
    logits = model(input_ids=inp, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    bad, tgt, wr = _supervise_tool(tc_id, logits, item)
    if not bad:
        top2 = torch.topk(logits, 2).indices.tolist()
        tgt, wr = top2[0], top2[1]
    return bad, inp, tgt, wr


@torch.no_grad()
def _forward_and_dla(model, input_ids, target_tok, wrong_tok, min_layer):
    """Single forward pass: returns (margin_val, c_exp, c_op) on CPU."""
    layers = model.model.layers
    L = len(layers)
    E = layers[2].feed_forward.experts.gate_up_proj.shape[0]
    I = layers[2].feed_forward.experts.down_proj.shape[2]
    W_U = model.lm_head.weight.float()
    norm_w = model.model.embedding_norm.weight.float()
    eps = model.model.embedding_norm.variance_epsilon

    moe_a, op_a, pre_h = {}, {}, {}
    hooks = []
    for li in range(max(2, min_layer), L):
        lay = layers[li]
        opm = lay.self_attn.out_proj if lay.is_attention_layer else lay.conv.out_proj
        hooks.append(opm.register_forward_pre_hook(
            lambda m, a, li=li: op_a.__setitem__(li, a[0][0, -1].float())))
        moe = lay.feed_forward
        def _mk(li=li, moe=moe):
            def _h(mod, args, kwargs=None):
                x = (args[0] if args else kwargs["hidden_states"])[0, -1].float()
                b = moe.expert_bias if getattr(moe, "use_expert_bias", False) else None
                _, rw, se = moe.gate(x.unsqueeze(0).to(moe.gate.weight.dtype), b)
                moe_a[li] = (x, rw[0].float(), se[0])
            return _h
        hooks.append(moe.register_forward_pre_hook(_mk(), with_kwargs=True))
    hooks.append(model.model.embedding_norm.register_forward_pre_hook(
        lambda m, a: pre_h.__setitem__("h", a[0][0, -1].float())))

    logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    for h in hooks:
        h.remove()

    h = pre_h["h"]
    rstd = torch.rsqrt(h.pow(2).mean() + eps)
    hu = h * rstd
    u = (W_U[wrong_tok] - W_U[target_tok]) * norm_w
    dv = rstd * (u - hu * (u @ hu) / h.numel())

    c_exp = torch.zeros(L, E, I)
    c_op = torch.zeros(L, op_a[max(2, min_layer)].numel())
    for li in range(max(2, min_layer), L):
        lay = layers[li]
        opm = lay.self_attn.out_proj if lay.is_attention_layer else lay.conv.out_proj
        c_op[li] = (op_a[li] * (opm.weight.float().T @ dv)).cpu()
        x, rw, se = moe_a[li]
        exps = lay.feed_forward.experts
        for k in range(se.numel()):
            e = int(se[k].item())
            g, uu = torch.nn.functional.linear(x, exps.gate_up_proj[e].float()).chunk(2, -1)
            inter = torch.nn.functional.silu(g) * uu
            c_exp[li, e] += (rw[k] * inter * (exps.down_proj[e].float().T @ dv)).cpu()

    margin_val = float((logits[target_tok] - logits[wrong_tok]).item())
    return margin_val, c_exp, c_op


def _apply_inplace(model, sel_e, sel_o, orig_down, orig_op):
    with torch.no_grad():
        for li in range(2, len(model.model.layers)):
            lay = model.model.layers[li]
            dn = lay.feed_forward.experts.down_proj.data
            dn.copy_(orig_down[li])
            es, cs = torch.nonzero(sel_e[li], as_tuple=True)
            if es.numel() > 0:
                dn[es.to(dn.device), :, cs.to(dn.device)] = 0
            opm = lay.self_attn.out_proj if lay.is_attention_layer else lay.conv.out_proj
            opm.weight.data.copy_(orig_op[li])
            oc = torch.nonzero(sel_o[li], as_tuple=True)[0]
            if oc.numel() > 0:
                opm.weight.data[:, oc.to(opm.weight.device)] = 0


def write_mask(path, sel_e, sel_o, n_rows, n_m, n_p, rnd):
    chunks = {}
    ls, es, cs = torch.nonzero(sel_e, as_tuple=True)
    for l, e, c in zip(ls.tolist(), es.tolist(), cs.tolist()):
        chunks.setdefault(str(l), {}).setdefault(str(e), []).append(c)
    lo, co = torch.nonzero(sel_o, as_tuple=True)
    op = {}
    for l, c in zip(lo.tolist(), co.tolist()):
        op.setdefault(str(l), []).append(c)
    json.dump({"channels": chunks, "operator": op,
               "counts": {"annotations": n_rows, "mistakes": n_m, "protects": n_p,
                          "pruned_expert_channels": int(sel_e.sum()),
                          "pruned_operator_channels": int(sel_o.sum()),
                          "rounds": rnd}}, open(path, "w"))


def main():
    artifact, ann_path = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(ann_path, encoding="utf-8") if l.strip()]
    if len(rows) > MAX_ANNOT:
        raise ValueError(f"at most {MAX_ANNOT} annotated items allowed, got {len(rows)}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(artifact, "tokenizer"))
    mask_path = os.path.join(artifact, "feedback_mask.json")
    if not rows:
        json.dump({"channels": {}, "operator": {}}, open(mask_path, "w"))
        print("empty feedback -> mask cleared (artifact unchanged)")
        return

    tc_id = tok.convert_tokens_to_ids("<|tool_call_start|>")
    prompts = [build_prompt(tok, it) for it in rows]

    model, _ = load_model(artifact, device=DEVICE)
    L = len(model.model.layers)
    E = model.model.layers[2].feed_forward.experts.gate_up_proj.shape[0]
    I = model.model.layers[2].feed_forward.experts.down_proj.shape[2]
    H_op = (model.model.layers[2].self_attn.out_proj if model.model.layers[2].is_attention_layer
            else model.model.layers[2].conv.out_proj).weight.shape[1]

    orig_down = {li: model.model.layers[li].feed_forward.experts.down_proj.data.clone()
                 for li in range(2, L)}
    orig_op = {li: (model.model.layers[li].self_attn.out_proj if model.model.layers[li].is_attention_layer
                    else model.model.layers[li].conv.out_proj).weight.data.clone()
               for li in range(2, L)}

    sel_e = torch.zeros(L, E, I, dtype=torch.bool)
    sel_o = torch.zeros(L, H_op, dtype=torch.bool)
    best_e, best_o = sel_e.clone(), sel_o.clone()
    best_key = (-1, -1e9)
    no_imp = 0

    for rnd in range(ROUNDS):
        we_list, wo_list = [], []
        pe_sum = torch.zeros(L, E, I)
        po_sum = torch.zeros(L, H_op)
        n_prot = 0
        margins = []
        for p, it in zip(prompts, rows):
            bad, ids, tgt, wr = _find_step_and_ids(model, tok, p, it, tc_id, DEVICE)
            mv, ce, co = _forward_and_dla(model, ids, tgt, wr, MIN_LAYER)
            margins.append(mv if bad else 1.0)
            if bad:
                we_list.append(ce)
                wo_list.append(co)
            else:
                pe_sum += (-ce).clamp_min(0)
                po_sum += (-co).clamp_min(0)
                n_prot += 1

        M = len(we_list)
        correct = len(rows) - M
        mean_m = sum(margins) / max(len(margins), 1)
        key = (correct, mean_m)
        if key > best_key:
            best_key = key
            best_e, best_o = sel_e.clone(), sel_o.clone()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 2:
                print(f"round {rnd}: mistakes={M} (no improvement), rolling back to correct={best_key[0]}", flush=True)
                break
        if M == 0:
            print(f"round {rnd}: 0 mistakes remaining!", flush=True)
            break

        se = torch.stack(we_list, 0)
        act_e = (se.abs() > 1e-6).float().sum(0)
        pos_e = (se > 1e-6).float().sum(0)
        sc_e = se.mean(0) * (pos_e / act_e.clamp_min(1.0))
        if n_prot > 0:
            sc_e = sc_e - LAM * (pe_sum / n_prot)
        min_hits_e = max(2, int(round(M * 0.20)))
        sc_e[(pos_e < min_hits_e) | (pos_e / act_e.clamp_min(1.0) < 0.75)] = -1e9
        sc_e[:MIN_LAYER] = -1e9
        sc_e[sel_e] = -1e9

        so = torch.stack(wo_list, 0)
        pos_o = (so > 1e-6).float().mean(0)
        sc_o = so.mean(0) * pos_o
        if n_prot > 0:
            sc_o = sc_o - LAM * (po_sum / n_prot)
        sc_o[pos_o < 0.70] = -1e9
        sc_o[:MIN_LAYER] = -1e9
        sc_o[sel_o] = -1e9

        ve = int((sc_e > 0).sum().item())
        vo = int((sc_o > 0).sum().item())
        print(f"round {rnd}: mistakes={M}/{len(rows)}, margin={mean_m:.2f}, "
              f"pruned=({int(sel_e.sum())},{int(sel_o.sum())}), valid=({ve},{vo})", flush=True)
        if ve == 0 and vo == 0:
            break
        if ve > 0:
            top = torch.topk(sc_e.flatten(), min(PER_ROUND_EXP, ve))
            sel_e.view(-1)[top.indices[top.values > 0]] = True
        if vo > 0:
            top = torch.topk(sc_o.flatten(), min(PER_ROUND_OP, vo))
            sel_o.view(-1)[top.indices[top.values > 0]] = True
        _apply_inplace(model, sel_e, sel_o, orig_down, orig_op)

    _apply_inplace(model, best_e, best_o, orig_down, orig_op)
    write_mask(mask_path, best_e, best_o, len(rows), len(rows) - best_key[0], best_key[0], ROUNDS)
    print(f"annotated items correct after feedback: {best_key[0]}/{len(rows)}")
    print(f"mask: {os.path.getsize(mask_path)} bytes "
          f"({int(best_e.sum())} expert channels, {int(best_o.sum())} operator columns)")


if __name__ == "__main__":
    main()
