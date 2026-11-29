"""infer.py -- load the packed artifact and run the model. No training, no side memory.

The artifact stores codes + per-group scales. This module rebuilds bf16 weights exactly as they
were quantised at build time. Feedback is a channel mask applied on top of those weights.
"""
import json
import os

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

import qpack as Q


def _dq(codes_t, scale_t, zp_t, scheme):
    if scheme == "gptq":
        return Q.dequant_gptq(codes_t.long(), scale_t, zp_t)
    return Q.dequant_rtn(codes_t.long(), scale_t, zp_t)


def _tensor(tup):
    """One stored entry -> bf16 tensor. Accepts raw / packed ("qp") / compacted ("qc") / plain ("q")."""
    if tup[0] == "raw":
        return torch.from_numpy(np.asarray(tup[1], dtype=np.float16)).to(torch.bfloat16)
    if tup[0] == "qp":
        _, packed, n, scale, zp, scheme, bits, group = tup
        sarr = np.asarray(scale)
        if sarr.ndim == 2:
            shape = (sarr.shape[0], sarr.shape[1] * group)
        else:
            shape = (sarr.shape[0], sarr.shape[1], sarr.shape[2] * group)
        codes = np.ascontiguousarray(Q.unpack_np(packed, bits, int(n)).reshape(shape))
    elif tup[0] == "qc":
        # compacted channel storage: only Ik of the full_I intermediate dimensions are kept
        _, packed, n, scale, zp, scheme, bits, group, idx, full_I = tup[:10]
        idx = np.asarray(idx)
        K, Ik = idx.shape
        sarr = np.asarray(scale)
        gu_tag = tup[10] if len(tup) > 10 else None
        is_gu = (gu_tag == "gu") if gu_tag is not None else (sarr.shape[1] == 2 * Ik)
        ct = torch.from_numpy(Q.unpack_np(packed, bits, int(n))).float()
        s = torch.from_numpy(np.ascontiguousarray(sarr)).float()
        z = torch.from_numpy(np.ascontiguousarray(np.asarray(zp))).float()
        if is_gu:                                       # gate_up: (K, 2*Ik, H)
            H = sarr.shape[2] * group
            ct = ct.reshape(K, 2 * Ik, H)
            out = torch.zeros(K, 2 * full_I, H, dtype=torch.bfloat16)
            for e in range(K):
                w = _dq(ct[e], s[e], z[e], scheme)
                j = torch.from_numpy(idx[e].astype(np.int64))
                out[e, j] = w[:Ik]
                out[e, j + full_I] = w[Ik:]
        else:                                            # down: (K, H, Ik)
            H = sarr.shape[1]
            ct = ct.reshape(K, H, Ik)
            out = torch.zeros(K, H, full_I, dtype=torch.bfloat16)
            for e in range(K):
                w = _dq(ct[e], s[e], z[e], scheme)
                out[e][:, torch.from_numpy(idx[e].astype(np.int64))] = w
        return out
    elif tup[0] == "qhlm":
        # 1D-Hadamard + variance-preserved Gaussian Lloyd-Max compacted channels (no zp)
        _, packed, n, scale, bits, group, idx, full_I, gu_tag = tup
        idx = np.asarray(idx)
        K, Ik = idx.shape
        sarr = np.asarray(scale)
        ct = torch.from_numpy(Q.unpack_np(packed, bits, int(n)))
        s = torch.from_numpy(np.ascontiguousarray(sarr)).float()
        if gu_tag == "gu":
            H = sarr.shape[2] * group
            ct = ct.reshape(K, 2 * Ik, H)
            out = torch.zeros(K, 2 * full_I, H, dtype=torch.bfloat16)
            for e in range(K):
                w = Q.dequant_had_lm(ct[e], s[e], bits, group)
                j = torch.from_numpy(idx[e].astype(np.int64))
                out[e, j] = w[:Ik]
                out[e, j + full_I] = w[Ik:]
        else:
            H = sarr.shape[1]
            ct = ct.reshape(K, H, Ik)
            out = torch.zeros(K, H, full_I, dtype=torch.bfloat16)
            for e in range(K):
                w = Q.dequant_had_lm(ct[e], s[e], bits, group)
                out[e][:, torch.from_numpy(idx[e].astype(np.int64))] = w
        return out
    elif tup[0] == "qsym":
        # Half-integer symmetric compacted channels (zero-point free!)
        _, packed, n, scale, bits, group, idx, full_I, gu_tag = tup
        idx = np.asarray(idx)
        K, Ik = idx.shape
        sarr = np.asarray(scale)
        ct = torch.from_numpy(Q.unpack_np(packed, bits, int(n)))
        s = torch.from_numpy(np.ascontiguousarray(sarr)).float()
        if gu_tag == "gu":
            H = sarr.shape[2] * group
            ct = ct.reshape(K, 2 * Ik, H)
            out = torch.zeros(K, 2 * full_I, H, dtype=torch.bfloat16)
            for e in range(K):
                w = Q.dequant_sym(ct[e], s[e], bits, group)
                j = torch.from_numpy(idx[e].astype(np.int64))
                out[e, j] = w[:Ik]
                out[e, j + full_I] = w[Ik:]
        else:
            H = sarr.shape[1]
            ct = ct.reshape(K, H, Ik)
            out = torch.zeros(K, H, full_I, dtype=torch.bfloat16)
            for e in range(K):
                w = Q.dequant_sym(ct[e], s[e], bits, group)
                out[e][:, torch.from_numpy(idx[e].astype(np.int64))] = w
        return out
    elif tup[0] == "qtcq":
        # 2D-Hadamard + Bitshift Trellis Coded Quantization (+ optional BCOS output channel scale)
        _, packed, n, s0, sc, bits, n_states, br, bc, idx, full_I, gu_tag, gamma = tup
        idx = np.asarray(idx)
        K, Ik = idx.shape
        s0_t = torch.from_numpy(np.ascontiguousarray(np.asarray(s0)))
        sc_t = torch.from_numpy(np.ascontiguousarray(np.asarray(sc))).float()
        ct = torch.from_numpy(Q.unpack_np(packed, bits, int(n)))
        if gu_tag == "gu":
            H = int(n) // (K * 2 * Ik)
            ct = ct.reshape(K, 2 * Ik, H)
            out = torch.zeros(K, 2 * full_I, H, dtype=torch.bfloat16)
            for e in range(K):
                w = Q.dequant_tcq(ct[e], s0_t[e], sc_t[e], bits, n_states, br, bc)
                j = torch.from_numpy(idx[e].astype(np.int64))
                out[e, j] = w[:Ik]
                out[e, j + full_I] = w[Ik:]
        else:
            H = s0_t.shape[1]
            ct = ct.reshape(K, H, Ik)
            out = torch.zeros(K, H, full_I, dtype=torch.bfloat16)
            g_t = torch.from_numpy(np.ascontiguousarray(np.asarray(gamma))).float().unsqueeze(1) if gamma is not None else None
            for e in range(K):
                w = Q.dequant_tcq(ct[e], s0_t[e], sc_t[e], bits, n_states, br, bc)
                if g_t is not None:
                    w = (w.float() * g_t).to(torch.bfloat16)
                out[e][:, torch.from_numpy(idx[e].astype(np.int64))] = w
        return out
    else:
        _, codes, scale, zp, scheme, bits, group = tup
        codes = np.ascontiguousarray(codes)
    c = torch.from_numpy(codes).float()
    s = torch.from_numpy(np.ascontiguousarray(np.asarray(scale))).float()
    z = torch.from_numpy(np.ascontiguousarray(np.asarray(zp))).float()
    if c.ndim == 3:
        return torch.stack([_dq(c[e], s[e], z[e], scheme) for e in range(c.shape[0])])
    return _dq(c, s, z, scheme)


def _accumulate(built, name, t):
    """Two shards may target the same parameter (disjoint channel subsets, e.g. mixed precision)."""
    if name in built:
        built[name] = built[name] + t
    else:
        built[name] = t


def load_model(artifact_dir, device="cuda"):
    man = json.load(open(os.path.join(artifact_dir, "manifest.json")))
    cfg = AutoConfig.from_pretrained(artifact_dir)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    emb = None
    with torch.no_grad():
        for sh in man["shards"]:
            d = Q.read_shard(os.path.join(artifact_dir, sh["file"]))
            built = {}
            for name, tup in d.items():
                if isinstance(tup, list):
                    for t in tup:
                        _accumulate(built, name, _tensor(t))
                else:
                    _accumulate(built, name, _tensor(tup))
                if name == "model.embed_tokens.weight":
                    emb = built[name]
            missing, unexpected = model.load_state_dict(built, strict=False)
            assert not unexpected, f"unexpected keys in {sh['file']}: {unexpected}"
            if emb is not None:
                mk = "lm_head.weight"
                if mk in model.state_dict():
                    model.load_state_dict({mk: emb}, strict=False)
    model.eval()
    return model.to(device), man


def apply_feedback(model, mask_path):
    """Zero an existing-channel mask: structural pruning of the model's own computation."""
    if not os.path.exists(mask_path):
        return 0
    m = json.load(open(mask_path))
    n = 0
    with torch.no_grad():
        for layer_s, chans in m.get("channels", {}).items():
            li = int(layer_s)
            gup = model.model.layers[li].feed_forward.experts.gate_up_proj.data
            dn = model.model.layers[li].feed_forward.experts.down_proj.data
            I = dn.shape[2]
            for e_s, cols in chans.items():
                e = int(e_s)
                idx = torch.tensor(cols, dtype=torch.long, device=gup.device)
                gup[e, idx, :] = 0
                gup[e, idx + I, :] = 0
                dn[e, :, idx] = 0
                n += len(cols)
        for layer_s, cols in m.get("operator", {}).items():
            li = int(layer_s)
            lay = model.model.layers[li]
            opm = lay.self_attn.out_proj if lay.is_attention_layer else lay.conv.out_proj
            idx = torch.tensor(cols, dtype=torch.long, device=opm.weight.device)
            opm.weight.data[:, idx] = 0
            n += len(cols)
    return n