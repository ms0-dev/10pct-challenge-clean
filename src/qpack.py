"""qpack.py -- quantization, bit packing and artifact I/O shared by build/answer/feedback.

Layout of one artifact shard file (.zst): zstd(pickle(dict)) where every value is a numpy array
or a small python object. Nothing here trains anything: all statistics come from unlabelled
calibration text.
"""
import io
import math
import pickle
import numpy as np
import torch
import zstandard as zstd

C = zstd.ZstdCompressor(level=9)
D = zstd.ZstdDecompressor()


# ------------------------------------------------------------------ transforms
def fwht(x, block=256):
    """Orthogonal Walsh-Hadamard transform along the last dim, in blocks."""
    orig = x.shape
    y = x.reshape(-1, block).clone()
    h = 1
    while h < block:
        y = y.view(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :] + y[:, :, 1, :]
        b = y[:, :, 0, :] - y[:, :, 1, :]
        y = torch.stack((a, b), dim=2).view(-1, block)
        h *= 2
    return (y / math.sqrt(block)).view(orig)


# ------------------------------------------------------------------ bit packing
def pack_np(vals, bits):
    """uint8 codes (< 2**bits) -> bytes, 8 codes per group."""
    flat = np.asarray(vals, dtype=np.uint8).reshape(-1)
    pad = (-len(flat)) % 8
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.uint8)])
    g = flat.reshape(-1, 8).astype(np.uint64)
    w = np.zeros(len(g), dtype=np.uint64)
    for j in range(8):
        w |= g[:, j] << np.uint64(bits * j)
    return w.view(np.uint8).reshape(-1, 8)[:, :bits].tobytes(), flat.size


def unpack_np(buf, bits, n):
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, bits)
    full = np.zeros((raw.shape[0], 8), dtype=np.uint8)
    full[:, :bits] = raw
    vals = np.ascontiguousarray(full).view(np.uint64).reshape(-1)
    out = np.zeros((len(vals), 8), dtype=np.uint8)
    mask = np.uint64((1 << bits) - 1)
    for j in range(8):
        out[:, j] = ((vals >> np.uint64(bits * j)) & mask).astype(np.uint8)
    return out.reshape(-1)[:n]


# ------------------------------------------------------------------ quantizers
GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _best_group_scale(g, bits):
    """g: [rows, k] float32. Returns (scale, zero_point) per row chosen by MSE."""
    qm = (1 << bits) - 1
    lo = g.amin(1, keepdim=True)
    hi = g.amax(1, keepdim=True)
    full = (hi - lo).clamp_min(1e-8)
    best_s = None
    best_z = None
    best_m = None
    for a in GRID:
        s = (full * a / qm).clamp_min(1e-8)
        z = (-(lo + full * (1 - a) / 2) / s).round()
        r = (torch.clamp(torch.round(g / s + z), 0, qm) - z) * s
        m = (g - r).pow(2).mean(1, keepdim=True)
        if best_s is None:
            best_s, best_z, best_m = s, z, m
        else:
            k = m < best_m
            best_s = torch.where(k, s, best_s)
            best_z = torch.where(k, z, best_z)
            best_m = torch.where(k, m, best_m)
    return best_s, best_z


def quant_rtn(W, bits, group=64):
    """Asymmetric group quantisation with MSE-chosen clipping. Returns (codes, scale, zp)."""
    o, d = W.shape
    assert d % group == 0, (o, d, group)
    X = W.float().view(o, d // group, group)
    qm = (1 << bits) - 1
    lo = X.amin(-1, keepdim=True)
    hi = X.amax(-1, keepdim=True)
    full = (hi - lo).clamp_min(1e-8)
    bs_, bz_, bm_ = None, None, None
    for a in GRID:
        sc = (full * a / qm).clamp_min(1e-8)
        zc = (-(lo + full * (1 - a) / 2) / sc).round()
        r = (torch.clamp(torch.round(X / sc + zc), 0, qm) - zc) * sc
        m = (X - r).pow(2).mean(-1, keepdim=True)
        if bs_ is None:
            bs_, bz_, bm_ = sc, zc, m
        else:
            k = m < bm_
            bs_ = torch.where(k, sc, bs_)
            bz_ = torch.where(k, zc, bz_)
            bm_ = torch.where(k, m, bm_)
    codes = torch.clamp(torch.round(X / bs_ + bz_), 0, qm).to(torch.uint8)
    return codes.view(o, d), bs_.squeeze(-1), bz_.squeeze(-1)


def dequant_rtn(codes, scale, zp, dtype=torch.bfloat16):
    o, d = codes.shape
    g = scale.shape[1]
    s = scale.float().repeat_interleave(d // g, dim=1)
    z = zp.float().repeat_interleave(d // g, dim=1)
    W = (codes.float() - z) * s
    return W.to(dtype)


def quant_gptq(W, H, bits=2, group=64, block=256, use_had=True):
    """GPTQ with error feedback. Returns (codes, scale, zp) in the *unrotated* basis."""
    o, d = W.shape
    qm = (1 << bits) - 1
    Wr = fwht(W.float(), block) if use_had else W.float().clone()
    Hr = H.float().clone()
    if use_had:
        Hr = fwht(Hr, block).T.contiguous()
        Hr = fwht(Hr, block)
    Hr = Hr / Hr.diag().mean().clamp_min(1e-8)
    Hr.diagonal().add_(0.01)
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hr))
    U = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(Wr)
    Ww = Wr.clone()
    codes = torch.zeros((o, d), dtype=torch.uint8, device=W.device)
    scales = torch.zeros((o, (d + group - 1) // group), device=W.device)
    zps = torch.zeros_like(scales)
    bs = max(128, group)
    for i1 in range(0, d, bs):
        i2 = min(i1 + bs, d)
        cnt = i2 - i1
        W1 = Ww[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        s = z = None
        for j in range(cnt):
            col = i1 + j
            if col % group == 0:
                end = min(col + group, d)
                g = W1[:, j:j + (end - col)] if end <= i2 else torch.cat([W1[:, j:], Ww[:, i2:end]], 1)
                s, z = _best_group_scale(g, bits)
                gi = col // group
                scales[:, gi] = s.squeeze(1)
                zps[:, gi] = z.squeeze(1)
            w = W1[:, j:j + 1]
            idx = torch.clamp(torch.round(w / s + z), 0, qm)
            qv = (idx - z) * s
            Q1[:, j:j + 1] = qv
            codes[:, col] = idx.squeeze(1).to(torch.uint8)
            err = (w - qv) / U1[j, j].clamp_min(1e-6)
            E1[:, j:j + 1] = err
            if j + 1 < cnt:
                W1[:, j + 1:] -= err @ U1[j:j + 1, j + 1:]
        Q[:, i1:i2] = Q1
        if i2 < d:
            Ww[:, i2:] -= E1 @ U[i1:i2, i2:]
    return codes, scales, zps


def dequant_gptq(codes, scales, zps, dtype=torch.bfloat16, block=256, use_had=True):
    """Rebuild weights in the unrotated basis from GPTQ codes."""
    o, d = codes.shape
    g = scales.shape[1]
    s = scales.float().repeat_interleave(d // g, dim=1)
    z = zps.float().repeat_interleave(d // g, dim=1)
    Q = (codes.float() - z) * s
    if use_had:
        Q = fwht(Q, block)
    return Q.to(dtype)


# ------------------------------------------------------------------ shard io
# Variance-preserved Gaussian Lloyd-Max centroids (exact E[q^2] = 1.0, zero zp storage)
LM2_C_VP = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104]) / math.sqrt(0.8825)
LM2_T = torch.tensor([-0.9816, 0.0, 0.9816])
LM3_C_VP = torch.tensor([-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520]) / math.sqrt(0.9655)
LM3_T = torch.tensor([-1.7479, -1.0499, -0.5006, 0.0, 0.5006, 1.0499, 1.7479])


def quant_had_lm(W, bits, group=128):
    """1D Walsh-Hadamard per group + variance-preserved Gaussian Lloyd-Max (no zero-point)."""
    o, d = W.shape
    g = group
    while d % g != 0:
        g //= 2
    R = fwht(W.float(), g).view(o, d // g, g)
    std = R.std(dim=-1, keepdim=True).clamp_min(1e-8)
    Z = R / std
    if bits == 2:
        codes = torch.bucketize(Z, LM2_T).to(torch.uint8)
    elif bits == 3:
        codes = torch.bucketize(Z, LM3_T).to(torch.uint8)
    else:
        raise ValueError(f"unsupported bits for quant_had_lm: {bits}")
    return codes.view(o, d), std.squeeze(-1), g


def dequant_had_lm(codes, std, bits, group, dtype=torch.bfloat16):
    """Inverse of quant_had_lm -> bf16 tensor."""
    o, d = codes.shape
    lut = LM2_C_VP if bits == 2 else LM3_C_VP
    R = lut[codes.long()] * std.float().repeat_interleave(group, dim=1)
    return fwht(R, group).to(dtype)


def quant_sym(W, bits, group=128):
    """Half-integer symmetric groupwise RTN (no zero-point storage: 1 fp16 scale / group)."""
    o, d = W.shape
    g = group
    while d % g != 0:
        g //= 2
    X = W.float().view(o, d // g, g)
    half = (1 << bits) / 2.0 - 0.5
    amax = X.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    best_sc, best_m = None, None
    for a in (0.65, 0.75, 0.85, 0.92, 1.0):
        sc = (amax * a / half).clamp_min(1e-8)
        q = torch.clamp(torch.round(X / sc + half), 0, (1 << bits) - 1)
        r = (q - half) * sc
        m = (X - r).pow(2).mean(-1, keepdim=True)
        if best_sc is None:
            best_sc, best_m = sc, m
        else:
            k = m < best_m
            best_sc = torch.where(k, sc, best_sc)
            best_m = torch.where(k, m, best_m)
    codes = torch.clamp(torch.round(X / best_sc + half), 0, (1 << bits) - 1).to(torch.uint8)
    return codes.view(o, d), best_sc.squeeze(-1), g


def dequant_sym(codes, scale, bits, group, dtype=torch.bfloat16):
    """Inverse of quant_sym -> bf16 tensor."""
    half = (1 << bits) / 2.0 - 0.5
    s = scale.float().repeat_interleave(group, dim=1)
    return ((codes.float() - half) * s).to(dtype)


# ------------------------------------------------------------------ 2D Hadamard + Bitshift TCQ (QTIP-style)
_TCQ_LUT_CACHE = {}


def make_tcq_lut(n_states=16, bits=2, seed=42, device="cpu"):
    """Deterministic unit-variance Gaussian-quantile LUT [n_states, 1<<bits]."""
    dev = torch.device(device)
    key = (n_states, bits, seed, str(dev))
    if key not in _TCQ_LUT_CACHE:
        n_trans = n_states * (1 << bits)
        u = (torch.arange(n_trans, dtype=torch.float64) + 0.5) / n_trans
        q = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).float()
        g = torch.Generator().manual_seed(seed)
        lut = q[torch.randperm(n_trans, generator=g)].view(n_states, 1 << bits)
        lut = (lut / lut.pow(2).mean().sqrt()).to(dev)
        _TCQ_LUT_CACHE[key] = lut
    return _TCQ_LUT_CACHE[key]


def fwht2d(W, block_r=256, block_c=256):
    o, d = W.shape
    br, bc = block_r, block_c
    while o % br != 0:
        br //= 2
    while d % bc != 0:
        bc //= 2
    Y = fwht(W.float(), bc)
    Y = fwht(Y.T.contiguous(), br).T.contiguous()
    return Y, br, bc


def ifwht2d(Y, br, bc):
    return fwht(fwht(Y.T.contiguous(), br).T.contiguous(), bc)


def quant_tcq(W, bits=2, n_states=16, block_r=256, block_c=256, seed=42):
    """2D Walsh-Hadamard + bitshift Trellis Coded Quantization (zero group-scale overhead).
    Runs on W.device (CPU or CUDA). Returns (codes_u8 [B,T], s0_u8 [B], sc_f32 [B], br, bc, W_recon_f32 [B,T]).
    """
    dev = W.device
    R, br, bc = fwht2d(W, block_r, block_c)
    B, T = R.shape
    std = R.std(dim=1, keepdim=True).clamp_min(1e-8)
    X = R / std
    lut = make_tcq_lut(n_states, bits, seed, device=dev)
    S, K = lut.shape
    shift_hi = S >> bits
    s_next = torch.arange(S, device=dev)
    c_in = s_next & (K - 1)
    p_idx = torch.arange(K, device=dev)
    prev_s = (s_next >> bits).unsqueeze(1) + p_idx.unsqueeze(0) * shift_hi
    val = lut[prev_s, c_in.unsqueeze(1)]

    cost = torch.zeros(B, S, dtype=torch.float32, device=dev)
    bp = torch.empty(T, B, S, dtype=torch.uint8, device=dev)
    for t in range(T):
        xt = X[:, t].unsqueeze(1).unsqueeze(2)
        tot = cost[:, prev_s] + (xt - val.unsqueeze(0)).pow(2)
        cost, best_p = tot.min(dim=2)
        bp[t] = best_p.to(torch.uint8)

    s = cost.argmin(dim=1)
    codes = torch.empty(B, T, dtype=torch.uint8, device=dev)
    Zq = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_ar = torch.arange(B, device=dev)
    mask_c = K - 1
    for t in range(T - 1, -1, -1):
        p = bp[t, b_ar, s].long()
        codes[:, t] = (s & mask_c).to(torch.uint8)
        Zq[:, t] = val[s, p]
        s = prev_s[s, p]
    s0 = s.to(torch.uint8)
    sc = (R * Zq).sum(dim=1) / Zq.pow(2).sum(dim=1).clamp_min(1e-8)
    W_recon = ifwht2d(Zq * sc.unsqueeze(1), br, bc)
    return codes.cpu(), s0.cpu(), sc.cpu(), br, bc, W_recon.cpu()


def dequant_tcq(codes, s0, sc, bits, n_states, br, bc, seed=42, dtype=torch.bfloat16):
    """O(1) vectorized parallel bitshift TCQ decoder + inverse 2D FWHT."""
    dev = codes.device
    lut = make_tcq_lut(n_states, bits, seed, device=dev)
    B, T = codes.shape
    L = int(round(math.log2(n_states)))
    k = (L + bits - 1) // bits
    mask_c = (1 << bits) - 1
    mask_s = n_states - 1
    s0_l = s0.to(dev).long()
    prefs = [((s0_l >> (bits * (k - 1 - i))) & mask_c).unsqueeze(1) for i in range(k)]
    c_l = codes.long()
    c_pad = torch.cat(prefs + [c_l], dim=1)  # [B, T + k]
    st = torch.zeros(B, T, dtype=torch.long, device=dev)
    for i in range(k):
        st = ((st << bits) | c_pad[:, i:i + T]) & mask_s
    Zq = lut[st, c_l]
    return ifwht2d(Zq * sc.to(dev).float().unsqueeze(1), br, bc).to(dtype)


def write_shard(path, obj):
    raw = pickle.dumps(obj, protocol=4)
    blob = C.compress(raw)
    with open(path, "wb") as f:
        f.write(blob)
    return len(blob)


def read_shard(path):
    with open(path, "rb") as f:
        return pickle.loads(D.decompress(f.read()))