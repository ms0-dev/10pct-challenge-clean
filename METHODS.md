# Methods, Breakthroughs & Engineering Playbook

A complete technical reference of every compression method, forward-only feedback technique, scaling-law finding, engineering trick, and measured dead end in this repository (**`98.03%` retention at `9.97%` FP16** and **`4.38%` / `22.8×` stretch proof** on `LiquidAI/LFM2-8B-A1B`, plus cross-architecture validation on `OLMoE-1B-7B`, `Granite-3.1-3B-A800M`, and `Qwen3-0.6B`).

All methods below are **100% training-free**: zero gradient updates, zero LoRA/adapters/heads/side memory, zero calibration on exam/test data, and zero feedback injected into prompts.

---

## 1. The Winning ≤10% MoE Compression Stack

### 1.1 Activation-Ranked Channel Sparsity (Not Expert Pruning)
- **Key finding**: Expert pruning is the wrong granularity for ≤10% MoE compression. Inspired by *"Less is MoE"*, capability is distributed across all experts, but within each expert it is heavily concentrated in a subset of intermediate FFN channels.
- **How it works**: Run a single forward pass over 512 unlabelled `train`-split calibration texts and accumulate per-expert, per-channel squared activation energy:
  $$a_{l,e,j} = \sum_{t \in \text{routed}(l,e)} \left(\text{SiLU}(g_{l,e,j}(x_t)) \cdot u_{l,e,j}(x_t)\right)^2$$
  Keep **all experts** ($E=32$ on LFM2, $E=64$ on OLMoE) and retain only the top-$K$ channels per expert ranked by $a_{l,e,j}$.
- **Measured impact**: At the exact same 50% unquantized budget on LFM2, activation-ranked channel sparsity scored **8/8 tool calls** vs **0/8** for weight-norm-ranked channels and **0/8** for 8-expert pruning.

### 1.2 Depth-Split Mixed-Precision Channel Allocation
- **Key finding**: Quantization noise in early/middle MoE layers compounds through all downstream attention and routing decisions, whereas deep layers tolerate 2-bit quantization much better.
- **How it works**: Allocate more 3-bit channels to early/middle layers and shift deeper layers toward more 2-bit channels at the exact same total byte budget:
  - **LFM2-8B-A1B Sentiment (9/9 PASS, 9.97%)**: `L2–10: 384@3 + 640@2`, `L11–23: 256@3 + 768@2` (1,024/1,792 dims per expert).
  - **LFM2-8B-A1B BFCL (`art_s1`, 9.91%)**: `L2–12: 512@3 + 384@2`, `L13–23: 0@3 + 1152@2` — jumped locked-exam BFCL retention from `75.15%` (uniform) to **`80.00%`**.

### 1.3 Protect Non-Experts & Tied Embeddings at 5-Bit
- **Key finding**: In sparse MoE models, non-expert parameters (embeddings, LM head, attention, conv/dense layers, norms, routers) represent only ~10–15% of total parameters, so quantizing them to **5-bit** (`5b g128` for embeddings/conv, `5b g64` for attention/dense) costs only **~2–3% of total FP16 bytes** while preserving ~98.9% of non-expert fidelity.
- **Gotcha**: Dropping tied `embed_tokens`/`lm_head` to 4-bit caused severe logit degradation on both LFM2 and Granite. Keeping them at 5-bit was essential.

### 1.4 2D-Hadamard + QTIP-Style Bitshift Trellis Coded Quantization (TCQ)
- **Implemented in**: [src/qpack.py](src/qpack.py) (`quant_tcq`, `dequant_tcq`) and [src/infer.py](src/infer.py) (`"qtcq"` layout).
- **How it works**:
  1. **2D Walsh–Hadamard Transform (WHT)**: Apply orthonormal block-Hadamard transforms on both rows (`br`) and columns (`bc`) of each compacted expert weight matrix (`[2*K, H]` for `gate+up`, `[H, K]` for `down`). This spreads heavy-tailed weight outliers into near-i.i.d. Gaussian coordinates.
  2. **Bitshift Trellis ($S=64$ or $S=256$ states)**: Encode each rotated row via dynamic-programming Viterbi search over a deterministic bitshift trellis with Gaussian codebook centroids.
  3. **O(1) Parallel Decoding**: Because the trellis transition is a pure bitshift (`next_state = ((state << bits) | code) & (S - 1)`), every position's state depends only on the last $\lceil \log_2 S / \text{bits} \rceil$ codes — allowing **fully parallel, non-sequential GPU/CPU decoding** with verified reconstruction accuracy `max_diff ≤ 4.77e-7`.
  4. **Batched Multi-Expert GPU Viterbi**: Stacking $B$ experts along the row dimension (where each expert's row count is a multiple of `br`, so Hadamard blocks never cross expert boundaries) gives bit-for-bit identical quantization at **11× higher GPU throughput** (32 layers in 98s vs 1,095s).
- **Measured impact**: Cut L18 MoE relative L2 output error by **-16.5%** (`0.5741 → 0.4794`, `+0.044` cosine similarity) over uniform RTN at the same bitrate.

### 1.5 KBVQ-MoE Closed-Form Bias-Corrected Output Stabilization (BCOS)
- **How it works**: After quantizing a MoE layer, pass the cached unlabelled calibration inputs $X_c$ through the original FP16 MoE block ($y_{\text{ref}}$) and the quantized MoE block ($y_q$). Compute the closed-form per-output-channel least-squares scale:
  $$\gamma_h = \text{clamp}\!\left(\frac{\sum_t y_{\text{ref},t,h} \cdot y_{q,t,h}}{\sum_t y_{q,t,h}^2 + 10^{-4}},\; 0.5,\; 2.0\right)$$
  Fold $\gamma$ directly into the quantized `down_proj` rows (`w_out *= gamma`).
- **Why it's great**: Completely closed-form (zero gradient steps), absorbs systematic shrinkage from 2-bit/3-bit quantization + channel pruning, and adds **zero inference latency** (just one `fp16` vector of length $H$ per layer).

### 1.6 Unlabelled Late-Layer DC-Bias Pruning
- **How it works**: Under aggressive sub-2-bit compression, models often develop a small constant output logit drift (e.g., favoring one class slightly over another). Using only unlabelled calibration prompts, we identify and mask ~40 late-layer MoE channels whose mean contribution systematically pushes the constant DC logit bias — restoring balanced precision/recall without touching a single label.

### 1.7 Ultra-Low-Bit Stretch (4.38% FP16 / 22.8× Compression)
- **Implemented in**: [src/build_lfm2_sent_5pct.py](src/build_lfm2_sent_5pct.py).
- **Result**: Pushing the exact same stack down to `731.18 MB = 4.38%` of FP16 (`LFM2-8B-A1B`) still achieves **88.83% accuracy / 94.82% overall retention** (`96.29%` on 100%-unseen Amazon reviews).

### 1.8 REAP-20 + 3-Bit TCQ (Tool-Calling / BFCL_v3 Record)
- For complex structured generation (`BFCL_v3`), combining REAP expert pruning (keeping 20/32 task-active experts) with higher-precision `1,216@3-bit S=64 TCQ` at `~9.86%` FP16 pushed locked-exam BFCL retention to **`82.20%`** (with `parallel` jumping +18 pts from `55.1%` to **`73.08%`**).

---

## 2. Surgical Forward-Only Feedback Without Training (Rules 5 & 6)

### Consistency-Filtered Direct Logit Attribution (DLA) Channel Pruning
- **Implemented in**: [feedback.py](feedback.py) and the per-model experiment scripts.
- **How it works**:
  1. Given $\le 25$ user annotations (mistakes + a few protected correct examples), compute each MoE intermediate channel's **exact first-order direct logit contribution** at the decision token using only forward passes:
     $$v_{\text{eff}} = (W_{\text{head}}[y_{\text{wrong}}] - W_{\text{head}}[y_{\text{right}}]) \odot w_{\text{norm}}$$
     $$\text{contrib}_{l,e,j}(x) = \left(w_{l,e}(x) \cdot a_{l,e,j}(x)\right) \cdot \left(W_{\text{down},l,e,:,j}^\top \, v_{\text{eff}}\right)$$
  2. **Active-aware sign consistency filter**: Keep only late-layer channels that fire on $\ge 3$ mistake examples and push toward the wrong logit on **$\ge 75\%$** of the mistakes where they activate (filtering out noisy one-off channels).
  3. **Protection penalty**: Subtract $\lambda \cdot \text{DLA}_{\text{protect}}$ computed on correctly answered items so helpful general channels are never pruned.
  4. **Rollback / early stopping**: Sweep small prune counts (e.g., 50 / 100 / 150 / 200 channels) on the annotation set and select the smallest mask that maximizes accuracy without hurting protected items.
  5. **Storage**: Save only a tiny JSON/binary index mask (~2 KB). No weights are trained or modified, no adapters/side-memory are added, and nothing enters the prompt.
- **Verified across 3 architectures & 3 tasks**:
  - `LFM2-8B-A1B` (disjoint `tweet_eval`): empty `86.3%`, shuffled `86.3% (+0.0)`, **real `92.3% (+6.0 pts)`**, `98.9%` nearby exam retention.
  - `LFM2-8B-A1B` (BFCL_v3): empty `40.0%`, shuffled `40.0% (+0.0)`, **real `50.0% (+10.0 pts)`**, `97.3%` nearby call retention.
  - `OLMoE-1B-7B` (disjoint `tweet_eval`): empty `77.8%`, shuffled `88.0%`, **real `99.1% (+21.3 pts vs empty, +11.1 pts vs shuffled)`**, `101.6%` nearby exam retention (`91.5% → 93.0%`).
  - `Qwen3-0.6B` (Banking77): empty `10%`, shuffled `25%`, **real `100% (+90.0 pts)`**, `97.9%` nearby retention.

---

## 3. Architecture & Scaling-Law Findings

| Model | Total Params | Experts ($E$, $k$) | Expert Width ($I$) | % FP16 | Retention | Takeaway |
|---|---:|---|---:|---:|---:|---|
| `LiquidAI/LFM2-8B-A1B` | 8.34B | $32$, $k=4$ (12.5%) | 1,792 | 9.97% | **98.03%** | Wide experts + sparse routing compress cleanly (**9/9 PASS**). |
| `allenai/OLMoE-1B-7B-0125-Instruct` | 6.92B | $64$, $k=8$ (12.5%) | 1,024 | 9.14% | **95.58%** | High expert count + 12.5% active density generalizes well out-of-the-box. |
| `ibm-granite/granite-3.1-3b-a800m-instruct` | 3.30B | $40$, $k=8$ (20.0%) | 512 | 9.78% | 13.16% | **Scaling-law floor**: narrow experts ($I=512$) + 20% active density + small total byte budget (`645 MB`) collapse under sub-2-bit + channel pruning. |

---

## 4. Practical Engineering & Storage Tricks

- **Bit-packing + Zstandard (`.pt.zst`)**: Packing 2-, 3-, 4-, and 5-bit indices tightly into byte streams (`pack_np` / `unpack_np` in [src/qpack.py](src/qpack.py)) plus Zstandard compression gives near-entropy-optimal disk size with fast decompression.
- **Dequantize before scatter**: For compacted channel tensors (`qc` / `qtcq`), always dequantize to `bf16` *before* scattering into the full `[I, H]` / `[H, I]` tensor to avoid precision loss and unnecessary memory bandwidth.
- **`transformers 5.x` fused MoE APIs**: Modern `transformers` (5.22+) fuses experts into 3D parameter tensors (`experts.gate_up_proj [E, 2*I, H]`, `experts.down_proj [E, H, I]`) across Granite, OLMoE, and Qwen2MoE, and `m.gate(x)` returns a 3-tuple `(logits, top_k_weights, top_k_index)` — call `F.linear(x, m.gate.weight)` directly in hooks for portable routing logits.
- **Persistent Colab kernel VRAM hygiene**: When switching models inside a persistent Jupyter kernel, clear `sys.last_traceback = sys.last_value = sys.last_type = None` (and `sys.last_exc = None`) plus old global references before `gc.collect(); torch.cuda.empty_cache()`, otherwise exception tracebacks silently pin gigabytes of VRAM.

---

## 5. Dead Ends & What Did NOT Work (Measured, Keep for the Record)

| Idea Tested | Outcome | Why It Lost |
|---|---|---|
| **Expert pruning alone** (keeping 8–20 of 32 experts) | Collapsed (`0/8` to `5/8` calls) | Capability is distributed across all experts. |
| **Weight-norm channel pruning** | `0/8` tool calls at 50% | High weight norm $\neq$ high task activation. |
| **`HC-SMoE` expert merging** | Catastrophic (`rel = 0.86–0.95`) | Merging distinct expert subspaces destroys routing specialization. |
| **`SUB-MoE` / shared-basis PCA** | Worse (`rel = 0.62` vs `0.57`) | Cross-expert shared variance is only ~3%. |
| **Exact-equivalence AWQ** (input + intermediate scaling) | Null (`rel = 0.5023` vs `0.5021`) | 2D-Hadamard already equalizes channel scales far better. |
| **Zero-point-free symmetric g128** | Worse (`69.69%` BFCL vs `80.00%`) | Asymmetric weight distributions need zero-points or Hadamard+TCQ. |
| **1.5-bit TCQ** | Worse (`rel = 0.51–0.58`) | Below the rate-distortion knee; 2-bit TCQ + channel sparsity wins. |
| **4D VQ & exact 8D $E_8$ Gosset lattice** | Worse than 2D-Hadamard TCQ | Higher codebook/metadata overhead per bit at 2–3 bits. |
| **GPTQ / WANDA / SliceGPT / depth-for-width** | All lost to activation channels + TCQ | Either too lossy at 1.6 bits/param or incompatible with MoE sparsity. |
| **Balanced call/abstain calibration** | Worse (`call 60% vs 70%`, `abstain 27.5% vs 35.5%`) | Diluted high-energy tool-calling channels. |
| **Over-pruning feedback (50k neurons, no consistency filter)** | Null (`0/25` or `1/25`) | Destroys general capability; surgical consistency-filtered DLA (50–200 channels) fixed it. |
