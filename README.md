# Sub-10% Training-Free MoE Compression & Forward-Only Feedback

**Compress sparse Mixture-of-Experts (and dense) LLMs to `<10%` of their FP16 disk size — down to `4.38%` (`22.8×`) — and adapt them from `≤25` user annotations with zero weight training.**

No fine-tuning, no LoRA/adapters, no auxiliary heads, no retrieval/side-memory, and no feedback injected into prompts. Every compressed model runs its original forward pass using bit-packed quantized weights, activation-ranked channel sparsity, closed-form output stabilization, and a tiny binary channel mask (~2 KB) for post-deployment feedback.

---

## Highlights

- **`98.03%` fidelity retention at `9.97%` FP16** on `LiquidAI/LFM2-8B-A1B` (`1,663.2 MB` full disk tree vs `16,680.2 MB` FP16) across a SHA-256 locked 2,400-item multi-source sentiment exam — including **`98.54%` retention** on 800 completely unseen Amazon product reviews (`91.12%` artifact accuracy vs `90.96%` FP16 base).
- **`22.8×` stretch compression (`4.38%` FP16, `731.2 MB`)** on `LiquidAI/LFM2-8B-A1B` retaining **`94.82%`** overall (`96.29%` on unseen Amazon reviews).
- **Cross-architecture validation** on 4 distinct model families: `LiquidAI/LFM2-8B-A1B` (32 experts), `allenai/OLMoE-1B-7B-0125-Instruct` (64 experts), `ibm-granite/granite-3.1-3b-a800m-instruct` (40 narrow experts, rescued `+70.7 pts` via physical REAP + 3-bit), and dense `Qwen/Qwen3-0.6B` (`118.1 MB` via 2-bit Hadamard-GPTQ).
- **Forward-only user feedback (`≤25` annotations)** via consistency-filtered Direct Logit Attribution (DLA) channel pruning: improves unseen target-class accuracy by **`+6.0` to `+90.0 pts`** across 4 models while beating empty and shuffled-label controls and preserving nearby exam accuracy.

---

## Benchmarks

### 1. Compression Leaderboard (`≤10%` of FP16 on Disk)

All sentiment runs are evaluated on the same SHA-256 locked 2,400-item exam ([`exam/LOCK_SENTIMENT.json`](exam/LOCK_SENTIMENT.json): 800 SST-2 val + 800 IMDB test + **800 100%-unseen Amazon product reviews**) using greedy free generation. Calibration uses only unlabelled SST-2/IMDB `train` text (zero exam or Amazon data).

| Model | Params (FP16) | Task / Exam | Disk Size | % FP16 | Base Acc | Artifact Acc | Overall Retention | Unseen Domain Ret. | Details |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`LiquidAI/LFM2-8B-A1B`** | 8.34B (16.68 GB) | Sentiment (2,400) | **1,663.2 MB** | **9.97%** | 90.96% | **91.12%** | **98.03%** | **98.54%** (Amazon) | [lfm2-8b-a1b](experiments/lfm2-8b-a1b/README.md) |
| **`LiquidAI/LFM2-8B-A1B`** *(stretch)* | 8.34B (16.68 GB) | Sentiment (2,400) | **731.2 MB** | **4.38%** | 90.96% | 88.83% | **94.82%** | **96.29%** (Amazon) | [lfm2-8b-a1b](experiments/lfm2-8b-a1b/README.md) |
| **`allenai/OLMoE-1B-7B-0125-Instruct`** | 6.92B (13.84 GB) | Sentiment (2,400) | **1,265.5 MB** | **9.14%** | 94.21% | **91.62%** | **95.58%** | **96.26%** (Amazon) | [olmoe-1b-7b](experiments/olmoe-1b-7b/README.md) |
| **`ibm-granite/granite-3.1-3b-a800m`** | 3.30B (6.60 GB) | Sentiment (2,400) | **655.9 MB** | **9.94%** | 88.00% | 77.92% | **83.85%** | **91.38%** (Amazon) | [granite-3.1-3b-a800m](experiments/granite-3.1-3b-a800m/README.md) |
| **`Qwen/Qwen3-0.6B`** *(dense)* | 0.60B (1.19 GB) | Sentiment (2,400) | **118.1 MB** | **9.90%** | 81.54% | 68.96% | **76.75%** | **83.41%** (Amazon) | [qwen3-0.6b-feedback](experiments/qwen3-0.6b-feedback/README.md) |
| **`LiquidAI/LFM2-8B-A1B`** *(tool use)* | 8.34B (16.68 GB) | BFCL_v3 (2,040) | ~1,645 MB | ~9.86% | 55.64% | 50.83% | **82.20%** | — | [lfm2-8b-a1b](experiments/lfm2-8b-a1b/README.md) |

> **Per-class & per-source breakdown for flagship `LFM2-8B-A1B` (`9.97%`):**
> `positive = 98.77%`, `negative = 97.33%` | `sst2 = 96.65%`, `imdb = 98.97%`, `amazon_unseen = 98.54%`.

### 2. Forward-Only User Feedback (`≤25` Annotations, Zero Training)

Feedback runs forward-only consistency-filtered Direct Logit Attribution (DLA) to prune 25–200 harmful intermediate channels (saved as a ~2 KB index mask). Every run is controlled against empty feedback and shuffled-label feedback on a disjoint distribution (`cardiffnlp/tweet_eval` for sentiment, `PolyAI/banking77` for dense intent classification).

| Model | Compressed Size | Feedback Domain | Ann. | Empty | Shuffled | **Real Feedback (DLA)** | Gain vs Empty | Nearby Exam Ret. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `LiquidAI/LFM2-8B-A1B` | 9.97% FP16 | `tweet_eval` (unseen) | 22 | 86.3% | 86.3% | **92.3%** | **+6.0 pts** | **98.9%** (185/200) |
| `allenai/OLMoE-1B-7B` | 9.87% FP16 | `tweet_eval` (unseen) | 23 | 77.8% | 88.0% | **99.1%** | **+21.3 pts** | **101.6%** (186/200) |
| `ibm-granite/granite-3.1-3b-a800m` | 9.94% FP16 | `tweet_eval` (unseen) | 25 | 45.9% | 100.0%* | **82.4%** | **+36.5 pts** | **104.3%** (170/200) |
| `Qwen/Qwen3-0.6B` *(dense)* | 9.90% FP16 | `tweet_eval` (unseen) | 25 | 52.6% | 86.0% | **89.8%** | **+37.2 pts** | 87.2% (109/200) |
| `Qwen/Qwen3-0.6B` *(dense, FP16)* | 100% FP16 | `banking77` (77-class) | ≤25 | 10.0% | 25.0% | **100.0%** | **+90.0 pts** | **97.9%** |

*\*On Granite, shuffled feedback collapsed overall `tweet_eval` accuracy to `34.0%` (`-23.0 pts` on nearby exam), whereas real feedback reached `72.7%` overall (`+38.7 pts` vs shuffled) and improved nearby exam accuracy.*

### 3. BFCL_v3 Tool-Calling Ablation Progression (`LFM2-8B-A1B`, `<10%` FP16)

| Configuration | Size (% FP16) | Locked Exam Retention | Key Insight |
|---|---:|---:|---|
| 20/32 experts pruned + 2-bit GPTQ | ~9.9% | 42.5% *(0 tool calls)* | Expert pruning destroys distributed routing capability |
| All 32 experts, `768@3b` uniform | 9.92% | 69.07% | Activation-ranked channel sparsity restores tool calling |
| All 32 experts, `1152@2b` uniform | 9.85% | 72.78% | Extra width beats uniform 3-bit |
| All 32 experts, `256@3b + 768@2b` uniform | 9.88% | 75.15% | Mixed-precision channels beat uniform precision |
| Depth-split `512@3+384@2` / `1152@2` (`art_s1`) | 9.91% | 80.00% | Early layers need precision; deep layers tolerate 2-bit |
| **REAP-20 + `1216@3b` `S=64` 2D-Had TCQ** | **~9.86%** | **82.20%** | Parallel multi-call jumps `55.1% → 73.1%` |

---

## Method Overview

See [`METHODS.md`](METHODS.md) for the full technical playbook, equations, scaling-law analysis, and 10+ measured dead ends.

1. **Activation-Ranked Channel Sparsity (Not Blind Expert Pruning)**
   Instead of dropping entire experts, keep all experts (or physically REAP-prune only on narrow `I=512` MoEs) and retain the top-$K$ intermediate FFN channels per expert ranked by squared activation energy $\sum (\text{SiLU}(\text{gate}) \cdot \text{up})^2$ over 512 unlabelled calibration prompts.
2. **Depth-Split Mixed-Precision + 5-Bit Non-Experts**
   Non-expert weights (tied embeddings/head, attention, conv/dense layers) take only ~10–15% of parameters in sparse MoEs; keeping them at `5-bit` preserves logit fidelity while MoE layers use depth-split `3-bit + 2-bit` channels (more 3-bit early, more 2-bit deep).
3. **2D-Hadamard + QTIP-Style Bitshift Trellis Coded Quantization (TCQ)**
   Implemented in [`src/qpack.py`](src/qpack.py). Applies orthonormal 2D Walsh–Hadamard rotations to equalize outliers, then encodes rows with a `S=256` bitshift trellis via batched GPU Viterbi search. Because transitions are pure bitshifts, decoding is **$O(1)$ parallel** (`max_diff ≤ 4.77e-7`).
4. **Closed-Form BCOS & Unlabelled DC-Bias Pruning**
   Bias-Corrected Output Stabilization (`BCOS`) folds a closed-form least-squares per-channel scale $\gamma_h$ into `down_proj` to absorb 2-bit shrinkage with zero inference overhead. Unlabelled late-layer DC-bias pruning removes ~15–40 channels that cause constant logit drift.
5. **Surgical Forward-Only DLA Feedback**
   Implemented in [`feedback.py`](feedback.py). Computes exact first-order Direct Logit Attribution through the final RMSNorm on `≤25` annotated examples, keeps only late-layer channels with `≥75%` sign consistency across mistakes (penalized by protected correct examples), and writes a tiny binary channel mask.

---

## Quickstart

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Build the Flagship 9.97% `LFM2-8B-A1B` Artifact

Requires a CUDA GPU (tested on an NVIDIA L4 24 GB):

```bash
python src/build_lfm2_sent_tcq.py \
  --out art_lfm2_sent_tcq \
  --n-states 256 \
  --k-prune 40 \
  --device cuda
```

Or build the `4.38%` (`22.8×`) stretch artifact:

```bash
python src/build_lfm2_sent_5pct.py --out art_lfm2_sent_5pct --device cuda
```

### Run Inference & Apply Forward-Only Feedback

```bash
# Greedy free-generation inference from a packed artifact directory
python answer.py art_lfm2_sent_tcq requests.jsonl out.jsonl

# Apply <=25 user annotations (writes feedback_mask.json next to manifest.json)
python feedback.py art_lfm2_sent_tcq annotations.jsonl
```

### Cross-Architecture Experiment Scripts

Each model family has a self-contained runner and saved JSON outputs under [`experiments/`](experiments/README.md):

- [`experiments/olmoe-1b-7b/run_olmoe.py`](experiments/olmoe-1b-7b/run_olmoe.py)
- [`experiments/granite-3.1-3b-a800m/run_granite_reap_10pct.py`](experiments/granite-3.1-3b-a800m/run_granite_reap_10pct.py)
- [`experiments/qwen3-0.6b-feedback/run_qwen3_06b_10pct.py`](experiments/qwen3-0.6b-feedback/run_qwen3_06b_10pct.py)
- [`experiments/qwen1.5-moe-a2.7b/run_qwen15_moe.py`](experiments/qwen1.5-moe-a2.7b/run_qwen15_moe.py) *(ready for ≥40 GB GPU)*

---

## Repository Structure

```text
.
├── README.md                    # Project overview, benchmarks, and quickstart
├── METHODS.md                   # Technical playbook, scaling laws, and measured dead ends
├── requirements.txt             # Python dependencies
├── answer.py                    # CLI: greedy inference on packed artifacts
├── feedback.py                  # CLI: forward-only consistency-filtered DLA feedback
├── src/
│   ├── qpack.py                 # 2D-Hadamard + bitshift TCQ + bit-packing + zstd
│   ├── infer.py                 # Artifact loader (raw / qp / q / qc / qtcq) & mask applier
│   ├── build_lfm2_sent_tcq.py   # Flagship 9.97% FP16 builder (98.03% retention)
│   ├── build_lfm2_sent_5pct.py  # 4.38% FP16 (22.8×) stretch builder
│   ├── build_lfm2_sent_compact.py # Compact ~6.7% FP16 builder
│   ├── eval_local.py            # Local BFCL evaluator
│   ├── exam_eval.py             # Exam evaluator
│   ├── scoring.py               # Scoring helpers
│   ├── make_plans.py            # Per-layer precision schedule generator
│   └── legacy/                  # Earlier BFCL & ablation builders (kept for reproducibility)
├── experiments/                 # Multi-model showcase portfolio & saved results
│   ├── README.md                # Full multi-model leaderboard & historical controls
│   ├── lfm2-8b-a1b/
│   ├── olmoe-1b-7b/
│   ├── granite-3.1-3b-a800m/
│   ├── qwen3-0.6b-feedback/
│   └── qwen1.5-moe-a2.7b/
├── exam/                        # SHA-256 locked evaluation suites & lock manifests
├── results/                     # Verbatim benchmark outputs & analysis notes
├── scripts/                     # End-to-end Colab/GPU runner scripts
├── plans/                       # Per-layer precision schedules (BFCL crossover search)
└── docs/
    ├── PROOF.md                 # Detailed verification report
    ├── PROTOCOL.md              # Exam locking & evaluation protocol
    ├── HANDOFF.md               # Resume notes & open engineering items
    └── BFCL_ARTIFACT.md         # Earlier BFCL artifact notes
```

---

## Reproducibility & Open Engineering Notes

- **Locked evaluation hashes**: Both [`exam/LOCK_SENTIMENT.json`](exam/LOCK_SENTIMENT.json) and [`exam/LOCK_BFCL.json`](exam/LOCK_BFCL.json) are verified against the committed `.jsonl` files, and all reported sentiment retention numbers are reproducible directly from the saved per-item outputs under [`results/`](results/README.md).
- **Large binary weights**: Packed `.pt.zst` shards (`~1.66 GB`) are excluded from Git (see `.gitignore`) and can be rebuilt from the open-weight base models using the builders in `src/` and `experiments/`.
- **Known follow-ups**: Full end-to-end CLI verification of the flat-vs-nested `feedback_mask.json` format and a full 2,400-item post-feedback exam rerun (beyond the 200-item nearby subset) are documented in [`docs/HANDOFF.md`](docs/HANDOFF.md).
