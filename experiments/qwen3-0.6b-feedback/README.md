# `Qwen/Qwen3-0.6B` (0.6B Dense) — ≤10% FP16 Compression & Surgical DLA Feedback Proof

## 1. ≤10.0% FP16 Compression on Locked 2,400-Item Sentiment Exam
Compresses a **0.6B dense** model (`596,049,920` unique parameters, `1,192.10 MB` fp16, `10%` budget = `119.21 MB`) strictly under `10.00%` on disk — **100% training-free**, zero new parameters:
- **BPE-order mixed-precision tied embeddings**: token IDs `0..43,008` + special chat tokens (`151,640..151,936`) @ `3-bit sym g128`, remaining `108k` rare/multilingual tokens @ `1-bit` row-scale.
- **Sequential 2-bit Hadamard-GPTQ (`g256`, 3-bit packed zp)** on all 28 attention layers + **`2,048/3,072` (66.7%)** activation-ranked MLP channels + closed-form **BCOS** + **2 unlabelled median-0 DC-bias prunes**.
- **Minimal Zstd-9 tokenizer** (`vocab.json` + `merges.txt` + `tokenizer_config.json`, avoiding the redundant 11 MB `tokenizer.json`).

| Run | Disk Size | % of FP16 | Base Acc | Artifact Acc | Overall Retention | Negative Ret | Positive Ret | Unseen Amazon Ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base FP16 | 1,192.10 MB | 100.00% | 81.54% (1,957/2,400) | — | 100.00% | 100.00% | 100.00% | 100.00% |
| **Artifact (`2b-Had-GPTQ`)** | **118.06 MB** | **9.90%** | 81.54% | **68.96%** (1,655/2,400) | **76.75%** (1,502/1,957) | **84.06%** | **66.25%** | **83.41%** |

### Rules 5 & 6 Feedback on Disjoint `cardiffnlp/tweet_eval` (`9.90%` Artifact)
`25` annotations (`15` mistakes + `10` protects), `40` pruned dense MLP channels via forward-only consistency-filtered DLA:

| Condition | Target (`negative`) Acc | Overall `tweet_eval` Acc | Nearby Exam (200 items) |
|---|---:|---:|---:|
| Empty feedback | `52.56%` (113/215) | `53.00%` | `62.50%` (125/200) |
| Shuffled labels | `86.05%` (185/215) | `61.67%` | `50.00%` (100/200) |
| **Real feedback (`25` ann.)** | **`89.77%` (+37.2 pts vs empty, +3.7 pts vs shuf)** | **`66.00%` (+13.0 pts vs empty, +4.3 pts vs shuf)** | **`54.50%` (`87.2%` retention)** |

---

## 2. Earlier Uncompressed Banking77 Feedback-Only Proof
Secondary distribution validation of our zero-training forward-only consistency-filtered DLA pruning feedback mechanism ([`feedback.py`](../../feedback.py)) on uncompressed `Qwen/Qwen3-0.6B` and a 77-intent commercial banking task (`PolyAI/banking77`):

| Condition | Pruned Neurons | Locked Unseen Target Accuracy |
|---|---:|---:|
| Empty feedback | `0` | `10.0%` |
| Shuffled labels | — | `25.0%` |
| **Real feedback (`≤ 25` annotations)** | **`75`** | **`100.0%`** (`97.9%` nearby) |

## Files
- ≤10% GPTQ script: [run_qwen3_06b_10pct.py](run_qwen3_06b_10pct.py)
- Base results: [qwen3_06b_base.json](results/qwen3_06b_base.json)
- ≤10% exam results: [qwen3_06b_exam_art.json](results/qwen3_06b_exam_art.json)
- ≤10% feedback results: [qwen3_06b_feedback.json](results/qwen3_06b_feedback.json)
