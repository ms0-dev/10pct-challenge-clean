# Multi-Model Experiments Portfolio

All experiments share the exact same **training-free** methodology (zero weight training, zero LoRA/adapters/heads/side memory, zero feedback in prompts) and the same SHA-256 locked 2,400-item unseen multi-source commercial sentiment exam ([exam_sentiment.jsonl](../exam/exam_sentiment.jsonl), [LOCK_SENTIMENT.json](../exam/LOCK_SENTIMENT.json): 800 SST-2 val + 800 IMDB test + 800 100%-unseen Amazon product reviews) plus disjoint `cardiffnlp/tweet_eval` Rules 5 & 6 feedback verification (except where noted for BFCL_v3 / Banking77).

## Master Leaderboard

| Model | Params (FP16) | Task / Exam | Disk Size | % of FP16 | Base Acc | Artifact Acc | Overall Retention | Unseen Domain Ret | Rules 5 & 6 Feedback (Real vs Empty / Shuffled) | Verdict | Folder |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **`LiquidAI/LFM2-8B-A1B`** | 8.34B (16.68 GB) | Locked 2,400 Sentiment | **1,663.21 MB** | **9.97%** | 90.96% | **91.12%** | **98.03%** | **98.54%** (Amazon) | **+6.0 pts** (`92.3%` vs `86.3%` / `86.3%`), `98.9%` nearby | **9/9 PASS** | [lfm2-8b-a1b/](lfm2-8b-a1b/README.md) |
| **`LiquidAI/LFM2-8B-A1B`** *(stretch)* | 8.34B (16.68 GB) | Locked 2,400 Sentiment | **731.18 MB** | **4.38%** | 90.96% | 88.83% | **94.82%** | **96.29%** (Amazon) | *(uses same DLA mask mechanism)* | **22.8× Stretch Proof** | [lfm2-8b-a1b/](lfm2-8b-a1b/README.md) |
| **`allenai/OLMoE-1B-7B-0125-Instruct`** | 6.92B (13.84 GB) | Locked 2,400 Sentiment | **1,265.50 MB** | **9.14%** | 94.21% | **91.62%** | **95.58%** | **96.26%** (Amazon) | **+21.3 pts** (`99.1%` vs `77.8%` / `88.0%`), `101.6%` nearby* | **Strong Cross-Arch + R5/R6 PASS** | [olmoe-1b-7b/](olmoe-1b-7b/README.md) |
| **`LiquidAI/LFM2-8B-A1B`** *(tool calling)* | 8.34B (16.68 GB) | Locked 2,040 BFCL_v3 | ~1,645 MB | ~9.86% | 55.64% | 50.83% | **82.20%** | — | *(REAP-20 + 1216@3b TCQ)* | **8/9 PASS (BFCL Best)** | [lfm2-8b-a1b/](lfm2-8b-a1b/README.md) |
| **`ibm-granite/granite-3.1-3b-a800m-instruct`** | 3.30B (6.60 GB) | Locked 2,400 Sentiment | **655.93 MB** | **9.94%** | 88.00% | **77.92%** | **83.85%** | **91.38%** (Amazon) | **+36.5 pts** target (`82.4%` vs `45.9%`), `72.7%` all vs `34.0%` shuf, **`104.3%` nearby** | **Rescued Narrow-MoE (REAP+3b)** | [granite-3.1-3b-a800m/](granite-3.1-3b-a800m/README.md) |
| **`Qwen/Qwen3-0.6B`** *(dense)* | 0.60B (1.19 GB) | Locked 2,400 Sentiment | **118.06 MB** | **9.90%** | 81.54% | **68.96%** | **76.75%** | **83.41%** (Amazon) | **+37.2 pts** target (`89.8%` vs `52.6%` / `86.0%`), `66.0%` all vs `61.7%` shuf, `87.2%` nearby | **Dense 0.6B Proof (2b-GPTQ)** | [qwen3-0.6b-feedback/](qwen3-0.6b-feedback/README.md) |
| **`Qwen/Qwen1.5-MoE-A2.7B-Chat`** | 14.32B (28.63 GB) | Locked 2,400 Sentiment | — | ≤9.85% target | — | — | — | — | Script ready (needs ≥40 GB GPU) | **Ready (≥40 GB GPU)** | [qwen1.5-moe-a2.7b/](qwen1.5-moe-a2.7b/README.md) |
| **`deepseek-ai/DeepSeek-V2-Lite-Chat`** | 15.70B (31.40 GB) | Locked 2,400 Sentiment | — | ≤9.85% target | — | — | — | — | Deferred (needs ≥40 GB GPU) | **Needs ≥40 GB GPU** | — |
| **`Qwen/Qwen3-30B-A3B`** | 30.50B (61.00 GB) | Locked 2,400 Sentiment | — | ≤9.85% target | — | — | — | — | Deferred (needs ≥80 GB GPU) | **Needs ≥80 GB GPU** | — |

*\*OLMoE's Rules 5 & 6 feedback proof was measured on the `9.87%` (`192@3+384@2`) artifact (`77.8% → 99.1%`, `+11.1 pts` over shuffled, nearby exam `91.5% → 93.0%`).*

## Earlier Controls & Feedback-Only Runs

Preserved historical baselines and standalone proofs (kept separate from the main ≤10% leaderboard):

| Model | Params (FP16) | Task / Scope | Disk Size (% FP16) | Key Result | Notes | Folder |
|---|---:|---|---|---:|---|---|
| **`ibm-granite/granite-3.1-3b-a800m-instruct`** *(initial untuned run)* | 3.30B (6.60 GB) | Locked 2,400 Sentiment | 645.01 MB (9.78%) | `13.16%` ret (`14.08%` acc vs `88.00%` base) | Initial narrow-MoE control (`I=512`, `S=64` TCQ, 56.3% channels) | [granite-3.1-3b-a800m/](granite-3.1-3b-a800m/README.md) |
| **`Qwen/Qwen3-0.6B`** *(feedback-only proof)* | 0.60B (1.20 GB) | Banking77 (Rules 5 & 6 only) | Uncompressed | **+90.0 pts** (`100%` vs `10%` empty / `25%` shuffled), `97.9%` nearby | Early dense-model DLA neuron-mask proof (75 pruned neurons) | [qwen3-0.6b-feedback/](qwen3-0.6b-feedback/README.md) |

## Directory Structure
- [METHODS.md](../METHODS.md) — Full playbook of every compression method, surgical DLA feedback technique, scaling-law finding, engineering trick, and measured dead end.
- [experiments/lfm2-8b-a1b/](lfm2-8b-a1b/README.md) — Primary **9/9 PASS** entry (`9.97%`), **4.38% stretch proof**, and BFCL_v3 (`82.20%` / `80.00%`).
- [experiments/olmoe-1b-7b/](olmoe-1b-7b/README.md) — Cross-architecture sparse MoE proof (`9.14%` → `95.58%` retention; Rules 5 & 6 `+21.3 pts` real vs empty).
- [experiments/granite-3.1-3b-a800m/](granite-3.1-3b-a800m/README.md) — Small/narrow MoE (`I=512`, 3.3B) scaling-law control at `9.78%`.
- [experiments/qwen3-0.6b-feedback/](qwen3-0.6b-feedback/README.md) — Early dense-model Rules 5 & 6 DLA feedback proof on Banking77.
- [experiments/qwen1.5-moe-a2.7b/](qwen1.5-moe-a2.7b/README.md) — Ready-to-run script for 14.3B `Qwen1.5-MoE-A2.7B-Chat` on a ≥40 GB GPU.
