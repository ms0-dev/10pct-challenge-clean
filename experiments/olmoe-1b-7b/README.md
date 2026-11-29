# `allenai/OLMoE-1B-7B-0125-Instruct` (6.9B, 64 experts) — Sparse MoE Cross-Architecture Proof

## Overview
Evaluates our exact training-free compression method (4–5 bit non-experts + 2D-Hadamard Bitshift TCQ `S=64` + closed-form BCOS + surgical DLA feedback) on `allenai/OLMoE-1B-7B-0125-Instruct` (`6,919,161,856` unique parameters, `13.84 GB` fp16, `10%` budget = `1,383.83 MB`, `E=64`, `I=1024`, `top_k=8`, 16 layers) on the exact same SHA-256 locked 2,400-item multi-source commercial sentiment exam ([exam_sentiment.jsonl](../../exam/exam_sentiment.jsonl)) and disjoint `cardiffnlp/tweet_eval` Rules 5 & 6 feedback proof.

## Results

### 1. Locked 2,400-Item Multi-Source Sentiment Exam (Rule 1 & Rule 2)

| Run | Disk Size | % of FP16 | Schedule | Base Acc | Artifact Acc | Overall Retention | Negative Ret | Positive Ret | Unseen Amazon Ret |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base FP16 | 13,838.32 MB | 100.00% | Full BF16 | 94.21% (2,261/2,400) | — | 100.00% | 100.00% | 100.00% | 100.00% |
| Run 1 (`192@3+320@2`) | **1,265.50 MB** | **9.14%** | `4b-emb + 5b-head + 5b-attn + 192@3+320@2` (`50.0%` dims) | 94.21% | **91.62%** (2,199/2,400) | **95.58%** | 97.95% | 93.23% | **96.26%** |
| Run 2 (`192@3+384@2`) | **1,366.43 MB** | **9.87%** | `4b-emb + 5b-head + 5b-attn + 192@3+384@2` (`56.2%` dims) | 94.21% | 89.42% (2,146/2,400) | 92.75% | 99.91% | 85.66% | 95.75% |

### 2. Disjoint `tweet_eval` Feedback Proof (Rules 5 & 6, 23 Annotations)

| Condition | Pruned Channels | Unseen Target (`positive`, n=117) | Gain vs Empty | Nearby Exam (n=200) |
|---|---:|---:|---:|---:|
| Empty feedback | 0 | 91/117 (77.8%) | — | 183/200 (91.5%) |
| Shuffled feedback | 100 | 103/117 (88.0%) | +10.2 pts | 185/200 (92.5%) |
| **Real feedback (DLA)** | **200** | **116/117 (99.1%)** | **+21.3 pts (+11.1 pts vs shuffled)** | **186/200 (93.0%, 101.6% retention)** |

## Key Findings
- **Cross-architecture validation**: Without any architecture-specific tuning or unlabelled DC-bias pruning, our 2D-Hadamard TCQ + BCOS method achieves **95.58% retention at 9.14% fp16** (`96.26%` on 100%-unseen Amazon reviews) on a 64-expert OLMoE model.
- **Strong Rules 5 & 6 feedback**: Forward-only surgical DLA channel pruning lifts unseen `tweet_eval` target-class accuracy by **+21.3 pts** (`77.8% → 99.1%`), beating shuffled feedback by **+11.1 pts** while actually *improving* nearby exam accuracy (`91.5% → 93.0%`).

## Files
- Script: [run_olmoe.py](run_olmoe.py)
- Base results: [olmoe_base.json](results/olmoe_base.json)
- Compressed exam results: [olmoe_exam_art.json](results/olmoe_exam_art.json)
- Feedback results: [olmoe_feedback.json](results/olmoe_feedback.json)
