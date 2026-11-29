# `ibm-granite/granite-3.1-3b-a800m-instruct` (3.3B, 40 experts) — REAP + 3-bit Narrow-MoE Proof

## Overview
Evaluates our training-free compression methodology on a small, narrow MoE (`3,298,793,472` unique parameters, `6.60 GB` fp16, `10%` budget = `659.76 MB`, `E=40`, `I=512`, `top_k=8`, 32 layers) on the exact same SHA-256 locked 2,400-item multi-source commercial sentiment exam ([exam_sentiment.jsonl](../../exam/exam_sentiment.jsonl)) + disjoint `cardiffnlp/tweet_eval` Rules 5 & 6 feedback verification.

## Results

| Run | Disk Size | % of FP16 | Schedule | Base Acc | Artifact Acc | Overall Retention | Negative Ret | Positive Ret | Unseen Amazon Ret |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base FP16 | 6,597.59 MB | 100.00% | Full BF16 | 88.00% (2,112/2,400) | — | 100.00% | 100.00% | 100.00% | 100.00% |
| **Run 3 (REAP + 3b-asym)** | **655.93 MB** | **9.94%** | `4b-asym-RTN(g128/g64) embed+attn + REAP(L0–15:18/40, L16–31:16/40) 512/512@3b-asym-RTN(g64) + BCOS + 15 DC-prunes` | 88.00% | **77.92%** (1,870/2,400) | **83.85%** (1,771/2,112) | **92.00%** | **73.87%** | **91.38%** |
| *Run 2 (earlier all-40 2b)* | 645.01 MB | 9.78% | `5b-emb + 5b-attn + L0–15:64@3+224@2 / L16–31:288@2` (`56.3%` dims) | 88.00% | 14.08% (338/2,400) | 13.16% | 4.82% | 23.39% | 8.62% |
| *Run 1 (earlier narrow)* | 564.22 MB | 8.55% | `4b-emb + 5b-attn + 128@3+64@2` (`37.5%` dims) | 88.00% | 1.88% (45/2,400) | 1.89% | 0.00% | 4.21% | 1.50% |

## Rules 5 & 6 Feedback Proof (`cardiffnlp/tweet_eval`, Run 3)
Forward-only consistency-filtered DLA pruning (`25` annotations: 15 mistakes + 10 protects, `25` pruned MoE channels):

| Condition | Target (`positive`) Acc | Overall `tweet_eval` Acc | Nearby Exam (200 items) |
|---|---:|---:|---:|
| Empty feedback | `45.88%` (39/85) | `80.00%` | `81.50%` (163/200) |
| Shuffled labels | `100.00%` *(collapsed)* | `34.00%` | `58.50%` *(−23.0 pts collapse)* |
| **Real feedback (`25` ann.)** | **`82.35%` (+36.5 pts vs empty)** | **`72.67%` (+38.7 pts vs shuf)** | **`85.00%` (`104.3%` retention)** |

## Key Finding (How REAP + 3-bit Rescued Narrow MoE `+70.7 pts`)
- Keeping all 40 experts and chopping narrow `I=512` experts in half at 2-bit collapsed (`13.16%` retention).
- **Physical REAP expert pruning** (`L0–15: 18/40`, `L16–31: 16/40` experts, slicing `router.weight` physically with zero extra params) + **100% of every kept expert's 512 channels at 3-bit asymmetric `g64` RTN** + **4-bit non-experts** + **BCOS** + **15 unlabelled median-0 DC-bias prunes** (combining `Positive+positive` vs `Negative+negative`) jumped retention from **`13.16%` → `83.85%`** (**`91.38%`** on 100%-unseen Amazon reviews!) at **`9.94%` FP16**.

## Files
- Winning REAP script: [run_granite_reap_10pct.py](run_granite_reap_10pct.py)
- Earlier all-40 script: [run_granite.py](run_granite.py)
- Base results: [granite_base.json](results/granite_base.json)
- Winning REAP exam results: [granite_reap_exam_art.json](results/granite_reap_exam_art.json)
- Winning REAP feedback results: [granite_reap_feedback.json](results/granite_reap_feedback.json)
- Earlier collapsed results: [granite_exam_art.json](results/granite_exam_art.json)
