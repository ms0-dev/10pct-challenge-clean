# `LiquidAI/LFM2-8B-A1B` — Experiment Summary

Base model: `LiquidAI/LFM2-8B-A1B` (`16,680,151,504 B` fp16, 8.3B params, 22 MoE layers × 32 experts, top-4 active + 2 dense layers, tied head).

## Results Overview

| Variant | Task | Disk Size (% fp16) | Base Acc | Artifact Acc | Overall Retention | Per-Class / Worst | Rules Passed |
|---|---|---:|---:|---:|---:|---:|---|
| **`art_lfm2_sent_tcq`** *(Qualifying 9/9)* | Commercial Sentiment (2,400 items, 800 unseen Amazon) | **`1,663.21 MB (9.97%)`** | `90.96%` | **`91.12%`** | **`98.03%`** | `pos 98.77%`, `neg 97.33%` | **9 / 9 PASS** |
| **`art_lfm2_sent_5pct`** *(Stretch Proof)* | Commercial Sentiment (same 2,400 locked exam) | **`731.18 MB (4.38%)`** | `90.96%` | `88.83%` | **`94.82%`** | `pos 95.18%`, `neg 94.49%`, `amazon 96.29%` | 8 / 9 (22.8× compression) |
| **`REAP-20 + 1,216@3b TCQ`** | BFCL_v3 Tool Calling (2,040 items) | `~1,644 MB (9.86%)` | `55.6%` | `50.34%` | **`82.20%`** | `single 92.5%`, `mult 87.4%`, `par 73.1%`, `abs 77.4%` | 8 / 9 (Rule 2 < 98%) |
| **`art_s1`** *(earlier shipped)* | BFCL_v3 Tool Calling (2,040 items) | `1,652.27 MB (9.91%)` | `55.6%` | `51.6%` | `80.00%` | `single 93.8%`, `mult 83.3%`, `par 55.1%`, `abs 79.7%` | 8 / 9 (Rule 2 < 98%) |

## Key Artifacts & Builders
- **9/9 Builder**: [`src/build_lfm2_sent_tcq.py`](../../src/build_lfm2_sent_tcq.py) (`5b` non-experts + `32/32` `S=256` 2D-Hadamard Bitshift TCQ + BCOS + 40 unlabelled DC-bias prunes)
- **4.38% Stretch Builder**: [`src/build_lfm2_sent_5pct.py`](../../src/build_lfm2_sent_5pct.py) (`4b g128` non-experts + `32/32` `448/384@2b` `S=256` TCQ + BCOS)
- **Locked Exam**: [`exam/LOCK_SENTIMENT.json`](../../exam/LOCK_SENTIMENT.json) (`sha256: 03553e48aae63038...`)
- **Result JSONs**:
  - [`results/base_sentiment.json`](../../results/base_sentiment.json)
  - [`results/exam_sentiment_art.json`](../../results/exam_sentiment_art.json)
  - [`results/exam_sentiment_5pct.json`](../../results/exam_sentiment_5pct.json)
  - [`results/feedback_sentiment_dla.json`](../../results/feedback_sentiment_dla.json) (`empty 86.3%`, `shuffled 86.3%`, **`real 92.3% (+6.0 pts)`**, `98.9%` nearby exam retention)
  - [`results/exam_reap20_tcq3b.json`](../../results/exam_reap20_tcq3b.json)
