# Locked Evaluation Suites (`exam/`)

All evaluation files were sealed by SHA-256 before any compressed model was evaluated.

## 1. Multi-Source Commercial Sentiment (`LOCK_SENTIMENT.json`)

| File | Items | SHA-256 | Notes |
|---|---:|---|---|
| `exam_sentiment.jsonl` | 2,400 | `03553e48aae63038631a64bb0726161a9d2b7c1fa94dc5de6228aaacd3e7517a` | 800 SST-2 val + 800 IMDB test + **800 100%-unseen Amazon product reviews** (1,200 pos / 1,200 neg) |
| `teach_sentiment.jsonl` | 400 | `528bfd188e02042557c489e8f21d2a3d9838021b5d7f77260f8033a5769194b3` | Disjoint development/teach split |

Calibration uses only 512 unlabelled `train`-split texts (256 SST-2 train + 256 IMDB train); zero exam or Amazon items are touched.

## 2. BFCL_v3 Tool Calling (`LOCK_BFCL.json`)

| File | Items | SHA-256 | Notes |
|---|---:|---|---|
| `exam_bfcl.jsonl` | 2,040 | `d75a567816a8b103f7fdab86affe1b288b9c75b847a6ed56f109715a87de8abf` | 400 single / 400 multiple / 440 parallel / 800 abstain |
| `teach_bfcl.jsonl` | 200 | `21c0815605edd30e6a394268c01c27d0610c9e6d2b988ecba05b1046d5016c92` | 100 multiple / 100 abstain |
| `annot_bfcl.jsonl` | 30 | `ed5115104ff21542f7eec2484cf04e85645d9821df8256b7ce4e2e05cb67bc6c` | 15 multiple / 15 abstain |

Source: BFCL_v3 (`ShishirPatil/gorilla` commit `70b6a4a2144597b1f99d1f4d3185d35d7ee532a4`), sampled deterministically with `random.Random(1234)` before any model run.
