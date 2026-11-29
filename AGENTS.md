# AGENTS.md — continuity for compacted sessions (READ FIRST)

**Status: goal paused by the user.** Start with [HANDOFF.md](HANDOFF.md) for the latest sentiment
results, verification gaps, and resume instructions. The original deadline (2026-11-12 17:05 UTC)
has passed. The user posts any final issue to
`DeusExperiments/ten-percent-challenge` themselves; do not file issues or comments there.

## Earlier BFCL artifact

| item | value |
|---|---|
| Base | `LiquidAI/LFM2-8B-A1B`, 16,680,151,504 B fp16 |
| **Shipped artifact** | **all 32 experts; per expert 2304 bit-units/layer, split by depth: layers 2–12 = 512@3 + 384@2 dims, layers 13–23 = 0@3 + 1152@2; non-experts + tied head 4-bit** |
| Shards | **1,647,474,909 B = 9.88%** |
| Tree on disk | **1,652,265,444 B = 9.91%** |
| Tarball | `artifact_s1.tgz`, 1,644,144,773 B, sha256 **`d7d606ced3b95bf431c44ab7e9a6896bdadc4aacf947c6ccf1c1d48ad121bcd1`** |
| On the box | `tenpct-work:/home/boxd/art_s1` and `/home/boxd/artifact_s1.tgz` |
| Historical builder | The box-side `build_sparse.py` supported `--tier-plan`. This checkout's copy lacks that option. |

**Locked exam:** artifact 1,053/2,040 = 51.6%, base 1,135/2,040 = 55.6%, **retention 80.00%**.
Per kind: single 93.8%, multiple 83.3%, parallel 55.1%, abstain 79.7%.
Previous best 75.15% (uniform 256@3+768@2); 69.07% before that.

## Latest sentiment results and multi-model portfolio

The experiment's own audit reports 9 of 9 rules passed. See `HANDOFF.md` for verification and packaging still pending.
- **Qualifying 9/9 entry (Commercial Multi-Source Sentiment Analysis, `art_lfm2_sent_tcq`)**:
  - Built by `src/build_lfm2_sent_tcq.py` (`5b g128` embed/conv, `5b g64` attn/dense, all 32 MoE experts @ `L2–10: 384@3+640@2`, `L11–23: 256@3+768@2` `S=256` 2D-Hadamard Bitshift TCQ + BCOS + 40 unlabelled DC-bias prunes).
  - **Rule 1 (Size)**: `1,658,447,291 B` shards (`9.94%`), **`1,663,210,068 B = 9.97%`** full tree + tokenizer + config + manifest + code + feedback mask (`≤ 10.00%`).
  - **Rule 2 (Fidelity)**: locked 2,400-item unseen exam (`exam/exam_sentiment.jsonl`, `exam/LOCK_SENTIMENT.json`, sha256 `03553e48aae63038...`: 800 SST-2 val + 800 IMDB test + **800 100%-unseen Amazon product reviews**): artifact **`2,187/2,400 = 91.12%`** vs base `2,183/2,400 = 90.96%`, **overall retention `2,140/2,183 = 98.03%`** (`≥ 98%`), `positive = 98.77%`, `negative = 97.33%` (`≥ 95%`), `sst2 = 96.65%`, `imdb = 98.97%`, **`amazon_unseen = 98.54%`** (`results/exam_sentiment_art.json`, `results/base_sentiment.json`).
  - **Rules 5 & 6 (Feedback)**: disjoint `cardiffnlp/tweet_eval` (`22 ≤ 25` annotations, 150 pruned MoE channels via forward-only consistency-filtered DLA): empty `158/183 (86.3%)`, shuffled `158/183 (86.3%, +0.0 pts)`, **real `169/183 (92.3%, +6.0 pts)`**, net `+2.0 pts` across all 300 unseen tweets, **`98.9%` nearby exam retention** (`185/200` vs `187/200`, `results/feedback_sentiment_dla.json`).
- **4.38% Stretch Proof on `LiquidAI/LFM2-8B-A1B`**: `src/build_lfm2_sent_5pct.py` (`731,179,765 B = 4.38%` fp16, 22.8× compression) hits `88.83%` raw acc / **`94.82%` overall retention** (`96.29%` on unseen Amazon, `results/exam_sentiment_5pct.json`).
- **Multi-Model Portfolio (`experiments/README.md`)**:
  - `experiments/lfm2-8b-a1b/`: 9.97% 9/9 PASS, 4.38% stretch, BFCL 82.20% / 80.00%.
  - `experiments/olmoe-1b-7b/`: `allenai/OLMoE-1B-7B-0125-Instruct` (6.92B, 64 experts) at **`9.14%` fp16** → **`95.58%` retention** (`96.26%` unseen Amazon); Rules 5 & 6 PASS (`77.8% → 99.1%`, `+21.3 pts` vs empty, `+11.1 pts` vs shuffled, `101.6%` nearby retention).
  - `experiments/granite-3.1-3b-a800m/`: `ibm-granite/granite-3.1-3b-a800m-instruct` (3.30B, `I=512`, 40 experts) rescued from `13.16%` (all-40 2b) → **`83.85%` retention (`91.38%` unseen Amazon)** at **`9.94%` fp16** via physical REAP (`L0–15: 18/40, L16–31: 16/40`) + `512/512@3b-asym-RTN(g64)` + BCOS + 15 DC-prunes; Rules 5 & 6 `+36.5 pts` target vs empty, `104.3%` nearby retention.
  - `experiments/qwen3-0.6b-feedback/`: `Qwen/Qwen3-0.6B` (0.60B dense) at **`9.90%` fp16** (`118.06 MB`) → **`76.75%` retention (`83.41%` unseen Amazon)** via `43k@3b+tail@1b` BPE-order embed + sequential 2-bit Hadamard-GPTQ (`g256`) + `2048/3072` MLP + BCOS + 2 DC-prunes; Rules 5 & 6 `+37.2 pts` target vs empty / `+3.7 pts` vs shuffled (plus earlier uncompressed Banking77 DLA proof `10% → 100%`).
  - `experiments/qwen1.5-moe-a2.7b/`: script ready (`run_qwen15_moe.py`) for ≥40 GB GPU (Colab A100/H100 unavailable during run).
  - `deepseek-ai/DeepSeek-V2-Lite-Chat` (15.7B, 31.4 GB fp16) & `Qwen/Qwen3-30B-A3B` (30.5B, 61.0 GB fp16): listed as deferred pending ≥40 GB / ≥80 GB GPU.
- **Earlier BFCL_v3 record on `LiquidAI/LFM2-8B-A1B`**: `REAP-20 + 1,216@3-bit S=64 TCQ` (`~9.86%` fp16) pushed locked-exam BFCL retention to **`82.20%`** (`parallel 73.08%`, `results/exam_reap20_tcq3b.json`), up from `art_s1`'s `80.00%` (8/9 rules PASS on BFCL).

**Noted sparser MoE candidates for a future 9/9 entry** (where ~35–40% of experts fit at 4-bit
within 10% of fp16): `Qwen/Qwen3-30B-A3B` (128 experts), `Qwen/Qwen1.5-MoE-A2.7B-Chat` (60+4
experts), `deepseek-ai/DeepSeek-V2-Lite-Chat` (64+2 experts), `allenai/OLMoE-1B-7B-0125-Instruct`
(64 experts), `ibm-granite/granite-3.1-3b-a800m-instruct` (40 experts).

## Historical BFCL pause (2026-11-14)

Goal paused by the user. boxd `tenpct-work` hibernated.

**Artifact at that point:** `art_s1` / `artifact_s1.tgz` (sha256
`d7d606ced3b95bf431c44ab7e9a6896bdadc4aacf947c6ccf1c1d48ad121bcd1`), per-layer mixed precision
(layers 2-12 = 512@3+384@2, 13-23 = 0@3+1152@2), 9.88% shards / 9.91% tree,
**locked-exam retention 80.00%** (single 93.8%, multiple 83.3%, parallel 55.1%, abstain 79.7%).
Rules: 6 of 9 (2, 5, 6 fail).

**Unfinished BFCL experiment:** the crossover search around s1. Results so far on the 40+40
teach screen (combined correct of 80):

| schedule | crossover | call | abstain | combined |
|---|---|---:|---:|---:|
| **t1** | after layer 8 | 67.5% | 52.5% | **48/80 = 60.0%** |
| s1 (shipped) | after 12 | 70.0% | 42.5% | 45/80 = 56.3% |
| t2 | after 16 | 70.0% | 30.0% | 40/80 = 50.0% |
| t3 | after 20 | 72.5% | (pending) | — |
| t4 | two crossovers (8, 17) | not run | | |
| t5 | after 4 | not run | | |

Plans are committed in `plans/` (`plan_s1.json`, `plan_t1..t5.json`, `plan_s5.json`) and can be
regenerated with `python src/make_plans.py`. `t1` led the teach screen and remains unevaluated on the
full BFCL exam. Restore tier-plan support before attempting this build.

Caveat measured the hard way: teach combined accuracy is a weak predictor of exam retention
(1152@2 scored 67.5% teach but only 72.78% exam, while the 1024-mixed scored 51.3% teach and 75.15%
exam), so t1 needs its own exam run before replacing s1.

## The single most important finding

Expert pruning was the wrong granularity. *"Less is MoE"* (EMNLP 2026): capability is distributed
across experts but concentrated in a few intermediate dimensions. Keeping **all 32 experts** and
storing only the highest-activation dimensions gives, at the same 50% budget and unquantised:
activation-ranked **8/8 tool calls** vs weight-norm-ranked **0/8**. The previous expert-pruned
artifact emitted 0 tool calls in 2,040 items; this one emits 397/400 on single-call.

## What was tried and measured (all dead ends, keep for the record)

`results/rule2_investigation.md` + `results/sparse_artifact.md`:

| axis | result |
|---|---|
| true bf16 head swapped in | no change (median rank 18 vs 17); embed cosine 0.9945 |
| all non-expert weights at bf16 | no change (median rank 24) |
| expert count by task mass, bf16 | 20→5/8, 16→2/8, 12→1/8, 8→0/8 calls |
| channel sparsity by **weight norm** | 50% → 0/8, 25% → 0/8 |
| channel sparsity by **activation** | 50% → 8/8, 25% → 7/8 ← the fix |

Budget sweep at 10%: 576 dims @4 = 52.5% teach, 896 dims @2 = 55.0%, **768 dims @3 = 70.0%**
(teach 40, base 29/40). Balanced call/abstain calibration was built and measured worse
(call 60% vs 70%, abstain 27.5% vs 35.5%) — do not revisit.

## Machine state

- boxd `tenpct-work` (8×32 GB) was **hibernated/turned off by the user** when the goal was paused and
  was unreachable at handoff (2026-11-21). Do not rely on anything still being on it.
- All per-layer plans are committed in `plans/` (regenerate: `python src/make_plans.py`).
- The 1.6 GB `artifact_s1.tgz` is excluded from git. Recover a copy matching its SHA-256 or restore
  the box-side builder's tier-plan support and make its calibration path portable.
- Kaggle kernels deleted; quota mostly unused. Vast.ai credit ~$2.63, unused.
- Lium pod `cosmic-orbit-95` stopped, negative balance.

## Gotchas learned the hard way

1. `infer._tensor` must handle three layouts: `raw`, `qp` (packed dense), `q` (plain), plus `qc`
   (compacted channels with an index list). Dequantise **before** scattering for `qc`, and scatter
   into a **bf16** buffer (`_dq` returns bf16).
2. `pkill -f <script>` inside a `boxd m exec` kills the shell running it (the pattern matches its own
   command line). Run pkill alone, or accept the error.
3. Long `boxd m exec` chains need shell scripts copied over with LF endings (`sed -i 's/\r$//'`).
4. CPU generation on this box: ~3–5 s/item single-stream, ~15 s per batch of 8. The full 2,040-item
   exam takes ~1.8 h per model.
