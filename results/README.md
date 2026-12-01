# Benchmark Results (`results/`)

Verbatim per-item model outputs, manifests, feedback control logs, and ablation writeups for `LiquidAI/LFM2-8B-A1B`. Per-model cross-architecture results live under [`experiments/`](../experiments/README.md).

## Multi-Source Sentiment (Flagship 9.97% & 4.38% Stretch)

| File | Contents |
|---|---|
| `base_sentiment.json` | Base FP16 `LFM2-8B-A1B` per-item output on the locked 2,400-item exam (`2,183/2,400 = 90.96%`) |
| `exam_sentiment_art.json` | Flagship `9.97%` TCQ+BCOS artifact output (`2,187/2,400 = 91.12%`, **`98.03%` retention**, `98.54%` unseen Amazon) |
| `exam_sentiment_5pct.json` | `4.38%` (`22.8×`) stretch artifact output (`88.83%` acc, **`94.82%` retention**, `96.29%` unseen Amazon) |
| `manifest_lfm2_sent_tcq.json` | Packed shard manifest (`1,658,447,291 B` shards = `9.94%`, `1,663,210,068 B` full tree = `9.97%`) |
| `feedback_sentiment_dla.json` | Disjoint `tweet_eval` DLA feedback proof (`empty 86.3%`, `shuffled 86.3%`, **`real 92.3% (+6.0 pts)`**, `98.9%` nearby) |
| `feedback_mask_sent_tcq.json` | Recorded 150-channel binary DLA pruning mask |

## BFCL_v3 Tool Calling & Compression Ablations

| File | Contents |
|---|---|
| `base.json` | Base BF16 `LFM2-8B-A1B` output on the locked 2,040-item BFCL_v3 exam (`1,135/2,040 = 55.6%`) |
| `exam_reap20_tcq3b.json` | Best BFCL_v3 run: `REAP-20 + 1216@3b S=64 TCQ` (`~9.86%` FP16, **`82.20%` retention**) |
| `exam_s1_perlayer.json` | `art_s1` depth-split per-layer mixed precision (`9.91%` FP16, `80.00%` retention) |
| `exam_mix1024.json` | Uniform `256@3 + 768@2` mixed precision (`9.88%` FP16, `75.15%` retention) |
| `exam_had_vp.json` | 1D-Hadamard + variance-preserved Lloyd-Max (`9.53%` FP16, `73.30%` retention) |
| `exam_s1_g128.json` | Zero-point-free symmetric g128 (`9.89%` FP16, `69.69%` retention) |
| `artifacts_sparse_exam.json` | Uniform `768@3b` activation-ranked sparse artifact (`9.92%` FP16, `69.07%` retention) |
| `artifact.json` / `retention.json` | Early 20-expert pruned + 2-bit GPTQ baseline (0 tool calls, `42.5%` spurious abstain) |
| `sparse_artifact.md` | Detailed budget sweep and design notes behind activation-ranked channel sparsity |
| `rule2_investigation.md` | Component attribution and measured dead ends |
| `attribution.md` | Head vs non-expert vs expert error attribution |
