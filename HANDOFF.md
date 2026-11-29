# 10% challenge handoff (2026-11-29)

The user paused the challenge. The original deadline was 2026-11-12 at 17:05 UTC.
The user will handle any submission to the challenge repository.

## Latest recorded result

The primary candidate is `art_lfm2_sent_tcq`, built from `LiquidAI/LFM2-8B-A1B`
for commercial sentiment classification. The experiment's rule-by-rule self-assessment
is in [PROOF.md](PROOF.md). No maintainer verdict is recorded.

| Measurement | Recorded result |
|---|---:|
| Weight shards | 1,658,447,291 B (9.94% of fp16) |
| Reported tree size | 1,663,210,068 B (9.97% of fp16) |
| Locked exam, base | 2,183/2,400 (90.96%) |
| Locked exam, artifact | 2,187/2,400 (91.12%) |
| Retention of base-correct items | 2,140/2,183 (98.03%) |
| Retention on the unseen Amazon source | 743/754 (98.54%) |
| Feedback target, empty / shuffled / real | 158 / 158 / 169 correct out of 183 |
| Nearby exam subset, empty / real | 187/200 / 185/200 correct |

The two [sentiment lock hashes](exam/LOCK_SENTIMENT.json) were checked against the
files in this checkout. The stored [base outputs](results/base_sentiment.json) and
[artifact outputs](results/exam_sentiment_art.json) were rescored with the recorded
first-token rule, reproducing every verdict and the overall, per-class, and
per-source retention. The [manifest](results/manifest_lfm2_sent_tcq.json) shard
sizes also sum to the recorded total. This check used saved outputs and metadata.

## Resume the sentiment run

The sentiment weights need to be rebuilt or recovered. This checkout contains the
[builder](src/build_lfm2_sent_tcq.py), [feedback results](results/feedback_sentiment_dla.json),
and [recorded mask](results/feedback_mask_sent_tcq.json). The original run used a Colab L4
with CUDA, PyTorch, NumPy, a Transformers build with fused LFM2 MoE support, Accelerate,
Datasets, and Zstandard. Exact dependency versions were not captured here.

The archived [build and exam runner](scratch/colab_step23_build_and_eval.py) expects
`build_lfm2_sent_tcq.py`, `infer.py` and `qpack.py` from `src/`, plus
`exam/exam_sentiment.jsonl` and `results/base_sentiment.json`, copied directly into
`/content` under their basenames. Run it in a Colab kernel. The equivalent builder
command from a checkout is:

```sh
python src/build_lfm2_sent_tcq.py --out art_lfm2_sent_tcq --n-states 256 --k-prune 40 --device cuda
```

The recorded run used explicit flags. The builder defaults are 64 states and
80 prunes. For the empty, shuffled and real feedback conditions, run the
[feedback runner](scratch/colab_step4_tweeteval_feedback.py) in the same kernel
and namespace after the exam runner. It uses the live `model` and `tok`
and derives the disjoint tweet splits from the dataset using seed 19.

### Verification and packaging still pending

- Rebuild or recover the sentiment artifact and verify the bytes of the final package,
  including the actual shipped code and mask. The archived size check runs before
  the feedback script writes its mask.
- The archived feedback run saves a flat list of `[layer, expert, channel]` triples.
  The shipped loader expects `channels` grouped by layer and expert and `operator`
  as a mapping. Convert or support the flat format and verify that the CLI reproduces
  the mask's effect. The archived feedback proof ran in memory with its own procedure.
- The feedback check records accuracy on a 200-item nearby subset. A full locked
  exam rerun with the real mask applied and a maintainer evaluation remain pending.

## Other recorded work

- The [experiment portfolio](experiments/README.md) covers the 4.38% LFM2 stretch
  run, cross-model results and deferred experiments. Qwen1.5-MoE was deferred
  pending a GPU with at least 40 GB of memory.
- [Methods and failed approaches](METHODS.md) records technical details and controls.
- BFCL is an earlier line of work. Its best recorded retention is 82.20% using
  REAP-20 with 3-bit TCQ. The older `art_s1` retained 80.00%. The
  [BFCL artifact notes](artifact/README.md) document the tarball and checksum.
  This checkout's `src/build_sparse.py` lacks the historical `--tier-plan` option
  and expects calibration data at a box-specific path. The saved plans and unfinished
  crossover results are in [AGENTS.md](AGENTS.md). For BFCL scoring use
  [src/eval_local.py](src/eval_local.py), which matches the recorded scoring.
- Git excludes generated artifacts under `scratch/art_*/` and the local virtual
  environment. The archived experiment scripts stay with the handoff.
