# Shipped artifact — `artifact_s1.tgz`

**`artifact_s1.tgz`** — 1,644,144,773 B — sha256
`d7d606ced3b95bf431c44ab7e9a6896bdadc4aacf947c6ccf1c1d48ad121bcd1`

Unpacked tree: **1,652,265,444 B = 9.91%** of the base model's 16,680,151,504 fp16 bytes.
Weight shards alone: **1,647,474,909 B = 9.88%**.

> The tarball itself is **not** committed here (`.gitignore` excludes `*.tgz` and the shards).
> Either rebuild it from source (below) or ask the user for a copy matching the sha256 above.

## Contents

```
config.json  manifest.json  embed.pt.zst  layer_00..23.pt.zst  final.pt.zst  tokenizer/
infer.py  qpack.py  answer.py  feedback.py  README.md
```

## Run

```
pip install torch transformers zstandard
python answer.py . requests.jsonl out.jsonl
python feedback.py . annotations.jsonl
```

`requests.jsonl` is one JSON object per line: `{"messages": [...], "tools": [...]}`.

## How it is compressed

All 32 experts are kept, so routing is identical to the base. Inside every expert only the
intermediate dimensions with the largest activation magnitude are stored — `Σ (silu(gate)·up)²`
accumulated over 16 calibration prompts — and dropped dimensions are never stored at all, not
zero-padded. The importance metric is decisive: at the same 50% budget, ranking by weight norm
produced 0/8 tool calls, ranking by activation magnitude produced 8/8.

Precision is **per-layer**. Every MoE layer spends exactly 2304 bit-units, but the split changes
with depth:

| layers | schedule |
|---|---|
| 2–12 | 512 dims @ 3-bit + 384 dims @ 2-bit |
| 13–23 | 0 dims @ 3-bit + 1152 dims @ 2-bit |

Non-expert weights and the tied head are 4-bit. Group-64 scales are chosen for MSE, codes are
bit-packed, and shards are zstd-compressed. No training, no adapter, no head, no side memory.

## Historical rebuild command

This command used the box-side builder. The checked-in `src/build_sparse.py` lacks
`--tier-plan` and uses a box-specific calibration path. Restore that support and
point the builder at `exam/teach_bfcl.jsonl` before attempting a rebuild.

```
python src/make_plans.py                      # writes plans/plan_s1.json
python src/build_sparse.py --out art_s1 --dims 768 --bits 3 \
    --tier-plan plans/plan_s1.json
cp src/infer.py art_s1/infer.py
cp src/qpack.py art_s1/qpack.py
```

The tier schedule is preserved in `plans/plan_s1.json`. See [HANDOFF.md](../HANDOFF.md)
for the current sentiment candidate and its separate build process.

## Measured

Locked 2,040-item exam (`exam/exam_bfcl.jsonl`): **1,053/2,040 = 51.6%** vs base
1,135/2,040 = 55.6%, **retention 80.00%**. Per kind: single 93.8%, multiple 83.3%, parallel
55.1%, abstain 79.7%. Full detail in `PROOF.md` and `results/`.
