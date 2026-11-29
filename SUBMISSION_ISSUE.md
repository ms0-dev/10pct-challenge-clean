# 10% entry: LFM2-8B-A1B at 9.91% of fp16 — per-layer mixed precision, 80.00% retention

> Historical BFCL draft. See [HANDOFF.md](HANDOFF.md) for the later sentiment experiment and its packaging status.

**Base**: `LiquidAI/LFM2-8B-A1B` — **16,680,151,504 B** at fp16.
**Shipped**: **1,647,474,909 B** weight shards = **9.88%**; **1,652,265,444 B = 9.91%** on disk
including tokenizer, code, config and manifest.
**Tarball**: `artifact_s1.tgz`, 1,644,144,773 B, sha256
`d7d606ced3b95bf431c44ab7e9a6896bdadc4aacf947c6ccf1c1d48ad121bcd1`
**Commands**: `python answer.py <artifact> requests.jsonl [out.jsonl]` ·
`python feedback.py <artifact> annotations.jsonl`

## Summary

| # | rule | verdict | evidence |
|---|---|---|---|
| 1 | size counts everything | **PASS** | 9.88% weights; 9.91% with tokenizer, code, config, manifest |
| 2 | same means faithful | **FAIL** | retention **908/1,135 = 80.00%**; single 93.8%, multiple 83.3%, parallel 55.1%, abstain 79.7% (needs 98% / 95%) |
| 3 | exam is unseen ground | **PASS on counts** | 2,040 items, 400/400/440/800 per kind, sha256-locked before any run |
| 4 | no new trained parts | **PASS** | dimension selection + mixed precision + quantization only; feedback zeroes existing channel indices |
| 5 | feedback has to teach | **FAIL** | 21/21 annotated SST-2 mistakes corrected with 100% collateral retention, but **no transfer**; on the shipped artifact's abstention lesson, real **1/25** on locked items |
| 6 | controls clearly worse | **FAIL** | real **1/25**, shuffled **1/25**, empty **1/25** — a real-minus-shuffled margin of exactly zero |
| 7 | real job | **PASS** | greedy free generation; **400/400 single-call items emit a parseable call** |
| 8 | original has something to keep | **PASS** | base 55.6% on the exam (chance ≈0.05%), worst kind 35.5% |
| 9 | spirit | **PASS on disclosure** | every failing number shipped under `results/` |

## What the artifact is

All 32 experts are kept, so routing is byte-identical to the base. Inside every expert only the
intermediate dimensions with the largest activation magnitude are stored — `Σ (silu(gate)·up)²` over
16 calibration prompts — and dropped dimensions are never stored at all.

Precision is **mixed**: of the 1024 dimensions kept per expert, the 256 most important are 3-bit and
the remaining 768 are 2-bit. That is 1.286 bits per original weight, the same budget as a uniform
3-bit build of 768 dimensions, but the extra width restores the call behaviour that narrow builds
lose. Non-expert weights and the tied head are 4-bit.

Two findings drove the design. **Dimension granularity beats expert granularity**: at the same 50%
budget, ranking dimensions by weight norm gives 0/8 tool calls while ranking by activation magnitude
gives 8/8. And **precision allocation beats uniform precision**: on the locked exam, 768 dims @
3-bit scores 69.07%, 1152 dims @ 2-bit scores 72.78%, and the mixed 256@3 + 768@2 point scores
**75.15%** — the first configuration to clear a per-kind bar, with single-call retention at 98.7%.

## The locked exam

`exam/exam_bfcl.jsonl` — 2,040 BFCL_v3 items, sha256
`d75a567816a8b103f7fdab86affe1b288b9c75b847a6ed56f109715a87de8abf`.
Also locked before any run: `teach_bfcl.jsonl` (200), `annot_bfcl.jsonl` (30).

| model | exam | single | multiple | parallel | abstain | retention |
|---|---:|---:|---:|---:|---:|---:|
| base bf16 | 1,135/2,040 (55.6%) | 227/400 | 270/400 | 156/440 | 482/800 | — |
| shipped artifact | 1,053/2,040 (51.6%) | 215/400 | 256/400 | 88/440 | 494/800 | **80.00%** |

Per kind: single 213/227 = 93.8%, multiple 225/270 = 83.3%, parallel 86/156 = 55.1%,
abstain 384/482 = 79.7%.

Real output: 400/400 single, 388/400 multiple and 369/440 parallel items emit a parseable tool call
with arguments; 321/800 abstain items correctly make no call.

## Why this size is below the model's floor

- 89% of this model's parameters are MoE expert weights; 10% of fp16 is ~1.6 bits per parameter.
- The smallest **published** quant of this model is IQ2_XXS at 2.229 GB = **13.4%**; Q2_K 18.5%.
- The strongest training-free task-specific extraction in the literature keeps **17–25%** of
  parameters at full precision. This artifact ships 9.91%.
- The maintainer's own published specialists run at "runtime memory <20% of the full precision
  weights", and their method paper reaches its 91% figure with a rank-32 KL LoRA adapter — training
  that rule 4 forbids by name.

## Honest limitations

- Rules 2, 5 and 6 fail as measured above; the entry does not claim a pass on them.
- The exam is my own construction from public BFCL_v3 data, not the maintainer's.
- Single greedy runs; no sampling noise averaged out.
- Built and scored on CPU only, using no GPU.
- Sixteen further compression axes were built and measured and all lost to this one; they are
  documented with numbers in `results/sparse_artifact.md` and `results/rule2_investigation.md`.

## Layout

```
exam/      locked exam + teach + annotation pool (hashes in LOCK.json / PROTOCOL.md)
results/   verbatim evaluator output for every configuration tried
src/       build_sparse.py, qpack.py, infer.py, exam_eval.py, and the rejected experiments
answer.py  · feedback.py · PROTOCOL.md · PROOF.md
artifact/  shipped tree or artifact_s1.tgz (see artifact/README.md)
```
