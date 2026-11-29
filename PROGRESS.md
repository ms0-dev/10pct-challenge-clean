# PROGRESS.md — historical (superseded)

> **This file is a historical snapshot of 2026-11-12 and is superseded by `HANDOFF.md`.**
> It describes the earlier 69.1% BFCL artifact (`artifact_sp.tgz`). See [HANDOFF.md](HANDOFF.md)
> for the current results and what remains to be verified.

**Original deadline**: 2026-11-12 17:05 UTC (passed)
**Last update of this snapshot**: 2026-11-12 12:45 UTC

## What is finished and on disk

- **Artifact (9.92% shards, 9.945% tree)**: all 32 experts kept, top-768 of 1792 intermediate
  dimensions per expert by activation magnitude, 3-bit; non-experts and tied head 4-bit; compacted
  storage with per-tensor index lists; bit-packed + zstd.
  - shards `1,654,007,034 B`; tree `1,658,795,814 B`
  - tarball `artifact_sp.tgz`, `1,641,590,590 B`, sha256
    `f39485acb2d82b4b15b727f1952b41472770ab7ddcd38f735413ccef1383e683`
- **Verbatim results** in `results/`: `artifacts_sparse_exam.json` (full per-item artifact output),
  `base.json`, `rule2_investigation.md`, `sparse_artifact.md`, `attribution.md`.
- **Method + builder**: `src/build_sparse.py`, `src/infer.py` (four storage layouts), `qpack.py`.
- **CLIs**: `answer.py` verified end-to-end on the new artifact (real calls with arguments);
  `feedback.py` unchanged.
- **Docs**: `PROOF.md`, `SUBMISSION_ISSUE.md`, `PROTOCOL.md`, `AGENTS.md`.
- **Git**: nothing pushed. Repo at upstream `645d161`; work untracked locally.

## Measured verdicts

| rule | result |
|---|---|
| 1 size | **PASS** 9.92% shards / 9.945% tree |
| 2 fidelity | **FAIL** retention 69.1% (single 93.4, multiple 91.1, parallel 53.2, abstain 50.4) |
| 3 exam | **PASS on counts** 2,040 items, 400/400/440/800; 840 from unseen prefix families |
| 4 no trained parts | **PASS** |
| 5 feedback teaches | **FAIL** repairs annotated items, no transfer |
| 6 controls | **FAIL** real 99 = shuffled 99 |
| 7 real job | **PASS** 397/400 single items emit a real call |
| 8 headroom | **PASS** base 55.6% |
| 9 spirit | **PASS on disclosure** |

## What changed today

The first artifact (expert pruning + 2-bit) emitted **zero** tool calls in 2,040 items. Replacing
expert pruning with **activation-ranked dimension sparsity inside every expert** restored the
behaviour: 397/400 single-call items now emit parseable calls, retention went 42.5% → 69.1%, and
two of four kinds are above 90%.

## What remains unreachable and why

- Rule 2 needs 98%; the best task measured at this size (binary sentiment) retains 86.7%, and 89%
  of this model's parameters are expert weights that 10% cannot buy at usable precision.
- Parallel multi-call (53.2%) and abstention (50.4%) are the two weak behaviours; balancing the
  calibration across both was measured and was worse on both, so it was not kept.
- Rules 5–6 fail because channel-pruning feedback repairs annotated items without transferring.
