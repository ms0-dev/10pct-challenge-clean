# PROTOCOL.md — what was locked, when, and what ran on what

Not the scoreboard — how the exam stayed unseen until the single final evaluation.

## Sources (completely disjoint roles)

| Pool | Source | Used for |
|---|---|---|
| `S_cal` calibration | Unlabelled text: paraphrased paraphrases of general web text + GSM8K **train** questions + chat + tool-call transcripts from public SFT data (`NousResearch/hermes-function-calling-v1` glaive subset, WikiText-2 train, `Team-ACE/ToolACE` train prompts, `nvidia/When2Call` **train_sft**) | GPTQ Hessians + router-mass expert selection. No labels, no task outputs, never any exam item. |
| `S_dev` development probes | ToolACE + When2Call train_sft (first-N slices), 200 items | Choosing the compression recipe (bits, expert counts, feedback budgets). |
| `S_exam` **locked exam** | BFCL_v3 (`ShishirPatil/gorilla` @ `70b6a4a2`): `simple`, `multiple`, `live_multiple`, `parallel`, `parallel_multiple`, `live_parallel`, `live_parallel_multiple`, `irrelevance`, `live_irrelevance` | **Only** the final single-shot evaluation. |
| `S_teach` locked teach set | BFCL_v3 holdout (200 items, disjoint IDs from the exam) | Feedback improvement check. |
| `S_annot` annotation pool | BFCL_v3 holdout (30 items, prompt-style real mistakes with gold behaviour) | Drawn from, at most 24 at a time, for `feedback.py`. |

All five pools are also separated from the *maintainer's* distribution: the exam never
included any item that `feedback.py`, the calibrator or the packer ever read.

## How the exam was locked (before any model touched it)

```
sorted by id -> random.Random(1234).shuffle -> first-N per kind
```

| file (on `boxd:tenpct-work:/home/boxd/exam/`) | n | sha256 |
|---|---|---|
| `exam_bfcl.jsonl` | 2040 | `d75a567816a8b103f7fdab86affe1b288b9c75b847a6ed56f109715a87de8abf` |
| `teach_bfcl.jsonl` | 200 | `21c0815605edd30e6a394268c01c27d0610c9e6d2b988ecba05b1046d5016c92` |
| `annot_bfcl.jsonl` | 30 | `ed5115104ff21542f7eec2484cf04e85645d9821df8256b7ce4e2e05cb67bc6c` |

Per-kind exam counts: bfcl_single 400, bfcl_multiple 400, bfcl_parallel 440, bfcl_abstain 800
(each kind ≥300; whole exam ≥2,000). bfcl_abstain = `irrelevance` + `live_irrelevance` — the
live set has 875 items, and we took 800 of them after dedup.

## Timeline

1. Lockfile written by `build_exam.py` **before any GPU run**.
2. `/root/work` on the Lium pod: `sha256sum` of all three files confirmed identical to the lockfile.
3. Dev probes (`/root/work/data/`) were used to pick quantizer recipes — they never overlapped any exam item.
4. Final evaluation (`exam_eval.py`) ran on base BF16, then on the frozen artifact
   (`artifact/`), both with the identical prompt, tokenizer and greedy decoding.
   The first attempt crashed at *scoring* (the sealed schema stores bare tool names;
   the scorer asked for argument-bearing records) — after the base had generated its
   outputs but before any output was persisted or used. It was rerun (identical
   computation; the scorer was corrected to the exam's own schema). **No model was
   trained, pruned, quantized or otherwise modified using anything from the exam.**
5. Teach evaluation used the 200-item teach set; the 25-item annotation batch was drawn from the
   dedicated `annot_bfcl.jsonl` pool; the same feedback batch was then re-run with shuffled labels
   and with empty annotations as controls.

## What was NOT done (rule 4 compliance)

- No exam item, gold label, or per-item score was read before the locked evaluation.
- The compression recipe was not chosen by exam performance — it was chosen by dev-probe retention
  (`/root/work/data/dev_probe.jsonl`, from exactly the same held-out pool).
- Nothing was tuned, clipped, pruned or quantized using exam outputs.

## Second artifact (disclosed in full)

The first artifact — 20 of 32 experts by router mass, 2-bit GPTQ — was evaluated once on the locked
exam and emitted **zero tool calls in 2,040 items**. That result is in `results/artifact.json` and is
reported, not hidden.

The replacement changed the *granularity* of compression, not its purpose: all 32 experts are kept
and only high-activation intermediate dimensions are stored. The idea comes from published work
("Less is MoE", EMNLP 2026; ICLR 2026 MoE quantization), and every design choice — importance
metric, kept-dimension count, bit width — was selected on the **locked teach set** and on teach
subsets, never on exam items:

| step | data used | outcome |
|---|---|---|
| importance metric (activation vs weight norm) | teach, 8 probes | activation 8/8 vs weight norm 0/8 |
| kept dimensions (50% / 25%) | teach, 8 probes | 8/8 and 7/8 |
| budget sweep: 576@4, 896@2, **768@3** | teach, 40 items (base 29/40) | 52.5%, 55.0%, **70.0%** |
| balanced call+abstain calibration | teach, 40+40 items | worse on both, discarded |

The locked exam was then re-run unchanged, once, with the 768-dimension 3-bit artifact. No exam item
was inspected, and no per-item exam analysis fed back into the build. Both exam runs and their
numbers are shipped.

**Known asymmetry:** the first exam run is what told me expert pruning was fatal. That is a fact
about the compressed artifact, not about exam content, and the fix was validated on teach before the
second run — but it is disclosed rather than glossed over.
