# results/ — what each file is

Two artifacts were measured on the locked exam. Both are reported.

**Artifact A (superseded)** — 20 of 32 experts by router mass, 2-bit GPTQ, 4-bit rest.
It emitted **zero** tool calls in 2,040 items.

| file | contents |
|---|---|
| `base.json` | base bf16 per-item output on the locked exam (1,135/2,040) |
| `artifact.json` | artifact A per-item (800/2,040; every `pred` empty) |
| `retention.json` | artifact A retention (42.5%; the abstain share is spurious) |
| `results.json` | artifact A summary |
| `attribution.md` | why A failed: component attribution (head, non-experts, experts) |
| `attrib_head_swap.json` | true bf16 head swapped into A — no change |
| `attrib_base_probe.json` | base vs A, logit of `<\|tool_call_start\|>` |
| `rule2_investigation.md` | all five dead-end axes, with numbers |

**Artifact B (shipped)** — all 32 experts, top-768/1792 intermediate dimensions by activation,
3-bit; non-experts and tied head 4-bit; compacted storage. 9.92% / 9.945% tree.

| file | contents |
|---|---|
| `artifacts_sparse_exam.json` | B per-item output on the locked exam, with texts and audit |
| `retention_sparse.json` | B retention overall and per kind |
| `results_sparse.json` | B summary (size, accuracy, per-kind accuracy) |
| `sparse_artifact.md` | how B was built and the budget sweep behind it |

**Feedback**

| file | contents |
|---|---|
| `annotations_real.json`, `annotations_shuffled.json` | the annotation batches used for rules 5–6 |
| `teach_real.json`, `teach_shuffled.json` | locked teach-set results for the controls |
