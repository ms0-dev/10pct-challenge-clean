# Component attribution for the rule-2 failure

Machine: boxd `tenpct-work`, CPU only (no GPU), torch 2.15.0+cpu, transformers 5.22.2.
Artifact: the shipped `artifact_E20` tree (9.68%). Code: the shipped `infer.py`/`qpack.py`.

Question: the artifact emits `<|tool_call_start|>` (token id 10) essentially never, while the base
emits it on 78% of the exam's call items. Which weight group destroys it?

Method: eight prompts from the locked teach set. For each, one forward pass, then the rank of token
10 in the 64k-vocabulary next-token distribution. Nothing is generated, so the measurement is
deterministic and cheap. Then the *true* weights from `LiquidAI/LFM2-8B-A1B` are copied into the
loaded artifact, one group at a time, and the same eight positions are re-read.

## Base vs shipped artifact

`attrib_base_probe.json` (base produced 8/8 real tool calls on these items):

| model | rank of token 10 | its logit |
|---|---|---|
| base bf16 | 0, 0, 0, 0, 0, 0, 0, 0 | 23.5, 29.6, 21.1, 25.8, 31.9, 28.1, 31.0, 27.1 |
| shipped artifact | 330, 1, 11, 40, 14, 47, 17, 14 | 5.75, 12.56, 11.31, 8.63, 10.88, 9.94, 11.0, 12.31 |

The base is never close to losing this decision; the artifact loses it by ~17 logits.

## Swapping true weights back in

`attrib_head_swap.json` and `attrib_nonexpert_swap.txt`:

| replaced with true bf16 | median rank | top-1 | logits |
|---|---:|---:|---|
| — (shipped) | 17 | 0/8 | 5.8 – 12.6 |
| tied embed + head (268 MB) | 18 | 0/8 | — |
| non-expert weights, 168 tensors, 1,175 MB | 24 | 0/8 | 7.1 – 11.9 |
| non-expert weights, 6-bit RTN | 33 | 0/8 | 7.8 – 12.7 |

Tied-matrix fidelity, shipped vs true: mean per-row cosine **0.99453**, min 0.98159, row 10
0.99533, relative Frobenius error 0.10043. Quantising the *true* head to 8/6/4 bits gives median
ranks 20/19/19, so the shipped 4-bit head is not an outlier either.

## Conclusion

Neither the output matrix nor the attention/conv/dense path carries the failure. What remains is
the 2-bit, 20-of-32 expert set, which holds ~7.4 B of the model's 8.2 B parameters and is the only
group the 10% budget constrains to ~2 bits (1,225 MB of the 1,615 MB shipped).

That also rules out the two re-allocations that were still on the table: raising the head to 6–8
bits, and raising the non-experts' precision. Both were tested directly and neither moves the
decision.
