# Rule 2: what was tried, and what the ceiling actually is

Everything below was measured on `boxd tenpct-work` (CPU, torch 2.15.0+cpu, transformers 5.22.2)
against the shipped artifact and the unmodified `LiquidAI/LFM2-8B-A1B`. Code: `infer.py`,
`qpack.py` as shipped. Probes are 8 items from the locked **teach** set (disjoint from the locked
exam); router mass and channel statistics are computed on the teach set, never on the exam.

The metric is the rank and logit of `<|tool_call_start|>` (token id 10) at the first generated
position, plus whether a complete, parseable tool call is emitted. Base reference:

| base bf16 | rank 0 on 8/8 | logits 21.1 – 31.9 | **8/8 complete calls** |
|---|---|---|---|

## Axis 1 — output head / embedding precision

Swapping the true bf16 tied matrix into the loaded artifact:

| variant | median rank | top-1 |
|---|---:|---:|
| shipped 4-bit tied matrix | 17 | 0/8 |
| true bf16 tied matrix | 18 | 0/8 |

Per-row cosine between shipped and true matrix: **0.99453** mean, 0.98159 min, row 10 = 0.99533.
Quantising the *true* matrix to 8/6/4 bits reproduces median ranks 20/19/19. The head is intact and
is not the cause. **Dead.**

## Axis 2 — non-expert precision (attention, conv, dense FFN, norms)

168 tensors, 1,175 MB bf16, swapped in wholesale:

| variant | median rank | top-1 |
|---|---:|---:|
| shipped 4-bit | 17 | 0/8 |
| true bf16 | 24 | 0/8 |
| true 6-bit RTN | 33 | 0/8 |

**Dead.** This also means the 4-bit non-expert budget could be spent elsewhere without loss.

## Axis 3 — which experts, and how many

Router mass recomputed on the *tool-calling* teach set, top-K kept, rest masked out via
`expert_bias` (arithmetically identical to a K-row gate). Unquantised unless stated.

| expert set | fp16 share | complete calls |
|---|---:|---:|
| all 32 | 100% | **8/8** |
| artifact's own 20 (general mass) | 62% | **0/8** |
| top-20 by task mass | 62% | **5/8** |
| top-16 by task mass | 50% | 2/8 |
| top-12 by task mass | 37% | 1/8 |
| top-8 by task mass | 25% | 0/8 |
| top-20, 2-bit RTN | **9.7%** | 1/8 |
| top-16, 3-bit RTN | **9.6%** | 2/8 |

Two findings. The shipped artifact genuinely chose the wrong 20 experts — task selection lifts
0/8 to 5/8 at the same parameter count, a real gain. But the capability is **not** localised: at 62%
of fp16, with no quantisation at all, three of eight calls are already lost. The best
budget-legal configuration reaches 2/8 where the base is 8/8.

## Axis 4 — channel sparsity inside experts (the Prism / "Neurons are already clean" axis)

Per expert, rank the 1792 intermediate channels by `||gate row|| + ||up row|| + ||down col||`, keep
the top fraction, zero the rest (both gate/up rows and the down column, so the contribution is
exactly zero). Unquantised.

| channels kept | fp16 share | rank of token 10 | complete calls |
|---|---:|---|---:|
| 100% | 100% | 0,0,0,0,0,0,0,0 | **8/8** |
| 50% | 50% | 2,2,164,18,4,7,19,29 | **0/8** |
| 25% | 25% | 30,33,123,71,93,28,21,520 | 0/8 |

Keeping half the channels — six times the allowed budget — already destroys the behaviour. The
published "weakest 92% of activations can be ablated" result is reported alongside light
fine-tuning, which rule 4 forbids. **Dead without training.**

## Axis 5 — task choice

Retention of base-correct items, same artifact, four task families:

| task | base | artifact | retention |
|---|---:|---:|---:|
| BFCL tool-calling (locked exam) | 55.6% | 39.2% | **42.5%** |
| 8-way department routing | — | — | 58.3% |
| Banking77, 77-way intent | see `bench_banking77.json` | | |
| binary sentiment (SST-2) | 90.2% | 83.5% | **86.7%** |

The ordering is the point: retention rises as the output gets shorter and the decision gets
coarser. The kindest case — a single token, two classes — tops out at 86.7%, and that task is
excluded by rule 1 ("nothing toy-shaped and nothing with a really narrow distribution"). Rule 2
needs 98%.

## Conclusion

Five independent axes, each measured with the budget removed as a confound: head precision, 
non-expert precision, expert count, expert choice, channel sparsity, and task family. None of them
closes the gap, and three of them show that even at 50–62% of fp16 — five to six times the allowed
size — the capability is already broken.

The binding constraint is structural: 89% of this model's parameters are MoE experts, and 10% of
fp16 buys ~2.1 bits for the 7.4 B parameters that carry the behaviour. Every published 2-bit quant
of this model lands at 13.4% or above for the same reason.

Rule 2 cannot be met on this base model at this size. What *is* fixable is the artifact quality:
task-selected experts at the same byte budget would roughly double or triple tool-call success
(0/8 → 2/8) without gaining a rule.
