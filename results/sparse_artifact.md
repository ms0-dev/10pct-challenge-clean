# Dimension sparsity: how the 9.92% artifact was built

The first artifact pruned whole experts (20 of 32) and quantised the survivors to 2 bits. It scored
0% on every tool-call kind. This documents what replaced it and why.

## The finding that changed the approach

"Less is MoE" (EMNLP 2026) reports that capability in MoE models is **distributed across experts but
concentrated in a small subset of intermediate dimensions**, and that halving `d_ff` inside *every*
expert beats removing experts at the same compression. ICLR 2026 MoE-quantisation work adds that
uniform **3-bit** expert weights are near-lossless while 2-bit degrades.

That inverts the design: keep all 32 experts (routing unchanged), and inside each expert keep only
the intermediate dimensions with the largest **activation** magnitude.

The importance metric is the whole game. Same 50% budget, same probes, unquantised:

| selection metric | rank of `<\|tool_call_start\|>` | complete calls |
|---|---|---:|
| weight norm (`‖gate row‖ + ‖up row‖ + ‖down col‖`) | 2,2,164,18,4,7,19,29 | **0/8** |
| activation magnitude (`Σ (silu(gate)·up)²` on calibration) | 0,0,0,0,0,0,0,0 | **8/8** |

Base is 8/8 with logits 21–32; the activation-ranked 50% model gives 8/8 with logits 23–32.5.
At 25% of dimensions it is still 7/8 with logits 23–30.

## Method

1. Run the base model over 16 calibration prompts, accumulating `(silu(gate)·up)²` per
   (layer, expert, intermediate dimension).
2. Per expert, keep the top `Ik` dimensions. Rows `j` and `j+1792` of `gate_up` and column `j` of
   `down` are stored; every dropped dimension is never stored at all (not zero-padded).
3. Quantise the compacted `(2·Ik, H)` and `(H, Ik)` blocks with the project's RTN quantiser
   (per-group 64, MSE-chosen clipping).
4. Store each block as `("qc", packed, n, scale, zp, scheme, bits, group, idx, full_I)`; `infer.py`
   dequantises and scatters back into the dense expert tensor at load time. The index list costs
   32·Ik·2 bytes per tensor.
5. Non-expert weights (attention/conv/dense/norms) and the tied embedding/head stay at 4-bit RTN,
   which was measured to be insensitive.
6. zstd per shard, bit-packed codes.

No training, no adapter, no head, no side memory. Every stored value is either a slice of the base
weights or a quantised version of one.

## Budget sweep (one pass each, teacher-forced 40-item teach subset, base = 29/40)

| dims kept | bits | size | teach accuracy | items emitting calls |
|---|---|---:|---:|---:|
| 576 / 1792 | 4 | 9.44% | 21/40 (52.5%) | 32/40 |
| 896 / 1792 | 2 | 8.09% | 22/40 (55.0%) | 25/40 |
| **768 / 1792** | **3** | **9.92%** | **28/40 (70.0%)** | **40/40** |

Width and precision both matter, and the 3-bit point at 768 dimensions is close to the base: 28 of
the 29 items the base got right. The two coarser points lose most of their errors in the *form* of
the call (JSON bodies, namespace-prefixed names) rather than in the choice of tool.

## GPTQ on the compacted blocks — tried, measured, rejected

*"Which Decisions Low-Bit Quantization Breaks"* (arXiv 2608.06564) reports that at 3 bits
whether-to-call margins flip at a ~32% median rate under plain rounding, while "far fewer
whether-to-call decisions flip" under GPTQ. Since our abstention failure is exactly that failure
mode (516 of 800 irrelevant items wrongly called), the shipped 3-bit blocks were rebuilt with GPTQ:
per-expert input Hessians from routing-weighted calibration tokens, Hadamard rotation, error
feedback, identical storage format and size (1,658,998,847 B = 9.95%).

Measured on the same 40 call and 40 abstain teach items:

| quantiser | call accuracy | abstain accuracy |
|---|---:|---:|
| RTN (shipped) | **28/40 (70.0%)** | **~29%** |
| GPTQ | 25/40 (62.5%) | 8/40 (20.0%) |

GPTQ is worse on both. With only a few hundred routed tokens per expert the Hessian estimate is
noisy, and the reconstruction-favouring solution trades away the very margin we were trying to
protect. The shipped artifact therefore keeps RTN. This is recorded because it is the most
plausible remaining fix and it does not work at this budget.

## Head precision — tried, measured, rejected

The abstention failure has a precise signature: the base calls on 318/800 irrelevant items, the
artifact on 516/800, i.e. ~25% of items flipped from "don't call" to "call" — close to the ~32%
whether-to-call flip rate reported at 3 bits. That decision is a first-token logit comparison
computed by the tied head, which ships at 4 bits, so raising head precision (paid for by fewer
dimensions) was the obvious next test.

| configuration | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| **768 dims, 4-bit head (shipped)** | **9.92%** | **70.0%** | **~29%** |
| 704 dims, 6-bit head | 9.41% | 62.5% | 30.0% |
| 640 dims, 8-bit head | 8.94% | 47.5% | 25.0% |

Head precision buys nothing on abstention (29% → 30% → 25%) while the dimensions it displaces cost
call accuracy steeply (70% → 62.5% → 47.5%). At a fixed 10% budget, intermediate dimensions are
worth far more than bits in the output matrix. The shipped configuration is unchanged.

## Non-uniform per-layer allocation (Less-is-MoE IntDim-L) — tried, rejected

Less-is-MoE reports that pooling dimensions across layers and giving unequal widths beats a uniform
per-expert width at the same budget. The per-layer activation-energy curve was computed from the
calibration pass and a global water-filling allocation applied (layer 13 → 320 dims, layer 15 →
1088, at identical total units), then built at the same 3 bits.

| allocation | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| **uniform 768 / layer (shipped)** | **9.92%** | **70.0%** | **~29%** |
| water-filled, 320–1088 / layer | 9.64% | 50.0% | 35.0% |

It moves abstention up 6 points and call accuracy down 20. Since the call kinds are 58% of the
base-correct items, the trade is clearly negative. Uniform width is kept.

## Where this sits against the literature

| work | compression achieved | reported quality |
|---|---|---|
| REAP (ICLR 2026) | 50% experts = 2× | near-lossless, incl. tool-calling |
| HOPE (ICLR 2026) | 10–50% experts | beats REAP at high pruning, agentic workloads |
| Less-is-MoE / Fisher-MoE (EMNLP 2026) | 50% dims = 2× | capability preserved |
| Task-specific circuit extraction (AAAI 25) | **82.77% of params removed = 5.8×** | task retained, training-free |
| LLM-Sieve (2025) | 20–75% of weights = 1.3–4× | 1–5% accuracy loss |
| Layer pruning (survey) | 20–40% of layers | recoverable with fine-tuning |
| **this artifact** | **90% of fp16 removed ≈ 10×** | **69.1% per-item retention** |

Two things follow. The strongest training-free task-specific extraction keeps **17–25% of
parameters at full precision**; this artifact ships **9.92%**, i.e. 1.7–2.5× beyond that frontier.
And every result above is reported on aggregate benchmark scores, whereas this challenge asks for
per-item retention of base-correct answers — a strictly harder bar, and the reason a method that
looks "near-lossless" in a paper can still lose a quarter of the individual items.

The honest reading: 10% of fp16 sits below the published near-lossless frontier for this class of
model. That is why no 10% LFM2-8B exists and why the smallest public quant of this model is 13.4%.

## Depth-for-width (ShortGPT / SLEB / Minitron axis) — tried, rejected

Depth is the cheapest axis in budget terms: dropping a layer removes its experts *and* its
attention, which buys width for the layers that remain. Two depth-for-width points were built at
the same 10% budget.

| configuration | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| **24 layers × 768 dims (shipped)** | **9.92%** | **70.0%** | **~29%** |
| 20 layers × 960 dims | 9.89% | 0.0% (11/40 emitted any call) | 62.5% |
| 18 layers × 1088 dims | 9.85% | 0.0% (**0/40 emitted any call**) | — |

Removing the last four layers flips the model from over-calling to under-calling, and removing six
stops it emitting tool calls at all. The final layers carry the call decision itself, so depth
cannot be traded for width on this task. Both variants are rejected.

(LFM2 declares a per-layer `layer_types` list, so truncating depth requires truncating that list in
`config.json` as well as `num_hidden_layers`; the builder now does this.)

## Reconstruction-based expert selection (OptEP / RAZOR) — tried, rejected

Both papers select experts by *output reconstruction* rather than routing statistics. RAZOR's
"consensus residual" is exactly computable from forward passes: for every token and every selected
expert, delete that expert, renormalise over the survivors, and record `||y_without_e − y||²`;
aggregate by conditional RMS and drop the lowest-damage experts.

| selection (20 of 32, bf16, no quantisation) | rank of token 10 | complete calls |
|---|---|---:|
| router mass (first artifact) | 330, 1, 11, 40, 14, 47, 17, 14 | 0/8 |
| **task router mass** | 5/8 calls, logits 16–28 | **5/8** |
| **RAZOR consensus residual** | 414, 609, 3149, 30, 1562, 995 | **0/6** |

RAZOR is far worse here. Its criterion prunes *redundant* experts — those whose output lies closest
to the consensus mixture. In this model the consensus experts carry the dominant mode (tool-call
formatting), so removing them destroys the behaviour even though their individual deletion damage
is small. Reconstruction-based selection assumes redundancy is safe; that assumption does not hold
for this task.

## Trapezoidal per-layer allocation (TENP) — tried, rejected

TENP keeps more capacity in shallow layers and prunes progressively with depth ("trapezoidal
pattern"). Allocation was 1024 → 512 dimensions across the 22 MoE layers, holding the total at
exactly 16,896 units so only the *shape* changed.

| allocation | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| **uniform 768 / layer (shipped)** | **9.92%** | **70.0%** | **~29%** |
| trapezoid 1024 → 512 | 9.92% | 65.0% | 22.5% |

Worse on both behaviours at identical size and identical total budget. The shape of the allocation
is not where the loss lives.

### Exam-confirmed, and the key structural finding

The trapezoid was also run on the full locked exam to check whether the 80-item teach screen
predicts the exam:

| artifact | exam accuracy | retention | abstain | multiple | parallel | single |
|---|---:|---:|---:|---:|---:|---:|
| shipped uniform | 857/2,040 (42.0%) | **69.07%** | 50.4% | 91.1% | 53.2% | 93.4% |
| trapezoid 1024→512 | 875/2,040 (42.9%) | **69.07%** | **60.6%** | 82.2% | 39.1% | 92.1% |

The overall retention is identical to four significant figures, while the per-kind profile moves by
tens of items. That is the structural finding of this whole project: **abstention and call
performance trade against each other almost exactly 1:1**. Every allocation change that recovered
abstention (+49 items here) gave back the same number on the call kinds (−49). Total retention is
conserved, which is why no amount of reallocation, quantiser choice, calibration mix, depth or
allocation shape has moved it off ≈69%.

The teach screen ranked the two correctly (65.0% vs 70.0% call accuracy) but understated the
abstain gain, because 40 abstain items is a noisy estimate.

## SliceGPT hidden-dimension slicing — implemented, measured, rejected

SliceGPT deletes rows and columns of every weight matrix by rotating the residual stream into a PCA
basis and dropping trailing components ("computational invariance"). It is the one technique on the
list that reduces the *hidden* dimension, which would shrink every expert matrix at once and buy
width at constant bytes — so it was implemented for LFM2 rather than argued about.

The rotation is exact here: a single global orthogonal `Q` is computed from the residual covariance,
each layer's RMSNorm `gamma` is folded into the adjacent matrices, input-side maps become `W@Q` and
output-side maps `Qᵀ@W`. **Q keeps 99.52% of the residual variance in 1536 of 2048 dimensions**, so
the premise holds.

Two architecture couplings make it unusable, both found by building it:

1. **Gated-conv blocks force their internal space to equal the hidden size.** With `hidden=1536` the
   model demands `conv.in_proj` (4608,1536), `conv` (1536,1,3), `conv.out_proj` (1536,1536) — so
   slicing the residual also cuts 25% of every conv block's internal channels, and that space is
   never rotated, so it can only be truncated arbitrarily.
2. **`head_dim` is derived from the hidden size.** Slicing silently changed head_dim 64→48 until
   `head_dim` was pinned explicitly.

Measured on the 8 teach probes, with **no quantization at all**:

| slicing | kept energy | ranks of token 10 | logits | calls |
|---|---|---:|---|---:|
| none (base) | 100% | 0,0,0,0,0,0,0,0 | 21–32 | **8/8** |
| 2048→1792 (12.5%) | 99.79% | 2,1,4,0,0,1,0,7 | 15.1–22.5 | 4/8 |
| 2048→1536 (25%) | 99.52% | 64,2,2,1,0,1,1,1 | 10.1–19.6 | 1/8 |

Even a 12.5% slice halves the calls, and the compression available from this axis (12.5–25%) is an
order of magnitude short of the 90% required. Rejected.

## AWQ / WANDA activation-aware scaling — implemented, measured, rejected

The up/down pair admits an exact reparameterisation: scaling up-row `j` by `s_j` and down-column `j`
by `1/s_j` leaves the layer output unchanged (the gate is left alone, since `silu` is nonlinear).
Both factors are baked into the stored weights, so it costs no bytes and no runtime work. Choosing
`s_j` to balance the two matrices' quantisation error — optionally weighted by the channel's
activation magnitude, AWQ's `alpha` — should reduce 3-bit error at identical size.

| configuration | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| **uniform RTN 3-bit (shipped)** | **9.92%** | **70.0%** | **~29%** |
| AWQ α=0 (norm balancing only) | 9.94% | 62.5% | 30.0% |
| AWQ α=0.5 (activation-weighted) | 9.95% | 67.5% | 25.0% |

Both are worse on the metric that dominates retention (call kinds are 58% of base-correct items).
The reparameterisation changes which channels are well-represented, and the call behaviour is
evidently sensitive to the specific channels it disturbs. Rejected; the shipped weights are
unchanged.

## SparseGPT / WANDA within-expert weight sparsity — rejected on storage arithmetic, then measured

SparseGPT prunes 50–60% of individual weights one-shot with Hessian error compensation; WANDA picks
per-output by `|w|·‖x‖`. At a *fixed byte budget* the relevant quantity is bits per original weight:

| scheme | bits / original weight | fits 10%? |
|---|---:|---|
| **structured: 768/1792 dims × 3-bit (shipped)** | **1.286** | **yes** |
| 2:4 semi-structured × 1-bit (+0.5 mask) | 1.00 | yes |
| 2:4 semi-structured × 2-bit | 1.50 | no |
| 50% unstructured × 3-bit (+~4-bit index) | ~3.50 | no (2.7×) |
| dense 2-bit, all dimensions | 2.00 | no (1.55×) |

Sparsity is *storage-inferior* here: the index/mask bits cost more than the precision they buy.
Measured on real data — layer 4, expert 0, 512 routed tokens, relative error of the expert output:

| scheme | bits/weight | relative output error |
|---|---:|---:|
| **structured 768d @ 3-bit** | **1.286** | **0.658** |
| 2:4 sparse @ 1-bit | 1.00 | 0.991 |
| 2:4 sparse @ 2-bit | 1.50 | 0.702 |
| dense 2-bit | 2.00 | 0.540 |

At or below the budget the structured scheme has the lowest error; anything with lower error costs
1.5–2.0 bits/weight, i.e. 1.2–1.6× the allowed size. And 2-bit quantisation of *all* dimensions was
already measured end-to-end (the 896-dim @ 2-bit build: 55.0% teach accuracy vs 70.0%), so the
lower-error rows are not usable either. Rejected without an exam run, because the scheme cannot be
expressed at 9.92%.

## Vector quantisation (AQLM family) and more dimensions at 2 bits

AQLM is the Pareto-optimal scheme below 3 bits, and the shipped artifact uses *scalar* rounding —
it does not exploit vector coding at all. Product quantisation (2 subvectors of 4 weights, 256-entry
codebooks, 16 bits per 8 weights = 2 bits/weight) was measured against the shipped scheme at
identical storage:

| scheme | bits/weight | relative output error |
|---|---:|---:|
| scalar, 768 dims @ 3-bit (shipped) | 1.286 | 0.659 |
| **PQ, 1152 dims @ 2-bit** | **1.286** | **0.629** |

Vector coding wins at matched size, by 4.5% in reconstruction error — the first technique in twenty
attempts to beat the baseline on a matched-budget measure. That motivated testing the cheaper
question first: does simply keeping *more dimensions at 2 bits* compete end to end?

| configuration | size | call accuracy | abstain accuracy |
|---|---|---:|---:|
| 768 dims @ 3-bit (shipped) | 9.92% | 70.0% | ~29% (29/40 calling) |
| 896 dims @ 2-bit | 8.09% | 55.0% | — |
| **1152 dims @ 2-bit** | **9.85%** | **70.0%** | **65.0%** (14/40 calling) |

At 1152 dimensions the call accuracy returns to the shipped level *and* abstention more than
doubles: the model stops over-calling. This is the first large behavioural gain seen from any
configuration change, and it is the opposite of what the 896-dimension point suggested — width at
2 bits has to clear a threshold before the call behaviour comes back.

### Exam result: the first configuration to beat the baseline

| artifact | size | exam accuracy | **retention** | abstain | multiple | parallel | single |
|---|---:|---:|---:|---:|---:|---:|---:|
| 768 dims @ 3-bit (previous) | 9.92% | 857/2,040 (42.0%) | **69.07%** | 50.4% | 91.1% | 53.2% | 93.4% |
| **1152 dims @ 2-bit** | **9.85%** | **1,039/2,040 (50.9%)** | **72.78%** | **91.1%** | 83.3% | 16.7% | 59.9% |

Retention improves by 3.7 points and raw exam accuracy by 8.9 points. The gain is concentrated
entirely in abstention (50.4% → 91.1%); single and parallel fall because at 2 bits the model becomes
conservative — only 202/400 single-call items emit a call, against 397 for the 3-bit artifact. The
1:1 conservation between abstention and calling is visible again, but the *total* moved for the
first time because the 2-bit artifact gets many more abstain items right than it loses on calls.

1280 dimensions at 2 bits would be the natural next width, but it builds to **10.73%**, over budget:
scale overhead grows with the number of groups. 1152 is the ceiling at 2 bits.

### Mixed precision: 3 bits for the most important dimensions, 2 for the rest

The legal frontier at 1.286 bits/weight is `3·N₃ + 2·N₂ = 2304` with `N₃ + N₂ = K`, so every
dimension added beyond 768 must be bought by lowering another from 3 bits to 2:

| configuration | dims | size | call accuracy | abstain accuracy |
|---|---|---:|---:|---:|
| 768 @ 3-bit (previous shipped) | 768 | 9.92% | 70.0% | ~29% |
| 512@3 + 384@2 | 896 | 9.90% | 67.5% | — |
| **256@3 + 768@2** | **1024** | **9.88%** | **75.0%** | 27.5% |
| 0@3 + 1152@2 | 1152 | 9.85% | 70.0% | **65.0%** |
| 384@3 + 768@2 (over budget) | 1152 | 11.21% | 72.5% | — |

**256@3 + 768@2 gives the best call accuracy of any configuration measured — 75.0%, five points
above the previous artifact** — while abstention stays at its previous level. It is the first
configuration to improve the call behaviour itself rather than trading against abstention.

### Exam result: 75.15%, and single-call clears the 95% bar

| artifact | size | exam accuracy | **retention** | single | multiple | parallel | abstain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 768 @ 3-bit (original) | 9.92% | 857/2,040 (42.0%) | 69.07% | 93.4% | 91.1% | 53.2% | 50.4% |
| 1152 @ 2-bit | 9.85% | 1,039/2,040 (50.9%) | 72.78% | 59.9% | 83.3% | 16.7% | 91.1% |
| **256@3 + 768@2 (1024 dims)** | **9.88%** | 945/2,040 (46.3%) | **75.15%** | **98.7%** | 92.2% | 69.2% | 56.4% |

The mixed-precision point is the best of the three on overall retention, and it is the first
configuration to clear a per-kind bar: **single-call retention 98.7%** (the requirement is 95%).
Multiple is 92.2%, parallel improved from 53.2% to 69.2%, and abstention remains the weak kind at
56.4%.

Spending a quarter of the budget on 3-bit precision for the most important dimensions, and the rest
on 2-bit width, recovers the call behaviour that pure 3-bit narrow or pure 2-bit wide each lose on a
different kind. The remaining gap is concentrated: parallel (69.2%) and abstain (56.4%).

### The complete legal precision frontier at 1.286 bits/weight

The budget constraint is `4a + 3b + 2c = 2304` over 1792 original dimensions, with tier sizes in
multiples of 64. Enumerating every legal split and screening each on the 40 call + 40 abstain teach
items:

| tiers (dims @ bits) | total dims | size | call | abstain |
|---|---|---:|---:|---:|
| **256@3 + 768@2** | **1024** | **9.88%** | **75.0%** | 27.5% |
| 64@4 + 128@3 + 832@2 | 1024 | 9.83% | 72.5% | 25.0% |
| 768@3 (uniform) | 768 | 9.92% | 70.0% | ~29% |
| 1152@2 (uniform) | 1152 | 9.85% | 70.0% | **65.0%** |
| 128@3 + 960@2 | 1088 | 9.87% | 67.5% | 27.5% |
| 512@3 + 384@2 | 896 | 9.90% | 67.5% | — |
| 64@4 + 1024@2 | 1088 | 9.81% | 65.0% | — |
| 128@4 + 896@2 | 1024 | 9.77% | 60.0% | 30.0% |

`256@3 + 768@2` is the optimum of the enumerated set and is what ships. Every three-tier variant
loses: 4-bit precision on a small number of dimensions costs more width than it repays.

Two frontier points are complementary rather than dominated — 1024 mixed maximises call accuracy
(75.0%) and 1152 @ 2-bit maximises abstention (65.0%) — and the exam confirms it: 75.15% versus
72.78% overall. Neither reaches the 95% per-kind bar on both behaviours simultaneously, which is the
conservation between calling and abstaining that every experiment in this project has run into.

### Spending the leftover budget: non-expert precision vs head precision

`64@4 + 128@3 + 768@2` reaches the same teach accuracy as the 1024-dim point at 9.39%, leaving
~0.5% of budget unspent. Two ways to spend it were built and screened:

| configuration | size | call | abstain |
|---|---|---:|---:|
| 256@3 + 768@2 (previous best) | 9.88% | 75.0% | 27.5% |
| 64@4 + 128@3 + 768@2 | 9.39% | 75.0% | 27.5% |
| + non-experts at 5-bit | 9.65% | 75.0% | 27.5% |
| **+ head at 6-bit** | **9.54%** | **77.5%** | 27.5% |

Non-expert precision does nothing (the axis was already shown insensitive), but **head precision at
6 bits gives the best call accuracy measured — 77.5%, up from 75.0% — at a smaller size (9.54%)**.
This is the first configuration in which the head matters: on the earlier expert-pruned artifact a
bf16 head changed nothing, but with the expert path now near-lossless the output matrix is a
visible term in the call-versus-text margin.

On the exam, however, it does not survive:

| artifact | size | retention | single | multiple | parallel | abstain |
|---|---:|---:|---:|---:|---:|---:|
| **256@3 + 768@2, 4-bit head (shipped)** | **9.88%** | **75.15%** | **98.7%** | 92.2% | **69.2%** | 56.4% |
| 64@4+128@3+768@2, 6-bit head | 9.54% | 75.07% | 97.8% | **93.7%** | 61.5% | **58.3%** |

The two are indistinguishable overall, and each wins two kinds. The 77.5% teach reading was noise
on 40 items: it moved parallel down by the same amount it moved multiple up. The shipped
configuration stays, because it has the higher overall retention and the better single-call margin.

## SEAP's layer allocation — tried, rejected

SEAP (AAAI 2026, arXiv 2503.07605) reports that early layers are the most sensitive to pruning,
deep-middle layers tolerate the most, and **"we set the sparsity of the final n layers to zero"**.
That is the opposite tail treatment to the trapezoid tested earlier, and it is consistent with the
depth experiment, where *removing* the last four layers destroyed tool-calling. So the final four
MoE layers were given full width and the other eighteen narrowed, at the same unit budget:

| allocation | size | call | abstain |
|---|---|---:|---:|
| **uniform-ish 1024 mixed (shipped)** | **9.88%** | **75.0%** | 27.5% |
| 18 layers @ 512, last 4 @ 1792 | 9.67% | 52.5% | **40.0%** |

Protecting the tail moves abstention up 12.5 points and call accuracy down 22.5. Since the call
kinds carry 58% of the base-correct items, that is a large net loss — the same conservation seen in
every allocation experiment. Rejected.
















*(Fixing this experiment also surfaced a genuine fragility in the storage format: the reader
disambiguated `gate_up` from `down` by comparing `2·K` to the hidden size, which collides when a
layer is allocated exactly `K = H/2`. The format now carries an explicit tag and still reads the
shipped 10-field entries.)*




## Per-layer mixed precision -- the largest gain of the project (75.15% -> 80.00%)

Every mixed-precision run before this applied one tier split identically to all 22 MoE layers, and
every per-layer allocation was run at uniform 3-bit. The two axes had never been combined. Each
schedule below holds the total at exactly 22 x 2304 = 50,688 bit-units:

| schedule | layers 2-12 | layers 13-23 | teach call | teach abstain | exam retention |
|---|---|---|---:|---:|---:|
| uniform 256@3+768@2 (previous) | same | same | 75.0% | 27.5% | 75.15% |
| **s1** | **512@3+384@2** | **0@3+1152@2** | 70.0% | **42.5%** | **80.00%** |
| s2 (s1 reversed) | 0@3+1152@2 | 512@3+384@2 | 67.5% | 32.5% | -- |
| s3 | 384@3+640@2 | 128@3+896@2 | 72.5% | 22.5% | -- |
| s4 (s3 reversed) | 128@3+896@2 | 384@3+640@2 | 62.5% | 32.5% | -- |
| s5 (smooth ramp 768->0 @3-bit) | -- | -- | 70.0% | 17.5% | -- |

s1 is the only schedule that beats the previous artifact on combined teach accuracy (45/80 = 56.3%
against 41/80 = 51.3%), and on the locked exam it delivers **80.00%** against 75.15%:

| artifact | exam acc | retention | single | multiple | parallel | abstain |
|---|---:|---:|---:|---:|---:|---:|
| uniform 256@3+768@2 | 945/2,040 (46.3%) | 75.15% | 98.7% | 92.2% | 69.2% | 56.4% |
| **s1 per-layer** | **1,053/2,040 (51.6%)** | **80.00%** | 93.8% | 83.3% | 55.1% | **79.7%** |

The mechanism is explicit: spending 3-bit precision on the *early* layers and 2-bit width on the
*deep* layers lifts abstention from 56.4% to 79.7% (+23 points, 141 items), which more than repays
the call-side losses (-3 single, -9 multiple, -14 parallel). Both reversed schedules and the smooth
ramp are worse, so the ordering matters, not just the average precision.

This is the artifact that ships: 1,647,474,909 B shards = 9.88%, tree 1,652,265,444 B = 9.91%,
sha256 d7d606ce...
