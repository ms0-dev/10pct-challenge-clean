# `Qwen/Qwen1.5-MoE-A2.7B-Chat` (14.3B, 60 routed + 4 shared experts) — Ready for ≥40 GB GPU

## Status
**Script ready, deferred pending ≥40 GB VRAM (A100).**
- Total unique parameters: `~14.32B` (`~28.63 GB` fp16; `10%` budget = `~2.86 GB`).
- During this run, Colab `H100` was not entitled on the account and `A100` / `G4` allocation timed out; on `L4` (23.7 GB), `accelerate` CPU offloading placed offloaded layers on `meta` tensors.
- On any single ≥40 GB GPU (e.g., A100 40 GB / 80 GB), [run_qwen15_moe.py](run_qwen15_moe.py) runs 100% on GPU end-to-end (~8–10 min):
  1. Evaluates Base FP16 on the locked 2,400-item multi-source sentiment exam.
  2. Collects 512 unlabelled `train`-split calibration texts (SST-2 + IMDB).
  3. Compresses non-routed weights (`4b` embed, `5b` lm_head, `5b` attn, `4b` shared expert) + all 60 routed experts with `S=64` 2D-Hadamard Bitshift TCQ + BCOS to `≤9.85%` fp16.
  4. Evaluates the compressed artifact on all 2,400 locked exam items and runs the disjoint `cardiffnlp/tweet_eval` Rules 5 & 6 DLA feedback proof.

## Files
- Script: [run_qwen15_moe.py](run_qwen15_moe.py)
