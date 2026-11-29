import gc, time, torch
from transformers import AutoModelForCausalLM

for _v in ["model", "moes", "m", "gup", "dn", "reap_s", "act_s", "orig_biases", "reap_scores"]:
    if _v in globals():
        del globals()[_v]
gc.collect()
torch.cuda.empty_cache()
print("VRAM after cleanup:", round(torch.cuda.memory_allocated()/1e9, 2), "GB")

model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-8B-A1B", dtype=torch.bfloat16, device_map="cuda").eval()
print("Reloaded fresh BASE FP16!")
b_res = eval_model_on_tasks(model, "BASE FP16")

print("\n=== EXACT BASE-CORRECT RETENTION (BFCL-calibrated REAP-20 + 3-bit TCQ @ ~9.86% fp16) ===")
for tname, (_, items) in tasks.items():
    b = b_res[tname]
    q = q_res[tname]
    bc = sum(b)
    keep = sum(bi and qi for bi, qi in zip(b, q))
    print(f"\nTask: {tname} | Base={bc}/{len(b)} ({bc/len(b)*100:.1f}%) | RETENTION = {keep}/{bc} = {keep/max(1,bc)*100:.2f}%")
    classes = sorted(set(g for _, g in items))
    for cl in classes:
        idx = [i for i, (_, g) in enumerate(items) if g == cl]
        bc_c = sum(b[i] for i in idx)
        kp_c = sum(b[i] and q[i] for i in idx)
        print(f"  {cl:12s}: base={bc_c}/{len(idx)} ({bc_c/len(idx)*100:5.1f}%) | ret={kp_c}/{bc_c} = {kp_c/max(1,bc_c)*100:6.2f}%")
