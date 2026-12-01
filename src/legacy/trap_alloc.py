"""trap_alloc.py -- TENP-style trapezoidal per-layer dimension allocation.

TENP keeps more capacity in shallow layers and prunes progressively more with depth. We hold the
total unit budget identical to the shipped uniform allocation (22 layers x 768 = 16,896) so the
comparison isolates the *shape* of the allocation, not the size.
"""
import json

LAYERS = list(range(2, 24))          # 22 MoE layers
TOTAL = len(LAYERS) * 768
HI, LO = 1024, 512
G = 64

raw = [HI - (HI - LO) * i / (len(LAYERS) - 1) for i in range(len(LAYERS))]
alloc = {li: max(G, int(round(v / G)) * G) for li, v in zip(LAYERS, raw)}

diff = TOTAL - sum(alloc.values())
i = 0
while diff != 0 and i < 10000:
    li = LAYERS[i % len(LAYERS)]
    step = G if diff > 0 else -G
    if alloc[li] + step >= G:
        alloc[li] += step
        diff -= step
    i += 1

print("total", sum(alloc.values()), "budget", TOTAL)
for li in LAYERS:
    print(f"  layer {li:2d}: {alloc[li]}")
json.dump({str(k): v for k, v in alloc.items()}, open("/home/boxd/alloc_trap.json", "w"), indent=1)
print("written /home/boxd/alloc_trap.json")
