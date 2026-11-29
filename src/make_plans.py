"""Regenerate every per-layer precision plan used in the project.

Usage:  python src/make_plans.py            # writes plans/*.json

The builder reads these with:
    python src/build_sparse.py --out <dir> --dims 768 --bits 3 \
        --tier-plan plans/plan_s1.json

Every MoE layer is held to exactly 2304 bit-units (22 layers -> 50,688 total),
so the total artifact size is independent of which schedule is chosen. Only the
crossing point between 3-bit precision and 2-bit width changes.

Plan format: {"<layer index>": [[dims, bits], ...], ...} for layers 2..23.
"""

import json
import os

LAYERS = list(range(2, 24))  # 22 MoE layers (layers 0,1 are dense)

RICH = [[512, 3], [384, 2]]  # 2304 units, fewer dims, more precision
MID = [[256, 3], [768, 2]]   # 2304 units, the old uniform artifact
WIDE = [[0, 3], [1152, 2]]   # 2304 units, most dims, 2-bit only

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plans")


def check(name, plan):
    total = sum(sum(d * b for d, b in spec) for spec in plan.values())
    assert total == 22 * 2304, (name, total)
    assert set(plan) == {str(li) for li in LAYERS}, name
    return total


def crossover(rich_until, wide_from, mid=False):
    """RICH for li <= rich_until; optionally MID below wide_from; WIDE from wide_from."""
    out = {}
    for li in LAYERS:
        if li <= rich_until:
            out[str(li)] = RICH
        elif mid and li < wide_from:
            out[str(li)] = MID
        else:
            out[str(li)] = WIDE
    return out


def ramp():
    """Smooth 768@3 -> 0@3 across depth, 2 bits filling the rest. Multiple of 128."""
    L = len(LAYERS)
    out = {}
    for i, li in enumerate(LAYERS):
        d3 = int(round(768 * (1 - i / (L - 1)) / 128)) * 128
        d3 = max(0, min(768, d3))
        d2 = (2304 - 3 * d3) // 2
        assert d2 % 64 == 0, (li, d3, d2)
        out[str(li)] = [[d3, 3], [d2, 2]] if d3 else WIDE
    return out


PLANS = {
    # SHIPPED: 3-bit emphasis in early layers, 2-bit width in deep layers.
    "s1": crossover(12, 13),
    # Crossover search around s1. t1 is the lead candidate to exam-test on resume.
    "t1": crossover(8, 9),
    "t2": crossover(16, 17),
    "t3": crossover(20, 21),
    "t4": crossover(8, 17, mid=True),
    "t5": crossover(4, 5),
    # Smooth ramp (tested: worse than the step; kept for the record).
    "s5": ramp(),
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, plan in PLANS.items():
        total = check(name, plan)
        path = os.path.join(OUT_DIR, f"plan_{name}.json")
        with open(path, "w") as f:
            json.dump(plan, f, indent=1)
        print(f"{name}: {total} bit-units -> {path}")


if __name__ == "__main__":
    main()
