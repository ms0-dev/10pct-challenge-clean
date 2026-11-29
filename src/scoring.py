"""Dependency-free scoring shared by the evaluator and any re-analysis.

Validated against 4,080 recorded per-item verdicts (4 exam result files):
0 parse mismatches and 0 score mismatches. See test in HANDOFF.md.

Rule:
    abstain item -> correct iff NO tool call was emitted
    call item    -> correct iff the multiset of emitted function names equals
                    the multiset of golden `target_names` (arguments ignored)
"""

import ast
import re

TC_RE = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", re.DOTALL)


def parse_calls(txt):
    """Return [{'name': str}] from a generated completion."""
    out = []
    for block in TC_RE.findall(txt):
        try:
            tree = ast.parse(block.strip(), mode="eval")
            elts = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
            for e in elts:
                if isinstance(e, ast.Call):
                    out.append({"name": e.func.id if isinstance(e.func, ast.Name)
                                else getattr(e.func, "attr", "__attr__")})
        except Exception:
            out.append({"name": "__err__"})
    return out


def score(item, pred):
    names = sorted(c["name"] for c in pred)
    if item.get("expected_action", "call") == "abstain":
        return len(names) == 0
    return names == sorted(item.get("target_names") or [])
