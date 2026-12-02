#!/usr/bin/env python3
"""Local-unitary relations within the AME(4,4) family (Sec. III A).

Overlaps maximised over single-party unitaries (40 random starts, at most 3000 sweeps each) between members of the
family |psi(J_25)> of the nine-edge graph state:
  J_25 = 0.2 vs -0.2 and vs 0.8 (equal to one: the states with J_25, -J_25 and 1 - J_25 are in one LU class);
  J_25 = 0.2 vs the added coupling (6,7) at 0.2 (equal to one) and vs (1,6) at 0.2 (0.95; equal to one after
  relabelling the parties, family_party_permutation.py);
  control: J_25 = 0.2 vs 0.3 (0.994, below one: different m_2).
Plain numpy. Usage: python scripts/ame44_classes/family_local_equivalence.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import edges, overlap_max, state  # noqa: E402

G = {e: 1.0 for e in edges}
tests = [('(2,5) J=0.2 vs J=-0.2', state({**G, (2, 5): 0.2}), state({**G, (2, 5): -0.2})),
         ('(2,5) J=0.2 vs J=0.8', state({**G, (2, 5): 0.2}), state({**G, (2, 5): 0.8})),
         ('(2,5) J=0.2 vs (1,6) J=0.2', state({**G, (2, 5): 0.2}), state({**G, (1, 6): 0.2})),
         ('(2,5) J=0.2 vs (6,7) J=0.2', state({**G, (2, 5): 0.2}), state({**G, (6, 7): 0.2})),
         ('control: (2,5) J=0.2 vs J=0.3', state({**G, (2, 5): 0.2}), state({**G, (2, 5): 0.3}))]
EXPECTED_EQUIVALENT = [True, True, False, True, False]     # (1,6) needs a relabelling of the parties, see family_party_permutation.py
ok = True
for (name, a, b), equivalent in zip(tests, EXPECTED_EQUIVALENT):
    overlap, starts = overlap_max(a, b)
    passed = (overlap > 1 - 1e-8) if equivalent else (overlap < 0.999)
    ok &= passed
    print(f"{name}: maximised overlap {overlap:.10f} ({starts} starts), expected "
          f"{'one' if equivalent else 'below one'}: {'PASS' if passed else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
