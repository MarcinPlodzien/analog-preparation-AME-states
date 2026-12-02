#!/usr/bin/env python3
"""The free couplings (1,7), (2,8), (5,8) give the same AME(4,4) family as (2,5) up to a relabelling of the parties
(Sec. III A). Together with family_party_permutation.py (pair (1,6)) and the overlap test of
family_local_equivalence.py (pair (6,7)) this covers the five other free couplings that change m_2.

For each pair, loops over the permutations of the parties and maximises the overlap over single-party unitaries
(8 starts, at most 1500 sweeps) with |psi(J_25 = 0.2)>.
Plain numpy. Usage: python scripts/ame44_classes/family_party_permutation_all.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import edges, overlap_max, state  # noqa: E402

G = {e: 1.0 for e in edges}
a = state({**G, (2, 5): 0.2})
ok = True
for p in [(1, 7), (2, 8), (5, 8)]:
    b = state({**G, p: 0.2})
    found = None
    for perm in itertools.permutations(range(4)):
        overlap, starts = overlap_max(a, np.transpose(b, perm), starts=8, maxsweep=1500)
        if overlap > 1 - 1e-8:
            found = perm
            break
    ok &= found is not None
    print(f"coupling {p}: " + (f"equivalent to (2,5) under the party order {found}, maximised overlap {overlap:.10f}: PASS"
                               if found else "no relabelling of the parties found: FAIL"), flush=True)
sys.exit(0 if ok else 1)
