#!/usr/bin/env python3
"""The free coupling (1,6) gives the same AME(4,4) family as (2,5) up to a relabelling of the parties
(Sec. III A: 'The other five free couplings that give new states produce the same family up to a
relabelling of the parties').

For every permutation of the four parties, the overlap maximised over single-party unitaries (8 starts, at most 1500
sweeps) between |psi(J_25 = 0.2)> and the state with the coupling (1,6) = 0.2 with permuted parties; stops at the first
permutation with overlap one. family_party_permutation_all.py does the same for (1,7), (2,8), (5,8).
Plain numpy. Usage: python scripts/ame44_classes/family_party_permutation.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import edges, overlap_max, state  # noqa: E402

G = {e: 1.0 for e in edges}
a = state({**G, (2, 5): 0.2}); b = state({**G, (1, 6): 0.2})
found = None
for perm in itertools.permutations(range(4)):
    overlap, starts = overlap_max(a, np.transpose(b, perm), starts=8, maxsweep=1500)
    print(f"party order {perm}: maximised overlap {overlap:.10f} ({starts} starts)", flush=True)
    if overlap > 1 - 1e-8:
        found = perm
        break
print(f"coupling (1,6) equivalent to (2,5) under the party order {found}: PASS" if found else
      "no relabelling of the parties maps the coupling (1,6) onto (2,5): FAIL")
sys.exit(0 if found else 1)
