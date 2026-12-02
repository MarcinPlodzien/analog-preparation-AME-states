#!/usr/bin/env python3
"""Free couplings of the nine-edge AME(4,4) graph state and the moments along the families they generate
(Sec. III A; Appendix E 2).

A coupling between two uncoupled qubits of different parties is called free when the state stays AME for every
strength; here a pair is listed as free when the state is AME at J = 0.3 and J = 0.5 (the full scan over many
strengths is in scripts/check_free_couplings_and_grouped_moments.py). For every free pair the moments
(m_2, m_3, m_4) of the three pairings are printed at J = 0.1, ..., 0.5: six pairs leave m_2 = 256 (the coupling acts
as a unitary within one party) and six change it along m_2 = 256 - 64 sin^2(pi J).
Plain numpy. Usage: python scripts/ame44_classes/family_free_couplings.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import edges, mom, pairs, res, state  # noqa: E402

import numpy as np  # noqa: E402

GRAPH = {e: 1.0 for e in edges}
free = [p for p in pairs if p not in edges and all(res(state({**GRAPH, p: J})) < 1e-9 for J in (0.3, 0.5))]
print("free couplings:", free)
on_curve, unchanged, other = [], [], []
for p in free:
    deviation_curve = deviation_constant = 0.0
    for J in (0.1, 0.2, 0.3, 0.4, 0.5):
        m2, _, m4 = mom(state({**GRAPH, p: J}))[0]                    # pairing AB|CD
        deviation_curve = max(deviation_curve, abs(m2 - (256 - 64 * np.sin(np.pi * J) ** 2)),
                              abs(m4 - (256 - 64 * np.sin(2 * np.pi * J) ** 2)))
        deviation_constant = max(deviation_constant, abs(m2 - 256), abs(m4 - 256))
    # mom() returns the moments rounded to four decimals, hence the tolerance 1e-4
    kind = on_curve if deviation_curve < 1e-4 else unchanged if deviation_constant < 1e-4 else other
    kind.append(p)
    print(f"  {p}: largest deviation from Eq. (29) and the m_4 curve {deviation_curve:.1e}, from (256, 256) {deviation_constant:.1e}")
ok = (len(free), len(on_curve), len(unchanged), len(other)) == (12, 6, 6, 0)
print(f"free couplings {len(free)} (paper 12), on the family curves {len(on_curve)} (paper 6), "
      f"moments unchanged {len(unchanged)} (paper 6): {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
