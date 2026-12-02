#!/usr/bin/env python3
"""The Latin-square AME(4,4) state of Hontarenko and Zyczkowski (2026) and its moments (Sec. III A, Appendices B 4 and F 1).

Builds |psi_Latin> = (1/4) sum_ij |i,j>|Phi_ij> from the sixteen cells of Eq. (F2) (transcribed from Fig. 2 of the
reference) and the GF(4) stabilizer AME(4,4) state (1/4) sum_{x,y} |x, y, x+y, x+eta y>, and prints for both the norm,
the number of nonzero amplitudes, the AME residual and (m_2, m_3, m_4) for the pairings AB|CD, AC|BD, AD|BC:
36 amplitudes and (m_2, m_4) = (208, 256) for every pairing for the Latin-square state, 256 for the stabilizer state.
Writes the state vector to outputs/ame44_classes/latin_square_ame44.npy (a stored copy is data/derived/ame44_classes/psi4.npy).
Plain numpy. Usage: python scripts/ame44_classes/latin_square_ame44.py [--out DIR]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _ame44 import gf4_stabilizer_state, is_ame, latin_square_state, moments  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "outputs", "ame44_classes"))
args = ap.parse_args()

psi4 = latin_square_state()
cl = gf4_stabilizer_state()
pairings = {'AB|CD': (0, 1, 2, 3), 'AC|BD': (0, 2, 1, 3), 'AD|BC': (0, 3, 1, 2)}
ok = True
for name, psi, nonzero, expected in [("Latin-square state", psi4, 36, (208, 256)), ("GF(4) stabilizer state", cl, 16, (256, 256))]:
    count, residual = int(np.count_nonzero(np.abs(psi) > 1e-12)), float(is_ame(psi))
    print(f"{name}: norm {np.sum(np.abs(psi) ** 2):.12f}, nonzero amplitudes {count}, AME residual {residual:.1e}")
    passed = count == nonzero and residual < 1e-12
    for p, o in pairings.items():
        m2, m3, m4 = (float(v) for v in moments(psi, o))
        print(f"   {p}: m_2 = {m2:.6f}, m_3 = {m3:.6f}, m_4 = {m4:.6f}")
        passed &= abs(m2 - expected[0]) < 1e-6 and abs(m4 - expected[1]) < 1e-6
    ok &= passed
    print(f"   paper: {nonzero} nonzero amplitudes, AME, (m_2, m_4) = {expected} for every pairing: {'PASS' if passed else 'FAIL'}")
os.makedirs(args.out, exist_ok=True)
np.save(os.path.join(args.out, 'latin_square_ame44.npy'), psi4)
sys.exit(0 if ok else 1)
