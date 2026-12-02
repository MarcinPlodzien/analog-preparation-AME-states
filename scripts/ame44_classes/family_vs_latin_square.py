#!/usr/bin/env python3
"""The Latin-square AME(4,4) state is not a member of the AME(4,4) family (Sec. III A).

Compares |psi_Latin> of Hontarenko and Zyczkowski (2026) with members |psi(J_25)> of the family of the nine-edge graph state
plus the free coupling J_25 (the figure 'Continuous family of AME(4,4) states'): moments (m_2, m_3, m_4) for the three
pairings at J_25 = 1/3, and the overlap maximised over single-party unitaries (60 random starts, 400 sweeps) for
J_25 = 1/3, 0 (graph state) and 1/4. The overlaps stay below one, consistent with the different moments.
Plain numpy. Usage: python scripts/ame44_classes/family_vs_latin_square.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import is_ame, latin_square_state  # noqa: E402


def moments2(psi, order):
    """[m_2, m_3, m_4] (6 digits, complex) for the pairing `order`, from the dense echo operator."""
    U = 4 * np.transpose(psi, order).reshape(16, 16); UU = np.kron(U, U)
    idx = np.arange(256).reshape(4, 4, 4, 4); P = np.zeros((256, 256)); P[idx.transpose(0, 3, 2, 1).ravel(), idx.ravel()] = 1
    I = P @ UU.conj().T @ P @ UU
    return [np.round(np.trace(np.linalg.matrix_power(I, k)), 6) for k in (2, 3, 4)]


edges = [(1, 3), (1, 8), (2, 4), (2, 6), (3, 6), (3, 7), (4, 5), (4, 8), (5, 7)]


def fam(J25):
    """Family member: the nine graph couplings J = 1 plus J_25 (Ising evolution, qubits q1..q8, q1 most significant)."""
    J = {e: 1.0 for e in edges}; J[(2, 5)] = J25
    amp = np.zeros(256, complex)
    for k, x in enumerate(itertools.product([0, 1], repeat=8)):
        z = 1 - 2 * np.array(x); ph = sum(v * z[i - 1] * z[j - 1] for (i, j), v in J.items())
        amp[k] = np.exp(-1j * np.pi / 4 * ph) / 16
    return amp.reshape(4, 4, 4, 4)   # parties (q1 q2)(q3 q4)(q5 q6)(q7 q8)


psi4 = latin_square_state()
phi = fam(1 / 3)
print('fam(1/3) AME res', is_ame(phi))
for o in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]: print(o, 'fam', moments2(phi, o), 'psi4', moments2(psi4, o))


def overlap_max(a, b, starts=200, sweeps=400, seed=0):
    """max |<a| U_A x U_B x U_C x U_D |b>|^2 by alternating polar decompositions, fixed number of sweeps per start."""
    rng = np.random.default_rng(seed); best = 0
    for s in range(starts):
        Us = [np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0] for _ in range(4)]
        for sw in range(sweeps):
            for k in range(4):
                bb = b
                for m in range(4):
                    if m != k: bb = np.moveaxis(np.tensordot(Us[m], bb, axes=([1], [m])), 0, m)
                # overlap = sum_ij (U_k)_ij M_ij with M from contracting a* with the other three rotated factors of b
                M = np.tensordot(np.moveaxis(a.conj(), k, 0), np.moveaxis(bb, k, 0), axes=([1, 2, 3], [1, 2, 3]))
                W, S, Vh = np.linalg.svd(M.conj())   # optimal U_k = unitary polar factor of M^*
                Us[k] = W @ Vh
            ov = abs(np.sum(S)) ** 2
        best = max(best, ov)
        if best > 1 - 1e-10: break
    return best, s + 1


for name, b in [('fam(1/3)', phi), ('fam(0) graph', fam(0.0)), ('fam(1/4)', fam(0.25))]:
    print(name, 'max LU overlap with psi4 =', overlap_max(psi4, b, starts=60))
