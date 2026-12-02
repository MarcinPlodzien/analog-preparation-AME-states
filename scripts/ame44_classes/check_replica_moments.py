#!/usr/bin/env python3
"""Replica form of the moments, checked on random states (Appendix B 3: Eq. (B8) against Eq. (20)
for k = 2 and k = 3).

For two random four-qubit states (d = 2, seed 1) and k = 2, 3 the moment m_k = Tr[I(U)^k] is computed from the dense
echo operator I(U) = S_24 (U^dag x U^dag) S_24 (U x U) and from the replica expression
    m_k = d^{4k} <psi|^{(x)2k} Sigma_A x Sigma_B x Sigma_C x Sigma_D |psi>^{(x)2k},
and the permutations Sigma_X of the 2k replicas (replica index 2l + s) are printed. The two columns agree to 1e-10.
Plain numpy. Usage: python scripts/ame44_classes/check_replica_moments.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ame44 import perm_moment, trace_perms  # noqa: E402


def direct(psi, k):
    """Tr[I(U)^k] from the dense d^4 x d^4 echo operator."""
    d = psi.shape[0]; D = d * d
    U = d * psi.reshape(D, D); UU = np.kron(U, U); idx = np.arange(D * D).reshape(d, d, d, d)
    P = np.zeros((D * D, D * D)); P[idx.transpose(0, 3, 2, 1).ravel(), idx.ravel()] = 1
    I = P @ UU.conj().T @ P @ UU; return np.trace(np.linalg.matrix_power(I, k))


rng = np.random.default_rng(1)
worst = 0.0
for k in (2, 3):
    L = trace_perms(k)
    for t in range(2):
        psi = rng.normal(size=(2,) * 4) + 1j * rng.normal(size=(2,) * 4); psi /= np.linalg.norm(psi)
        from_echo, from_copies = complex(direct(psi, k)), complex(perm_moment(psi, L, k))
        worst = max(worst, abs(from_echo - from_copies))
        print(f"k = {k}: m_k from the echo operator {from_echo.real:.10f}, from Eq. (B8) {from_copies.real:.10f}, "
              f"difference {abs(from_echo - from_copies):.1e}", flush=True)
    for X in 'ABCD': print('   ', X, {2 * u[0] + u[1]: 2 * v[0] + v[1] for u, v in L[X].items()})
print(f"Eq. (B8) against Eq. (20), k = 2, 3, largest difference {worst:.1e} (tolerance 1e-9): {'PASS' if worst < 1e-9 else 'FAIL'}")
sys.exit(0 if worst < 1e-9 else 1)
