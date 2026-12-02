"""Overlap maximised over single-party unitaries (the maximised overlap of Sec. III A; method in
Appendix A):
    F_LU(psi, phi) = max_{U_1..U_n} |<phi| U_1 x ... x U_n |psi>|^2.

Alternating maximisation: with all U_j (j != k) fixed, <phi|U|psi> = Tr(U_k M_k), and the optimal U_k is
the unitary polar factor of M_k^dagger (from its SVD), so the overlap never decreases. F_LU = 1 to numerical
precision proves local equivalence; local maxima exist (20 restarts can stop at 0.5625 for the non-stabilizer
AME(4,4) state), hence 200 random restarts by default. The first restart starts from identities. Numpy.
"""
from __future__ import annotations

import numpy as np


def _apply_to_party(unitary, psi, party):
    return np.moveaxis(np.tensordot(unitary, psi, axes=([1], [party])), 0, party)


def _apply_to_all_parties(unitaries, psi):
    x = psi
    for k, U in enumerate(unitaries):
        x = _apply_to_party(U, x, k)
    return x


def haar_unitary(local_dim, rng):
    z = (rng.normal(size=(local_dim, local_dim)) + 1j * rng.normal(size=(local_dim, local_dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def local_unitary_fidelity(psi, phi, n_parties, local_dim, restarts=200, sweeps=500, tol=1e-13, seed=0, stop_at=None):
    """Returns (F_LU, list of the n local unitaries). psi, phi: flat states, consecutive parties of dimension d.
    restarts: number of starts (the first from identities, the others Haar random from numpy.random.default_rng(seed));
    sweeps: largest number of sweeps per start; tol: a start stops when a sweep raises the overlap by less than tol;
    stop_at: if given, no further starts are made once the overlap exceeds this value (e.g. 1 - 1e-12)."""
    psi = np.asarray(psi).reshape((local_dim,) * n_parties)
    phi = np.asarray(phi).reshape((local_dim,) * n_parties)
    rng = np.random.default_rng(seed)
    best, best_unitaries = -1.0, None
    for r in range(restarts):
        unitaries = [np.eye(local_dim, dtype=complex) if r == 0 else haar_unitary(local_dim, rng) for _ in range(n_parties)]
        prev = -1.0
        for _ in range(sweeps):
            for k in range(n_parties):
                x = psi
                for j in range(n_parties):
                    if j != k:
                        x = _apply_to_party(unitaries[j], x, j)
                others = [j for j in range(n_parties) if j != k]
                M = np.tensordot(x, phi.conj(), axes=(others, others))     # M_k[b, a]
                W, _, Vh = np.linalg.svd(M.conj().T)                         # optimal U_k: unitary polar factor of M_k^dagger
                unitaries[k] = W @ Vh
            overlap = abs(np.vdot(phi, _apply_to_all_parties(unitaries, psi))) ** 2
            if overlap - prev < tol:
                break
            prev = overlap
        if overlap > best:
            best, best_unitaries = overlap, [u.copy() for u in unitaries]
        if stop_at is not None and best > stop_at:
            break
    return best, best_unitaries
