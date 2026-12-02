#!/usr/bin/env python3
"""Independent check of the AME(4,8) state of the static two-party Hamiltonian (m_2 = Tr I^2 = 314).

In the paper this Hamiltonian appears only in Appendix A 2: its ZZ terms between parties are the initial
couplings of the minimisation that gives the Ising AME(4,8) state with m_2 = 832.

|psi> = exp(-i (pi/4) H)|+>^12, H = sum_k h_k P_k over the 24 066 Pauli strings of data/ame48_two_qudit_hamiltonian.json
(paper units). The strings are grouped into one 64 x 64 matrix per pair of parties,
built from explicit Kronecker products of Pauli matrices, and exp(-i (pi/4) H) is applied by a Chebyshev expansion
(Tal-Ezer and Kosloff 1984) whose coefficients are computed by a cosine sum. No 4096 x 4096 matrix is formed, and no
code is shared with the search (which uses Walsh-Hadamard phase vectors and a Taylor series). numpy only.
Usage: python verify/stored_data/verify_two_party_evolution.py
"""
import itertools
import json
import os
import sys
from functools import reduce

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}


def two_party_state(data):
    """Returns (psi as a vector of 4096 amplitudes, Hermiticity error, number of Chebyshev terms)."""
    parties = data["parties"]; blocks = {}
    for s, h in data["terms"]:
        ps = sorted({p for p, qs in enumerate(parties) for q in qs if s[q] != "I"})
        if len(ps) == 1: ps = [ps[0], ps[0] + 1] if ps[0] < 3 else [0, 3]     # single-party strings go to one pair
        M = reduce(np.kron, [PAULI[s[q]] for p in ps for q in parties[p]])
        blocks[tuple(ps)] = blocks.get(tuple(ps), 0) + h * M
    hermiticity_error = max(np.abs(M - M.conj().T).max() for M in blocks.values())

    def apply_H(T):
        out = np.zeros_like(T)
        for (a, b), M in blocks.items():
            X = np.moveaxis(T, (a, b), (0, 1)).reshape(64, -1)
            out += np.moveaxis((M @ X).reshape((8,) * 4), (0, 1), (a, b))
        return out

    t = np.pi / 4; spectral_bound = 1.01 * sum(np.abs(np.linalg.eigvalsh(M)).max() for M in blocks.values())   # ||H|| <= a
    n_chebyshev_terms = int(spectral_bound * t) + 60; angles = np.pi * (np.arange(2048) + 0.5) / 2048
    coefficients = np.array([(1 if k == 0 else 2) * np.mean(np.exp(-1j * spectral_bound * t * np.cos(angles)) * np.cos(k * angles)) for k in range(n_chebyshev_terms)])
    T0 = np.ones((8,) * 4, complex) / 64; T1 = apply_H(T0) / spectral_bound; psi = coefficients[0] * T0 + coefficients[1] * T1
    for k in range(2, n_chebyshev_terms):
        T0, T1 = T1, 2 * apply_H(T1) / spectral_bound - T0; psi = psi + coefficients[k] * T1
    return psi.reshape(-1), hermiticity_error, n_chebyshev_terms


def ame_residual(psi, d=8):
    T = psi.reshape(d, d, d, d)
    return max(np.linalg.norm((M := np.transpose(T, c).reshape(d * d, -1)) @ M.conj().T - np.eye(d * d) / d ** 2)
               for c in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)])


def trace_I_squared(psi, d=8):
    """Tr I^2 = sum_{ij} I_ij I_ji with I applied factor by factor (as in scripts/check_ame48_moments.py)."""
    D = d ** 4; scaled_state_matrix = d * psi.reshape(d * d, d * d)
    swap_rows = lambda M: M.reshape(d, d, d, d, D).transpose(0, 3, 2, 1, 4).reshape(D, D)
    X = swap_rows(np.kron(scaled_state_matrix, scaled_state_matrix)).reshape(d * d, d * d, D); Ud = scaled_state_matrix.conj().T
    X = (Ud @ X.reshape(d * d, -1)).reshape(d * d, d * d, D); X = np.matmul(Ud, X)
    I = swap_rows(X.reshape(D, D))
    return np.sum(I * I.T).real


def main():
    data = json.load(open(os.path.join(HERE, "..", "..", "data", "ame48_two_qudit_hamiltonian.json")))
    psi, hermiticity_error, n_chebyshev_terms = two_party_state(data)
    r, t2 = ame_residual(psi), trace_I_squared(psi)
    ok = r < 1e-6 and abs(t2 - 314) < 1e-6
    print(f"{len(data['terms'])} Pauli strings, Hermiticity error {hermiticity_error:.0e}, {n_chebyshev_terms} Chebyshev terms, "
          f"norm error {abs(np.linalg.norm(psi) - 1):.0e}")
    print(f"residual r = {r:.1e} (bound 1e-6), m_2 = {t2:.6f} (stored value 314)  -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
