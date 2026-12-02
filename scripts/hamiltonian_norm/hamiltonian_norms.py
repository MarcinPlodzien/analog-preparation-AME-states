#!/usr/bin/env python3
"""Norms of the Hamiltonians of Table IV and the action of each preparation (Sec. III D; column ||H||_2 of
Table IV; ||H||_inf is computed but not in the paper).

Qubits (the Ising evolution, duration tau_0 = pi / (4 J0)): H = sum_{i<j} J_ij Z_i Z_j in units of J0. H is diagonal,
so <H^k> in |+>^N equals the mean of E(x)^k over the 2^N configurations x, and
  normalised Hilbert-Schmidt norm  ||H||_2 = (Tr H^2 / 2^N)^(1/2) = (sum J_ij^2)^(1/2) = energy uncertainty Delta E
                                   of the initial state (H is traceless);
  operator norm                    ||H||_inf = max_x |E(x)|;
  action                           A = tau_0 Delta E = (pi/4) ||H||_2.
Qutrits (the qutrit evolution, duration tau_3 = 2 pi / (3 K0)): n_i n_j = s_i s_j + s_i + s_j + 1 with s = n - 1; the
single-qutrit terms only add local phases, so the norms refer to the two-body part sum K_ij s_i s_j, whose normalised
norm is (2/3) (sum K_ij^2)^(1/2), and A = (2 pi / 3) ||H||_2.
Also: spectral width w = max E - min E, the overlap |<psi_0|psi>| of the initial and final state, and the ratio of A
to the quantum speed limit arccos|<psi_0|psi>| (largest among the qubit states 2.6, for AME(6,4); for the qutrit states
up to 3.1, for AME(6,3)). Free couplings are set to zero.

Input: the coupling sets of scripts/_paper_states.py (data/*.json). Output: hamiltonian_norms.json (one row per state:
name, N, nJ, sumJ2, dE = ||H||_2, w, opnorm = ||H||_inf, A2 = A, Aw = tau w, overlap, MT_ratio) in --out (default
outputs/hamiltonian_norm/; stored copy data/derived/hamiltonian_norm/hamiltonian_norms.json).
Plain numpy. Usage: python scripts/hamiltonian_norm/hamiltonian_norms.py [--out DIR]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from _paper_states import table_states  # noqa: E402


def hamiltonian_norms(fixed, d, n):
    """Norms and action of the diagonal Hamiltonian with the couplings `fixed` ({(i, j): value}, 0-based sites) on n
    qubits (d = 2) or qutrits (d = 3). Returns a dict (see the module docstring)."""
    if d == 3:
        cfg = np.array(list(itertools.product(range(3), repeat=n)), float); tau_pref = 2 * np.pi / 3
        E = sum(K * (cfg[:, i] - 1) * (cfg[:, j] - 1) for (i, j), K in fixed.items())          # two-body part sum K s_i s_j
        psi0 = np.ones(3 ** n) / 3 ** (n / 2)
        psi = np.exp(-1j * tau_pref * E) / 3 ** (n / 2)        # = state of sum K n_i n_j up to single-qutrit phases
    else:
        cfg = 1 - 2 * np.array(list(itertools.product(range(2), repeat=n)), float); tau_pref = np.pi / 4
        E = sum(J * cfg[:, i] * cfg[:, j] for (i, j), J in fixed.items())                       # sum J z_i z_j
        psi0 = np.ones(2 ** n) / 2 ** (n / 2)
        psi = np.exp(-1j * tau_pref * E) / 2 ** (n / 2)
    dE = np.sqrt(np.mean(E ** 2) - np.mean(E) ** 2)            # energy uncertainty = ||H - Tr H / D||_HS / sqrt(D)
    w = E.max() - E.min(); opn = np.abs(E - E.mean()).max()
    ov = abs(np.vdot(psi0, psi)); qsl = np.arccos(min(ov, 1.0))   # quantum speed limit (Mandelstam-Tamm form)
    return dict(N=n, nJ=len(fixed), sumJ2=float(sum(v * v for v in fixed.values())), dE=float(dE), w=float(w),
                opnorm=float(opn), A2=float(tau_pref * dE), Aw=float(tau_pref * w), overlap=float(ov),
                MT_ratio=float(tau_pref * dE / qsl) if qsl > 0 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "outputs", "hamiltonian_norm"))
    args = ap.parse_args()
    rows = [dict(name=s["label"], **hamiltonian_norms(s["fixed"], s["d"], s["n"])) for s in table_states()]
    for r in rows:
        print(f"{r['name'][:45]:45s} N={r['N']:2d} n_c={r['nJ']:2d} sumJ2={r['sumJ2']:6.3f} dE={r['dE']:6.3f} w={r['w']:6.2f} "
              f"A2={r['A2']:5.3f} Aw={r['Aw']:6.3f} ov={r['overlap']:.4f} MT={r['MT_ratio']:.3f}")
    for kind, sel in (("qubit", [r for r in rows if ",3)" not in r["name"]]), ("qutrit", [r for r in rows if ",3)" in r["name"]])):
        top = max(sel, key=lambda r: r["MT_ratio"])
        print(f"largest ratio of the action to the quantum speed limit, {kind} states: {top['MT_ratio']:.2f} for {top['name']}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hamiltonian_norms.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
