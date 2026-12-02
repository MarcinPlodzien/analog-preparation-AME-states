#!/usr/bin/env python3
"""Grid check of the free couplings (Appendix A 2: a coupling is free when the loss vanishes on a grid of
201 strengths in [-1, 1]; used in Secs. III A and III B and Appendix E 2).

A coupling added on an uncoupled pair of qubits in different parties of the nine-edge AME(4,4) graph state or of the
13-edge AME(4,8) graph state is called free when the state stays AME for every strength J. The AME property is
periodic in J with period 2 (exp(-i pi/2 Z_i Z_j) = -i Z_i Z_j is a product of local unitaries), so J in [-1, 1]
covers all strengths. For every uncoupled inter-party pair this script evaluates the loss L_AME on a grid of
--grid strengths in [-1, 1] and reports the pairs whose largest loss stays below 1e-10, i.e. free on the grid. The
script exits with status 1 unless it finds the twelve free couplings of Sec. III A and the thirty of Sec. III B, with
the free coupling of each family among them.
Plain numpy, couplings from data/ through scripts/_paper_states.py, qubits numbered from 1 as in the paper.
Usage: python scripts/check_free_couplings_grid.py [--grid 201]
"""
import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paper_states import table_states  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--grid", type=int, default=201, help="number of strengths in [-1, 1]")
NGRID = parser.parse_args().grid
T = {s["title"]: s for s in table_states()}


def entry(key):
    """Couplings and free pairs of the Table IV row whose LaTeX label contains `key`, sites from 1."""
    s = [v for k, v in T.items() if key in k][0]
    return {(i + 1, j + 1): v for (i, j), v in s["fixed"].items()}, [(i + 1, j + 1) for i, j in s["free"]]


def ising_state(N, J):
    """psi_x = 2^{-N/2} exp(-i (pi/4) sum J_ij z_i z_j), qubit 1 = most significant bit."""
    x = np.arange(2 ** N)
    z = [1 - 2 * ((x >> (N - 1 - i)) & 1) for i in range(N)]
    ph = np.zeros(2 ** N)
    for (i, j), v in J.items():
        ph += v * z[i - 1] * z[j - 1]
    return np.exp(-1j * np.pi / 4 * ph) / 2 ** (N / 2)


def loss(psi, n, d):
    """L_AME: mean normalised excess purity of the balanced cuts of n parties of dimension d."""
    k = n // 2
    cuts = [c for c in itertools.combinations(range(n), k) if 0 in c]
    t = psi.reshape((d,) * n); e = []
    for S in cuts:
        rest = [q for q in range(n) if q not in S]
        M = np.transpose(t, list(S) + rest).reshape(d ** k, -1)
        r = M @ M.conj().T
        e.append((np.real(np.vdot(r, r)) - d ** -k) / (1 - d ** -k))
    return float(np.mean(e))


def grid_scan(key, N, n, d, m, expected):
    """Scan every uncoupled pair of qubits in different parties; True if `expected` pairs are free on the grid and
    the free coupling listed in the data is one of them."""
    base, free_listed = entry(key)
    party = lambda q: (q - 1) // m
    pairs = [(i, j) for i, j in itertools.combinations(range(1, N + 1), 2) if party(i) != party(j) and (i, j) not in base]
    grid = np.linspace(-1, 1, NGRID)
    free = []
    for p in pairs:
        worst = max(loss(ising_state(N, {**base, p: v}), n, d) for v in grid)
        if worst < 1e-10:
            free.append(p)
    print(f"{key}: uncoupled inter-party pairs {len(pairs)}, free on a grid of {NGRID} strengths in [-1, 1]: {len(free)}")
    print("   free pairs:", free)
    listed = set(free_listed) <= set(free)
    print("   free pairs listed in the data:", free_listed, " all free on the grid:", listed)
    ok = listed and len(free) == expected
    print(f"   paper: {expected} free couplings -> {'PASS' if ok else 'FAIL'}")
    return ok


results = [grid_scan(r"AME$(4,4)$, Fig.~\ref{fig:families}", 8, 4, 4, 2, expected=12),
           grid_scan(r"AME$(4,8)$, Fig.~\ref{fig:family48}", 12, 4, 8, 3, expected=30)]
sys.exit(0 if all(results) else 1)
