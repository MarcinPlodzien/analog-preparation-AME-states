#!/usr/bin/env python3
"""Exact proof, in integer arithmetic, that the reduced states are maximally mixed for the states of the Ising evolution
whose couplings are multiples of 1/4 (Appendix A 2 and Appendix E 3 of the paper). Standalone: numpy, json, fractions.

If every J_ij is a multiple of 1/4, the amplitudes of Eq. (9) are
    psi(x) = 2^{-N/2} zeta^{k(x)},   zeta = e^{i pi/16},   k(x) = -4 sum_{i<j} J_ij z_i z_j  (mod 32), an integer.
An entry of a reduced state is
    rho_S[a, b] = sum_c psi(a, c) psi*(b, c) = 2^{-N} sum_{j=0}^{31} n_j zeta^j,   n_j = #{c : k(a,c) - k(b,c) = j mod 32}.
Since zeta^16 = -1 and 1, zeta, ..., zeta^15 are linearly independent over the rationals (the minimal polynomial of
zeta is x^16 + 1), the entry vanishes if and only if n_j = n_{j+16} for j = 0..15. A diagonal entry is 2^{-N} times
the number of configurations c. Hence rho_S = 1/d^|S| holds exactly if and only if all these integer conditions hold.

Statements of the paper checked for the states named in REQUIRED (a missing or non-eligible state is a failure):
* Appendix A 2: for the states of Figs. 2 and 5 the sum S(z) = sum_{i<j} J_ij z_i z_j is an integer for every
  configuration; for the Latin-square state of Fig. 4 it is an integer up to a constant; the reduced states are exactly
  maximally mixed.
* Appendix E 3: for the AME(5,4) state of Fig. 11(a) at J_13 = 0 the sum is an integer plus 1/2 for every
  configuration and the balanced reductions are exactly maximally mixed. Its stored couplings are the output of the
  optimiser; they must agree with multiples of 1/2 within 1e-7, and the test uses the multiples of 1/2 of Table IV.
* Appendix E 1: the graph states of Table IV.
Every other stored Ising state with couplings that are exact multiples of 1/4 is tested as well.

Usage: python verify/stored_data/verify_exact_couplings.py      Exit status 1 on any failure. 
"""
import glob
import itertools
import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
COUPLING_TOL = 1e-7

# label of the stored state -> (paper item, residues allowed for 4 S(z) modulo 4: 0 means S(z) is an integer)
REQUIRED = {
    "AME(4,4) non-stabilizer, 15 couplings": ("Fig. 2, Appendix A 2: sum is an integer", {0}),
    "AME(4,8) Ising evolution, m_2 = 832": ("Fig. 5, Appendix A 2: sum is an integer", {0}),
    "AME(4,4) Latin square, 13 couplings": ("Fig. 4, Appendix A 2: sum is an integer up to a constant", {1}),
    "AME(5,4) solution 0": ("Fig. 11(a) at J_13 = 0, Appendix E 3: sum is an integer plus 1/2", {2}),
    "AME(5,2) ring": ("graph state, Table IV", None),
    "AME(6,2) circulant": ("graph state, Table IV", None),
    "AME(4,4) graph of Casas et al. (2026)": ("ring graph state, Table IV", None),
    "AME(4,8) graph": ("graph state of Fig. 6", None),
}
TABLE_IV_FREE = {"AME(5,4) solution 0": [(0, 2)]}          # J_13 of the paper, set to zero


def four_times_couplings(entry):
    """{(i, j): 4 J_ij as an integer}, or None if a coupling is not an exact multiple of 1/4. For the labels in
    TABLE_IV_FREE the stored optimiser output is replaced by the multiples of 1/2 of Table IV (free couplings zero);
    a stored value farther than COUPLING_TOL from a multiple of 1/2 raises ValueError."""
    free = TABLE_IV_FREE.get(entry["label"])
    out = {}
    for i, j, v in entry["couplings"]:
        pair = (min(int(i), int(j)), max(int(i), int(j)))
        if free is not None:
            if pair in free:
                continue
            nearest = round(2 * v) / 2
            if abs(nearest - v) > COUPLING_TOL:
                raise ValueError(f"{entry['label']}: stored coupling {v!r} of {pair} is not a multiple of 1/2")
            v = nearest
        four = Fraction(v) * 4                                 # Fraction(float) is the exact binary value
        if four.denominator != 1:
            return None
        out[pair] = out.get(pair, 0) + int(four)
    return out


def exponents_mod32(n_qubits, four_j):
    """k(x) = -4 sum J_ij z_i z_j modulo 32 for every configuration x (qubit 0 most significant)."""
    x = np.arange(2 ** n_qubits, dtype=np.int64)
    z = [1 - 2 * ((x >> (n_qubits - 1 - q)) & 1) for q in range(n_qubits)]
    k = np.zeros(2 ** n_qubits, dtype=np.int64)
    for (i, j), t in four_j.items():
        k -= t * z[i] * z[j]
    return k


def is_exactly_ame(n_qubits, parties, four_j):
    """Exact test of every reduced state of floor(n/2) parties. Returns (is AME, entries tested, first failure)."""
    n, d = len(parties), 2 ** len(parties[0])
    order = [q for p in parties for q in p]
    k = np.mod(exponents_mod32(n_qubits, four_j), 32)
    tensor = np.transpose(k.reshape((2,) * n_qubits), order).reshape((d,) * n)
    size, tested = n // 2, 0
    for S in itertools.combinations(range(n), size):
        if n % 2 == 0 and 0 not in S:
            continue                                           # the complementary cut has the same spectrum
        rest = tuple(p for p in range(n) if p not in S)
        M = np.transpose(tensor, S + rest).reshape(d ** size, -1)          # M[a, c] = k(a, c)
        n_rows, n_cols = M.shape
        if n_cols * d ** size != 2 ** n_qubits:
            return False, tested, (S, "diagonal")
        vanishes = np.ones((n_rows, n_rows), dtype=bool)
        for a in range(n_rows):                                # one row at a time keeps the memory small
            diff = np.mod(M[a][None, :] - M, 32)               # (b, c)
            counts = np.stack([(diff == j).sum(axis=1) for j in range(32)], axis=-1)
            vanishes[a] = np.all(counts[:, :16] == counts[:, 16:], axis=-1)
        off_diagonal = ~np.eye(n_rows, dtype=bool)
        tested += n_rows * n_rows
        if not np.all(vanishes[off_diagonal]):
            a, b = np.argwhere(off_diagonal & ~vanishes)[0]
            return False, tested, (S, (int(a), int(b)))
    return True, tested, None


def main():
    rows, failed, met = [], False, set()
    for file_path in sorted(glob.glob(os.path.join(DATA, "*.json"))):
        for entry in json.load(open(file_path)).get("states", []):
            if entry.get("kind") != "ising":
                continue
            label = entry["label"]
            four_j = four_times_couplings(entry)
            if four_j is None:
                rows.append((label, "not tested: couplings are not multiples of 1/4", None))
                if label in REQUIRED:
                    failed = True
                    rows[-1] = (label, "REQUIRED state is not on the grid of multiples of 1/4", False)
                continue
            ok, tested, why = is_exactly_ame(entry["n_qubits"], entry["parties"], four_j)
            message = f"{tested} entries of the reduced states exact" + ("" if ok else f", failure at {why}")
            if label in REQUIRED:
                met.add(label)
                item, residues = REQUIRED[label]
                if residues is not None:
                    found = set(np.mod(-exponents_mod32(entry["n_qubits"], four_j), 4).tolist())
                    ok = ok and found == residues
                    message += f"; 4 S(z) mod 4 = {sorted(found)} (paper: {sorted(residues)})"
                message += f"  [{item}]"
            failed |= not ok
            rows.append((label, message, ok))
    for label in sorted(set(REQUIRED) - met - {r[0] for r in rows if r[2] is False}):
        failed = True
        rows.append((label, "REQUIRED state not found in data/", False))
    width = max(len(r[0]) for r in rows)
    for label, message, ok in rows:
        print(f"{label:<{width}s}  {'-   ' if ok is None else ('PASS' if ok else 'FAIL')}  {message}")
    print("\nExact criterion: every reduced state of floor(n/2) parties equals 1/d^|S| in integer arithmetic over "
          "Q(e^{i pi/16}).")
    print("RESULT:", "FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
