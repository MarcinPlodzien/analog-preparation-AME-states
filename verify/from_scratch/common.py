"""Shared helpers of the from-scratch checks (numpy and the standard library only; no code from ameq/ or scripts/).

This module provides
* PAPER_TABLE_IV: the couplings and norms of Table IV of the paper, transcribed from the paper, with sites
  numbered from 1 as in the paper;
* table_iv_rows(): the same rows together with the largest difference between the couplings stored in data/*.json and
  the transcribed values (tolerance COUPLING_TOL); the states of every check are built from the transcribed values,
  and check_table_IV_states.py fails if the stored couplings differ from them;
* builders of the final states of the Ising evolution, Eq. (8), and of the qutrit evolution, Eq. (32);
* the echo-operator moments of Eqs. (18)-(20) and (B10);
* a small report object that prints "quantity | paper | computed | |difference| | tolerance | pass" and sets the exit
  status to 1 if any comparison fails.

Conventions: hbar = 1; dimensionless couplings; qubit 1 (paper) is the most significant bit of the computational
index; parties are consecutive groups of r qubits (r = 1, 2, 3 for d = 2, 4, 8). The data files number sites from 0.
"""
import json
import os
import sys

import numpy as np

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))

# ----------------------------------------------------------------------------------------------------------------------
# Table IV of the paper, transcribed: (label, n, d, ||H||_2, {J: [(i, j), ...]}, [free pairs]); sites from 1.
# For the qutrit rows the couplings are K_ij of Eq. (32).
# ----------------------------------------------------------------------------------------------------------------------
PAPER_TABLE_IV = [
    ("AME(4,4), Fig. 2", 4, 4, 3.46, {1.0: [(1, 4), (1, 8), (2, 4), (2, 5), (3, 5), (3, 6), (5, 7)], -1.0: [(3, 7), (4, 8), (5, 8), (6, 8)], 0.5: [(1, 7)], -0.5: [(1, 6), (4, 6), (4, 7)]}, []),
    ("AME(4,4), Latin square (Fig. 4)", 4, 4, 3.19, {1.0: [(1, 7), (2, 6), (4, 7)], -1.0: [(1, 3), (1, 6), (2, 8), (3, 5), (4, 6), (4, 8), (5, 8)], 0.25: [(3, 6), (3, 7)], -0.25: [(6, 7)]}, []),
    ("AME(4,4), family (Fig. 3)", 4, 4, 3.00, {1.0: [(1, 3), (1, 8), (2, 4), (2, 6), (3, 6), (3, 7), (4, 5), (4, 8), (5, 7)]}, [(2, 5)]),
    ("AME(4,8), family (Fig. 6)", 4, 8, 3.61, {1.0: [(1, 4), (1, 11), (2, 5), (2, 7), (2, 12), (3, 8), (3, 10), (4, 7), (5, 9), (5, 11), (6, 8), (6, 12), (9, 10)]}, [(1, 6)]),
    ("AME(4,8), m2 = 832 (Fig. 5)", 4, 8, 4.21, {1.0: [(2, 4), (3, 5), (3, 10), (4, 8), (5, 9), (5, 12), (7, 12), (8, 11)], -1.0: [(1, 7), (1, 9), (1, 10), (2, 11), (2, 12), (5, 10), (6, 8), (6, 10)], 0.5: [(9, 11)], -0.5: [(3, 4), (3, 11), (3, 12), (4, 9), (6, 9)], 0.25: [(4, 11), (6, 12)], -0.25: [(4, 12), (6, 11)]}, []),
    ("AME(5,2) graph state", 5, 2, 2.24, {1.0: [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5)]}, []),
    ("AME(6,2) graph state", 6, 2, 3.00, {1.0: [(1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6), (4, 6)]}, []),
    ("AME(4,4) ring graph", 4, 4, 2.83, {1.0: [(1, 4), (1, 5), (2, 3), (2, 7), (3, 6), (4, 8), (5, 7), (6, 8)]}, []),
    ("AME(5,4), Fig. 11(a)", 5, 4, 4.21, {1.0: [(1, 6), (1, 8), (2, 5), (4, 7), (5, 9), (5, 10), (6, 8), (6, 10), (7, 9)], -1.0: [(2, 3), (2, 7), (3, 5), (3, 7), (4, 9), (5, 7), (8, 10)], 0.5: [(2, 6), (3, 6), (3, 8), (4, 6), (4, 10)], -0.5: [(2, 8), (3, 10)]}, [(1, 3)]),
    ("AME(6,4), Fig. 11(b)", 6, 4, 5.20, {1.0: [(1, 5), (1, 11), (1, 12), (2, 5), (2, 6), (2, 12), (3, 5), (3, 8), (4, 6), (4, 12), (5, 11), (6, 10), (6, 11), (7, 10), (7, 11)], -1.0: [(1, 4), (1, 7), (1, 9), (2, 3), (2, 4), (2, 11), (4, 9), (5, 8), (6, 8), (8, 9), (8, 11), (10, 12)]}, [(2, 8), (10, 11)]),
    ("AME(3,3)", 3, 3, 0.94, {1.0: [(1, 2), (2, 3)]}, []),
    ("AME(4,3), Fig. 13(a)", 4, 3, 1.33, {1.0: [(1, 4)], -1.0: [(1, 2), (2, 3), (3, 4)]}, [(1, 3)]),
    ("AME(5,3), Fig. 13(b)", 5, 3, 1.76, {1.0: [(1, 3), (1, 5), (2, 4), (3, 5), (4, 5)], -1.0: [(2, 3), (3, 4)]}, [(1, 2)]),
    ("AME(6,3), Fig. 13(c)", 6, 3, 2.21, {1.0: [(1, 3), (2, 3), (4, 5), (5, 6)], -1.0: [(1, 2), (1, 6), (2, 4), (3, 4), (3, 5), (3, 6), (4, 6)]}, []),
]


def _load(name):
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)


# The stored couplings of the optimiser differ from the exact values of Table IV by less than 1e-8 (AME(5,4), AME(6,4));
# every other file stores the exact values. A stored coupling farther than COUPLING_TOL from its tabulated value fails.
COUPLING_TOL = 1e-7


def stored_deviation(raw, sites_per_party, modulus, paper_J, paper_free):
    """Largest |stored - tabulated| over the couplings between different parties. raw: {(i, j): value} with sites from
    0; paper_J {(i, j): value} and paper_free [(i, j), ...] with sites from 1. A stored value v is reduced to
    v - modulus * round(v / modulus), the reduction used to print Table IV (couplings matter modulo 2 for qubits,
    Appendix A 2, and modulo 3 for qutrits). A pair listed as free in the table may hold any value; a stored pair that
    is absent from the table must vanish; a tabulated pair that is absent from the data counts with its full value."""
    worst, seen = 0.0, set()
    for (i, j), v in raw.items():
        i, j = min(i, j), max(i, j)
        if i // sites_per_party == j // sites_per_party:
            continue
        pair = (i + 1, j + 1)
        seen.add(pair)
        if pair in paper_free:
            continue
        v = v - modulus * np.round(v / modulus)
        worst = max(worst, abs(v - paper_J.get(pair, 0.0)))
    for pair, v in paper_J.items():
        if pair not in seen:
            worst = max(worst, abs(v))
    return float(worst)


def table_iv_rows():
    """Rows of Table IV: list of dicts with label, n, d, sites_per_party, norm (paper), J {(i, j): value} (sites from
    1, the transcribed values of the table), free [pairs] (transcribed) and stored_deviation, the largest difference
    between the couplings stored in data/*.json and J (see stored_deviation). AME(3,3) has no data file; its couplings
    K_12 = K_23 = 1 are defined in the text of Sec. III C."""
    pairs = lambda c: {(int(i), int(j)): float(v) for i, j, v in c}
    first = lambda name: pairs(_load(name)["states"][0]["couplings"])
    graphs = {e["label"]: e for e in _load("ame_graph_states.json")["states"]}
    qutrits = {e["label"]: e for e in _load("qutrits_density_density.json")["states"]}
    qk = lambda lab: {(a, b): t / (2 * np.pi / 3) for a, b, t in qutrits[lab]["theta"]}
    ame64 = [e for e in _load("ame64_solutions.json")["states"] if e.get("start") == 5 and "rounded" not in e["label"]][0]

    def family(name):
        """Unit couplings of the graph state and the free pair, which the family files store separately."""
        f = _load(name)
        return {tuple(sorted(e)): 1.0 for e in f["graph_edges"]}, [tuple(sorted(x + 1 for x in f["bond"]))]

    f44, f48 = family("ame44_family.json"), family("ame48_family.json")
    sources = [  # (stored couplings with sites from 0, modulus, free pairs named by the data file or None)
        (first("ame44_nonstabilizer_couplings.json"), 2.0, None),
        (first("ame44_latin_square_couplings.json"), 2.0, None),
        (f44[0], 2.0, f44[1]),
        (f48[0], 2.0, f48[1]),
        (first("ame48_ising832.json"), 2.0, None),
        (pairs(graphs["AME(5,2) ring"]["couplings"]), 2.0, None),
        (pairs(graphs["AME(6,2) circulant"]["couplings"]), 2.0, None),
        (pairs(graphs["AME(4,4) graph of Casas et al. (2026)"]["couplings"]), 2.0, None),
        (first("ame54_solutions.json"), 2.0, None),
        (pairs(ame64["couplings"]), 2.0, None),
        ({(0, 1): 1.0, (1, 2): 1.0}, 3.0, None),
        (qk("AME(4,3) density-density, start 1"), 3.0, None),
        (qk("AME(5,3) density-density, start 2"), 3.0, None),
        (qk("AME(6,3) density-density, start 7"), 3.0, None),
    ]
    rows = []
    for (label, n, d, norm, paper_groups, paper_free), (raw, modulus, named_free) in zip(PAPER_TABLE_IV, sources):
        paper_J = {p: float(v) for v, ps in paper_groups.items() for p in ps}
        spp = {2: 1, 3: 1, 4: 2, 8: 3}[d]
        deviation = stored_deviation(raw, spp, modulus, paper_J, paper_free)
        if named_free is not None and sorted(named_free) != sorted(paper_free):
            deviation = float("inf")
        rows.append(dict(label=label, n=n, d=d, sites_per_party=spp, norm=norm, J=paper_J, free=sorted(paper_free),
                         stored_deviation=deviation))
    return rows


def row(prefix):
    """The first row of table_iv_rows() whose label starts with `prefix`."""
    hits = [r for r in table_iv_rows() if r["label"].startswith(prefix)]
    assert hits, prefix
    return hits[0]


# ----------------------------------------------------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------------------------------------------------
def qubit_state(J, N, time_fraction=1.0):
    """Eq. (8): exp(-i (pi/4)(t/tau_0) sum J_ij Z_i Z_j)|+>^N; J {(i, j): J_ij} with qubits from 1, qubit 1 most
    significant. Returns the flat vector of the 2^N amplitudes, Eq. (9) at t = tau_0."""
    z = 1 - 2 * np.indices((2,) * N).reshape(N, -1)
    ph = np.zeros(2 ** N)
    for (i, j), v in J.items():
        ph += v * z[i - 1] * z[j - 1]
    return np.exp(-1j * np.pi / 4 * time_fraction * ph) / np.sqrt(2.0 ** N)


def qutrit_state(K, n, time_fraction=1.0):
    """Eq. (32) at t = time_fraction * tau_3: exp(-i (2 pi/3) sum K_ij n_i n_j) on the equal superposition of n
    qutrits, Eq. (31); K with qutrits from 1. Amplitudes Eq. (E2)."""
    x = np.indices((3,) * n).reshape(n, -1)
    ph = np.zeros(3 ** n)
    for (i, j), v in K.items():
        ph += v * x[i - 1] * x[j - 1]
    return np.exp(-1j * 2 * np.pi / 3 * time_fraction * ph) / np.sqrt(3.0 ** n)


def state_of_row(r, J=None):
    """Final state of a Table IV row (free couplings as given in J, default the fixed couplings with free = 0),
    reshaped to (d,)*n with party 1 the first axis."""
    J = r["J"] if J is None else J
    if r["d"] == 3:
        return qutrit_state(J, r["n"]).reshape((3,) * r["n"])
    return qubit_state(J, r["n"] * r["sites_per_party"]).reshape((r["d"],) * r["n"])


def ame_residual(psi):
    """Delta of Eq. (A10): the largest Hilbert-Schmidt distance ||rho_S - 1/d^|S||| over all groups S of floor(n/2)
    parties; psi has shape (d,)*n."""
    import itertools
    n, d = psi.ndim, psi.shape[0]
    k = n // 2
    worst = 0.0
    for S in itertools.combinations(range(n), k):
        rest = [p for p in range(n) if p not in S]
        M = psi.transpose(list(S) + rest).reshape(d ** k, -1)
        worst = max(worst, np.linalg.norm(M @ M.conj().T - np.eye(d ** k) / d ** k))
    return worst


def _swap_perm(a, b):
    """Index map (x1 y1 x2 y2) -> (x1 y2 x2 y1): exchange of the second factor (dimension b) between two copies."""
    return np.arange((a * b) ** 2).reshape(a, b, a, b).transpose(0, 3, 2, 1).reshape(-1)


def echo_moments(psi_flat, dims, ks=(2, 4)):
    """Moments m_k = Tr I(U)^k, Eqs. (19), (20), of the echo operator I(U) = S (U^dag x U^dag) S (U x U), with
    U = sqrt(D1 D2) psi as a (D1 D2) x (D3 D4) matrix, Eqs. (18) and (B10); the exchanges act on block 2 (output side)
    and block 4 (input side). Returns {k: complex m_k}."""
    D1, D2, D3, D4 = dims
    U = np.sqrt(D1 * D2) * np.asarray(psi_flat).reshape(D1 * D2, D3 * D4)
    Po, Pi = _swap_perm(D1, D2), _swap_perm(D3, D4)
    I = np.kron(U.conj().T, U.conj().T)[Pi] @ np.kron(U, U)[Po]
    # Tr A^2 = sum_ij A_ij A_ji avoids one matrix product; m_4 = Tr (I^2)^2 needs one more product
    out = {}
    if 1 in ks:
        out[1] = np.trace(I)
    if 2 in ks or 4 in ks:
        out[2] = np.sum(I * I.T)
    if 4 in ks:
        I2 = I @ I
        out[4] = np.sum(I2 * I2.T)
    if 3 in ks:
        out[3] = np.sum((I @ I) * I.T)
    return {k: out[k] for k in ks}


# ----------------------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------------------
class Report:
    """Collects comparisons with the paper and prints them as a table; `finish()` exits with status 1 on any failure."""

    def __init__(self, title):
        self.title, self.rows = title, []
        print(title)
        print("=" * len(title))

    def compare(self, quantity, paper, computed, tol):
        """Record |computed - paper| <= tol (numbers) or computed == paper (anything else)."""
        if isinstance(paper, (int, float, np.floating, np.integer)) and not isinstance(paper, bool):
            diff = abs(complex(computed) - float(paper))        # an imaginary part counts as a difference
            ok = bool(diff <= tol)
            self.rows.append((quantity, f"{paper:g}", f"{float(np.real(computed)):.6g}", f"{diff:.1e}", f"{tol:g}", ok))
        else:
            ok = computed == paper
            self.rows.append((quantity, str(paper), str(computed), "-", "equal", ok))
        return ok

    def finish(self):
        w = max(len(r[0]) for r in self.rows)
        print(f"\n{'quantity':<{w}}  {'paper':>12}  {'computed':>12}  {'|diff|':>8}  {'tol':>7}  pass")
        for q, p, c, dlt, t, ok in self.rows:
            print(f"{q:<{w}}  {p:>12}  {c:>12}  {dlt:>8}  {t:>7}  {'yes' if ok else 'NO'}")
        n_bad = sum(not r[-1] for r in self.rows)
        print(f"\n{len(self.rows) - n_bad} of {len(self.rows)} comparisons agree with the paper." + ("" if n_bad == 0 else f" {n_bad} FAIL."))
        sys.exit(1 if n_bad else 0)
