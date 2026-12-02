"""The states of Table IV of the paper, read from the coupling files of data/.

This module provides `table_iv_states()`, one dictionary per row of Table IV in the order of the table, with
    label            row label (with the figure that shows the state)
    n, d             number of parties and their dimension
    sites_per_party  r = 1 (qubits, qutrits), 2 (ququarts) or 3 (dimension eight)
    n_sites          number of qubits N = n r, or of qutrits n
    couplings        {(i, j): J_ij} with sites from 0: the Ising couplings of Eq. (8) for qubits, the couplings K_ij of
                     Eq. (32) for qutrits, with the exact values +-1, +-1/2, +-1/4 printed in the table. The stored
                     couplings are reduced modulo 2 (qubits) or 3 (qutrits) and must agree with these values within
                     1e-7 (exact_couplings raises ValueError otherwise); couplings within a party are dropped
    free             [(i, j), ...] couplings of arbitrary strength (sites from 0)
    norm_paper       the column ||H||_2 of Table IV
and `final_state(row, free_values=None, time_fraction=1.0)` for the state of a row at t = time_fraction * tau_0
(or tau_3), with consecutive parties. AME(3,3) has no data file; its couplings K_12 = K_23 = 1 are those given in the
text of Sec. III C.
"""
from __future__ import annotations

import numpy as np

from .data_io import load_data_file
from .states import density_density_phase_tables, ising_evolution_state, qudit_phase_state

QUTRIT_UNIT = 2 * np.pi / 3          # theta_ij = (2 pi / 3) K_ij, Eq. (32)


COUPLING_TOL = 1e-7                  # largest accepted |stored coupling - value of Table IV|


def exact_couplings(raw, sites_per_party, modulus, allowed, free=()):
    """Couplings of a Table IV row from the stored ones. raw: {(i, j): value}, sites from 0. Couplings within a party
    are dropped (single-party unitaries); the others are reduced to v - modulus * round(v / modulus) and must lie
    within COUPLING_TOL of zero (dropped) or of a value in `allowed` (returned as that exact value), unless the pair is
    listed in `free`. The stored outputs of the optimiser agree with the tabulated values to 1e-8; any other stored
    value raises ValueError. Returns ({pair: exact value}, sorted free pairs)."""
    free = {tuple(sorted(p)) for p in free}
    fixed, seen = {}, set()
    for (i, j), v in raw.items():
        i, j = min(i, j), max(i, j)
        if i // sites_per_party == j // sites_per_party:
            continue
        seen.add((i, j))
        if (i, j) in free:
            continue
        v = v - modulus * np.round(v / modulus)
        if abs(v) <= COUPLING_TOL:
            continue
        nearest = min(allowed, key=lambda a: abs(a - v))
        if abs(nearest - v) > COUPLING_TOL:
            raise ValueError(f"stored coupling {v!r} of the pair {(i, j)} is not a value of Table IV and is not free")
        fixed[(i, j)] = float(nearest)
    missing = sorted(free - seen)
    if missing:
        raise ValueError(f"free couplings {missing} are not in the stored data")
    return fixed, sorted(free)


def table_iv_states() -> list[dict]:
    """The fourteen rows of Table IV (see the module docstring)."""
    pairs = lambda c: {(int(i), int(j)): float(v) for i, j, v in c}
    first = lambda name: pairs(load_data_file(name)["states"][0]["couplings"])
    graphs = {e["label"]: e for e in load_data_file("ame_graph_states.json")["states"]}
    qutrits = {e["label"]: e for e in load_data_file("qutrits_density_density.json")["states"]}
    qk = lambda lab: {(a, b): t / QUTRIT_UNIT for a, b, t in qutrits[lab]["theta"]}
    ame64 = [e for e in load_data_file("ame64_solutions.json")["states"] if e.get("start") == 5 and "rounded" not in e["label"]][0]

    def family(name):
        f = load_data_file(name)
        return {tuple(sorted(e)): 1.0 for e in f["graph_edges"]}, [tuple(sorted(f["bond"]))]

    q2, q4 = (1, -1, 0.5, -0.5), (1, -1, 0.5, -0.5, 0.25, -0.25)
    graph = lambda label, r: exact_couplings(pairs(graphs[label]["couplings"]), r, 2.0, (1, -1))
    qutrit = lambda label, free=(): exact_couplings(qk(label), 1, 3.0, (1, -1), free)
    rows = [  # label, n, d, ||H||_2 of Table IV, (couplings, free couplings); free pairs as in Table IV, sites from 0
        ("AME(4,4), Fig. 2", 4, 4, 3.46, exact_couplings(first("ame44_nonstabilizer_couplings.json"), 2, 2.0, q4)),
        ("AME(4,4), Latin square, Fig. 4", 4, 4, 3.19, exact_couplings(first("ame44_latin_square_couplings.json"), 2, 2.0, q4)),
        ("AME(4,4), family, Fig. 3", 4, 4, 3.00, family("ame44_family.json")),
        ("AME(4,8), family, Fig. 6", 4, 8, 3.61, family("ame48_family.json")),
        ("AME(4,8), Fig. 5", 4, 8, 4.21, exact_couplings(first("ame48_ising832.json"), 3, 2.0, q4)),
        ("AME(5,2) graph state", 5, 2, 2.24, graph("AME(5,2) ring", 1)),
        ("AME(6,2) graph state", 6, 2, 3.00, graph("AME(6,2) circulant", 1)),
        ("AME(4,4) ring graph", 4, 4, 2.83, graph("AME(4,4) graph of Casas et al. (2026)", 2)),
        ("AME(5,4), Fig. 11(a)", 5, 4, 4.21, exact_couplings(first("ame54_solutions.json"), 2, 2.0, q2, [(0, 2)])),
        ("AME(6,4), Fig. 11(b)", 6, 4, 5.20, exact_couplings(pairs(ame64["couplings"]), 2, 2.0, q2, [(1, 7), (9, 10)])),
        ("AME(3,3)", 3, 3, 0.94, ({(0, 1): 1.0, (1, 2): 1.0}, [])),
        ("AME(4,3), Fig. 13(a)", 4, 3, 1.33, qutrit("AME(4,3) density-density, start 1", [(0, 2)])),
        ("AME(5,3), Fig. 13(b)", 5, 3, 1.76, qutrit("AME(5,3) density-density, start 2", [(0, 1)])),
        ("AME(6,3), Fig. 13(c)", 6, 3, 2.21, qutrit("AME(6,3) density-density, start 7")),
    ]
    out = []
    for label, n, d, norm, (fixed, free) in rows:
        r = {2: 1, 3: 1, 4: 2, 8: 3}[d]
        out.append(dict(label=label, n=n, d=d, sites_per_party=r, n_sites=n * r, couplings=fixed, free=free, norm_paper=norm))
    return out


def final_state(row: dict, free_values=None, time_fraction: float = 1.0) -> np.ndarray:
    """State of a Table IV row at t = time_fraction * tau_0 (qubits, Eq. (8)) or tau_3 (qutrits, Eq. (32)).
    free_values: {pair: value} for the free couplings (default all zero). Returns a flat vector with consecutive
    parties (party 0 most significant)."""
    J = dict(row["couplings"])
    J.update(free_values or {})
    if row["d"] == 3:
        tables = density_density_phase_tables(3, {k: QUTRIT_UNIT * v for k, v in J.items()})
        return qudit_phase_state(row["n"], 3, tables, time_fraction)
    return ising_evolution_state(row["n_sites"], J, time_fraction)
