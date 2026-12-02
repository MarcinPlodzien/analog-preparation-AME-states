#!/usr/bin/env python3
"""From-scratch check of the exhaustive search over unit couplings of Sec. III A.

Claim: among all sets of couplings J_ij in {0, 1} between qubits of different parties of four ququarts (24 pairs), the
smallest AME graph states have eight couplings, and the ring graph of Table IV is one of them.
Method, independent of the loss: a graph state is AME(4,4) when for each balanced cut (AB|CD, AC|BD, AD|BC) the 4 x 4
block of the adjacency matrix between the qubits of the two sides has full rank over GF(2), because the entanglement
entropy of a graph state across a cut equals the GF(2) rank of that block (Hein et al. (2006)). Cross-check: the
AME property of every eight-coupling solution is tested on the state itself, Eq. (9).
Only numpy and itertools.
Run: python verify/from_scratch/check_minimal_ame44_graph_states.py
"""
import itertools

import numpy as np

from common import Report, qubit_state, row

rep = Report("Smallest AME(4,4) graph states, exhaustive search over unit couplings")
parties = [(1, 2), (3, 4), (5, 6), (7, 8)]
pairs = [(i, j) for a in range(4) for b in range(a + 1, 4) for i in parties[a] for j in parties[b]]
cuts = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def rank_gf2(M):
    """Rank of a binary matrix over GF(2) by Gaussian elimination."""
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = [i for i in range(r, M.shape[0]) if M[i, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


def is_ame_graph(edges):
    A = np.zeros((9, 9), np.uint8)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    for S, T in cuts:
        rows_ = [q for p in S for q in parties[p]]
        cols = [q for p in T for q in parties[p]]
        if rank_gf2(A[np.ix_(rows_, cols)]) < 4:
            return False
    return True


counts = {k: sum(is_ame_graph(e) for e in itertools.combinations(pairs, k)) for k in range(9)}
rep.compare("AME graph states with at most seven unit couplings", 0, sum(counts[k] for k in range(8)), 0)
rep.compare("AME graph states with eight unit couplings exist", True, counts[8] > 0, 0)
print(f"number of eight-coupling AME graph states: {counts[8]}")
ring = tuple(sorted(row("AME(4,4) ring graph")["J"]))
rep.compare("ring graph of Table IV (data) is AME by the rank test", True, is_ame_graph(ring), 0)
rep.compare("ring graph of Table IV has eight couplings", 8, len(ring), 0)


def residual(psi):
    t = psi.reshape(4, 4, 4, 4)
    w = 0.0
    for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
        M = t.transpose(perm).reshape(16, 16)
        w = max(w, np.abs(M @ M.conj().T - np.eye(16) / 16).max())
    return w


solutions = [e for e in itertools.combinations(pairs, 8) if is_ame_graph(e)]
rep.compare("state check of all eight-coupling solutions: max residual", 0.0,
            max(residual(qubit_state({p: 1.0 for p in e}, 8)) for e in solutions), 1e-12)
rep.finish()
