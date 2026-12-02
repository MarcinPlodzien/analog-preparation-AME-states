#!/usr/bin/env python3
"""The real AME(4,6) state |psi_96> of Hontarenko and Zyczkowski (2026), arXiv:2610.17170,
built from a quantum Latin square of order six (Sec. III E and Appendix F 2 'AME(4,6) state').

|psi_96> = (1/6) sum_{i,j} |i, j> |Phi_ij>; each cell |Phi_ij> of the parties C, D has two terms of amplitude
+-1/sqrt(2) or four terms of amplitude +-1/2. TABLE transcribes Table 2 of the reference, which lists 2 T_ijkl with
psi_ijkl = T_ijkl / 6; the letters A..F of the fourth party are written 0..5.

Importable: latin46() returns psi[i, j, k, l]; moments(psi, d, ks, order) returns the moments m_k = Tr[I(U)^k] of the
echo operator I(U) = S_24 (U^dag x U^dag) S_24 (U x U), U = d psi reshaped to (A B) x (C D), for the pairing `order`.
Run as a script: prints the norm, the 96 nonzero amplitudes, L_AME and the residual Delta (both zero), and m_1, m_2, m_4
for the pairings AB|CD, AC|BD, AD|BC (m_2 = 108 for all; m_4 = 264, 2511/8, 2487/8, Appendix F 2).
Usage: python scripts/ame46_latin_square/latin46_state.py
"""
import os
import sys
import numpy as np
s = np.sqrt(2.0)
# (i,j): list of (k,l,2T)
TABLE = {
(0,0):[(1,2,s),(2,5,-s)], (0,1):[(2,0,s),(3,4,-s)], (0,2):[(1,1,-1),(3,0,1),(4,3,-1),(5,5,1)],
(0,3):[(0,3,-s),(4,2,-s)], (0,4):[(1,5,1),(3,3,-1),(4,0,1),(5,1,-1)], (0,5):[(0,1,s),(5,4,s)],
(1,0):[(3,1,s),(5,0,-s)], (1,1):[(0,4,-1),(1,5,-1),(2,2,1),(5,1,-1)], (1,2):[(2,3,-s),(4,4,-s)],
(1,3):[(0,4,1),(1,1,-1),(2,2,1),(5,5,-1)], (1,4):[(0,3,s),(4,2,-s)], (1,5):[(1,0,s),(3,5,s)],
(2,0):[(4,1,-s),(5,3,-s)], (2,1):[(0,4,1),(1,1,1),(2,2,1),(5,5,1)], (2,2):[(0,0,s),(3,2,-s)],
(2,3):[(0,4,1),(1,5,-1),(2,2,-1),(5,1,-1)], (2,4):[(2,0,-s),(3,4,-s)], (2,5):[(1,3,-s),(4,5,s)],
(3,0):[(0,5,s),(1,4,s)], (3,1):[(0,0,s),(3,2,s)], (3,2):[(1,5,1),(3,3,1),(4,0,-1),(5,1,-1)],
(3,3):[(2,3,-s),(4,4,s)], (3,4):[(1,1,1),(3,0,1),(4,3,-1),(5,5,-1)], (3,5):[(2,1,-s),(5,2,s)],
(4,0):[(0,2,1),(2,4,-1),(3,0,1),(4,3,1)], (4,1):[(1,3,s),(4,5,s)], (4,2):[(0,1,s),(5,4,-s)],
(4,3):[(1,0,s),(3,5,-s)], (4,4):[(2,1,s),(5,2,s)], (4,5):[(0,2,1),(2,4,1),(3,3,1),(4,0,1)],
(5,0):[(0,2,1),(2,4,1),(3,3,-1),(4,0,-1)], (5,1):[(4,1,s),(5,3,-s)], (5,2):[(1,2,-s),(2,5,-s)],
(5,3):[(3,1,s),(5,0,s)], (5,4):[(0,5,-s),(1,4,s)], (5,5):[(0,2,-1),(2,4,1),(3,0,1),(4,3,1)],
}
def latin46():
    psi = np.zeros((6,6,6,6))
    for (i,j),terms in TABLE.items():
        for k,l,t2 in terms: psi[i,j,k,l] = t2/2/6
    return psi

def moments(psi, d, ks=(1,2,4), order=(0,1,2,3)):
    """m_k = Tr[I(U)^k], I = S24 (U^+ x U^+) S24 (U x U), U_(ab),(cd) = d psi_abcd."""
    p = np.transpose(psi, order)
    U = d*p.reshape(d*d, d*d)
    D = d*d
    UU = np.kron(U, U)
    S = np.zeros((D*D, D*D))                     # S_24: swaps the second party between the two copies
    idx = np.arange(D*D).reshape(d,d,d,d)          # (a,b,a',b')
    perm = np.transpose(idx,(0,3,2,1)).ravel()
    S[perm, np.arange(D*D)] = 1
    W = UU.conj().T @ S @ UU
    I = S @ W
    out = {}; M = np.eye(D*D)
    for k in range(1, max(ks)+1):
        M = M @ I
        if k in ks: out[k] = float(np.real(np.trace(M)))
    return out

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root, for ameq
    from ameq.loss import ame_loss, ame_residual
    psi = latin46()
    print("norm", np.sum(psi**2), "nonzero", np.count_nonzero(psi))
    print("loss", ame_loss(psi.ravel(), 4, 6), "residual", ame_residual(psi.ravel(), 4, 6))
    for o in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
        print(o, moments(psi, 6, order=o))
