#!/usr/bin/env python3
"""AME(3,3) from the qutrit evolution with two couplings (Appendix E 4:
'For three qutrits the two couplings K_12 = K_23 = 1, the fewest that connect all qutrits, give an AME(3,3) state';
row AME(3,3) of Table IV).

The qutrit evolution from the equal superposition, psi_x = 3^{-3/2} exp(-i (2 pi/3) sum K_ij x_i x_j); a state of three
qutrits is AME when every single-qutrit reduced state is 1/3. Prints the largest entry of rho_k - 1/3 for: one coupling
(not AME), the path K_12 = K_23 = 1 (AME), the path with K_23 = 2 (AME), the triangle (AME), the path with couplings 1/2
(not AME).
Plain numpy. Usage: python scripts/check_ame33_qutrits.py
"""
import itertools

import numpy as np


def state(K):
    """Three-qutrit state of the qutrit evolution with couplings {(i, j): K_ij} (0-based qutrits)."""
    psi=np.zeros((3,3,3),complex)
    for x in itertools.product(range(3),repeat=3):
        psi[x]=np.exp(-1j*2*np.pi/3*sum(v*x[i]*x[j] for (i,j),v in K.items()))
    return psi/np.sqrt(27)
def res(psi):
    """Largest entry of rho_k - 1/3 over the three single-qutrit reduced states."""
    r=0
    for k in range(3):
        M=np.moveaxis(psi,k,0).reshape(3,9); r=max(r,np.abs(M@M.conj().T-np.eye(3)/3).max())
    return r


CASES = [("one coupling K_12 = 1", {(0, 1): 1}, False), ("K_12 = K_23 = 1 (Table IV)", {(0, 1): 1, (1, 2): 1}, True),
         ("K_12 = 1, K_23 = 2", {(0, 1): 1, (1, 2): 2}, True), ("triangle of unit couplings", {(0, 1): 1, (1, 2): 1, (0, 2): 1}, True),
         ("K_12 = K_23 = 1/2", {(0, 1): .5, (1, 2): .5}, False)]
ok = True
for name, K, ame in CASES:
    residual = res(state(K))
    passed = (residual < 1e-12) if ame else (residual > 0.1)
    ok &= passed
    print(f"{name}: residual {residual:.2e}, expected {'AME' if ame else 'not AME'}: {'PASS' if passed else 'FAIL'}")
raise SystemExit(0 if ok else 1)
