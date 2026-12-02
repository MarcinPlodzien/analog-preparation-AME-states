#!/usr/bin/env python3
"""Independent check that the thirteen couplings of Fig. 4 (Table IV, row "AME(4,4), Fig. 4"; read from
data/ame44_latin_square_couplings.json) prepare a state locally equivalent to the Latin-square AME(4,4) state
|psi_Latin> = (1/4) sum_ij |i,j>|Phi_ij> of Hontarenko and Zyczkowski (2026), arXiv:2610.17170, Eqs. (F1), (F2) of
the paper, as stated in Sec. III A: maximised overlap of Eq. (27) equal to one, moments m_2 = 208, m_4 = 256 for all
pairings.

The array Phi_ij is transcribed from Fig. 2 of that reference. Transcription checks against its text: 36 nonzero
amplitudes, m_2 = 208, stabilizer Renyi entropy over the 8-qubit Pauli strings equal to ln(2048/291).
Assertions (exit status 1 if one fails): both states AME (residual below 1e-12) with (m_2, m_4) = (208, 256) for the
three pairings within 1e-9; the sixteen cells orthonormal; 36 nonzero amplitudes; the entropy value; maximised overlap
above 1 - 1e-9; control: the overlap with the GF(4) stabilizer state, whose moments are (256, 256), stays below 0.999.
Only numpy. Usage: python verify/stored_data/verify_latin_square_equivalence.py
"""
import itertools
import json
import os
import sys

import numpy as np

d, N = 4, 8
HERE = os.path.dirname(os.path.abspath(__file__))

# ---- state of the Ising evolution, Eq. (8): psi_x = 2^{-N/2} exp(-i pi/4 sum J_ij z_i z_j); parties (q1q2)(q3q4)(q5q6)(q7q8)
with open(os.path.join(HERE, "..", "..", "data", "ame44_latin_square_couplings.json")) as f:
    entry = json.load(f)["states"][0]
J = {(int(i) + 1, int(j) + 1): float(v) for i, j, v in entry["couplings"]}          # qubits numbered from 1
z = 1 - 2*np.array(list(itertools.product([0,1], repeat=N)))
phase = sum(v*z[:,i-1]*z[:,j-1] for (i,j), v in J.items())
psiI = (np.exp(-1j*np.pi/4*phase)/2**(N/2)).reshape((d,)*4)

# ---- Latin-square state; numerals label the third party, letters A-D (-> 0-3) the fourth
L = {'A':0,'B':1,'C':2,'D':3}; s = 1/np.sqrt(2)
cells = {(0,0):[(1,'0A')],(0,1):[(1,'1C')],(0,2):[(s,'2B'),(s,'3D')],(0,3):[(s,'2B'),(-s,'3D')],
 (1,0):[(1,'2D')],(1,1):[(1,'3B')],(1,2):[(s,'0C'),(-s,'1A')],(1,3):[(s,'0C'),(s,'1A')],
 (2,0):[(s,'1B'),(s,'3C')],(2,1):[(s,'0D'),(-s,'2A')],(2,2):[(-.5,'0B'),(-.5,'1D'),(-.5,'2C'),(.5,'3A')],(2,3):[(.5,'0B'),(-.5,'1D'),(.5,'2C'),(.5,'3A')],
 (3,0):[(s,'1B'),(-s,'3C')],(3,1):[(s,'0D'),(s,'2A')],(3,2):[(.5,'0B'),(.5,'1D'),(-.5,'2C'),(.5,'3A')],(3,3):[(-.5,'0B'),(.5,'1D'),(.5,'2C'),(.5,'3A')]}
T = np.zeros((d,)*4)
for (i,j), terms in cells.items():
    for c, kl in terms: T[i,j,int(kl[0]),L[kl[1]]] += c
psiL = T/d

# ---- stabilizer state over GF(4), (1/4) sum |x,y,x+y,x+eta y>  (control)
mul = np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]])
psiS = np.zeros((d,)*4)
for a in range(4):
    for b in range(4): psiS[a,b,a^b,a^mul[2,b]] = 1/4

PAIRINGS = [(0,1,2,3),(0,2,1,3),(0,3,1,2)]
def ame_residual(p):
    return max(np.abs((lambda M: M@M.conj().T)(np.transpose(p,o).reshape(16,16)) - np.eye(16)/16).max() for o in PAIRINGS)
def moments(p, order, ks=(2,4)):
    U = d*np.transpose(p, order).reshape(16,16)
    UU = np.kron(U,U); idx = np.arange(256).reshape(4,4,4,4)
    P = np.zeros((256,256)); P[idx.transpose(0,3,2,1).ravel(), idx.ravel()] = 1
    I = P@UU.conj().T@P@UU
    return tuple(np.trace(np.linalg.matrix_power(I,k)) for k in ks)
def apply(Us, b):
    for m in range(4): b = np.moveaxis(np.tensordot(Us[m], b, axes=([1],[m])), 0, m)
    return b
def max_lu_overlap(a, b, starts=200, seed=1):
    """max |<a|U_A x U_B x U_C x U_D|b>|^2 by alternating polar updates of one unitary at a time."""
    rng = np.random.default_rng(seed); best = (0, None)
    for st in range(starts):
        Us = [np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0] for _ in range(4)]
        prev = -1
        for _ in range(5000):
            for k in range(4):
                bb = apply([Us[m] if m != k else np.eye(4) for m in range(4)], b)
                M = np.tensordot(np.moveaxis(bb,k,0), np.moveaxis(a.conj(),k,0), axes=([1,2,3],[1,2,3]))
                W, S, Vh = np.linalg.svd(M); Us[k] = (W@Vh).conj().T
            ov = abs(np.vdot(a, apply(Us, b)))**2
            if abs(ov-prev) < 1e-15: break
            prev = ov
        if ov > best[0]: best = (ov, [u.copy() for u in Us])
        if best[0] > 1-1e-13: break
    return best[0], best[1], st+1
def sre_qubits(p):
    """stabilizer Renyi-2 entropy over 8-qubit Pauli strings (natural log)."""
    ops = [np.eye(2), np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]
    q0 = p.reshape((2,)*N); tot = 0
    for combo in itertools.product(range(4), repeat=N):
        q = q0
        for m, c in enumerate(combo): q = np.moveaxis(np.tensordot(ops[c], q, axes=([1],[m])), 0, m)
        tot += abs(np.vdot(q0, q))**4
    return -np.log(tot/2**N)

CHECKS = []
def check(statement, condition):
    """Record one assertion; the script exits with status 1 if any is false."""
    CHECKS.append(bool(condition))
    print(f"[{'ok' if condition else 'FAIL'}] {statement}")

print("state      nonzero  AME residual   (m_2, m_4) for the pairings AB|CD, AC|BD, AD|BC")
expected = {"Fig. 4 couplings": (208, 256), "Latin square": (208, 256), "GF(4) stabilizer": (256, 256)}
for name, p in [("Fig. 4 couplings", psiI), ("Latin square", psiL), ("GF(4) stabilizer", psiS)]:
    ms = [moments(p, o) for o in PAIRINGS]
    print(f"{name:17s} {np.count_nonzero(np.abs(p)>1e-12):4d}  {ame_residual(p):.1e}      "
          + ", ".join(f"({m2.real:.6f}, {m4.real:.6f})" for m2, m4 in ms))
    check(f"{name}: AME, residual below 1e-12", ame_residual(p) < 1e-12)
    check(f"{name}: (m_2, m_4) = {expected[name]} for the three pairings",
          all(abs(m2 - expected[name][0]) < 1e-9 and abs(m4 - expected[name][1]) < 1e-9 for m2, m4 in ms))
check("number of stored couplings is thirteen", len(J) == 13)
check("Latin-square state has 36 nonzero amplitudes", np.count_nonzero(np.abs(psiL) > 1e-12) == 36)
gram = np.einsum('ijx,abx->ijab', T.reshape(4,4,16).conj(), T.reshape(4,4,16)).reshape(16,16)
check("the sixteen cells are orthonormal (1e-12)", np.abs(gram - np.eye(16)).max() < 1e-12)
sre = sre_qubits(psiL)
print(f"stabilizer Renyi entropy = {sre:.10f}, ln(2048/291) = {np.log(2048/291):.10f}")
check("stabilizer Renyi entropy equals ln(2048/291) (1e-9)", abs(sre - np.log(2048/291)) < 1e-9)
print(f"overlap |<Latin|Fig. 4 state>|^2 without local unitaries = {abs(np.vdot(psiL, psiI))**2:.4f}")
ov, Us, n = max_lu_overlap(psiL, psiI)
print(f"maximised overlap, Latin square with the Fig. 4 state = {ov:.15f} (1 - F = {1-ov:.1e}, {n} starts); "
      f"unitarity error {max(np.abs(u@u.conj().T-np.eye(4)).max() for u in Us):.1e}")
check("maximised overlap of Eq. (27) above 1 - 1e-9", ov > 1 - 1e-9)
ovc, _, _ = max_lu_overlap(psiL, psiS, starts=50)
print(f"control: maximised overlap, Latin square with the GF(4) stabilizer state = {ovc:.6f}")
check("control overlap below 0.999", ovc < 0.999)
print("RESULT:", "PASS" if all(CHECKS) else "FAIL")
sys.exit(0 if all(CHECKS) else 1)
