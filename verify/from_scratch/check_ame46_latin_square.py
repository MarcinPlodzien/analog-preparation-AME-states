#!/usr/bin/env python3
"""From-scratch check of the Latin-square AME(4,6) state and of its six-level qudit sequence (Sec. III E,
Appendix F 2, Eqs. (F3), (F4), (F8)-(F10)).

The 96 nonzero entries of the target |psi_96> are embedded below, transcribed from the table of complete coefficients
of the 96-term representative of M. Hontarenko and K. Zyczkowski (2026), arXiv:2610.17170; each listed number is
2 T_ijkl and psi_ijkl = T_ijkl / 6.
Claims checked:
* 36 orthonormal real cells, each with two terms of amplitude +-1/sqrt(2) or four of amplitude +-1/2 (App. F 2);
* AME property on the three balanced cuts; m_2 = 108 for all 24 orderings of the parties; m_4 = 264, 2511/8, 2487/8
  when A is paired with B, C, D (App. F 2);
* the nonzero amplitudes take two different moduli (Sec. III E);
* Eq. (F4): (U_96 x 1)|Omega_6>_AC |Omega_6>_BD = |psi_96> with U_96 = 6 psi as a 36 x 36 matrix, Eq. (18);
* Eq. (F8): the K = 16 sequence of data/derived/ame46_latin_square/qudit_K16_sequence.json, applied with the two-level
  rotations of Eq. (F9) (data key "two_level_rotations"), the drive layers of Eq. (F10) and the diagonal coupling evolutions of
  Eq. (F7) with the operators {Z, n, n^2, Zn, Zn^2} (data key "evolutions"), reproduces U_96 up to a global phase, with
  17 drive layers of at most fifteen two-level rotations per party.
Only numpy and scipy.linalg.expm.
Run: python verify/from_scratch/check_ame46_latin_square.py
"""
import itertools
import json
import os

import numpy as np
from scipy.linalg import expm

from common import DATA_DIR, Report, echo_moments

rep = Report("Latin-square AME(4,6) state and its K = 16 six-level sequence")

TABLE_2T = {
    (0,0): [(1,2,'+r2'), (2,5,'-r2')],
    (0,1): [(2,0,'+r2'), (3,4,'-r2')],
    (0,2): [(1,1,'-1'), (3,0,'+1'), (4,3,'-1'), (5,5,'+1')],
    (0,3): [(0,3,'-r2'), (4,2,'-r2')],
    (0,4): [(1,5,'+1'), (3,3,'-1'), (4,0,'+1'), (5,1,'-1')],
    (0,5): [(0,1,'+r2'), (5,4,'+r2')],
    (1,0): [(3,1,'+r2'), (5,0,'-r2')],
    (1,1): [(0,4,'-1'), (1,5,'-1'), (2,2,'+1'), (5,1,'-1')],
    (1,2): [(2,3,'-r2'), (4,4,'-r2')],
    (1,3): [(0,4,'+1'), (1,1,'-1'), (2,2,'+1'), (5,5,'-1')],
    (1,4): [(0,3,'+r2'), (4,2,'-r2')],
    (1,5): [(1,0,'+r2'), (3,5,'+r2')],
    (2,0): [(4,1,'-r2'), (5,3,'-r2')],
    (2,1): [(0,4,'+1'), (1,1,'+1'), (2,2,'+1'), (5,5,'+1')],
    (2,2): [(0,0,'+r2'), (3,2,'-r2')],
    (2,3): [(0,4,'+1'), (1,5,'-1'), (2,2,'-1'), (5,1,'-1')],
    (2,4): [(2,0,'-r2'), (3,4,'-r2')],
    (2,5): [(1,3,'-r2'), (4,5,'+r2')],
    (3,0): [(0,5,'+r2'), (1,4,'+r2')],
    (3,1): [(0,0,'+r2'), (3,2,'+r2')],
    (3,2): [(1,5,'+1'), (3,3,'+1'), (4,0,'-1'), (5,1,'-1')],
    (3,3): [(2,3,'-r2'), (4,4,'+r2')],
    (3,4): [(1,1,'+1'), (3,0,'+1'), (4,3,'-1'), (5,5,'-1')],
    (3,5): [(2,1,'-r2'), (5,2,'+r2')],
    (4,0): [(0,2,'+1'), (2,4,'-1'), (3,0,'+1'), (4,3,'+1')],
    (4,1): [(1,3,'+r2'), (4,5,'+r2')],
    (4,2): [(0,1,'+r2'), (5,4,'-r2')],
    (4,3): [(1,0,'+r2'), (3,5,'-r2')],
    (4,4): [(2,1,'+r2'), (5,2,'+r2')],
    (4,5): [(0,2,'+1'), (2,4,'+1'), (3,3,'+1'), (4,0,'+1')],
    (5,0): [(0,2,'+1'), (2,4,'+1'), (3,3,'-1'), (4,0,'-1')],
    (5,1): [(4,1,'+r2'), (5,3,'-r2')],
    (5,2): [(1,2,'-r2'), (2,5,'-r2')],
    (5,3): [(3,1,'+r2'), (5,0,'+r2')],
    (5,4): [(0,5,'-r2'), (1,4,'+r2')],
    (5,5): [(0,2,'-1'), (2,4,'+1'), (3,0,'+1'), (4,3,'+1')],
}

VALUE = {'+1': 1.0, '-1': -1.0, '+r2': np.sqrt(2), '-r2': -np.sqrt(2)}
T = np.zeros((6, 6, 6, 6))
for (i, j), cell in TABLE_2T.items():
    for k, l, v in cell:
        T[i, j, k, l] = VALUE[v] / 2
psi = T / 6
cells = T.reshape(36, 36)
rep.compare("nonzero amplitudes of psi_96", 96, int(np.count_nonzero(psi)), 0)
rep.compare("36 cells orthonormal: max |<Phi_ij|Phi_kl> - delta|", 0.0, np.abs(cells @ cells.T - np.eye(36)).max(), 1e-12)
rep.compare("terms per cell", "[2, 4]", str(sorted(set(int(np.count_nonzero(c)) for c in cells))), 0)
amps = sorted(set(np.round(np.abs(cells[cells != 0]), 12)))
rep.compare("cell amplitudes 1/2 and 1/sqrt(2): largest deviation", 0.0,
            np.abs(np.array(amps) - [0.5, 1 / np.sqrt(2)]).max() if len(amps) == 2 else 1.0, 1e-12)
rep.compare("distinct moduli of the nonzero amplitudes of psi_96", 2, len(set(np.round(np.abs(psi[psi != 0]), 12))), 0)
worst = 0.0
for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
    M = psi.transpose(perm).reshape(36, 36)
    worst = max(worst, np.abs(M @ M.T - np.eye(36) / 36).max())
rep.compare("AME residual of psi_96", 0.0, worst, 1e-12)
m2 = [echo_moments(psi.transpose(p).reshape(-1), (6, 6, 6, 6), ks=(2,))[2].real for p in itertools.permutations(range(4))]
rep.compare("m_2, smallest over 24 orderings", 108, min(m2), 1e-9)
rep.compare("m_2, largest over 24 orderings", 108, max(m2), 1e-9)
for label, perm, m4 in (("A with B", (0, 1, 2, 3), 264), ("A with C", (0, 2, 1, 3), 2511 / 8), ("A with D", (0, 3, 1, 2), 2487 / 8)):
    rep.compare(f"m_4 ({label})", m4, echo_moments(psi.transpose(perm).reshape(-1), (6, 6, 6, 6), ks=(4,))[4], 1e-9)

U96 = 6 * psi.reshape(36, 36)
rep.compare("U_96 orthogonal: max |U_96 U_96^T - 1|", 0.0, np.abs(U96 @ U96.T - np.eye(36)).max(), 1e-12)
# Eq. (F4) with explicit Kronecker products: |Omega_6>_AC |Omega_6>_BD as a vector on A, C, B, D, reordered to
# A, B, C, D, and U_96 on A, B. With U_96 defined as the matrix of psi_96 the equality holds by construction; the row
# tests the ordering of the parties, and the unitarity above is the content of Eq. (F4).
omega = np.eye(6).reshape(36) / np.sqrt(6)
pairs = np.kron(omega, omega).reshape(6, 6, 6, 6).transpose(0, 2, 1, 3).reshape(1296)
rep.compare("Eq. (F4): max |(U_96 x 1_CD)|Omega>_AC|Omega>_BD - psi_96|", 0.0,
            np.abs(np.kron(U96, np.eye(36)) @ pairs - psi.reshape(1296)).max(), 1e-14)

with open(os.path.join(DATA_DIR, "derived", "ame46_latin_square", "qudit_K16_sequence.json")) as f:
    seq = json.load(f)
x = np.array([a // 3 for a in range(6)])
y = np.array([a % 3 for a in range(6)])                       # level a = 3x + y
OPS = {"Z": (-1.0) ** x, "n": y * 1.0, "n^2": y ** 2 * 1.0, "Zn": (-1.0) ** x * y, "Zn^2": (-1.0) ** x * y ** 2}


def two_level_rotation(a, theta, phi):
    """Eq. (F9): exp[-i theta (e^{i phi}|a+1><a| + h.c.)]."""
    h = np.zeros((6, 6), complex)
    h[a + 1, a] = np.exp(1j * phi)
    h[a, a + 1] = np.exp(-1j * phi)
    return expm(-1j * theta * h)


def drive_layer(spec):
    """Eq. (F10): level phases exp(i sum delta_a |a><a|) first, then the listed two-level rotations in order."""
    R = np.diag(np.exp(1j * np.array(spec["phase_shifts"])))
    for p in spec["two_level_rotations"]:
        a, b = p["levels"]
        assert b == a + 1
        R = two_level_rotation(a, p["area"], p["phase"]) @ R
    return R, len(spec["two_level_rotations"])


def coupling_evolution(q):
    """Eq. (F7) with g = 0: exp(-i sum J_mu,nu O_mu,A O_nu,B), diagonal; keys such as 'Zn_A n^2_B'."""
    G = np.zeros(36)
    for key, val in q.items():
        oa, ob = key.split(" ")
        G += val * np.kron(OPS[oa[:-2]], OPS[ob[:-2]])
    return np.diag(np.exp(-1j * G))


U = np.eye(36, dtype=complex)
most = 0
for k in range(seq["K"] + 1):
    RA, nA = drive_layer([s for s in seq["rotations"][k] if s["party"] == "A"][0])
    RB, nB = drive_layer([s for s in seq["rotations"][k] if s["party"] == "B"][0])
    most = max(most, nA, nB)
    U = np.kron(RA, RB) @ U
    if k < seq["K"]:
        U = coupling_evolution(seq["evolutions"][k]) @ U
phase = np.trace(U96.conj().T @ U) / 36
rep.compare("K, number of coupling evolutions", 16, seq["K"], 0)
rep.compare("number of drive layers", 17, len(seq["rotations"]), 0)
rep.compare("at most fifteen two-level rotations per party and layer", True, most <= 15, 0)
rep.compare("Eq. (F8): |Tr(U_96^dag U)|/36", 1.0, abs(phase), 1e-12)
rep.compare("Eq. (F8): max |U - e^{i chi} U_96|", 0.0, np.abs(U - phase / abs(phase) * U96).max(), 1e-10)
rep.finish()
