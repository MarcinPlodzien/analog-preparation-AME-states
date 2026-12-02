#!/usr/bin/env python3
"""From-scratch check of the qutrit statements of Secs. III C, III D and Appendix E 4 and of the speed-limit ratios.

(a) Sec. III C: no graph of three couplings on four qutrits gives an AME state (all twenty graphs, every coupling on
    the grid of multiples of 1/4 in [0, 3), which contains the integer values; couplings matter modulo 3; the
    smallest residual on the grid is far from zero), whereas the ring of four couplings of Table IV does;
    for three qutrits a single coupling is not enough and K_12 = K_23 = 1 gives an AME(3,3) state.
(b) Appendix E 4: for the AME(5,3) family (free coupling K_12, Table IV) the grouping (A)(B)|(C)(DE) gives the same
    moments along the family, while (A)(C)|(B)(DE) gives m_2 = 9 throughout and an m_4 that changes with K_12.
(c) Sec. III D: the action of Eq. (34), pi/4 ||H||_2 for qubits and (2 pi/3)(2/3)(sum K^2)^(1/2) for qutrits, divided by
    the speed-limit bound arccos|<psi_0|psi_J>| of Eq. (35); the largest ratio is about 2.6 (AME(6,4)) among the
    qubit states of Table IV and about 3.1 (AME(6,3)) among the qutrit states.
Couplings read from data/*.json. Only numpy.
Run: python verify/from_scratch/check_qutrits_and_speed_limit.py
"""
import itertools

import numpy as np

from common import Report, ame_residual, echo_moments, qubit_state, qutrit_state, row, table_iv_rows

rep = Report("Qutrit evolutions and speed-limit ratios, recomputed from data/*.json")
best = 1.0
for E in itertools.combinations(list(itertools.combinations(range(1, 5), 2)), 3):
    for vals in itertools.product(np.arange(12) / 4, repeat=3):
        best = min(best, ame_residual(qutrit_state(dict(zip(E, vals)), 4).reshape((3,) * 4)))
rep.compare("four qutrits, three couplings: smallest AME residual on the grid exceeds 0.1", True, bool(best > 0.1), 0)
print(f"smallest AME residual of the three-coupling evolutions: {best:.3f}")
r43 = row("AME(4,3)")
rep.compare("AME(4,3) ring of four couplings (Table IV): residual", 0.0, ame_residual(qutrit_state(r43["J"], 4).reshape((3,) * 4)), 1e-12)
best3 = min(ame_residual(qutrit_state({p: v}, 3).reshape((3,) * 3)) for p in itertools.combinations(range(1, 4), 2)
            for v in np.linspace(0, 3, 31))
rep.compare("three qutrits, one coupling: smallest residual exceeds 0.1", True, bool(best3 > 0.1), 0)
rep.compare("AME(3,3) from K_12 = K_23 = 1: residual", 0.0, ame_residual(qutrit_state({(1, 2): 1, (2, 3): 1}, 3).reshape((3,) * 3)), 1e-12)

r53 = row("AME(5,3)")
free = r53["free"][0]
m4_AC = []
for Kf in (0.0, 0.2, 0.5, 0.8, 1.3):
    K = dict(r53["J"])
    K[free] = Kf
    psi = qutrit_state(K, 5).reshape((3,) * 5)
    mAB = echo_moments(psi.reshape(-1), (3, 3, 3, 9))
    mAC = echo_moments(psi.transpose(0, 2, 1, 3, 4).reshape(-1), (3, 3, 3, 9))
    rep.compare(f"AME(5,3), K_12 = {Kf}: AME residual", 0.0, ame_residual(psi), 1e-12)
    rep.compare(f"AME(5,3), K_12 = {Kf}: (A)(B)|(C)(DE) m_4 equals its value at K_12 = 0", 9.0, mAB[4], 1e-9)
    rep.compare(f"AME(5,3), K_12 = {Kf}: (A)(C)|(B)(DE) m_2", 9.0, mAC[2], 1e-9)
    m4_AC.append(mAC[4].real)
rep.compare("AME(5,3): (A)(C)|(B)(DE) m_4 changes with K_12", True, max(m4_AC) - min(m4_AC) > 1, 0)

ratios = {}
for r in table_iv_rows():
    if r["d"] == 3:
        psi = qutrit_state(r["J"], r["n"])
        action = 2 * np.pi / 3 * 2 / 3 * np.sqrt(sum(v * v for v in r["J"].values()))
    else:
        N = r["n"] * r["sites_per_party"]
        psi = qubit_state(r["J"], N)
        action = np.pi / 4 * np.sqrt(sum(v * v for v in r["J"].values()))
    bound = np.arccos(min(1.0, abs(psi.sum() / np.sqrt(psi.size))))
    ratios[r["label"]] = (r["d"] == 3, action / bound)
    print(f"{r['label']:<36} action/bound = {action / bound:.3f}")
qubit_max = max((v, k) for k, (q, v) in ratios.items() if not q)
qutrit_max = max((v, k) for k, (q, v) in ratios.items() if q)
rep.compare("largest action/bound among qubit states (Sec. III D)", 2.6, qubit_max[0], 0.05)
rep.compare("state with the largest qubit ratio", "AME(6,4)", qubit_max[1][:8], 0)
rep.compare("largest action/bound among qutrit states (Sec. III D)", 3.1, qutrit_max[0], 0.05)
rep.compare("state with the largest qutrit ratio", "AME(6,3)", qutrit_max[1][:8], 0)
rep.finish()
