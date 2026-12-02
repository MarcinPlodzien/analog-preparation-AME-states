#!/usr/bin/env python3
"""From-scratch check of Table IV and of the moments and family curves of Sec. III A, III B.

Reads the couplings of every row of Table IV from data/*.json and fails if a stored coupling differs from the
transcribed table by more than 1e-7 (the stored optimiser outputs agree with the table to 1e-8). Each state is then
built from the transcribed couplings with the Ising evolution of Eq. (8) (qubits) or the qutrit evolution of Eq. (32)
(qutrits), and the script checks
(1) the AME property, Eq. (2), on every balanced cut (residual Delta of Eq. (A10)) with the free couplings at zero and at
    three random values;
(2) the norm column ||H||_2 of Eq. (33) (for qutrits (2/3)(sum K^2)^(1/2), Sec. III D);
(3) the moments m_2, m_4 of Eqs. (18)-(20): (64, 160) for Fig. 2 [Eq. (24)], (208, 256) for the Latin-square state,
    (256, 256) for the ring graph state, m_2 = 832 for all pairings and m_4 = 1648, 1600, 2240 for the AME(4,8) state of
    Fig. 5 (Sec. III B and Appendix B 3);
(4) the family curves m_2 = 256 - 64 sin^2(pi J_25) [Eq. (29)], m_4 = 256 - 64 sin^2(2 pi J_25) (Sec. III A) and
    m_2 = 4096 - 1024 sin^2(pi J_16) [Eq. (E1)], with (m_2, m_4) = (208, 208) at J_25 = 1/3 and m_2 = 192 at
    J_25 = 1/2 and -1/2 (Sec. III A, Appendix D);
(5) Appendix D: the three layers of Eq. (D1) are made of disjoint pairs and contain the ten couplings of Eq. (28),
    the largest summed coupling of a qubit is 3 (qubits q_3 and q_4), eps = 0.04 and kappa tau_0 = 2.5e-3 for F = 0.99.
Only numpy. Random free couplings from numpy.random.default_rng(7).
Run: python verify/from_scratch/check_table_IV_states.py
"""
import numpy as np

from common import COUPLING_TOL, Report, ame_residual, echo_moments, state_of_row, table_iv_rows

rng = np.random.default_rng(7)
rep = Report("Table IV, moments and family curves, recomputed from data/*.json")
rows = table_iv_rows()
by = {r["label"]: r for r in rows}

for r in rows:
    rep.compare(f"{r['label']}: largest |stored coupling - Table IV|", 0.0, r["stored_deviation"], COUPLING_TOL)
    res = [ame_residual(state_of_row(r))]
    for _ in range(3 if r["free"] else 0):
        J = dict(r["J"])
        J.update({p: rng.uniform(-1, 1) for p in r["free"]})
        res.append(ame_residual(state_of_row(r, J)))
    rep.compare(f"{r['label']}: AME residual Delta (free = 0 and random)", 0.0, max(res), 1e-10)
    norm = np.sqrt(sum(v * v for v in r["J"].values())) * (2 / 3 if r["d"] == 3 else 1)
    rep.compare(f"{r['label']}: ||H||_2", r["norm"], norm, 0.005)

PAIRINGS = {"AB|CD": (0, 1, 2, 3), "AC|BD": (0, 2, 1, 3), "AD|BC": (0, 3, 1, 2)}


def moments(label, J=None, cuts=tuple(PAIRINGS), ks=(2, 4)):
    """m_k for the pairings in `cuts` of the state of a Table IV row (free couplings from J)."""
    r = by[label]
    psi = state_of_row(r, J)
    d = r["d"]
    return {c: echo_moments(psi.transpose(PAIRINGS[c]).reshape(-1), (d, d, d, d), ks) for c in cuts}


for label, (m2, m4) in [("AME(4,4), Fig. 2", (64, 160)), ("AME(4,4), Latin square (Fig. 4)", (208, 256)),
                        ("AME(4,4) ring graph", (256, 256))]:
    for cut, m in moments(label).items():
        rep.compare(f"{label}: m_2 ({cut})", m2, m[2], 1e-6)
        rep.compare(f"{label}: m_4 ({cut})", m4, m[4], 1e-6)
m832 = moments("AME(4,8), m2 = 832 (Fig. 5)")
for cut, m4 in zip(PAIRINGS, (1648, 1600, 2240)):
    rep.compare(f"AME(4,8) Fig. 5: m_2 ({cut})", 832, m832[cut][2], 1e-5)
    rep.compare(f"AME(4,8) Fig. 5: m_4 ({cut})", m4, m832[cut][4], 1e-5)

for label, d4 in (("AME(4,4), family (Fig. 3)", 256), ("AME(4,8), family (Fig. 6)", 4096)):
    r = by[label]
    pair = r["free"][0]
    dev, worst_res = 0.0, 0.0
    for Jf in (0.0, 0.1, 0.25, 1 / 3, 0.5, -0.5, 2 / 3, 0.9):
        J = dict(r["J"])
        J[pair] = Jf
        worst_res = max(worst_res, ame_residual(state_of_row(r, J)))
        m = moments(label, J, ("AB|CD",), (2, 4) if d4 == 256 else (2,))["AB|CD"]
        dev = max(dev, abs(m[2] - (d4 - d4 / 4 * np.sin(np.pi * Jf) ** 2)))
        if d4 == 256:
            dev = max(dev, abs(m[4] - (256 - 64 * np.sin(2 * np.pi * Jf) ** 2)))
    rep.compare(f"{label}: AME for every free coupling (8 values)", 0.0, worst_res, 1e-10)
    rep.compare(f"{label}: max deviation of m_2 (and m_4) from the family curve", 0.0, dev, 1e-6)
fam = by["AME(4,4), family (Fig. 3)"]
for Jf, m2, m4 in ((1 / 3, 208, 208), (0.5, 192, None), (-0.5, 192, None)):
    J = dict(fam["J"])
    J[fam["free"][0]] = Jf
    for cut, m in moments("AME(4,4), family (Fig. 3)", J).items():
        rep.compare(f"family J_25 = {Jf:+.3f}: m_2 ({cut})", m2, m[2], 1e-6)
        if m4 is not None:
            rep.compare(f"family J_25 = {Jf:+.3f}: m_4 ({cut})", m4, m[4], 1e-6)

# Appendix D: the ten couplings of Eq. (28) in the three layers of Eq. (D1), durations, and the error budgets
LAYERS = [{(1, 3), (2, 4), (5, 7)}, {(3, 6), (4, 8), (2, 5)}, {(1, 8), (2, 6), (3, 7), (4, 5)}]
ten = set(fam["J"]) | set(fam["free"])
rep.compare("App. D: the layers of Eq. (D1) contain each of the ten couplings of Eq. (28) once", True,
            sorted(p for layer in LAYERS for p in layer) == sorted(ten), 0)
rep.compare("App. D: every layer of Eq. (D1) acts on disjoint pairs", True,
            all(len({q for p in layer for q in p}) == 2 * len(layer) for layer in LAYERS), 0)
summed = {q: sum(abs({**fam["J"], fam["free"][0]: 0.5}[p]) for p in ten if q in p) for q in range(1, 9)}
rep.compare("App. D: largest summed coupling of a qubit (duration 3 tau_0 at a summed coupling J_0)", 3, max(summed.values()), 1e-12)
rep.compare("App. D: qubits with the largest summed coupling", "[3, 4]", str(sorted(q for q, s in summed.items() if s == 3)), 0)
rep.compare("App. D: eps for a mean fidelity 0.99, from Eq. (37) with ten couplings", 0.04, np.sqrt(0.01 / (10 * (np.pi / 4) ** 2)), 0.005)
kappa_single = -np.log(2 * 0.99 ** (1 / 8) - 1)                    # [(1 + e^{-kappa tau_0})/2]^8 = 0.99
rep.compare("App. D: kappa tau_0 for F = 0.99 under dephasing, single evolution (1e-3)", 2.5, kappa_single * 1e3, 0.05)
rep.compare("App. D: layered version of duration 3 tau_0, kappa tau_0 three times smaller (1e-3)", 2.5 / 3, kappa_single / 3 * 1e3, 0.02)
rep.finish()
