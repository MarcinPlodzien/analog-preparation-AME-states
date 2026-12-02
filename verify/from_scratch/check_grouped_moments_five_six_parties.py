#!/usr/bin/env python3
"""From-scratch check of the grouped moments of Sec. II D and Appendices B 5, E 3.

Grouped echo operator, Eq. (B10): the parties are merged into four blocks, (A)(B)|(C)(DE) for five ququarts and
(AB)(C)|(DE)(F) for six, U = sqrt(D1 D2) psi as a (D1 D2) x (D3 D4) matrix, m_k = Tr I(U)^k, Eqs. (19), (20).
Claims checked for the rows of Table IV (couplings read from data/*.json):
* AME(5,4), Fig. 11(a): the state is AME for every value of the free coupling J_13 tested, m_2 = 21 at J_13 = 0
  (Appendix E 3) and 45/2 at J_13 = 1/2, and |m_2|^2 is neither 0 nor a power of two, so Eq. (23) is violated and the
  state is not locally equivalent to a stabilizer state;
* the twelve stored AME(5,4) solutions (data/ame54_solutions.json, couplings as returned by the minimisation): all
  AME (residual below 1e-6), their grouped second moments all differ and all violate Eq. (23) (Appendix E 3);
* AME(6,4), Fig. 11(b): m_2 = 4096 for the graph state (free couplings at integers) and the fit of Appendix E 3,
  m_2 = 4096 [1 - sin^2(pi J_28)/4][1 - sin^2(pi J_10,11)/4], below 4096 for non-integer free couplings.
Only numpy.
Run: python verify/from_scratch/check_grouped_moments_five_six_parties.py
"""
import numpy as np

from common import Report, _load, ame_residual, echo_moments, qubit_state, row

rep = Report("Grouped moments of the AME(5,4) and AME(6,4) states, recomputed from data/*.json")


def power_of_two(m2):
    """True if |m_2|^2 is zero or a power of two, the values allowed by Eq. (23) for a stabilizer state."""
    a2 = abs(m2) ** 2
    return bool(a2 < 1e-9 or abs(np.log2(a2) - round(np.log2(a2))) < 1e-9)


r5 = row("AME(5,4)")
free5 = r5["free"][0]
for Jf in (0.0, 0.1, 0.25, 0.5, -0.37, 1.0):
    J = dict(r5["J"])
    J[free5] = Jf
    psi5 = qubit_state(J, 10)
    m2 = echo_moments(psi5, (4, 4, 4, 16), ks=(2,))[2]
    rep.compare(f"AME(5,4): AME residual at J_13 = {Jf:+.2f}", 0.0, ame_residual(psi5.reshape((4,) * 5)), 1e-10)
    if Jf in (0.0, 0.5):
        rep.compare(f"AME(5,4): grouped m_2 at J_13 = {Jf:+.2f}", 21 if Jf == 0.0 else 22.5, m2, 1e-9)
    rep.compare(f"AME(5,4): |m_2|^2 at J_13 = {Jf:+.2f} is 0 or a power of two (Eq. (23))", False, power_of_two(m2), 0)

stored_m2 = []
for entry in _load("ame54_solutions.json")["states"]:
    psi5 = qubit_state({(i + 1, j + 1): v for i, j, v in entry["couplings"]}, 10)
    m2 = echo_moments(psi5, (4, 4, 4, 16), ks=(2,))[2]
    stored_m2.append(m2.real)
    rep.compare(f"{entry['label']}: AME residual", 0.0, ame_residual(psi5.reshape((4,) * 5)), 1e-6)
    rep.compare(f"{entry['label']}: |m_2|^2 is 0 or a power of two (Eq. (23))", False, power_of_two(m2), 0)
gaps = np.diff(np.sort(stored_m2))
print("grouped m_2 of the stored AME(5,4) solutions:", np.round(np.sort(stored_m2), 6))
rep.compare("stored AME(5,4) solutions: number", 12, len(stored_m2), 0)
rep.compare("stored AME(5,4) solutions: grouped m_2 all differ (smallest gap above 1e-6)", True, bool(gaps.min() > 1e-6), 0)

r6 = row("AME(6,4)")
fa, fb = r6["free"]
for va, vb in ((0.0, 0.0), (1.0, 0.0), (0.25, 0.0), (0.5, 0.0), (-0.3, 0.0), (0.0, 0.77), (0.5, 0.5), (0.2, -0.4)):
    J = dict(r6["J"])
    J[fa], J[fb] = va, vb
    m2 = echo_moments(qubit_state(J, 12), (16, 4, 16, 4), ks=(2,))[2]
    fit = 4096 * (1 - np.sin(np.pi * va) ** 2 / 4) * (1 - np.sin(np.pi * vb) ** 2 / 4)
    rep.compare(f"AME(6,4): grouped m_2 at J_28 = {va:+.2f}, J_10,11 = {vb:+.2f} vs fit", fit, m2, 1e-6)
rep.finish()
