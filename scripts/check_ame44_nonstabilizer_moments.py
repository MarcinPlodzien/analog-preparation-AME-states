#!/usr/bin/env python3
"""The fifteen couplings of the non-stabilizer AME(4,4) state and the checks quoted for it in Sec. III A.

Paper items: Fig. 2 (couplings of the non-stabilizer AME(4,4) state), the moments m_2 = 64, m_4 = 160 of Eq. (24)
(second and fourth moments of the echo operator, called Tr I^2 and Tr I^4 in the code), the maximised overlap of
Eq. (27) with the state of Casas et al. (2026), Eq. (25) (equal to one), the statement that the eleven couplings +-1
alone give a graph state that is not AME on the cut AB|CD, and the coupling between q_4 and q_5 left out of the
fifteen (a coupling of any strength on the qubit pair (3,4), in 0-based indices, leaves the state AME with the same
moments).
Prints the coupling table grouped by value and the residual Delta (r in the code), the loss L_AME, m_2, m_4, and the
overlap maximised over single-party unitaries (alternating polar updates, 200 random starts by default). M2 (the
stabilizer Renyi entropy) is also printed; it is a diagnostic not used in the paper.
Input: data/ame44_nonstabilizer_couplings.json. Output: printed only.
Usage: python scripts/check_ame44_nonstabilizer_moments.py [--restarts 200]
"""
import argparse
from fractions import Fraction

import _common as common  # noqa: F401
import numpy as np

from ameq import data_io
from ameq.local_unitary_invariants import trace_I_squared, trace_I_power_dense
from ameq.loss import ame_loss, ame_residual
from ameq.local_unitary_fidelity import local_unitary_fidelity
from ameq.stabilizer_renyi_entropy import stabilizer_renyi_entropy
from ameq.states import ame44_nonstabilizer_state, ising_evolution_state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--restarts", type=int, default=200)
    args = ap.parse_args()
    entry = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    couplings = data_io.coupling_dict(entry)
    print("Couplings of Fig. 2: qubit pairs (i,j), 0-based (paper: q_{i+1}), and J_ij "
          "(parties A=(0,1), B=(2,3), C=(4,5), D=(6,7))")
    for v in sorted(set(couplings.values()), key=lambda x: (-abs(x), -x)):
        print(f"  {', '.join(str(k) for k, w in couplings.items() if w == v):<55s} {str(Fraction(v)):>5s}")
    psi = ising_evolution_state(8, couplings)                 # Ising evolution exp(-i (pi/4) sum J_ij Z_i Z_j)|+>^8 at t = tau_0
    magic = stabilizer_renyi_entropy(psi)
    print(f"\n{len(couplings)} couplings, r = {ame_residual(psi, 4, 4):.1e}, M2 = {magic['M2']:.4f} ({magic['n_unit_expectations']} Pauli strings with |<P>|=1)")
    m2, m4 = float(trace_I_squared(psi, 4)), float(trace_I_power_dense(psi, 4, 4))
    print(f"m_2 = {m2:.10f} (paper 64),  m_4 = {m4:.10f} (paper 160)")
    checks = {"fifteen couplings, AME": len(couplings) == 15 and ame_residual(psi, 4, 4) < 1e-12,
              "Eq. (24): m_2 = 64, m_4 = 160": abs(m2 - 64) < 1e-8 and abs(m4 - 160) < 1e-8}
    # overlap equation: max over U_A..U_D of |<AME(4,4)| U_A x U_B x U_C x U_D |psi_J>|^2, alternating polar updates
    fidelity_lu, _ = local_unitary_fidelity(psi, ame44_nonstabilizer_state(), 4, 4, restarts=args.restarts)
    print(f"maximised overlap with the state of Casas et al. (2026) ({args.restarts} restarts) = {fidelity_lu:.15f}")
    checks["Eq. (27): maximised overlap equal to one"] = fidelity_lu > 1 - 1e-9
    unit_couplings = {k: v for k, v in couplings.items() if abs(v) == 1}
    graph_psi = ising_evolution_state(8, unit_couplings)
    print(f"graph state of the {len(unit_couplings)} bonds with J = +-1 alone: L_AME = {ame_loss(graph_psi, 4, 4):.4f}, "
          f"r = {ame_residual(graph_psi, 4, 4):.3f}  (not AME)")
    checks["eleven couplings +-1 alone are not AME"] = len(unit_couplings) == 11 and ame_residual(graph_psi, 4, 4) > 0.1
    # the coupling between q_4 and q_5 of the paper (0-based pair (3,4)), removed from the optimiser output
    for x in (0.3, 1.0, -0.77):
        psi_extra = ising_evolution_state(8, {**couplings, (3, 4): x})
        print(f"with an extra coupling on the pair (3,4) [paper q_4 q_5] = {x:+.2f}: r = {ame_residual(psi_extra, 4, 4):.1e}, m_2 = {float(trace_I_squared(psi_extra, 4)):.8f}")
        checks[f"coupling {x:+.2f} between q_4 and q_5 leaves the state AME with m_2 = 64"] = (
            ame_residual(psi_extra, 4, 4) < 1e-12 and abs(float(trace_I_squared(psi_extra, 4)) - 64) < 1e-8)
    for statement, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {statement}")
    return all(checks.values())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
