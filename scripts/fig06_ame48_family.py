#!/usr/bin/env python3
"""Fig. 6 of the paper (fig_family48.pdf, Sec. III B): the thirteen-edge AME(4,8) graph state with the free
coupling J_16 (a, b), the evolution for J_16 = -1/2 (c), and the second moment along the family (d), compared with
Eq. (E1), m_2 = 4096 - 1024 sin^2(pi J_16). The paper's J_16 is the 0-based pair (0, 5) of the data file.

Model: N qubits in |+>^N evolve for the time tau_0 under H = sum_{i<j} J_ij Z_i Z_j, Eq. (8) of the paper,
|psi_J(t)> = exp(-i (pi/4)(t/tau_0) H)|+>^N, hbar = 1, dimensionless couplings (J_ij = 1: controlled-Z coupling).
Quantities: loss L_AME, Eqs. (14)-(16); entanglement entropy S_vN of the balanced cuts, Eq. (3); second moment m_2 of the echo operator, Eqs. (18)-(20), (E1).
Input: data/ame48_family.json.   Output: outputs/fig_family48.{pdf,png}   (layout in scripts/_weighted_graph_figures.py)
Run: python scripts/fig06_ame48_family.py [--out DIR]
"""
import argparse

import _common as common
from _weighted_graph_figures import make_figure

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_output_argument(ap)
    make_figure("family48", ap.parse_args().out)
