#!/usr/bin/env python3
"""Fig. 4 of the paper (fig_latin44.pdf, Sec. III A): the thirteen couplings that prepare the Latin-square
AME(4,4) state of Hontarenko and Zyczkowski (2026), arXiv:2610.17170, up to unitaries within the parties, as a graph (a) and as the coupling
matrix (b), and the loss and the entanglement entropy of the three balanced cuts during the evolution (c).

Model: N qubits in |+>^N evolve for the time tau_0 under H = sum_{i<j} J_ij Z_i Z_j, Eq. (8) of the paper,
|psi_J(t)> = exp(-i (pi/4)(t/tau_0) H)|+>^N, hbar = 1, dimensionless couplings (J_ij = 1: controlled-Z coupling).
Quantities: loss L_AME, Eqs. (14)-(16); entanglement entropy S_vN of the balanced cuts, Eq. (3).
Input: data/ame44_latin_square_couplings.json.   Output: outputs/fig_latin44.{pdf,png}   (layout in scripts/_weighted_graph_figures.py)
Run: python scripts/fig04_ame44_latin_square.py [--out DIR]
"""
import argparse

import _common as common
from _weighted_graph_figures import make_figure

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_output_argument(ap)
    make_figure("latin44", ap.parse_args().out)
