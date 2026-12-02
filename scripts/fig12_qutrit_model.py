#!/usr/bin/env python3
"""Fig. 12 of the paper (fig_qutrit_model.pdf, Appendix E 4): the qutrit evolution of Eq. (32).

Model: two qutrits i, j with basis states |0>, |1>, |2> and the number operators n_i|x_i> = x_i|x_i>, coupled by
H_3 = (2 pi/3) K_ij n_i n_j; hbar = 1, the evolution lasts tau_3 = 2 pi/(3 K_0).
Panels: (a) the two qutrits and their levels; (b) the integrated interaction energy K_ij x_i x_j of the nine
configurations, in units of 2 pi/3 (it vanishes when either qutrit is in |0>).
Input: data/qutrits_density_density.json (read for the shared definitions only).   Output: outputs/fig_qutrit_model.{pdf,png}
Run: python scripts/fig12_qutrit_model.py [--out DIR]
"""

import argparse, itertools, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "outputs")); OUT_DIR = ap.parse_args().out
os.makedirs(OUT_DIR, exist_ok=True)
PARTY_COLOURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
FREE_COUPLING_COLOUR = "#E7298A"                               # coupling of arbitrary strength (the state is AME for any value)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
QUTRIT_PHASE_UNIT = 2 * np.pi / 3
qutrit_states = {s["label"]: s for s in json.load(open(os.path.join(ROOT, "data", "qutrits_density_density.json")))["states"]}


def couplings_mod3(label):
    entry = qutrit_states[label]; n = entry["n_parties"]; K = np.zeros((n, n))
    for a, b, t in entry["theta"]:
        v = ((t / QUTRIT_PHASE_UNIT + 1.5) % 3) - 1.5
        K[a, b] = K[b, a] = 0.0 if abs(v) < 5e-3 else v
    return K


def coupling_colour(v):
    return "#1A3E8C" if abs(v + 1) < 5e-3 else "black" if abs(v - 1) < 5e-3 else FREE_COUPLING_COLOUR      # as in all coupling figures


# ------------------------------------------------------------------ model: two qutrits and the pair energies
fig = plt.figure(figsize=(3.4, 1.7))
ax = fig.add_axes([0.03, 0.14, 0.47, 0.74]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
for x0, lab, col in ((1.2, "i", PARTY_COLOURS[0]), (6.4, "j", PARTY_COLOURS[1])):
    ax.add_patch(Rectangle((x0 - 0.5, 1.0), 3.4, 7.4, facecolor=col, alpha=0.13, edgecolor="none", zorder=0))
    for k in range(3):
        y = 2.2 + 2.4 * k
        ax.plot([x0, x0 + 1.5], [y, y], color=col, lw=2.2, solid_capstyle="round")
        ax.text(x0 + 1.75, y, r"$|%d\rangle$" % k, va="center", fontsize=9, color="0.15")
    ax.text(x0 + 1.2, 9.2, r"qutrit $%s$" % lab, ha="center", fontsize=9, color=col, fontweight="bold")
ax.add_patch(FancyArrowPatch((4.15, 4.6), (5.85, 4.6), arrowstyle="<->", mutation_scale=9, lw=1.1, color="0.2"))
fig.text(0.265, 0.07, r"$\hat H_{ij}=\frac{2\pi}{3}K_{ij}\,\hat n_i\hat n_j$", ha="center", va="center", fontsize=9.5)
table_ax = fig.add_axes([0.66, 0.08, 0.32, 0.62]); table_ax.set_xlim(-0.5, 2.5); table_ax.set_ylim(2.5, -0.5); table_ax.set_aspect("equal")
energy_table = [["0", "0", "0"], ["0", r"$K_{ij}$", r"$2K_{ij}$"], ["0", r"$2K_{ij}$", r"$4K_{ij}$"]]
for k in range(3):
    for l in range(3):
        table_ax.add_patch(Rectangle((l - 0.5, k - 0.5), 1, 1, facecolor="white" if k * l == 0 else "#f3ead7", edgecolor="0.45", lw=0.6))
        table_ax.text(l, k, energy_table[k][l], ha="center", va="center", fontsize=8)
kets = [r"$|0\rangle$", r"$|1\rangle$", r"$|2\rangle$"]
table_ax.set_xticks(range(3)); table_ax.set_yticks(range(3)); table_ax.set_xticklabels(kets); table_ax.set_yticklabels(kets); table_ax.xaxis.tick_top()
table_ax.tick_params(length=0, labelsize=8.5, pad=1.5)
table_ax.set_xlabel(r"state of qutrit $j$", fontsize=8.5, labelpad=3); table_ax.xaxis.set_label_position("top")
table_ax.set_ylabel(r"state of qutrit $i$", fontsize=8.5, labelpad=2)
for sp in table_ax.spines.values():
    sp.set_visible(False)
fig.text(0.0, 0.995, "(a)", fontsize=10, va="top"); fig.text(0.52, 0.995, "(b)", fontsize=10, va="top")
fig.savefig(os.path.join(OUT_DIR, "fig_qutrit_model.png"), dpi=220); fig.savefig(os.path.join(OUT_DIR, "fig_qutrit_model.pdf"))

print("saved", os.path.join(OUT_DIR, "fig_qutrit_model.pdf"))
