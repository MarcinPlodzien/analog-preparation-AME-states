#!/usr/bin/env python3
"""Fig. 5 of the paper (fig_ising832.pdf, Sec. III B): the 26 couplings of the Ising evolution that prepare the
non-stabilizer AME(4,8) state with m_2 = 832 and m_4 = 1648.

Model: twelve qubits in |+>^12, parties A = (q1,q2,q3), ..., D = (q10,q11,q12), evolve under H = sum J_ij Z_i Z_j,
|psi_J(t)> = exp(-i (pi/4)(t/tau_0) H)|+>^12, Eq. (8) of the paper; hbar = 1, dimensionless couplings.
Panels: (a) coupling graph, qubits coloured and shaped by party, edge colour = J_ij; (b) the symmetric coupling matrix
on the same colour scale (grey blocks: pairs within a party, white: zero coupling); (c) the loss L_AME of Eq. (16)
(left axis) and the entanglement entropy S_vN, Eq. (3), of the three balanced cuts (right axis) during the evolution,
reaching S_vN = 6 at t = tau_0.
Input: data/ame48_ising832.json.   Output: outputs/fig_ising832.{pdf,png}
Run: python scripts/fig05_ame48_m2_832.py [--out DIR]
"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import _coupling_plots as coupling_plots

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "outputs")); OUT_DIR = ap.parse_args().out
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
coupling_list = json.load(open(os.path.join(ROOT, "data", "ame48_ising832.json")))["states"][0]["couplings"]
couplings = {(min(i, j), max(i, j)): v for i, j, v in coupling_list}
import numpy as np
FIG_HEIGHT, COUPLING_FRACTION = 3.5, 2.0 / 3.5          # figure height; the couplings occupy the upper fraction F
y_of = lambda v: 1 - COUPLING_FRACTION + COUPLING_FRACTION * v
fig = plt.figure(figsize=(3.4, FIG_HEIGHT))
ax = fig.add_axes([0.0, y_of(0.17), 0.47, COUPLING_FRACTION * 0.8])
coupling_plots.draw_coupling_graph(ax, 12, 3, couplings, fontsize=5.3, node_size=72, band_width=9, lw=1.4)
matrix_ax = fig.add_axes([0.585, y_of(0.23), 0.395, COUPLING_FRACTION * 0.62])
coupling_plots.draw_coupling_matrix(matrix_ax, 12, 3, couplings, fontsize=5.2, ylabel=True, xlabel=True)
fig.text(0.01, 0.992, "(a)", fontsize=9.5, va="top"); fig.text(0.5, 0.992, "(b)", fontsize=9.5, va="top")
cax = fig.add_axes([0.2, y_of(0.115), 0.72, COUPLING_FRACTION * 0.024])
coupling_plots.draw_coupling_colour_key(fig, cax, fontsize=7, values=(-1, -0.5, -0.25, 0.25, 0.5, 1))
fig.text(0.17, y_of(0.127), r"$J_{ij}$", ha="right", va="center", fontsize=9)

# (c) entanglement entropy of the three balanced cuts during the evolution
x = (np.arange(2 ** 12)[:, None] >> (11 - np.arange(12))[None, :]) & 1
z = 1 - 2 * x
phases = sum(v * z[:, i] * z[:, j] for (i, j), v in couplings.items())


def entropies(time_fraction):
    tensor = (np.exp(-1j * np.pi / 4 * time_fraction * phases) / 64).reshape(8, 8, 8, 8)
    out = []
    for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 2, 1)):
        schmidt_weights = np.linalg.svd(tensor.transpose(perm).reshape(64, 64), compute_uv=False) ** 2
        purity = float((schmidt_weights ** 2).sum())
        schmidt_weights = schmidt_weights[schmidt_weights > 1e-14]
        out.append((float(-(schmidt_weights * np.log2(schmidt_weights)).sum()), (purity - 1 / 64) / (1 - 1 / 64)))
    return out          # (S_vN, excess purity) of each cut


times = np.linspace(0, 1, 81)
entropy_and_excess = np.array([entropies(t) for t in times])
entropies_vs_time, loss = entropy_and_excess[:, :, 0], entropy_and_excess[:, :, 1].mean(axis=1)
assert np.allclose(entropies_vs_time[-1], 6) and np.allclose(entropies_vs_time[0], 0) and abs(loss[-1]) < 1e-10
loss_ax = fig.add_axes([0.17, 0.105, 0.66, 0.27])       # left axis: loss, right axis: entropy
loss_ax.plot(times, loss, "-.", color="#D62728", lw=2.0, label=r"loss $\mathcal{L}_{\rm AME}$")
loss_ax.set_xlim(0, 1); loss_ax.set_ylim(0, 1.117); loss_ax.set_yticks([0, 0.5, 1]); loss_ax.set_yticklabels(["0", "0.5", "1"]); loss_ax.set_xticks([0, 0.5, 1]); loss_ax.set_xticklabels(["0", "0.5", "1"])
loss_ax.tick_params(labelsize=7.5, length=2); loss_ax.tick_params(axis="y", colors="#D62728")
loss_ax.set_xlabel(r"time $t/\tau_0$", fontsize=9, labelpad=1); loss_ax.set_ylabel(r"loss $\mathcal{L}_{\rm AME}$", fontsize=9, labelpad=2, color="#D62728")
entropy_ax = loss_ax.twinx()
for c, (lab, ls, col) in enumerate([(r"$AB|CD$", "-", "#4C72B0"), (r"$AC|BD$", "--", "#DD8452"), (r"$AD|BC$", ":", "#55A868")]):
    entropy_ax.plot(times, entropies_vs_time[:, c], ls, color=col, lw=1.9, label=lab)
entropy_ax.axhline(6, color="0.3", lw=0.8, ls=(0, (3, 2)))
entropy_ax.set_ylim(0, 6.7); entropy_ax.set_yticks([0, 2, 4, 6]); entropy_ax.tick_params(labelsize=7.5, length=2)
entropy_ax.set_ylabel(r"entropy $S_{\rm vN}$", fontsize=9, labelpad=3)
h1, l1 = loss_ax.get_legend_handles_labels(); h2, l2 = entropy_ax.get_legend_handles_labels()
entropy_ax.legend(h2 + h1, l2 + l1, fontsize=6.8, loc="lower right", bbox_to_anchor=(1.0, 0.1), frameon=False, handlelength=2.0, labelspacing=0.25)
loss_ax.spines["top"].set_visible(False); entropy_ax.spines["top"].set_visible(False)
fig.text(0.01, 0.41, "(c)", fontsize=9.5, va="top")
fig.savefig(os.path.join(OUT_DIR, "fig_ising832.png"), dpi=220)
fig.savefig(os.path.join(OUT_DIR, "fig_ising832.pdf"))
print("saved", os.path.join(OUT_DIR, "fig_ising832.pdf"))
