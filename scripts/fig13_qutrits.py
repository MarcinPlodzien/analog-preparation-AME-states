#!/usr/bin/env python3
"""Fig. 13 of the paper (fig_qutrits.pdf, Appendix E 4): AME(4,3), AME(5,3) and AME(6,3) states prepared by a single
qutrit evolution.

Model: n qutrits start in the equal superposition of their levels, Eq. (31), and evolve under
H_3 = (2 pi/3) sum_{i<j} K_ij n_i n_j for the time tau_3, Eq. (32); final amplitudes Eq. (E2),
psi_x = 3^{-n/2} exp(-i (2 pi/3) sum K_ij x_i x_j). Couplings matter modulo 3.
Panels: (a)-(c) the couplings K_ij of one stored solution for n = 4, 5, 6 (K = -1 dashed dark blue, K = +1 black, free
coupling dotted pink); (d)-(f) the loss L_AME of Eq. (16) (left axis) and the entanglement entropy of every balanced
cut in units of its maximum floor(n/2) log2 3 (right axis) during the evolution, with the free coupling set to zero.
Qutrits are numbered from 1 in the figure and from 0 in the data.
Input: data/qutrits_density_density.json (phases theta_ij in radians, K_ij = theta_ij / (2 pi/3)).
Output: outputs/fig_qutrits.{pdf,png}
Run: python scripts/fig13_qutrits.py [--out DIR]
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


# ------------------------------------------------------------------ solutions: graphs and evolution
from _coupling_plots import cut_entropies
cases = [("AME(4,3) density-density, start 1", "AME(4,3)"), ("AME(5,3) density-density, start 2", "AME(5,3)"),
         ("AME(6,3) density-density, start 7", "AME(6,3)")]
times = np.linspace(0, 1, 121)
fig = plt.figure(figsize=(3.4, 3.05))
for c, (label, title) in enumerate(cases):
    K = couplings_mod3(label); n = len(K); x0 = 0.02 + 0.325 * c
    ax = fig.add_axes([x0, 0.585, 0.31, 0.345])
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n + (np.pi / 4 if n == 4 else 0); pos = np.c_[np.cos(ang), np.sin(ang)]
    for i in range(n):
        for j in range(i + 1, n):
            if K[i, j] != 0:
                free = coupling_colour(K[i, j]) == FREE_COUPLING_COLOUR
                ax.plot(*pos[[i, j]].T, color=coupling_colour(K[i, j]), lw=1.9, solid_capstyle="round", zorder=1 if free else 2,
                        ls=(0, (0.8, 1.1)) if free else (0, (3.0, 1.4)) if K[i, j] < 0 else "-")   # free dotted, negative dashed
    for q in range(n):
        ax.scatter(*pos[q], s=105, color=PARTY_COLOURS[q], edgecolor="white", lw=0.9, zorder=5)
        ax.text(*pos[q], str(q + 1), ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=6)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    fig.text(x0 + 0.155, 0.965, f"({'abc'[c]}) {title}", ha="center", va="center", fontsize=9)
    # evolution from the drawn couplings (+-1; the free coupling is set to zero)
    K_drawn = np.where(np.abs(np.abs(K) - 1) < 5e-3, np.round(K), 0.0)
    levels = np.array(list(itertools.product(range(3), repeat=n)))
    phases = sum(K_drawn[i, j] * levels[:, i] * levels[:, j] for i in range(n) for j in range(i + 1, n))
    entropies, loss = [], []
    k = n // 2
    for time_fraction in times:
        psi = np.exp(-1j * QUTRIT_PHASE_UNIT * time_fraction * phases) / 3 ** (n / 2)
        entropies.append(cut_entropies(psi, n, 3))
        tensor = psi.reshape([3] * n); excess = []
        for cut in itertools.combinations(range(n), k):
            rest = [q for q in range(n) if q not in cut]
            q = np.linalg.svd(tensor.transpose(list(cut) + rest).reshape(3 ** k, -1), compute_uv=False) ** 2
            excess.append((float((q ** 2).sum()) - 3.0 ** -k) / (1 - 3.0 ** -k))
        loss.append(np.mean(excess))
    entropies, loss = np.array(entropies), np.array(loss)
    max_entropy = k * np.log2(3)
    assert np.allclose(entropies[-1], max_entropy, atol=1e-9) and abs(loss[-1]) < 1e-12
    loss_ax = fig.add_axes([0.125 + 0.265 * c, 0.125, 0.215, 0.255])
    loss_ax.plot(times, loss, "-.", color="#D62728", lw=1.6)
    loss_ax.set_xlim(0, 1); loss_ax.set_ylim(0, 1.3); loss_ax.set_yticks([0, 0.5, 1]); loss_ax.set_yticklabels(["0", "0.5", "1"] if c == 0 else [])
    loss_ax.set_xticks([0, 0.5, 1]); loss_ax.set_xticklabels(["0", "0.5", "1"])
    loss_ax.tick_params(labelsize=7.5, length=2); loss_ax.tick_params(axis="y", colors="#D62728", pad=1)
    loss_ax.set_xlabel(r"$t/\tau_3$", fontsize=9, labelpad=1)
    entropy_ax = loss_ax.twinx()
    if n == 4:
        for q, (nm, ls, col) in enumerate([(r"$AB|CD$", "-", "#4C72B0"), (r"$AC|BD$", "--", "#DD8452"), (r"$AD|BC$", ":", "#55A868")]):
            entropy_ax.plot(times, entropies[:, q] / max_entropy, ls, color=col, lw=1.5, label=nm)
    else:
        entropy_ax.fill_between(times, entropies.min(axis=1) / max_entropy, entropies.max(axis=1) / max_entropy, color="#4C72B0", alpha=0.35, lw=0)
        for q in range(entropies.shape[1]):
            entropy_ax.plot(times, entropies[:, q] / max_entropy, "-", color="#4C72B0", lw=0.6, alpha=0.9)
    entropy_ax.axhline(1, color="0.3", lw=0.7, ls=(0, (3, 2)))
    entropy_ax.set_ylim(0, 1.3); entropy_ax.set_yticks([0, 0.5, 1]); entropy_ax.set_yticklabels(["0", "0.5", "1"] if c == 2 else [])
    entropy_ax.tick_params(length=2, labelsize=7.5, pad=1)
    loss_ax.spines["top"].set_visible(False); entropy_ax.spines["top"].set_visible(False)
    fig.text(0.125 + 0.265 * c + 0.105, 0.415, f"({'def'[c]})", fontsize=9, ha="center", va="center")
    if c == 0:
        loss_ax.set_ylabel(r"loss $\mathcal{L}_{\rm AME}$", fontsize=9, labelpad=1, color="#D62728")
    if c == 2:
        entropy_ax.set_ylabel(r"$S_{\rm vN}/S_{\max}$", fontsize=9, labelpad=2)
cax = fig.add_axes([0.03, 0.47, 0.94, 0.06]); cax.set_xlim(0, 3); cax.set_ylim(0, 1); cax.axis("off")
for k_, (c_, lab_, ls_) in enumerate([("#1A3E8C", r"$K_{ij}=-1$", (0, (3.0, 1.4))), ("black", r"$K_{ij}=+1$", "-"), (FREE_COUPLING_COLOUR, "free", (0, (0.8, 1.1)))]):
    cax.plot([k_ * 0.93 + 0.02, k_ * 0.93 + 0.18], [0.5, 0.5], color=c_, lw=1.9, ls=ls_)      # line samples, as drawn in the graphs
    cax.text(k_ * 0.93 + 0.22, 0.5, lab_, va="center", ha="left", fontsize=8)
fig.savefig(os.path.join(OUT_DIR, "fig_qutrits.png"), dpi=220); fig.savefig(os.path.join(OUT_DIR, "fig_qutrits.pdf"))
print("saved", os.path.join(OUT_DIR, "fig_qutrits.pdf"))
