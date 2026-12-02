"""Shared drawing helpers for the coupling figures (Figs. 2-6 and 11 of the paper: fig_weighted_graphs_ame44,
fig_family44, fig_latin44, fig_ising832, fig_family48, fig_graphs_54_64): a coupling set drawn as a graph (qubits on a circle, one colour and one node shape per party,
edge colour = J_ij, negative couplings dashed, free couplings dotted pink) and as the symmetric coupling matrix on
the same colour scale (grey blocks: pairs within a party; white: zero coupling), plus the colour key.
"""
import itertools

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["hatch.color"] = "white"; plt.rcParams["hatch.linewidth"] = 0.8
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

PARTY_COLOURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#2A9BAE", "#5E5E5E"]   # E, F: teal and dark grey, away from the PuOr edge colours
# diverging map without its pale centre, so that weak couplings stay visible on white
COUPLING_CMAP = ListedColormap(plt.get_cmap("PuOr_r")(np.r_[np.linspace(0.0, 0.36, 128), np.linspace(0.64, 1.0, 128)]))
COUPLING_NORM = TwoSlopeNorm(0, -1, 1)
# distinct colours for the coupling values that occur as simple fractions: sign = hue, magnitude = lightness
# J = +1 (a controlled-Z gate) is always black, J = -1 dark blue
FRACTION_COLOURS = {-1.0: "#1A3E8C", -0.5: "#8E63C7", -0.25: "#D4C2F0", 0.25: "#FDD49E", 0.5: "#F28E2B", 1.0: "black"}


FREE_COUPLING_COLOUR = "#E7298A"        # coupling of arbitrary strength (the state stays AME for any value): dotted in the graph
NEGATIVE_LINESTYLE = (0, (3.0, 1.4))    # negative couplings dashed in the graph and hatched in the matrix, so the sign survives greyscale print
NEGATIVE_HATCH = "////"
OTHER_COUPLING_COLOUR = None            # if set to a colour, couplings that are not +-1, +-1/2, +-1/4 are drawn in it


def coupling_colour(value):
    """Discrete colour for a coupling equal to +-1, +-1/2, +-1/4 (within 1e-6); otherwise OTHER if set, else the
    continuous colour map."""
    for fraction, hex_colour in FRACTION_COLOURS.items():
        if abs(value - fraction) < 1e-6:
            return hex_colour
    return OTHER_COUPLING_COLOUR if OTHER_COUPLING_COLOUR is not None else COUPLING_CMAP(COUPLING_NORM(value))
PARTY_MARKERS = ["o", "s", "^", "D", "v", "p"]                       # one node shape per party, readable without colour
MARKER_AREA = {"o": 1.0, "s": 0.85, "^": 1.15, "D": 0.7, "v": 1.45, "p": 1.35}


def draw_coupling_graph(ax, n_qubits, qubits_per_party, couplings, fontsize=7.5, node_size=170, band_width=17, lw=2.0, party_labels=True, free_pairs=()):
    """J: {(i, j): value}; N qubits in parties of m consecutive qubits; free: pairs whose coupling is arbitrary."""
    n_parties = n_qubits // qubits_per_party
    angles = np.pi / 2 - 2 * np.pi * np.arange(n_qubits) / n_qubits
    pos = np.c_[np.cos(angles), np.sin(angles)]
    for p in range(n_parties):
        ax.plot(*pos[[qubits_per_party * p, qubits_per_party * p + qubits_per_party - 1]].T, color=PARTY_COLOURS[p], lw=band_width, alpha=0.2, solid_capstyle="round", zorder=0)
    for (i, j), v in sorted(couplings.items(), key=lambda kv: abs(kv[1])):
        if (i, j) in free_pairs or (j, i) in free_pairs:
            ax.plot(*pos[[i, j]].T, color=FREE_COUPLING_COLOUR, lw=lw, zorder=3, ls=(0, (0.8, 1.1)), dash_capstyle="round")
        else:
            ax.plot(*pos[[i, j]].T, color=coupling_colour(v), lw=lw, zorder=1 + abs(v), solid_capstyle="round", ls=NEGATIVE_LINESTYLE if v < 0 else "-")
    for q in range(n_qubits):
        marker = PARTY_MARKERS[q // qubits_per_party]
        ax.scatter(*pos[q], s=node_size * MARKER_AREA[marker], marker=marker, color=PARTY_COLOURS[q // qubits_per_party], edgecolor="white", lw=1.0, zorder=4)
        dy = {"^": -0.045, "v": 0.045}.get(marker, 0.0)               # centre the label in the body of a triangle
        ax.text(pos[q][0], pos[q][1] + dy, str(q + 1), ha="center", va="center", color="white", fontsize=fontsize if q < 9 else fontsize - 0.8, fontweight="bold", zorder=5)
    if party_labels:
        for p in range(n_parties):
            c = pos[qubits_per_party * p:qubits_per_party * p + qubits_per_party].mean(0)
            ax.text(*(c / np.linalg.norm(c) * 1.3), "ABCDEF"[p], color=PARTY_COLOURS[p], fontsize=fontsize + 2.5, fontweight="bold",
                    ha="center", va="center")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.42, 1.42); ax.set_ylim(-1.42, 1.42)


def draw_coupling_matrix(ax, n_qubits, qubits_per_party, couplings, fontsize=8, ylabel=True, xlabel=True, free_pairs=()):
    ax.set_xlim(-0.5, n_qubits - 0.5); ax.set_ylim(n_qubits - 0.5, -0.5); ax.set_aspect("equal")
    for (i, j), v in couplings.items():
        for a, b in ((i, j), (j, i)):
            free = (i, j) in free_pairs or (j, i) in free_pairs
            ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor=FREE_COUPLING_COLOUR if free else coupling_colour(v),
                                   edgecolor="white" if (v < 0 and not free) else "none", hatch=NEGATIVE_HATCH if (v < 0 and not free) else None, lw=0, zorder=1))
    for p in range(n_qubits // qubits_per_party):
        ax.add_patch(Rectangle((qubits_per_party * p - 0.5, qubits_per_party * p - 0.5), qubits_per_party, qubits_per_party, facecolor="0.9", edgecolor="none", zorder=1))
    for k in range(n_qubits + 1):
        lw, c = (1.0, "0.25") if k % qubits_per_party == 0 else (0.3, "0.8")
        ax.plot([k - 0.5] * 2, [-0.5, n_qubits - 0.5], color=c, lw=lw, zorder=2)
        ax.plot([-0.5, n_qubits - 0.5], [k - 0.5] * 2, color=c, lw=lw, zorder=2)
    ax.set_xticks(range(n_qubits)); ax.set_yticks(range(n_qubits)); ax.tick_params(length=0, labelsize=fontsize, pad=1.5)
    ax.set_xticklabels(range(1, n_qubits + 1)); ax.set_yticklabels(range(1, n_qubits + 1))        # qubits are numbered from 1 in the figures
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_color(PARTY_COLOURS[(int(t.get_text()) - 1) // qubits_per_party]); t.set_fontweight("bold")
    if xlabel:
        ax.set_xlabel(r"qubit $j$", labelpad=3, fontsize=fontsize + 1.5)
    if ylabel:
        ax.set_ylabel(r"qubit $i$", labelpad=2, fontsize=fontsize + 1.5)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_coupling_colour_key(fig, cax, fontsize=8, fractions=True, values=(-1, -0.5, 0.5, 1), other=False, vertical=False, same_party=True, show_free=False):
    """Colour key. fractions=True: discrete swatches for the listed coupling values; False: continuous bar."""
    if not fractions:
        colour_bar = fig.colorbar(plt.cm.ScalarMappable(norm=COUPLING_NORM, cmap=COUPLING_CMAP), cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
        colour_bar.ax.tick_params(labelsize=fontsize, pad=1.5); colour_bar.outline.set_linewidth(0.5)
        return colour_bar
    value_labels = {-1: "$-1$", -0.5: r"$-\frac{1}{2}$", -0.25: r"$-\frac{1}{4}$", 0.25: r"$\frac{1}{4}$", 0.5: r"$\frac{1}{2}$", 1: "$1$"}
    if vertical:                                # swatches stacked from the largest value (top) to the smallest
        n = len(values)
        for k, v in enumerate(values):
            cax.add_patch(Rectangle((0, k + 0.08), 1, 0.84, facecolor=coupling_colour(v), edgecolor="0.3", lw=0.4, hatch=NEGATIVE_HATCH if v < 0 else None))
        ticks, labels = [k + 0.5 for k in range(n)], [value_labels[v] for v in values]
        lo = 0
        if show_free:                                # pink swatch: coupling of arbitrary strength
            cax.add_patch(Rectangle((0, n + 0.5 + 0.08), 1, 0.84, facecolor=FREE_COUPLING_COLOUR, edgecolor="0.3", lw=0.4))
            ticks, labels, n = ticks + [n + 1.0], labels + ["free"], n + 1.5
        if same_party:                          # grey swatch: pair of qubits within one party (no coupling needed)
            cax.add_patch(Rectangle((0, -1.6 + 0.08), 1, 0.84, facecolor="0.9", edgecolor="0.3", lw=0.4))
            ticks, labels, lo = [-1.1] + ticks, ["same\nparty"] + labels, -1.6
        cax.set_xlim(0, 1); cax.set_ylim(lo, n); cax.set_xticks([])
        cax.set_yticks(ticks); cax.set_yticklabels(labels, fontsize=fontsize, linespacing=0.9)
        cax.yaxis.tick_right(); cax.tick_params(length=0, pad=2)
        for s in cax.spines.values():
            s.set_visible(False)
        return cax
    n = len(values) + (1 if other else 0) + (1 if show_free else 0) + (1.25 if same_party else 0)
    labels_x, ticks_x = [value_labels[v] for v in values], [k + 0.5 for k in range(len(values))]
    for k, v in enumerate(values):
        cax.add_patch(Rectangle((k + 0.08, 0), 0.84, 1, facecolor=coupling_colour(v), edgecolor="0.3", lw=0.4, hatch=NEGATIVE_HATCH if v < 0 else None))
    if other:                                   # swatch for the couplings outside the listed values
        cax.add_patch(Rectangle((len(values) + 0.08, 0), 0.84, 1, facecolor=OTHER_COUPLING_COLOUR, edgecolor="0.3", lw=0.4))
    k0 = len(values)
    if other:
        labels_x.append("other"); ticks_x.append(k0 + 0.5); k0 += 1
    if show_free:                                    # pink swatch: coupling of arbitrary strength
        cax.add_patch(Rectangle((k0 + 0.08, 0), 0.84, 1, facecolor=FREE_COUPLING_COLOUR, edgecolor="0.3", lw=0.4))
        labels_x.append("free"); ticks_x.append(k0 + 0.5); k0 += 1
    if same_party:                              # grey swatch: pair of qubits within one party (no coupling needed)
        cax.add_patch(Rectangle((k0 + 0.25 + 0.08, 0), 0.84, 1, facecolor="0.9", edgecolor="0.3", lw=0.4))
        labels_x.append("same\nparty"); ticks_x.append(k0 + 0.75)
    cax.set_xlim(0, n); cax.set_ylim(0, 1); cax.set_yticks([])
    cax.set_xticks(ticks_x); cax.set_xticklabels(labels_x, fontsize=fontsize, linespacing=0.9)
    cax.tick_params(length=0, pad=1.5)
    for s in cax.spines.values():
        s.set_visible(False)
    return cax


def cut_entropies(psi, n, d):
    """Von Neumann entropy S_vN (bits), Eq. (3), of every balanced cut of n parties of dimension d, from the Schmidt
    weights; psi is the flat state vector with party 0 the most significant digit. For even n only one of two
    complementary cuts is listed."""
    k = n // 2
    T = np.asarray(psi).reshape([d] * n)
    out = []
    for S in itertools.combinations(range(n), k):
        if n % 2 == 0 and 0 not in S:
            continue                                  # complementary cuts coincide
        rest = [q for q in range(n) if q not in S]
        schmidt_weights = np.linalg.svd(T.transpose(list(S) + rest).reshape(d ** k, -1), compute_uv=False) ** 2
        schmidt_weights = schmidt_weights[schmidt_weights > 1e-15]
        out.append(float(-(schmidt_weights * np.log2(schmidt_weights)).sum()))
    return out

