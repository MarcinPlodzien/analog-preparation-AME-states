"""Shared layout of the single-column coupling figures of Secs. III A and III B of the paper:
Fig. 2 (fig_weighted_graphs_ame44.pdf), Fig. 3 (fig_family44.pdf), Fig. 4 (fig_latin44.pdf) and Fig. 6
(fig_family48.pdf). The thin scripts fig02_*.py, fig03_*.py, fig04_*.py and fig06_*.py call `make_figure`.

Panels: (a) the couplings J_ij of the Ising evolution, Eq. (8), as a graph (qubits coloured and shaped by party,
edge colour = J_ij, negative couplings dashed, free couplings dotted pink); (b) the symmetric coupling matrix on the
same colour scale (grey blocks: pairs within a party, white: zero coupling); (c) the loss L_AME of Eq. (16) (left
axis) and the entanglement entropy S_vN of Eq. (3) of the three balanced cuts (right axis) during the evolution
|psi_J(t)> = exp(-i (pi/4)(t/tau_0) H)|+>^N, for 81 times t/tau_0 in [0, 1]; for the families (d) the second
moment m_2 of Eq. (20) along the family, computed from the states (dots) and from Eq. (29) or (E1) (line).
Units: hbar = 1, couplings dimensionless (J_ij = 1 is a controlled-Z coupling), time in units of tau_0.
"""
import os

import numpy as np

import _common as common
from ameq import data_io

FIGURES = {   # panel key: (manuscript file name, data file, colour-key values, free coupling shown)
    "ame44": ("fig_weighted_graphs_ame44", "ame44_nonstabilizer_couplings.json", (-1, -0.5, 0.5, 1), False),
    "latin44": ("fig_latin44", "ame44_latin_square_couplings.json", (-1, -0.25, 0.25, 1), False),
    "family44": ("fig_family44", "ame44_family.json", (1,), True),
    "family48": ("fig_family48", "ame48_family.json", (1,), True),
}


def entropies(n_qubits, qubits_per_party, couplings, time_fraction):
    """(S_vN, excess purity e_S) of the cuts AB|CD, AC|BD, AD|BC at time t = time_fraction * tau_0, Eqs. (3), (14).

    Arguments: n_qubits N, qubits_per_party r (party dimension d = 2^r), couplings {(i, j): J_ij} with 0-based qubits,
    time_fraction t/tau_0. Returns a list of three (entropy in bits, excess purity) pairs."""
    x = (np.arange(2 ** n_qubits)[:, None] >> (n_qubits - 1 - np.arange(n_qubits))[None, :]) & 1
    z = 1 - 2 * x
    phases = sum(v * z[:, i] * z[:, j] for (i, j), v in couplings.items())
    d = 2 ** qubits_per_party
    tensor = (np.exp(-1j * np.pi / 4 * time_fraction * phases) / 2 ** (n_qubits / 2)).reshape(d, d, d, d)
    out = []
    for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 2, 1)):
        schmidt_weights = np.linalg.svd(tensor.transpose(perm).reshape(d * d, d * d), compute_uv=False) ** 2
        purity = float((schmidt_weights ** 2).sum())
        schmidt_weights = schmidt_weights[schmidt_weights > 1e-14]
        out.append((float(-(schmidt_weights * np.log2(schmidt_weights)).sum()), (purity - d ** -2) / (1 - d ** -2)))
    return out


def make_figure(panel, out_dir=None):
    """Draw one of the four figures (panel in FIGURES) and write <out_dir>/<manuscript name>.{pdf,png}."""
    plt = common.pyplot_with_agg_backend()
    import _coupling_plots as coupling_plots
    plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
    name, data_file, key_values, show_free = FIGURES[panel]
    data = data_io.load_data_file(data_file)
    if show_free:
        couplings = {tuple(sorted(e)): 1.0 for e in data["graph_edges"]}
        free_pair = tuple(sorted(data["bond"]))
        couplings[free_pair] = -0.5          # value used for panel (c); the coupling is free
        free_pairs = (free_pair,)
    else:
        couplings, free_pairs = dict(data_io.coupling_dict(data["states"][0])), ()
    n_qubits = 12 if panel == "family48" else 8
    qubits_per_party = n_qubits // 4
    times = np.linspace(0, 1, 81)
    plot_single_panel(plt, coupling_plots, (n_qubits, qubits_per_party, couplings, free_pairs, ""), entropies, times,
                      common.output_dir(out_dir), key_values=key_values, show_free=show_free, name=name)


def plot_single_panel(plt, coupling_plots, panel, entropies, times, out, key_values=(-1, -0.5, 0.5, 1), show_free=False,
                      name="fig_weighted_graphs_ame44"):
    """Column-width layout for one state, identical to that of Fig. 5 (fig05_ame48_m2_832.py):
    (a) coupling graph, (b) coupling matrix, horizontal colour key below them, (c) loss and entropy."""
    N, m, couplings, free_pairs, _ = panel
    extra = 1.45 if free_pairs else 0.0                    # (d) second moment along the family, below (c)
    fig_height, coupling_fraction = 3.5 + extra, 2.0 / (3.5 + extra)
    y_of = lambda v: 1 - coupling_fraction + coupling_fraction * v
    Y = lambda f: (f * 3.5 + extra) / fig_height           # vertical positions of the 3.5-inch layout, shifted up by extra
    H = lambda h: h * 3.5 / fig_height
    fig = plt.figure(figsize=(3.4, fig_height))
    graph_ax = fig.add_axes([0.0, y_of(0.17), 0.47, coupling_fraction * 0.8])
    small = N > 8
    coupling_plots.draw_coupling_graph(graph_ax, N, m, couplings, fontsize=5.3 if small else 6.4, node_size=72 if small else 90,
                                       band_width=9 if small else 10, lw=1.4 if small else 1.5, free_pairs=free_pairs)
    matrix_ax = fig.add_axes([0.585, y_of(0.23), 0.395, coupling_fraction * 0.62])
    coupling_plots.draw_coupling_matrix(matrix_ax, N, m, couplings, fontsize=5.2 if small else 6.0, ylabel=True, xlabel=True,
                                        free_pairs=free_pairs)
    fig.text(0.01, 0.992, "(a)", fontsize=9.5, va="top"); fig.text(0.5, 0.992, "(b)", fontsize=9.5, va="top")
    cax = fig.add_axes([0.2, y_of(0.115), 0.72, coupling_fraction * 0.024])
    coupling_plots.draw_coupling_colour_key(fig, cax, fontsize=7, values=key_values, show_free=show_free)
    fig.text(0.17, y_of(0.127), r"$J_{ij}$", ha="right", va="center", fontsize=9)
    data = np.array([entropies(N, m, couplings, tf) for tf in times])
    entropy_vs_time, loss = data[:, :, 0], data[:, :, 1].mean(axis=1)
    max_entropy = 2 * m
    bottom = [0.17, Y(0.105), 0.66, H(0.27)]
    loss_ax = fig.add_axes(bottom)       # left axis: loss, right axis: entropy
    loss_ax.plot(times, loss, "-.", color="#D62728", lw=2.0, label=r"loss $\mathcal{L}_{\rm AME}$")
    loss_ax.set_xlim(0, 1); loss_ax.set_ylim(0, 1.117); loss_ax.set_yticks([0, 0.5, 1]); loss_ax.set_yticklabels(["0", "0.5", "1"])
    loss_ax.set_xticks([0, 0.5, 1]); loss_ax.set_xticklabels(["0", "0.5", "1"])
    loss_ax.tick_params(labelsize=7.5, length=2); loss_ax.tick_params(axis="y", colors="#D62728")
    loss_ax.set_xlabel(r"time $t/\tau_0$", fontsize=9, labelpad=1)
    loss_ax.set_ylabel(r"loss $\mathcal{L}_{\rm AME}$", fontsize=9, labelpad=2, color="#D62728")
    entropy_ax = loss_ax.twinx()
    for c, (lab, ls, col) in enumerate([(r"$AB|CD$", "-", "#4C72B0"), (r"$AC|BD$", "--", "#DD8452"), (r"$AD|BC$", ":", "#55A868")]):
        entropy_ax.plot(times, entropy_vs_time[:, c], ls, color=col, lw=1.9, label=lab)
    entropy_ax.axhline(max_entropy, color="0.3", lw=0.8, ls=(0, (3, 2)))
    entropy_ax.set_ylim(0, max_entropy * 1.117); entropy_ax.set_yticks(range(0, max_entropy + 1, 1 if m == 2 else 2))
    entropy_ax.tick_params(labelsize=7.5, length=2)
    entropy_ax.set_ylabel(r"entropy $S_{\rm vN}$", fontsize=9, labelpad=3)
    h1, l1 = loss_ax.get_legend_handles_labels(); h2, l2 = entropy_ax.get_legend_handles_labels()
    entropy_ax.legend(h2 + h1, l2 + l1, fontsize=6.8, loc="lower right", bbox_to_anchor=(1.0, 0.1), frameon=False,
                      handlelength=2.0, labelspacing=0.25)
    loss_ax.spines["top"].set_visible(False); entropy_ax.spines["top"].set_visible(False)
    fig.text(0.01, Y(0.41), "(c)", fontsize=9.5, va="top")
    if free_pairs:
        draw_second_moment_panel(fig, N, m, couplings, free_pairs[0], fig_height, bottom)
    path = os.path.join(out, name + ".pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220)
    print("saved", path)


def second_moment(psi, n_qubits):
    """m_2 = Tr I(U)^2 for four parties of n_qubits/4 qubits, U_(ab),(cd) = d psi_abcd, I = S (U^+ x U^+) S (U x U),
    S exchanging the second party between the two copies (echo operator, Eqs. (18)-(20) of Sec. II D)."""
    d = 2 ** (n_qubits // 4)
    U = d * psi.reshape(d * d, d * d)
    D = d ** 4
    idx = np.arange(D).reshape(d, d, d, d)
    perm = idx.transpose(0, 3, 2, 1).ravel()                # (a, b, a', b') -> (a, b', a', b)
    UU = np.kron(U, U)
    invariant = UU.conj().T[perm][:, perm] @ UU               # S (U^+ x U^+) S (U x U), S an involutive permutation
    return float(np.real(np.einsum("ij,ji->", invariant, invariant)))


def draw_second_moment_panel(fig, n_qubits, qubits_per_party, couplings, free_pair, fig_height, bottom):
    """(d) m_2 of the family member as a function of the free coupling: computed states (dots) and the closed form
    d^4 - (d^4/4) sin^2(pi J) (line); dashed: the value d^4 of graph states, reached only at integer J."""
    d4 = 2 ** n_qubits
    z = 1 - 2 * ((np.arange(2 ** n_qubits)[:, None] >> (n_qubits - 1 - np.arange(n_qubits))[None, :]) & 1)
    base = sum(v * z[:, i] * z[:, j] for (i, j), v in couplings.items() if (i, j) != free_pair)
    i, j = free_pair
    values = np.linspace(-1, 1, 9 if n_qubits > 8 else 17)
    m2 = [second_moment(np.exp(-1j * np.pi / 4 * (base + J * z[:, i] * z[:, j])) / 2 ** (n_qubits / 2), n_qubits) for J in values]
    fine = np.linspace(-1, 1, 300)
    ax = fig.add_axes([0.17, 0.43 / fig_height, 0.66, 0.85 / fig_height])
    ax.axhline(d4, color="0.3", lw=0.8, ls=(0, (3, 2)))
    ax.text(-0.5, d4 * 1.004, r"stabilizer, $m_2=d^4$", fontsize=6.8, color="0.3", va="bottom", ha="center")
    ax.plot(fine, d4 - d4 / 4 * np.sin(np.pi * fine) ** 2, "-", color="#E7298A", lw=1.4)
    ax.plot(values, m2, "o", color="#E7298A", ms=3.6, markeredgecolor="white", markeredgewidth=0.4)
    label = r"J_{%d%d}" % (i + 1, j + 1)
    ax.set_xlim(-1, 1); ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["$-1$", r"$-\frac{1}{2}$", "0", r"$\frac{1}{2}$", "1"])
    ax.set_ylim(d4 * 0.72, d4 * 1.07); ax.set_yticks([0.75 * d4, d4]); ax.set_yticklabels([str(int(0.75 * d4)), str(d4)])
    ax.tick_params(labelsize=7.5, length=2)
    ax.set_xlabel(r"free coupling $%s$" % label, fontsize=9, labelpad=1); ax.set_ylabel(r"$m_2$", fontsize=9, labelpad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 1.42 / fig_height, "(d)", fontsize=9.5, va="top")
    print(f"m2 along the family ({label}): max deviation from closed form",
          max(abs(v - (d4 - d4 / 4 * np.sin(np.pi * J) ** 2)) for v, J in zip(m2, values)))
