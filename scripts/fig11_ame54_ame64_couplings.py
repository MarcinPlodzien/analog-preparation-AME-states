#!/usr/bin/env python3
"""Fig. 11 of the paper (fig_graphs_54_64.pdf, Appendix E 3): single evolutions that prepare AME(5,4) and AME(6,4) states.

Model: ten (AME(5,4)) or twelve (AME(6,4)) qubits, two per ququart, in |+>^N evolve under the Ising Hamiltonian of
Eq. (8) for the time tau_0; hbar = 1, dimensionless couplings.
Panels: (a) couplings of the stored AME(5,4) solution 0 and (b) of the AME(6,4) solution 1 (optimiser start 5) as a
graph (top) and as the symmetric coupling matrix (middle); the free couplings (J_13 in (a), J_28 and J_10,11 in (b),
qubits numbered from 1) are drawn dotted and set to zero for the curves; (c), (d) the loss L_AME of Eq. (16) (left
axis) and the entanglement entropy S_vN, Eq. (3), of the ten balanced cuts (right axis) during the evolution.
Couplings between parties are reduced modulo 2 to [-1, 1]; couplings below 1e-3 are not drawn.
Inputs: data/ame54_solutions.json, data/ame64_solutions.json.   Output: outputs/fig_graphs_54_64.{pdf,png}
Run: python scripts/fig11_ame54_ame64_couplings.py [--out DIR]
"""
import argparse
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import _common as common
import numpy as np

from ameq import data_io


def inter_party_couplings_mod2(entry):
    party_of = {q: p for p, qs in enumerate(entry["parties"]) for q in qs}
    out = {}
    for (i, j), v in data_io.coupling_dict(entry).items():
        reduced_value = v - 2 * np.round(v / 2)
        if abs(reduced_value) > 1e-3 and party_of[i] != party_of[j]:
            out[(min(i, j), max(i, j))] = reduced_value
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_output_argument(ap)
    args = ap.parse_args()
    plt = common.pyplot_with_agg_backend()
    import _coupling_plots as coupling_plots
    plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
    ame54_entry = data_io.load_data_file("ame54_solutions.json")["states"][0]
    ame64_entry = [entry for entry in data_io.load_data_file("ame64_solutions.json")["states"] if entry.get("start") == 5][0]
    from ameq.loss import excess_purities
    from _coupling_plots import cut_entropies
    FIG_HEIGHT, COUPLING_FRACTION = 5.75, 4.3 / 5.75          # figure height; the couplings occupy the upper fraction F
    y_of = lambda v: 1 - COUPLING_FRACTION + COUPLING_FRACTION * v
    times = np.linspace(0, 1, 81)
    fig = plt.figure(figsize=(3.4, FIG_HEIGHT))
    for column, (N, entry, title) in enumerate([(10, ame54_entry, "(a) AME(5,4)"), (12, ame64_entry, "(b) AME(6,4)")]):
        couplings = inter_party_couplings_mod2(entry)
        # couplings +-1 and +-1/2 are set to these values; the remaining ones (one in (a), two in (b)) are free, the state
        # is AME for any value of them (run with --keep-free to draw the values found), and they are set to zero here
        free_pairs = sorted(k for k, v in couplings.items() if min(abs(abs(v) - 1), abs(abs(v) - 0.5)) >= 1e-3)
        couplings = {k: min((1, -1, 0.5, -0.5), key=lambda time_fraction: abs(time_fraction - v)) for k, v in couplings.items() if k not in free_pairs}
        drawn_couplings = {**couplings, **{k: 0.0 for k in free_pairs}}                      # free couplings drawn pink and dashed
        ax = fig.add_axes([0.005 + 0.5 * column, y_of(0.55), 0.49, COUPLING_FRACTION * 0.385])
        coupling_plots.draw_coupling_graph(ax, N, 2, drawn_couplings, fontsize=5.8, node_size=95, band_width=10, lw=1.4, party_labels=True, free_pairs=free_pairs)
        fig.text(0.25 + 0.5 * column, y_of(0.965), title, ha="center", va="center", fontsize=10)
        matrix_ax = fig.add_axes([0.095 + 0.5 * column, y_of(0.165), 0.385, COUPLING_FRACTION * 0.305])
        coupling_plots.draw_coupling_matrix(matrix_ax, N, 2, drawn_couplings, fontsize=5.6 if N == 10 else 5.0, ylabel=(column == 0), free_pairs=free_pairs)
        # loss (left axis) and entanglement entropy of all balanced cuts (right axis) during the evolution
        n, d = entry["n_parties"], entry["local_dim"]
        drawn_entry = dict(entry, couplings=[[i, j, v] for (i, j), v in couplings.items()])      # the couplings drawn above
        entropies = np.array([cut_entropies(data_io.build_state(drawn_entry, time_fraction=time_fraction)[0], n, d) for time_fraction in times])
        loss = np.array([float(np.mean(np.asarray(excess_purities(data_io.build_state(drawn_entry, time_fraction=time_fraction)[0], n, d)))) for time_fraction in times])
        max_entropy = (n // 2) * 2
        assert np.allclose(entropies[-1], max_entropy, atol=1e-8) and loss[-1] < 1e-12
        loss_ax = fig.add_axes([0.14 + 0.44 * column, 0.065, 0.3, 0.155])
        loss_ax.plot(times, loss, "-.", color="#D62728", lw=1.8)
        loss_ax.set_xlim(0, 1); loss_ax.set_ylim(0, 1.12); loss_ax.set_yticks([0, 0.5, 1]); loss_ax.set_yticklabels(["0", "0.5", "1"] if column == 0 else [])
        loss_ax.set_xticks([0, 0.5, 1]); loss_ax.set_xticklabels(["0", "0.5", "1"])
        loss_ax.tick_params(labelsize=7.5, length=2); loss_ax.tick_params(axis="y", colors="#D62728")
        loss_ax.set_xlabel(r"time $t/\tau_0$", fontsize=9, labelpad=1)
        entropy_ax = loss_ax.twinx()
        entropy_ax.fill_between(times, entropies.min(axis=1), entropies.max(axis=1), color="#4C72B0", alpha=0.35, lw=0)   # spread over the ten cuts
        for k in range(entropies.shape[1]):
            entropy_ax.plot(times, entropies[:, k], "-", color="#4C72B0", lw=0.7, alpha=0.9)
        entropy_ax.axhline(max_entropy, color="0.3", lw=0.7, ls=(0, (3, 2)))
        entropy_ax.set_ylim(0, max_entropy * 1.12); entropy_ax.set_yticks([0, max_entropy // 2, max_entropy]); entropy_ax.tick_params(labelsize=7.5, length=2, pad=1)
        loss_ax.spines["top"].set_visible(False); entropy_ax.spines["top"].set_visible(False)
        if column == 0:
            loss_ax.set_ylabel(r"loss $\mathcal{L}_{\rm AME}$", fontsize=9, labelpad=2, color="#D62728")
        else:
            entropy_ax.set_ylabel(r"entropy $S_{\rm vN}$", fontsize=9, labelpad=3)
    fig.text(0.01, 0.245, "(c)", fontsize=10, va="center"); fig.text(0.53, 0.245, "(d)", fontsize=10, va="center")
    cax = fig.add_axes([0.2, y_of(0.075), 0.74, COUPLING_FRACTION * 0.016])
    coupling_plots.draw_coupling_colour_key(fig, cax, fontsize=7, show_free=True)
    fig.text(0.17, y_of(0.083), r"$J_{ij}$", ha="right", va="center", fontsize=10)
    out = common.output_dir(args.out)
    fig.savefig(os.path.join(out, "fig_graphs_54_64.pdf"))
    fig.savefig(os.path.join(out, "fig_graphs_54_64.png"), dpi=300)
    print("saved", os.path.join(out, "fig_graphs_54_64.pdf"))


if __name__ == "__main__":
    main()
