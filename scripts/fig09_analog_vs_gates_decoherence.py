#!/usr/bin/env python3
"""Fig. 9 of the paper (fig_analog_vs_gates_decoherence.pdf, Sec. IV): infidelity under dephasing of the analog evolution
with all couplings at once (blue circles) and of the compiled gate circuit C of Casas et al. (Quantum Sci.
Technol. 11, 025011 (2026), their Fig. 12; orange triangles), both preparing the non-stabilizer AME(4,4) state.

Model: common hardware model of Sec. IV (Ising couplings up to J_0 on every pair, instantaneous noiseless single-qubit
gates); all qubits decohere during the whole protocol by Eq. (40) with the dephasing model of Table I. The circuit is
compiled as in Appendix C (controlled-controlled-Z into six CNOT and seven T gates, duration 14 tau_0). Fidelity with
the noiseless output of each protocol, plotted against the dimensionless noise strength kappa tau_0.
Input: data/derived/analog_vs_gates/decoherence_ame44_nonstabilizer_dephasing.json (scripts/generate_noise_simulation_data.py).
Output: outputs/fig_analog_vs_gates_decoherence.{pdf,png}
Run: python scripts/fig09_analog_vs_gates_decoherence.py [--noise-model dephasing] [--out DIR]
"""
import argparse
import json
import os

import _common as common
import numpy as np

BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"
# Number of the reference Casas et al. (2026) in the bibliography of the paper, printed in the legend of Fig. 9.
CASAS_REF_NUMBER = 10
PROTOCOLS = {   # key in the data files: (legend label, colour, line style, marker)
    "analog": ("analog evolution", BLUE, "-", "o"),
    "casas_fig12_compiled": (f"circuit of Ref. [{CASAS_REF_NUMBER}]", ORANGE, "-", "^"),
}


def style_axes(ax):
    ax.grid(True, which="major", color="#e4e3dd", lw=0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True, width=0.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise-model", default="dephasing")
    common.add_output_argument(ap)
    args = ap.parse_args()
    plt = common.pyplot_with_agg_backend()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "font.family": "serif", "mathtext.fontset": "cm"})
    folder = os.path.join(common.DERIVED_DIR, "analog_vs_gates")
    tag = args.noise_model.replace(" ", "_").replace("+", "plus")
    decoherence = json.load(open(os.path.join(folder, f"decoherence_ame44_nonstabilizer_{tag}.json")))
    out_dir = common.output_dir(args.out)

    xs = np.array(decoherence["kappa_tau0"])
    ys = {k: 1 - np.array(decoherence[k]["fidelity"]) for k in PROTOCOLS}
    xlabel, ylabel = r"$\kappa\tau_0$", r"$1-F$"
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for key, (label, colour, style, marker) in PROTOCOLS.items():
        ax.loglog(xs, ys[key], color=colour, ls=style, lw=1.4, marker=marker, ms=3.8, mew=0.9,
                  markevery=2, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style_axes(ax)
    ax.legend(frameon=False, loc="upper left", handlelength=2.2)
    fig.tight_layout()
    out = os.path.join(out_dir, "fig_analog_vs_gates_decoherence.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
