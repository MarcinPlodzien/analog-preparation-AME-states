#!/usr/bin/env python3
"""Fig. 8 of the paper (fig_analog_noise_fidelity_negativity.pdf, Sec. III G): analog evolution to the non-stabilizer
AME(4,4) state of Fig. 2 under the five noise models of Table I, as a function of the noise strength kappa tau_0
(kappa_tau0 in the data; tau_0 = pi/(4 J_0)).

Model: master equation Eq. (40), d rho/dt = -i (pi/(4 tau_0))[H, rho] + kappa sum_k g_k (L_k rho L_k^dag
- {L_k^dag L_k, rho}/2), with the jump operators L_k and relative rates g_k of Table I; initial state |+><+|^8.
Panels: (a) infidelity 1 - F, F = <psi_J|rho|psi_J>, Eq. (39), at t = tau_0; dashed guides at F = 0.99 and 0.9. (b) negativity N, Eq. (41), at t = tau_0, averaged
over the three balanced cuts; dashed: N = 15/2 of the AME state. The data store the logarithmic negativity
E_N = log2 ||rho^{T_S}||_1, converted exactly as N = (2^{E_N} - 1)/2.
Input: data/derived/analog_vs_gates/decoherence_ame44_nonstabilizer_<model>.json (protocol "analog"), written by
scripts/generate_noise_simulation_data.py --overwrite (long run).
Output: outputs/fig_analog_noise_fidelity_negativity.{pdf,png}
Run: python scripts/fig08_analog_noise_fidelity_negativity.py [--out DIR]
"""
import argparse
import json
import os

import _common as common
import numpy as np

NOISE_MODELS = {   # key in the data files: (legend label, colour, marker)
    "dephasing": ("dephasing", "#2a78d6", "o"),
    "depolarizing": ("depolarizing", "#eb6834", "s"),
    "amplitude damping": ("amplitude damping", "#1baf7a", "^"),
    "bit flip": ("bit flip", "#c98500", "D"),
    "collective dephasing": ("collective dephasing", "#d55181", "P"),
}
N_QUBITS = 8


def style_axes(ax):
    ax.grid(True, which="major", color="#e4e3dd", lw=0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True, width=0.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_output_argument(ap)
    args = ap.parse_args()
    plt = common.pyplot_with_agg_backend()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.linewidth": 0.6, "font.family": "serif", "mathtext.fontset": "cm"})
    folder = os.path.join(common.DERIVED_DIR, "analog_vs_gates")
    fig, (ax_f, ax_n) = plt.subplots(2, 1, figsize=(3.4, 4.3), sharex=True)
    for model, (label, colour, marker) in NOISE_MODELS.items():
        tag = model.replace(" ", "_").replace("+", "plus")
        data = json.load(open(os.path.join(folder, f"decoherence_ame44_nonstabilizer_{tag}.json")))
        kappa_tau0 = np.array(data["kappa_tau0"])
        kw = dict(color=colour, marker=marker, ms=3.4, lw=1.2, markevery=2, label=label)
        ax_f.loglog(kappa_tau0, 1 - np.array(data["analog"]["fidelity"]), **kw)
        log_negativity = np.array([data["analog"]["log_negativity"][cut] for cut in data["analog"]["log_negativity"]])
        ax_n.semilogx(kappa_tau0, ((2.0 ** log_negativity - 1) / 2).mean(axis=0), **kw)
    for level, text in [(1e-2, r"$F=0.99$"), (1e-1, r"$F=0.9$")]:
        ax_f.axhline(level, color="0.35", lw=0.9, ls="--", zorder=1.8)   # above the grid, below the curves
        ax_f.text(1.1e-4, level * 1.15, text, fontsize=7, color="0.3", va="bottom")
    ax_f.set_ylabel(r"$1-F$")
    ax_f.set_ylim(2e-4, 1)
    ax_n.axhline(7.5, color="0.35", lw=0.9, ls="--", zorder=1.8)   # above the grid, below the curves
    ax_n.text(1.1e-4, 7.55, r"$\mathcal{N}=15/2$", fontsize=7, color="0.3", va="bottom")
    ax_n.set_ylabel(r"$\mathcal{N}$")
    ax_n.set_ylim(3.8, 7.9)
    ax_n.set_xlabel(r"$\kappa\tau_0$")
    for ax, panel in zip((ax_f, ax_n), "ab"):
        style_axes(ax)
        ax.text(0.97, 0.06 if panel == "a" else 0.06, f"({panel})", transform=ax.transAxes, ha="right", fontsize=8.5)
    fig.legend(*ax_f.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=6.8,
               handlelength=1.8, columnspacing=1.2, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.89), h_pad=0.6)
    out = os.path.join(common.output_dir(args.out), "fig_analog_noise_fidelity_negativity.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
