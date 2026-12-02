#!/usr/bin/env python3
"""Fig. 7 of the paper (fig_coupling_error_infidelity.pdf, Sec. III F): mean infidelity under coupling errors.

Model: every nonzero coupling of the Ising evolution, Eq. (8), is replaced by J_ij + eps xi_ij with independent
standard normal xi_ij, Eq. (36); the fidelity with the target is F = |<psi_J|psi_J'>|^2 at t = tau_0.
Curves: the non-stabilizer AME(4,4) state of Fig. 2 (n_c = 15), the AME(4,8) family member with J_16 = -1/2 (n_c = 14,
Fig. 6), the Latin-square AME(4,4) state of Fig. 4 (n_c = 13), the AME(4,4) family member with J_25 = -1/2 (n_c = 10,
Fig. 3) and the stabilizer AME(4,4) ring graph state of Table IV (n_c = 8).
Markers: simulation averaged over 400 realisations; lines: Eq. (37), 1 - F = (pi/4)^2 n_c eps^2. Dashed guides at
F = 0.99 and 0.9. The axes show 0.007 < eps < 0.13; the stored point at eps = 0.003 lies below the plotted range.
Input: data/derived/robustness.json (written by scripts/generate_coupling_error_data.py --overwrite).
Output: outputs/fig_coupling_error_infidelity.{pdf,png}
Run: python scripts/fig07_coupling_error_infidelity.py [--out DIR]
"""
import argparse
import json
import os

import _common as common
import numpy as np

STATES = {   # key in robustness.json: (legend label, number of couplings n_c, colour, marker)
    # ordered by the number of couplings, as the curves from top to bottom
    "AME(4,4) non-stabilizer": (r"AME(4,4), Fig. 2, $n_c=15$", 15, "#DD8452", "s"),
    "AME(4,8) graph + bond (0,5)": (r"AME(4,8) family, $J_{16}=-\frac{1}{2}$, $n_c=14$", 14, "#4C72B0", "o"),
    "AME(4,4) Latin square": (r"AME(4,4) Latin square, $n_c=13$", 13, "#8172B3", "v"),
    "AME(4,4) family theta=pi/8": (r"AME(4,4) family, $J_{25}=-\frac{1}{2}$, $n_c=10$", 10, "#55A868", "^"),
    "AME(4,4) graph": (r"AME(4,4) ring graph (stabilizer), $n_c=8$", 8, "#4D4D4D", "D"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_output_argument(ap)
    args = ap.parse_args()
    plt = common.pyplot_with_agg_backend()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.linewidth": 0.6, "font.family": "serif", "mathtext.fontset": "cm"})
    robustness = json.load(open(os.path.join(common.DERIVED_DIR, "robustness.json")))
    fig, ax = plt.subplots(figsize=(3.4, 3.75))
    fine = np.logspace(np.log10(6e-3), np.log10(0.14), 100)
    for key, (label, n_c, colour, marker) in STATES.items():
        rows = robustness[key]["random"]
        assert robustness[key]["n_couplings"] == n_c, (key, robustness[key]["n_couplings"], n_c)
        eps = np.array([row[0] for row in rows]); infidelity = 1 - np.array([row[3] for row in rows])
        ax.loglog(eps, infidelity, marker, color=colour, ms=5.0, markeredgecolor="white", markeredgewidth=0.4, label=label, zorder=3)
        ax.loglog(fine, (np.pi / 4) ** 2 * n_c * fine ** 2, "-", color=colour, lw=1.1, zorder=2)
    for level, text in [(1e-2, r"$F=0.99$"), (1e-1, r"$F=0.9$")]:
        ax.axhline(level, color="0.35", lw=0.9, ls="--", zorder=1.8)   # above the grid, below the curves
        ax.text(7.6e-3, level * 1.08, text, fontsize=7, color="0.3", va="bottom")
    ax.set_xlabel(r"coupling error $\epsilon$"); ax.set_ylabel(r"$1-\overline{F}$")
    ax.set_xlim(7e-3, 0.13); ax.set_ylim(3e-4, 0.16)   # range of experimental interest, 0.9 < F < 0.9995
    ax.grid(True, which="major", color="#e4e3dd", lw=0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True, width=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.3,
              borderaxespad=0.3, labelspacing=0.3)   # above the axes, clear of the curves
    fig.tight_layout()
    out = os.path.join(common.output_dir(args.out), "fig_coupling_error_infidelity.pdf")
    fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
