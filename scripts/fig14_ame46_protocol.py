"""Fig. 14 of the paper (fig_ame46_protocol.pdf, Appendix F 2): preparation of the Latin-square AME(4,6) state psi_96,
drawn at single-column width (3.4 in). The figure is a schematic and uses no data.

One line per six-level party (C, A, B, D). The pair evolution of Eq. (F5) prepares |Omega_6>_AC |Omega_6>_BD,
Eq. (F4); the operation on A and B then alternates drive layers R^(k) = exp(-i h^(k)), Eq. (F6), with coupling
evolutions Q_k = exp(-i G_k), Eq. (F7), K times, followed by a last drive layer, Eq. (F8). The numbers K of coupling
evolutions of the three encodings (16, 48, 195) are given in the caption of Fig. 14.
Output: outputs/fig_ame46_protocol.pdf
Run: python scripts/fig14_ame46_protocol.py [--out DIR]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

COLOURS = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868", "D": "#C44E52"}
DRIVE, EVOLUTION, PAIR = "#E8E8E8", "#B9C7DD", "#E3D3B8"
# Number K of A-B coupling evolutions per encoding (caption of Fig. 14 of the paper).
K_VALUES = (("six-level qudit", 16), ("qubit and qutrit", 48), ("three qubits", 195))


def box(ax, x, y0, y1, width, colour, label, rounded=False, fontsize=6.1):
    """Draw a control block covering the party lines between y0 and y1."""
    lo, hi = min(y0, y1) - 0.32, max(y0, y1) + 0.32
    if rounded:
        patch = FancyBboxPatch((x - width / 2, lo), width, hi - lo,
                               boxstyle="round,pad=0.02,rounding_size=0.08", fc=colour, ec="black", lw=0.7, zorder=3)
    else:
        patch = Rectangle((x - width / 2, lo), width, hi - lo, fc=colour, ec="black", lw=0.7, zorder=3)
    ax.add_patch(patch)
    ax.text(x, (lo + hi) / 2, label, ha="center", va="center", fontsize=fontsize, zorder=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"),
                        help="output folder (default: outputs/)")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})

    fig, ax = plt.subplots(figsize=(3.4, 1.45))
    ax.set_axis_off()
    y = {"C": 3, "A": 2, "B": 1, "D": 0}              # pairs (C,A), (B,D) and the operation on (A,B) are adjacent
    x_end = 7.4
    ax.set_xlim(-0.9, 9.0)
    ax.set_ylim(-1.15, 3.6)
    for party, yy in y.items():
        ax.plot([0, x_end], [yy, yy], color=COLOURS[party], lw=1.3, zorder=1)
        ax.text(-0.35, yy, party, ha="center", va="center", fontsize=7.5, color=COLOURS[party], fontweight="bold")

    # pair evolution, Eq. (F5)
    box(ax, 1.0, y["C"], y["A"], 1.1, PAIR, "Bell\npair", rounded=True, fontsize=6.1)
    box(ax, 1.0, y["B"], y["D"], 1.1, PAIR, "Bell\npair", rounded=True, fontsize=6.1)

    # one explicit round on (A,B): drive layer, then coupling evolution
    for party in "AB":
        box(ax, 2.6, y[party], y[party], 1.2, DRIVE, rf"$\hat R_{party}^{{(k-1)}}$", fontsize=7.1)
    box(ax, 4.15, y["A"], y["B"], 1.0, EVOLUTION, r"$\hat Q_k$", rounded=True, fontsize=7.5)
    ax.plot([1.95, 1.95, 4.7, 4.7], [2.75, 2.92, 2.92, 2.75], color="black", lw=0.8)
    ax.text(3.33, 3.0, r"$k=1,\dots,K$", ha="center", va="bottom", fontsize=6.1)
    ax.text(5.25, 1.5, r"$\cdots$", ha="center", va="center", fontsize=8.8)
    for party in "AB":
        box(ax, 6.35, y[party], y[party], 1.2, DRIVE, rf"$\hat R_{party}^{{(K)}}$", fontsize=7.1)
    # what the boxes are
    ax.text(2.6, 0.45, "drives", ha="center", va="center", fontsize=5.5, style="italic")
    ax.text(4.15, 0.45, "couplings", ha="center", va="center", fontsize=5.5, style="italic")
    ax.text(6.35, 0.45, "drives", ha="center", va="center", fontsize=5.5, style="italic")

    # result: one box spanning the four party lines (the state of A, B, C, D)
    ax.add_patch(Rectangle((x_end, -0.25), 1.25, 3.5, fc="white", ec="black", lw=0.8, zorder=3))
    ax.text(x_end + 0.625, 1.5, r"$|\psi_{96}\rangle$", ha="center", va="center", fontsize=8, zorder=4)

    # time axis
    ax.annotate("", xy=(x_end - 0.15, -0.62), xytext=(0.0, -0.62), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(x_end - 0.2, -0.85, "time", ha="right", va="top", fontsize=5.5)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_ame46_protocol.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    main()
