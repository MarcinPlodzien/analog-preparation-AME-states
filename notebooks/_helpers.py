"""Helpers shared by the companion notebooks: environment report, figure style, validation table, entanglement
entropies along an evolution.

This module provides
* `environment(seed)`: forces CPU-only numerics, prints the versions of Python and of the numerical libraries,
  fixes the NumPy random seed and returns a numpy.random.Generator;
* `paper_style()` and the colour constants used in the figures of the paper;
* `Validation`: collects comparisons "quantity | paper value | computed | |difference| | tolerance | pass" and raises
  an AssertionError listing every failed comparison;
* `cut_entropies(psi, n, d)` and `evolution_curves(...)`: entanglement entropies of the balanced cuts, Eq. (3), and the
  loss L_AME, Eq. (16), along the evolution of Eq. (8) or Eq. (32).
The repository root is added to sys.path so that the notebooks import the package `ameq`.
"""
import os
import platform
import sys

os.environ["JAX_PLATFORMS"] = "cpu"            # CPU only; set before jax is imported anywhere
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for path in (ROOT, os.path.join(ROOT, "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")

# colours of the figures of the paper
CUT_COLOURS = {"AB|CD": "#4C72B0", "AC|BD": "#DD8452", "AD|BC": "#55A868"}
CUT_STYLES = {"AB|CD": "-", "AC|BD": "--", "AD|BC": ":"}
LOSS_COLOUR = "#D62728"
FREE_COLOUR = "#E7298A"
NOISE_COLOURS = {"dephasing": "#2a78d6", "depolarizing": "#eb6834", "amplitude damping": "#1baf7a",
                 "bit flip": "#c98500", "collective dephasing": "#d55181"}
NOISE_MARKERS = {"dephasing": "o", "depolarizing": "s", "amplitude damping": "^", "bit flip": "D",
                 "collective dephasing": "P"}


def environment(seed=2026, uses_jax=False):
    """Print the software environment, fix the NumPy seed and return numpy.random.default_rng(seed)."""
    import matplotlib
    import scipy
    print(f"Python      {platform.python_version()}  ({platform.system()})")
    print(f"NumPy       {np.__version__}")
    print(f"SciPy       {scipy.__version__}")
    print(f"Matplotlib  {matplotlib.__version__}")
    try:
        import pandas
        print(f"pandas      {pandas.__version__}")
    except ImportError:
        pass
    if uses_jax:
        import jax
        jax.config.update("jax_enable_x64", True)
        print(f"JAX         {jax.__version__}  devices: {[d.platform for d in jax.devices()]}")
    print(f"random seed {seed};  CPU only (JAX_PLATFORMS=cpu)")
    np.random.seed(seed)
    return np.random.default_rng(seed)


def paper_style():
    """Matplotlib settings of the figures of the paper (serif fonts, Computer Modern mathematics, inline display)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "font.family": "serif", "mathtext.fontset": "cm", "axes.labelsize": 12,
                         "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.linewidth": 0.8,
                         "figure.dpi": 110, "savefig.dpi": 200, "legend.frameon": False})
    return plt


class Validation:
    """Comparisons with the paper. `check` records one row; `table()` returns a pandas DataFrame;
    `assert_all()` raises AssertionError if any comparison fails."""

    def __init__(self):
        self.rows = []

    def check(self, quantity, paper, computed, tol=0.0):
        """Record |computed - paper| <= tol for numbers (an imaginary part of `computed` counts as a difference), or
        computed == paper for any other value."""
        if isinstance(paper, (bool, str, tuple)):
            ok = computed == paper
            self.rows.append(dict(quantity=quantity, paper=str(paper), computed=str(computed), difference="",
                                  tolerance="equal", passed=bool(ok)))
            return
        else:
            value = float(np.real(computed))
            diff = abs(complex(computed) - float(paper))
            ok = diff <= tol
            self.rows.append(dict(quantity=quantity, paper=f"{paper:.6g}", computed=f"{value:.6g}",
                                  difference=f"{diff:.1e}", tolerance=f"{tol:g}", passed=bool(ok)))

    def table(self):
        """The comparisons as a styled table (quantity left-aligned, no index)."""
        import pandas as pd
        frame = pd.DataFrame(self.rows)
        frame["passed"] = frame["passed"].map({True: "yes", False: "NO"})
        frame.columns = ["quantity", "paper value", "computed", "|difference|", "tolerance", "pass"]
        return (frame.style.hide(axis="index").format(escape="html")
                .set_properties(subset=["quantity"], **{"text-align": "left"})
                .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))

    def assert_all(self):
        failed = [r["quantity"] for r in self.rows if not r["passed"]]
        assert not failed, "comparisons that disagree with the paper: " + "; ".join(failed)
        print(f"all {len(self.rows)} comparisons agree with the paper")


def cut_entropies(psi, n, d):
    """Entanglement entropies S_vN in bits, Eq. (3), of the balanced cuts of n parties of dimension d, in the order
    of ameq.loss.balanced_cuts (for even n only the cuts that contain party A); psi is a flat vector with consecutive
    parties."""
    from ameq.loss import balanced_cuts
    tensor = np.asarray(psi).reshape((d,) * n)
    out = []
    for cut in balanced_cuts(n):
        rest = [p for p in range(n) if p not in cut]
        w = np.linalg.svd(tensor.transpose(list(cut) + rest).reshape(d ** len(cut), -1), compute_uv=False) ** 2
        w = w[w > 1e-15]
        out.append(float(-(w * np.log2(w)).sum()))
    return np.array(out)


def evolution_curves(row, times, free_values=None):
    """Entropies of all balanced cuts and the loss L_AME at the times t/tau in `times` for a row of
    ameq.paper_states.table_iv_states(). Returns (entropies of shape (len(times), number of cuts), loss)."""
    from ameq.loss import ame_loss
    from ameq.paper_states import final_state
    ent, loss = [], []
    for t in times:
        psi = final_state(row, free_values, time_fraction=t)
        ent.append(cut_entropies(psi, row["n"], row["d"]))
        loss.append(ame_loss(psi, row["n"], row["d"]))
    return np.array(ent), np.array(loss)


def cut_labels(n):
    """Labels such as 'AB|CD' of the balanced cuts in the order of ameq.loss.balanced_cuts."""
    from ameq.loss import balanced_cuts
    names = "ABCDEF"[:n]
    return ["".join(names[p] for p in c) + "|" + "".join(names[p] for p in range(n) if p not in c) for c in balanced_cuts(n)]


def all_pairings():
    """Party orders that put A together with B, C and D on the row side of U, Eq. (18)."""
    return {"AB|CD": (0, 1, 2, 3), "AC|BD": (0, 2, 1, 3), "AD|BC": (0, 3, 1, 2)}


def reorder_parties(psi, n, d, order):
    """Flat state with the parties permuted to `order`."""
    return np.asarray(psi).reshape((d,) * n).transpose(order).reshape(-1)

