"""The rows of Table IV of the paper with their LaTeX row labels, for scripts/table4_couplings.py,
scripts/hamiltonian_norm/hamiltonian_norms.py and the checks of the free couplings.

The couplings are read by ameq.paper_states.table_iv_states(), the one reader of the coupling files; this module only
adds the first column of the table as written in the LaTeX source of the paper.

table_states() returns, in the order of the table, one dict per state:
  title  : first column of the table (LaTeX, with the figure reference where the state has a figure)
  label  : the same row in plain text, e.g. "AME(4,4), Fig. 2"
  d      : dimension of a site (2: qubits with the Ising evolution, 3: qutrits with the qutrit evolution)
  n      : number of sites (qubits or qutrits)
  m      : sites per party (1, 2 or 3)
  fixed  : {(i, j): value} with 0-based sites, the couplings J_ij (qubits) or K_ij (qutrits) of the table
  free   : [(i, j), ...] couplings of arbitrary strength
"""
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from ameq.paper_states import table_iv_states  # noqa: E402

TITLES = [
    r"AME$(4,4)$, Fig.~\ref{fig:graphs}",
    r"AME$(4,4)$, Fig.~\ref{fig:latin44}",
    r"AME$(4,4)$, Fig.~\ref{fig:families}",
    r"AME$(4,8)$, Fig.~\ref{fig:family48}",
    r"AME$(4,8)$, Fig.~\ref{fig:ising832}",
    r"AME$(5,2)$ graph state",
    r"AME$(6,2)$ graph state",
    r"AME$(4,4)$ ring graph",
    r"AME$(5,4)$, Fig.~\ref{fig:graphs5664}(a)",
    r"AME$(6,4)$, Fig.~\ref{fig:graphs5664}(b)",
    r"AME$(3,3)$",
    r"AME$(4,3)$, Fig.~\ref{fig:qutrits}(a)",
    r"AME$(5,3)$, Fig.~\ref{fig:qutrits}(b)",
    r"AME$(6,3)$, Fig.~\ref{fig:qutrits}(c)",
]


def table_states():
    """Rows of Table IV in the order of the table (see the module docstring)."""
    rows = table_iv_states()
    assert len(rows) == len(TITLES)
    return [dict(title=title, label=r["label"], d=3 if r["d"] == 3 else 2, n=r["n_sites"], m=r["sites_per_party"], fixed=r["couplings"],
                 free=r["free"]) for title, r in zip(TITLES, rows)]
