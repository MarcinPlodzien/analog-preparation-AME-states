#!/usr/bin/env python3
"""Table IV of the paper (couplings of the states, Appendix G): the LaTeX rows of the table body.

For every state of scripts/_paper_states.py (couplings from data/*.json) the script prints one block of LaTeX rows
    state & ||H||_2 & coupling value & pairs (i, j)
grouped by coupling value (1, -1, 1/2, -1/2, 1/4, -1/4, free), with qubits and qutrits numbered from 1 as in the paper.
The norm column is the normalised Hilbert-Schmidt norm of Sec. III D
(scripts/hamiltonian_norm/hamiltonian_norms.py), with free couplings set to zero.
Each printed block is parsed back from the LaTeX text and the state is rebuilt from it with plain numpy (the Ising
evolution for qubits, the qutrit evolution for qutrits); the script stops unless every balanced reduced state is
maximally mixed to 1e-12, with the free couplings at zero and at three random values.
Output: --out (default outputs/couplings_table_rows.tex). 
Usage: python scripts/table4_couplings.py [--out FILE]
"""
import argparse
import itertools
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "hamiltonian_norm"))
from _paper_states import ROOT, table_states  # noqa: E402
from hamiltonian_norms import hamiltonian_norms  # noqa: E402

U3 = 2 * np.pi / 3
rng = np.random.default_rng(7)
NAME = {1.0: r"1", -1.0: r"-1", 0.5: r"\tfrac12", -0.5: r"-\tfrac12", 0.25: r"\tfrac14", -0.25: r"-\tfrac14"}
VAL = {v: k for k, v in NAME.items()}


def rows(title, norm2, fixed, free):
    """Table rows of one state: state | ||H||_2 | coupling value | pairs (i, j), sites numbered from 1."""
    out = []
    for v in (1.0, -1.0, 0.5, -0.5, 0.25, -0.25):
        pr = sorted(p for p, u in fixed.items() if u == v)
        if pr:
            out.append(("$%s$" % NAME[v], ", ".join("$(%d,%d)$" % (i + 1, j + 1) for i, j in pr)))
    if free:
        out.append(("free", ", ".join("$(%d,%d)$" % (i + 1, j + 1) for i, j in free)))
    head = "%s & $%.2f$" % (title, norm2)
    return "\n".join("%s & %s & %s \\\\" % (head if k == 0 else " &", v, pr) for k, (v, pr) in enumerate(out))


def parse(block):
    """Inverse of rows(): ({pair: value}, [free pairs]) with 0-based sites, read from the printed LaTeX."""
    fixed, free = {}, []
    for line in block.splitlines():
        cells = [c.strip() for c in re.split(r"\s*&\s*", line.rstrip("\\ "))]
        v, pr = cells[-2], cells[-1]
        pairs_ = [(int(x) - 1, int(y) - 1) for x, y in re.findall(r"\((\d+),(\d+)\)", pr)]
        if v == "free":
            free = pairs_
        else:
            fixed.update({q: VAL[v.strip("$")] for q in pairs_})
    return fixed, free


def deviation(d, n_sites, m, fixed, extra):
    """Largest deviation of an eigenvalue of a balanced reduced state from 1/dim, for the state of the couplings
    fixed + extra: psi(x) = d^{-n/2} exp(-i phi sum c_ij u_i u_j), u = z = 1 - 2x and phi = pi/4 for qubits,
    u = x and phi = 2 pi/3 for qutrits."""
    X = np.array(list(itertools.product(range(d), repeat=n_sites)))
    Z = X if d == 3 else 1 - 2 * X
    ph = sum(v * Z[:, i] * Z[:, j] for (i, j), v in {**fixed, **extra}.items())
    psi = np.exp(-1j * (U3 if d == 3 else np.pi / 4) * ph) / d ** (n_sites / 2)
    n = n_sites // m; T = psi.reshape([d] * n_sites); w0 = 0.0
    for S in itertools.combinations(range(n), n // 2):
        qs = [q for p in S for q in range(m * p, m * p + m)]; rest = [q for q in range(n_sites) if q not in qs]
        M = T.transpose(qs + rest).reshape(d ** len(qs), -1)
        w0 = max(w0, float(np.abs(np.linalg.eigvalsh(M @ M.conj().T) - 1 / M.shape[0]).max()))
    return w0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "couplings_table_rows.tex"))
    out = ap.parse_args().out
    lines = []
    for st in table_states():
        title, d, ns, m, fixed, free = st["title"], st["d"], st["n"], st["m"], st["fixed"], st["free"]
        nrm = hamiltonian_norms(fixed, d, ns)
        line = rows(title, nrm["dE"], fixed, free)
        pf, pfree = parse(line)                                   # check the printed text, not the data it came from
        assert pf == fixed and sorted(pfree) == sorted(free), title
        dev = max([deviation(d, ns, m, pf, {p: 0.0 for p in pfree})] +
                  [deviation(d, ns, m, pf, {p: rng.uniform(-1, 1) for p in pfree}) for _ in range(3 if pfree else 0)])
        assert dev < 1e-12, (title, dev)
        print(f"% checked: {len(pf)} couplings, {len(pfree)} free, max deviation {dev:.1e}  [{title}]")
        lines.append(line)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n\\colrule\n".join(lines) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
