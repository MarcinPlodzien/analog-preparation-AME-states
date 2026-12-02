#!/usr/bin/env python3
"""Classes of AME(4,4) states reached by the Ising evolution: supports the text of Appendix B 4 'Classes of AME(4,4)
states reached by the evolution' (moment ranges below and above the family curve; no table in the paper).

Reads the stored runs it2_<mode>_<w>_<seed>.json of run_ame44_class_search.py (default data/derived/ame44_classes/),
reduces the couplings to [-1, 1) (a shift by 2 only adds single-qubit Z rotations), keeps the AME states
(L_AME < 1e-9 and residual Delta < 1e-6, Delta = largest Hilbert-Schmidt distance of a balanced reduced state from
the maximally mixed state), writes them with their couplings and moments m2, m3, m4 for the pairings AB|CD, AC|BD,
AD|BC to a CSV file, prints the distinct (m2, m4) values, and, separately for the three groups of runs (census:
loss alone; target 1.0: steered towards (208, 256); target 10.0: not used in the paper), counts the classes:
  graph states       (m2, m4) = (256, 256)          within --graph-tol
  Casas state        m2 = 64 (the state of the figure of the non-stabilizer AME(4,4) state, Casas et al. (2026))
  Latin square       (m2, m4) = (208, 256)          (Hontarenko and Zyczkowski (2026))
  family curve       m4 = 256 - 256 s (1 - s), s = (256 - m2)/64, i.e. m2 = 256 - 64 sin^2(pi J),
                     m4 = 256 - 64 sin^2(2 pi J), within --curve-tol
  below / above      the curve.
With the default --graph-tol 1e-3 the census has 20 graph states and 60 states on the curve; two family members with
(m2, m4) = (255.998, 255.994) and (255.941, 255.763) lie within 0.3 of (256, 256). With --graph-tol 0.3 the two counts become 22 and 58.
Plain numpy. 
Usage: python scripts/ame44_classes/collect_ame44_classes.py [--dir DIR] [--out FILE] [--graph-tol T] [--curve-tol T]
"""
import argparse
import collections
import csv
import glob
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", default=os.path.join(HERE, "..", "..", "data", "derived", "ame44_classes"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "outputs", "ame44_classes", "ame44_ising_states.csv"))
ap.add_argument("--graph-tol", type=float, default=1e-3)
ap.add_argument("--curve-tol", type=float, default=0.5)
a = ap.parse_args()
party = [0, 0, 1, 1, 2, 2, 3, 3]
pairs = [(i + 1, j + 1) for i in range(8) for j in range(i + 1, 8) if party[i] != party[j]]   # qubits from 1
rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "it2_*.json"))):
    run = os.path.basename(f)[4:-5]                              # "<mode>_<w>_<seed>"
    for k, r in enumerate(json.load(open(f))):
        rows.append(dict(run=run, start=k, L_AME=r["L"], **{f"m{n}_{c}": r["ms"][ci][ni] for ci, c in enumerate(["ABCD", "ACBD", "ADBC"]) for ni, n in enumerate([2, 3, 4])},
                         **{f"J{i}_{j}": round(((x + 1) % 2) - 1, 6) for (i, j), x in zip(pairs, r["J"])}))
X = np.array(list(itertools.product([0, 1], repeat=8))); Z = 1 - 2 * X


def residual(r):
    """Largest Hilbert-Schmidt distance of a balanced reduced state from the maximally mixed one (AME if < 1e-6)."""
    ph = sum(r[f"J{i}_{j}"] * Z[:, i - 1] * Z[:, j - 1] for i, j in pairs)
    psi = (np.exp(-1j * np.pi / 4 * ph) / 16).reshape(4, 4, 4, 4)
    return max(np.linalg.norm((M := np.transpose(psi, o).reshape(16, 16)) @ M.conj().T - np.eye(16) / 16) for o in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)])


ame = [r for r in rows if r["L_AME"] < 1e-9 and residual(r) < 1e-6]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(ame)
print(f"starts {len(rows)}, AME states {len(ame)} -> {a.out}")
cls = collections.Counter((round(r["m2_ABCD"], 1), round(r["m4_ABCD"], 1), round(r["m4_ACBD"], 1), round(r["m4_ADBC"], 1)) for r in ame)
for (m2, *m4), n in sorted(cls.items(), key=lambda kv: -kv[1]): print(n, "m2", m2, "m4 (three pairings)", m4)


def table_class(r):
    """Class of the table for one AME state (moments of the pairing AB|CD; all three pairings agree for these states)."""
    m2, m4 = r["m2_ABCD"], r["m4_ABCD"]
    s = (256 - m2) / 64; curve = 256 - 256 * s * (1 - s)        # m4 on the family curve at the same m2
    if abs(m2 - 256) < a.graph_tol and abs(m4 - 256) < a.graph_tol: return "graph states (256, 256)"
    if abs(m2 - 64) < 1e-3 and abs(m4 - 160) < 1e-3: return "Casas state (64, 160)"
    if abs(m2 - 208) < 1e-3 and abs(m4 - 256) < 1e-3: return "Latin square (208, 256)"
    if abs(m4 - curve) < a.curve_tol: return "family curve"
    return "above the curve" if m4 > curve else "below the curve"


print(f"\nclasses (graph-tol {a.graph_tol}, curve-tol {a.curve_tol}):")
for group in ("census_0.0", "target_1.0", "target_10.0"):
    starts = sum(1 for r in rows if r["run"].startswith(group))
    sel = [r for r in ame if r["run"].startswith(group)]
    c = collections.Counter(table_class(r) for r in sel)
    m2s = {k: (min(r["m2_ABCD"] for r in sel if table_class(r) == k), max(r["m2_ABCD"] for r in sel if table_class(r) == k)) for k in c}
    print(f"  {group:12s} AME states / starts = {len(sel)}/{starts}:",
          "; ".join(f"{k} {n} (m2 {m2s[k][0]:.1f}-{m2s[k][1]:.1f})" for k, n in sorted(c.items())))

# verdict: the collected AME states equal the stored table, and the classes named in Appendix B 4 are present
stored_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "derived", "ame44_classes", "ame44_ising_states.csv")
with open(a.out) as new, open(stored_csv) as old:
    same = new.read() == old.read()
found = {table_class(r) for r in ame}
needed = {"graph states (256, 256)", "Casas state (64, 160)", "Latin square (208, 256)", "family curve"}
ok = same and needed <= found
print(f"\ncollected table equal to data/derived/ame44_classes/ame44_ising_states.csv: {same}; classes of Appendix B 4 "
      f"present: {needed <= found}: {'PASS' if ok else 'FAIL'}")
raise SystemExit(0 if ok else 1)
