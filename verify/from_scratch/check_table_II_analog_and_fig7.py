#!/usr/bin/env python3
"""From-scratch check of the analog rows of Table II and of Fig. 7 (Secs. III F and IV).

Table II, analog rows for the fifteen couplings of Fig. 2 (data/ame44_nonstabilizer_couplings.json):
* all couplings at once: duration 1 tau_0 and integrated spectral width w = 18 (spectral width of H = sum J_ij Z_i Z_j);
* qubit budget: duration = largest summed coupling sum_j |J_ij| of a qubit = 4 tau_0, w = 18;
* gates on disjoint pairs: each coupling as a ZZ phase at full strength lasting |J_ij| tau_0, shortest schedule with
  no qubit in two phases at once = 4 tau_0 (exact search on a grid of tau_0/2), w = sum 2|J_ij| = 26.
Fig. 7 and Eq. (37), for the five states of Fig. 7 under J_ij -> J_ij + eps xi_ij, Eq. (36):
* one realisation: to second order in eps the infidelity equals (pi/4)^2 eps^2 sum_ij xi_ij^2, so at eps = 1e-4 the
  ratio of the two is one within 1e-3 for each of 20 realisations (this fails if a coupling is left without error);
* mean over 10^4 realisations at eps = 0.003 and 0.01 divided by Eq. (37), (pi/4)^2 n_c eps^2: one within 0.02. The
  relative standard error of this mean is (2 / (n_c R))^(1/2) for R realisations, 0.5 % for n_c = 8, so the
  tolerance is four standard errors and well below the change 1/n_c >= 6.7 % caused by one coupling more or less;
* the stored data of Fig. 7 (data/derived/robustness.json, R = 400 realisations): number of couplings n_c, and stored
  mean infidelity divided by Eq. (37) equal to one within three standard errors (2 / (n_c R))^(1/2) at eps = 0.003
  (below the plotted range of Fig. 7) and at eps = 0.01.
Random numbers: numpy.random.default_rng(5), drawn in sequence, so every state has its own realisations.
Only numpy.
Run: python verify/from_scratch/check_table_II_analog_and_fig7.py
"""
import numpy as np

import json
import os

from common import DATA_DIR, Report, qubit_state, row

rng = np.random.default_rng(5)
rep = Report("Table II (analog rows) and Fig. 7, recomputed from data/*.json")
J = row("AME(4,4), Fig. 2")["J"]
N = 8
z = 1 - 2 * np.indices((2,) * N).reshape(N, -1)
E = sum(v * z[i - 1] * z[j - 1] for (i, j), v in J.items())
budget = max(sum(abs(v) for (i, j), v in J.items() if q in (i, j)) for q in range(1, 9))
rep.compare("Table II: number of couplings", 15, len(J), 0)
rep.compare("Table II, all couplings: w = spectral width x 1 tau_0", 18, E.max() - E.min(), 1e-12)
rep.compare("Table II, qubit budget: duration (tau_0)", 4, budget, 1e-12)
J_budget = {p: v / budget for p, v in J.items()}                  # couplings rescaled to the budget, applied for 4 tau_0
rep.compare("Table II, qubit budget: largest summed coupling of a qubit after rescaling", 1,
            max(sum(abs(v) for (i, j), v in J_budget.items() if q in (i, j)) for q in range(1, 9)), 1e-12)
E_budget = sum(v * z[i - 1] * z[j - 1] for (i, j), v in J_budget.items())
rep.compare("Table II, qubit budget: w = spectral width of the rescaled H x duration", 18,
            (E_budget.max() - E_budget.min()) * budget, 1e-12)
edges = list(J.items())
durations = [int(round(abs(v) * 2)) for _, v in edges]          # in units of tau_0/2


def feasible(T):
    """All phases placed in [0, T) (units tau_0/2) with no qubit in two phases at once (depth-first search)."""
    order = sorted(range(len(edges)), key=lambda k: -durations[k])
    busy = {q: [False] * T for q in range(1, 9)}

    def place(idx):
        if idx == len(order):
            return True
        k = order[idx]
        (i, j), d = edges[k][0], durations[k]
        for s in range(T - d + 1):
            if not any(busy[i][s:s + d]) and not any(busy[j][s:s + d]):
                for t in range(s, s + d):
                    busy[i][t] = busy[j][t] = True
                if place(idx + 1):
                    return True
                for t in range(s, s + d):
                    busy[i][t] = busy[j][t] = False
        return False
    return place(0)


T = next(T for T in range(1, 40) if feasible(T))
rep.compare("Table II, gates on disjoint pairs: shortest duration (tau_0)", 4, T / 2, 1e-12)
rep.compare("Table II, gates on disjoint pairs: w", 26, sum(2 * abs(v) for _, v in edges), 1e-12)

fam = row("AME(4,4), family")
fam48 = row("AME(4,8), family")
states = [("ring graph (stabilizer)", row("AME(4,4) ring")["J"], 8),
          ("AME(4,4) family, J_25 = -1/2", {**fam["J"], fam["free"][0]: -0.5}, 8),
          ("Latin square", row("AME(4,4), Latin")["J"], 8),
          ("AME(4,8) family, J_16 = -1/2", {**fam48["J"], fam48["free"][0]: -0.5}, 12),
          ("Fig. 2", J, 8)]
for label, n_c in zip([s[0] for s in states], (8, 10, 13, 14, 15)):
    rep.compare(f"Fig. 7 legend, {label}: n_c", n_c, len([s for s in states if s[0] == label][0][1]), 0)
STORED_KEY = {"ring graph (stabilizer)": "AME(4,4) graph", "AME(4,4) family, J_25 = -1/2": "AME(4,4) family theta=pi/8",
              "Latin square": "AME(4,4) Latin square", "AME(4,8) family, J_16 = -1/2": "AME(4,8) graph + bond (0,5)",
              "Fig. 2": "AME(4,4) non-stabilizer"}
with open(os.path.join(DATA_DIR, "derived", "robustness.json")) as f:
    stored = json.load(f)
R_STORED = stored["_meta"]["samples"]
rep.compare("Fig. 7: realisations per point in the stored data", 400, R_STORED, 0)


def infidelities(Js, n, eps, xi):
    """1 - F for every row of xi (realisations x couplings). The errors commute with the ideal evolution, so
    F = |<+| exp(-i (pi/4) eps sum xi_ij Z_i Z_j) |+>|^2, the squared mean of the error phases over the configurations."""
    zz = np.array([z_all[n][i - 1] * z_all[n][j - 1] for (i, j) in Js])
    out = []
    for block in np.array_split(xi, max(1, len(xi) // 250)):
        out.append(1 - np.abs(np.exp(-1j * np.pi / 4 * eps * (block @ zz)).mean(axis=1)) ** 2)
    return np.concatenate(out)


z_all = {n: 1 - 2 * np.indices((2,) * n).reshape(n, -1) for n in (8, 12)}
for label, Js, n in states:
    n_c = len(Js)
    # the vectorised formula against the two full states, one realisation
    xi0 = rng.standard_normal((1, n_c))
    direct = 1 - abs(np.vdot(qubit_state(Js, n), qubit_state({p: v + 0.01 * x for (p, v), x in zip(Js.items(), xi0[0])}, n))) ** 2
    rep.compare(f"{label}: infidelity from the two states = from the error phases", direct, infidelities(Js, n, 0.01, xi0)[0], 1e-12)
    xi = rng.standard_normal((20, n_c))
    single = infidelities(Js, n, 1e-4, xi) / ((np.pi / 4) ** 2 * 1e-8 * (xi ** 2).sum(axis=1))
    rep.compare(f"Eq. (37), {label}: (1-F) / [(pi/4)^2 eps^2 sum xi^2], worst of 20 realisations", 1.0,
                single[np.argmax(abs(single - 1))], 1e-3)
    for eps in (0.003, 0.01):
        mean = infidelities(Js, n, eps, rng.standard_normal((10000, n_c))).mean()
        rep.compare(f"Eq. (37), {label}: mean (1-F) / Eq. (37) at eps = {eps}, 10^4 realisations", 1.0,
                    mean / ((np.pi / 4) ** 2 * n_c * eps ** 2), 0.02)
    entry = stored[STORED_KEY[label]]
    rep.compare(f"Fig. 7 data, {label}: stored number of couplings", n_c, entry["n_couplings"], 0)
    for eps, _, _, fidelity in entry["random"][:2]:
        rep.compare(f"Fig. 7 data, {label}: stored (1-F) / Eq. (37) at eps = {eps}", 1.0,
                    (1 - fidelity) / ((np.pi / 4) ** 2 * n_c * eps ** 2), 3 * np.sqrt(2 / (n_c * R_STORED)))
rep.finish()
