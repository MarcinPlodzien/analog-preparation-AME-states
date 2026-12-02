#!/usr/bin/env python3
"""Independent AME check and amplitude and phase figures for the stored state vectors (data/state_vectors/*.npz).

Paper item: none directly; checks that every stored state vector is AME. Reads only the stored vectors (numpy, json,
matplotlib; no ameq code, no optimisation). Exit status 1 if a stored state is not AME or a control passes the test.
For every state:
  * shape d^n and normalisation;
  * for EVERY subset S of the n parties with 1 <= |S| <= floor(n/2) (not only the balanced cuts), the reduced state
    rho_S is compared with the maximally mixed state, e_S = ||rho_S - 1/d^|S| ||_HS (the residual Delta of
    Eq. (A10) is the maximum over balanced cuts); also the smallest and largest eigenvalue of rho_S times
    d^|S| (both equal 1 for an AME state);
  * the state counts as AME when max_S e_S < 1e-6 (criterion of the paper).
Controls that must FAIL the test: GHZ(n,d), a product state and a Haar-random state for every (n,d) present.
Figure per state: one bar per basis string with nonzero weight |c_x|^2, colour = phase arg c_x (global phase fixed by
the first nonzero amplitude being real positive), strings written in party digits (base d).
Inputs: data/state_vectors/*.npz, data/state_vectors/index.json.
Outputs: <out>/state_figures/<name>.{pdf,png} and <out>/state_checks.json (default <out> = outputs/).

Usage: python scripts/check_state_vectors.py [--out DIR] [--no-figures]
"""
import argparse
import itertools
import json
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATE_VECTOR_DIR = os.path.join(ROOT, "data", "state_vectors")
AME_TOLERANCE = 1e-6


def marginal_errors(psi, n, d):
    """{S: (||rho_S - 1/d^k||_F, min eig * d^k, max eig * d^k)} for all subsets S, 1 <= |S| <= n//2."""
    T = psi.reshape((d,) * n)
    out = {}
    for k in range(1, n // 2 + 1):
        for S in itertools.combinations(range(n), k):
            rest = [i for i in range(n) if i not in S]
            M = T.transpose(list(S) + rest).reshape(d ** k, -1)
            rho = M @ M.conj().T
            ev = np.linalg.eigvalsh(rho) * d ** k
            out[S] = (float(np.linalg.norm(rho - np.eye(d ** k) / d ** k)), float(ev.min()), float(ev.max()))
    return out


def check_state(psi, n, d):
    assert psi.size == d ** n, (psi.size, n, d)
    errors = marginal_errors(psi, n, d)
    S, (e, lo, hi) = max(errors.items(), key=lambda kv: kv[1][0])
    max_error_balanced = max(v[0] for s, v in errors.items() if len(s) == n // 2)
    return {"norm_error": float(abs(np.linalg.norm(psi) - 1)), "n_subsets": len(errors), "max_error": e,
            "worst_subset": list(S), "max_error_balanced": max_error_balanced,
            "eig_range": [min(v[1] for v in errors.values()), max(v[2] for v in errors.values())],
            "AME": bool(e < AME_TOLERANCE and abs(np.linalg.norm(psi) - 1) < 1e-10)}


def control_states(n, d, rng):
    ghz = np.zeros(d ** n, complex); ghz[[sum(a * d ** k for k in range(n)) for a in range(d)]] = 1 / np.sqrt(d)
    product = np.ones(d ** n, complex) / np.sqrt(d ** n)
    haar = rng.normal(size=d ** n) + 1j * rng.normal(size=d ** n); haar /= np.linalg.norm(haar)
    return {"GHZ": ghz, "product": product, "Haar": haar}


def digits(x, n, d):
    return "".join(str((x // d ** (n - 1 - k)) % d) for k in range(n))


def plot_amplitudes(path, title, psi, n, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "font.family": "serif", "mathtext.fontset": "cm"})
    weights = np.abs(psi) ** 2
    nonzero = np.flatnonzero(weights > 1e-12)
    phased_psi = psi * np.exp(-1j * np.angle(psi[nonzero[0]]))
    phases = np.angle(phased_psi[nonzero]); phases[phases <= -np.pi + 1e-9] = np.pi
    n_nonzero = len(nonzero); cmap = plt.get_cmap("twilight_shifted"); norm = Normalize(-np.pi, np.pi)
    fig, ax = plt.subplots(figsize=(7.0, 2.8), constrained_layout=True)
    ax.bar(np.arange(n_nonzero), weights[nonzero], width=1.0 if n_nonzero > 100 else 0.85, color=cmap(norm(phases)),
           edgecolor="0.3" if n_nonzero <= 100 else "none", linewidth=0.4)
    ax.set_xlim(-0.6, n_nonzero - 0.4); ax.set_ylim(0, 1.15 * weights[nonzero].max())
    if n_nonzero <= 30:
        ax.set_xticks(np.arange(n_nonzero)); ax.set_xticklabels([digits(x, n, d) for x in nonzero], rotation=90, fontsize=9, family="monospace")
    else:
        t = np.linspace(0, n_nonzero - 1, 5).round().astype(int)
        ax.set_xticks(t); ax.set_xticklabels([digits(nonzero[i], n, d) for i in t], family="monospace", fontsize=11)
    ax.set_xlabel(f"basis string (party digits, base {d})"); ax.set_ylabel(r"$|c_x|^2$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.set_title(f"{title}: {n_nonzero} of {d ** n} strings", fontsize=13)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, pad=0.01, aspect=15)
    cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]); cb.set_label(r"$\arg c_x$")
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    figure_dir = os.path.join(args.out, "state_figures"); os.makedirs(figure_dir, exist_ok=True)
    index = json.load(open(os.path.join(STATE_VECTOR_DIR, "index.json")))["states"]
    results, rng, seen = {}, np.random.default_rng(0), set()
    print(f"{'state':48s} {'n':>2s} {'d':>2s} {'#S':>4s} {'max e_S':>9s} {'worst S':>10s} {'d^k eig range':>18s}  AME")
    for entry in index:
        stored = np.load(os.path.join(STATE_VECTOR_DIR, entry["file"]))
        psi, n, d = stored["psi"], int(stored["n_parties"]), int(stored["local_dim"])
        result = check_state(psi, n, d); results[entry["name"]] = {"label": entry["label"], **result}; seen.add((n, d))
        print(f"{entry['name']:48s} {n:2d} {d:2d} {result['n_subsets']:4d} {result['max_error']:9.1e} {str(tuple(result['worst_subset'])):>10s} "
              f"[{result['eig_range'][0]:.6f}, {result['eig_range'][1]:.6f}]  {'yes' if result['AME'] else 'NO'}")
        if not args.no_figures:
            plot_amplitudes(os.path.join(figure_dir, entry["name"]), str(stored["label"]), psi, n, d)
    print("\ncontrols (must all fail):")
    controls_fail = True
    for n, d in sorted(seen):
        for k, psi in control_states(n, d, rng).items():
            result = check_state(psi, n, d); controls_fail &= not result["AME"]
            print(f"  {k:8s} n={n} d={d}: max e_S = {result['max_error']:.2e}  AME: {'yes' if result['AME'] else 'no'}")
    n_ame = sum(r["AME"] for r in results.values())
    json.dump({"tolerance": AME_TOLERANCE, "states": results}, open(os.path.join(args.out, "state_checks.json"), "w"), indent=1)
    print(f"\n{n_ame} of {len(results)} stored states are AME (all subsets up to floor(n/2) parties, tolerance {AME_TOLERANCE:g}); "
          f"controls {'all fail as required' if controls_fail else 'FAILED TO FAIL'}")
    if not args.no_figures:
        print(f"figures: {figure_dir}")
    return n_ame == len(results) and controls_fail


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
