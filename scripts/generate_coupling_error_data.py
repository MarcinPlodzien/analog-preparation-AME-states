#!/usr/bin/env python3
"""Coupling errors (Sec. III F): the data of Fig. 7 (fig_coupling_error_infidelity.pdf),
data/derived/robustness.json.

(1) random errors  J_ij -> J_ij + eps xi_ij on every nonzero coupling, xi_ij independent standard normal (the
    coupling-error model of the paper), 400 samples per eps;
(2) timing error   J -> (1 +- eps) J, a systematic error in the duration of the evolution.
For each state and eps the script stores the mean loss L_AME, its 90th percentile and the mean fidelity
F = |<psi_J|psi_J'>|^2 with the ideal state, and compares 1 - <F> with the second-order formula
1 - F = (pi/4)^2 n_c eps^2 (n_c = number of nonzero couplings; n_b in the code).
States: AME(4,4) graph of Casas et al. (2026) (ring graph), the non-stabilizer AME(4,4) state (15 couplings; with
--optimiser-couplings the 16 unreduced optimiser couplings, including the pair (3,4) of q_4 q_5), the AME(4,4) family
member with J_25 = -1/2 and the AME(4,8) family member with J_16 = -1/2 (labelled theta = pi/8 in the data, theta =
(pi/4)|J|), the AME(4,8) graph state, and the Latin-square AME(4,4) state of Hontarenko and Zyczkowski (2026) (13 couplings).
Random numbers: jax.random.PRNGKey(int(1e4 eps)) for every state, so every run reproduces the stored file and two
states with the same number of couplings receive the same realisations xi_ij; the five states of Fig. 7 have
different numbers of couplings. The relative standard error of a stored mean infidelity is (2 / (n_c R))^(1/2) for
R samples, between 1.8 % and 2.5 % for the states of Fig. 7.
Outputs: data/derived/robustness.json with --overwrite, otherwise <out>/robustness.json (default outputs/).
Usage: python scripts/generate_coupling_error_data.py [--optimiser-couplings] [--samples 400] [--overwrite] [--out DIR]
"""
import argparse
import json

import _common as common
import jax
import jax.numpy as jnp
import numpy as np

from ameq import data_io
from ameq.loss import make_jax_ame_loss
from ameq.states import CASAS2026_AME44_GRAPH_EDGES, basis_z_table

COUPLING_ERRORS = [0.003, 0.01, 0.03, 0.1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--optimiser-couplings", action="store_true")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--overwrite", action="store_true", help="write data/derived/robustness.json")
    common.add_output_argument(ap)
    args = ap.parse_args()

    graph_states = {entry["label"]: entry for entry in data_io.load_data_file("ame_graph_states.json")["states"]}
    ame44_nonstabilizer = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    family44, family48 = data_io.load_data_file("ame44_family.json"), data_io.load_data_file("ame48_family.json")
    # order of the couplings = order of the random numbers xi_ij
    COUPLING_ORDER = {"AME(4,4) graph": CASAS2026_AME44_GRAPH_EDGES,
             "AME(4,4) family theta=pi/8": [tuple(entry) for entry in family44["graph_edges"]] + [tuple(family44["bond"])],
             "AME(4,8) graph": [tuple(entry) for entry in family48["graph_edges"]],
             "AME(4,8) graph + bond (0,5)": [tuple(entry) for entry in family48["graph_edges"]] + [tuple(family48["bond"])]}
    CASES = {"AME(4,4) graph": graph_states["AME(4,4) graph of Casas et al. (2026)"],
             "AME(4,4) non-stabilizer": (ame44_nonstabilizer, "source_couplings_16" if args.optimiser_couplings else "couplings"),
             "AME(4,4) family theta=pi/8": data_io.find_state("AME(4,4) family, theta=pi/8"),
             "AME(4,8) graph": graph_states["AME(4,8) graph"],
             "AME(4,8) graph + bond (0,5)": data_io.load_data_file("ame48_family.json")["states"][0],
             "AME(4,4) Latin square": data_io.load_data_file("ame44_latin_square_couplings.json")["states"][0]}
    results = {"_meta": {"noise": "J -> J + eps xi (random, Eq. 36); J -> (1 +- eps) J (timing)", "samples": args.samples,
                     "AME(4,4) non-stabilizer couplings": "source_couplings_16" if args.optimiser_couplings else "15 couplings (Table IV)",
                     "columns_random": ["eps", "mean L_AME", "90th percentile L_AME", "mean fidelity"],
                     "columns_timing": ["eps", "max L_AME over 1+-eps", "min fidelity over 1+-eps"]}}
    for name, entry in CASES.items():
        entry, couplings_key = entry if isinstance(entry, tuple) else (entry, "couplings")
        n, d, N = entry["n_parties"], entry["local_dim"], entry["n_qubits"]
        assert entry["parties"] == [list(range(k * (N // n), (k + 1) * (N // n))) for k in range(n)]
        couplings = data_io.coupling_dict(entry, couplings_key)
        ame_loss_fn, _ = make_jax_ame_loss(n, d)
        z_values = jnp.asarray(basis_z_table(N), jnp.float64)
        pairs = list(COUPLING_ORDER.get(name, sorted(couplings)))
        assert sorted(pairs) == sorted(couplings)
        ZZ = jnp.stack([z_values[:, i] * z_values[:, j] for i, j in pairs])
        ideal_phases = jnp.asarray([couplings[p] * np.pi / 4 for p in pairs])          # phases in radians
        state_from_phases = lambda phases: jnp.exp(-1j * (phases @ ZZ)) / 2 ** (N / 2)
        ideal = state_from_phases(ideal_phases)
        batched_loss = jax.jit(jax.vmap(lambda phases: ame_loss_fn(state_from_phases(phases))))
        batched_fidelity = jax.jit(jax.vmap(lambda phases: jnp.abs(jnp.vdot(ideal, state_from_phases(phases))) ** 2))
        result = {"n_couplings": len(pairs), "L0": float(ame_loss_fn(ideal)), "random": [], "timing": []}
        for eps in COUPLING_ERRORS:
            xi = jax.random.normal(jax.random.PRNGKey(int(1e4 * eps)), (args.samples, len(pairs)))
            noisy_phases = ideal_phases[None] + eps * (np.pi / 4) * xi                 # = (pi/4)(J + eps xi)
            losses = np.asarray(batched_loss(noisy_phases))
            fidelities = np.asarray(batched_fidelity(noisy_phases))
            result["random"].append((eps, float(losses.mean()), float(np.percentile(losses, 90)), float(fidelities.mean())))
            timing_phases = jnp.stack([(1 + eps) * ideal_phases, (1 - eps) * ideal_phases])
            result["timing"].append((eps, float(np.asarray(batched_loss(timing_phases)).max()), float(np.asarray(batched_fidelity(timing_phases)).min())))
        results[name] = result
        print(f"\n{name}  (n_b = {len(pairs)} couplings, ideal L = {result['L0']:.1e})")
        for (eps, mean_loss, loss_p90, mean_fidelity), (_, timing_loss, timing_fidelity) in zip(result["random"], result["timing"]):
            print(f"  eps={eps:<6}: <L>={mean_loss:.2e} (90%: {loss_p90:.2e}), 1-<F>={1 - mean_fidelity:.3e} "
                  f"[(pi/4)^2 n_b eps^2 = {(np.pi / 4) ** 2 * len(pairs) * eps ** 2:.3e}] | timing: L={timing_loss:.2e}, F={timing_fidelity:.5f}")
    path = common.derived_output_path("robustness.json", args.overwrite, args.out)
    json.dump(results, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
