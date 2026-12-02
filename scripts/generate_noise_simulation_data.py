#!/usr/bin/env python3
"""Analog versus gate-based preparation of AME(4,4) states on one common hardware model (ameq/analog_vs_gates.py):
two-body ZZ couplings of at most J0 per pair (tau0 = tau_0 = pi/(4 J0) = one controlled-Z time), instantaneous
noiseless single-qubit gates, continuous Lindblad noise on every qubit (master equation of Sec. III G, noise
models of Table I, ameq/noise_model_registry.py) and coherent coupling errors.

Paper items (data only; long run): Sec. III G 'Decoherence' (Fig. 8, via
fig08_analog_noise_fidelity_negativity.py) and Sec. IV 'Analog versus gate-based preparation' with Appendix C 'Gate
circuits of the comparison' (Fig. 9 via fig09_analog_vs_gates_decoherence.py; Table II: two-body phases and durations
in summary.json -> protocols; Table III: summary.json -> decoherence -> <model> -> kappa_tau0_at_F_0.99, in units of
1e-4 in the paper; the statement of Sec. IV that the coupling-error formula also holds for the compiled circuit:
coupling_errors_*.json). Tables II and III are printed by table2_table3_analog_vs_gates.py, which also computes the
column w of Table II.

States and preparation protocols
  non-stabilizer AME(4,4) state (couplings in data/ame44_nonstabilizer_couplings.json):
    analog                      all 15 couplings at once, 1 tau0 (equal maximal coupling J0 per pair)
    analog_per_qubit_budget     every qubit's summed coupling limited to J0: couplings / 4, 4 tau0
    gates_same_couplings        the 15 couplings as two-qubit ZZ gates, shortest order (4 tau0)
    casas_fig12_compiled        circuit of Fig. 12 of Casas et al. (2026); controlled-S as a ZZ gate (tau0/2),
                                controlled-controlled-Z compiled into 6 CNOT
    casas_fig5_compiled         circuit of Fig. 5 of Casas et al. (2026), same rules
    casas_fig12_native_ccz,     the same circuits with controlled-controlled-Z as one three-body gate of duration
    casas_fig5_native_ccz       tau0 (optimistic reference; not possible with two-body couplings)
  AME(4,4) graph state (graph of Fig. 2 of Casas et al. 2026):
    analog                      8 couplings at once, 1 tau0
    analog_per_qubit_budget     2 tau0
    gates_same_couplings        the 8 controlled-Z gates in the shortest order (2 tau0), i.e. the circuit of Fig. 2 of Casas et al.
Outputs (data/derived/analog_vs_gates/ with --overwrite, otherwise outputs/analog_vs_gates/)
  decoherence_<state>_<noise model>.json  fidelity with the protocol's own noiseless output and logarithmic
                                          negativity of the three balanced cuts versus kappa*tau0, every protocol
  coupling_errors_<state>.json            mean infidelity versus eps without decoherence (--realisations draws),
                                          every protocol, plus analog_with_crosstalk (errors also on uncoupled pairs)
  summary.json
Built-in checks: noiseless outputs equal the reference states; analog under dephasing equals ((1+e^{-kt})/2)^N;
splitting convergence (substeps vs 2 substeps) at the largest kappa*tau0; coupling-error infidelity versus
(pi/4)^2 n eps^2 at the smallest eps.
CPU only. 
Usage: python scripts/generate_noise_simulation_data.py [--noise-models ...] [--overwrite] [--substeps 4]
"""
import argparse
import json
import os

import _common as common
import numpy as np

KAPPA_TAU0 = np.logspace(-4, -1, 13)
COUPLING_ERROR_EPS = np.logspace(-2.5, -1, 7)
N_QUBITS = 8
COUPLING_ERROR_SEED = 1                      # numpy.random.default_rng seed of the coupling-error realisations


def kappa_tau0_at_fidelity(target_fidelity, kappa_tau0, fidelity):
    """Noise strength at which 1 - F reaches 1 - target_fidelity (log-log interpolation)."""
    log_infidelity = np.log(np.maximum(1 - np.asarray(fidelity), 1e-300))
    return float(np.exp(np.interp(np.log(1 - target_fidelity), log_infidelity, np.log(kappa_tau0))))


def overlap(a, b):
    return float(abs(np.vdot(a, b)) ** 2)


def file_tag(noise_model):
    return noise_model.replace(" ", "_").replace("+", "plus")


def main():
    from ameq import analog_vs_gates, casas2026_circuits, data_io, noise_model_registry as noise_registry
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise-models", nargs="+", default=list(noise_registry.NOISE_MODELS), choices=list(noise_registry.NOISE_MODELS))
    ap.add_argument("--substeps", type=int, default=4, help="splitting steps per tau0/2")
    ap.add_argument("--realisations", type=int, default=400, help="coupling-error draws per eps")
    ap.add_argument("--overwrite", action="store_true", help="write into data/derived/analog_vs_gates/")
    common.add_output_argument(ap)
    args = ap.parse_args()
    folder = common.derived_output_path("analog_vs_gates", args.overwrite, args.out)
    os.makedirs(folder, exist_ok=True)
    n = N_QUBITS

    nonstab_entry = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    graph_entry = data_io.find_state("AME(4,4) graph of Casas et al. (2026)")
    assert nonstab_entry["parties"] == graph_entry["parties"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    states = {}
    for key, label, entry in [("ame44_nonstabilizer", "non-stabilizer AME(4,4) state", nonstab_entry),
                              ("ame44_graph", "AME(4,4) graph state", graph_entry)]:
        couplings = data_io.coupling_dict(entry, "couplings")
        order, _, _ = analog_vs_gates.shortest_gate_order(n, couplings)
        protocols = {"analog": analog_vs_gates.analog_protocol(n, couplings),
                     "analog_per_qubit_budget": analog_vs_gates.analog_protocol(n, couplings, analog_vs_gates.largest_coupling_sum_per_qubit(n, couplings)),
                     "gates_same_couplings": analog_vs_gates.gate_protocol_same_couplings(n, couplings, order)}
        references = {k: data_io.build_state(entry)[0] for k in protocols}
        if key == "ame44_nonstabilizer":
            fig12 = casas2026_circuits.ideal_output(casas2026_circuits.casas_fig12_native_gates())      # independent gate lists of ameq/casas2026_circuits.py
            fig5 = casas2026_circuits.ideal_output(casas2026_circuits.casas_fig5_native_gates())
            protocols.update({"casas_fig12_compiled": analog_vs_gates.casas_fig12_circuit(n), "casas_fig5_compiled": analog_vs_gates.casas_fig5_circuit(n),
                              "casas_fig12_native_ccz": analog_vs_gates.casas_fig12_circuit(n, "native"),
                              "casas_fig5_native_ccz": analog_vs_gates.casas_fig5_circuit(n, "native")})
            references.update({"casas_fig12_compiled": fig12, "casas_fig12_native_ccz": fig12,
                               "casas_fig5_compiled": fig5, "casas_fig5_native_ccz": fig5})
        states[key] = {"label": label, "couplings": couplings, "gate_order": order, "protocols": protocols, "references": references}

    summary = {"coupling_error_seed": COUPLING_ERROR_SEED, "kappa_tau0": KAPPA_TAU0.tolist(),
               "coupling_error_eps": COUPLING_ERROR_EPS.tolist(), "states": {}}
    for key, state_info in states.items():
        info = {}
        for name, protocol in state_info["protocols"].items():
            two_body, three_body = analog_vs_gates.count_interactions(protocol)
            info[name] = {"duration_tau0": analog_vs_gates.schedule_as_soon_as_possible(protocol, n)[1],
                          "two_body_phases": two_body, "native_three_body_gates": three_body,
                          "overlap_with_reference": overlap(analog_vs_gates.noiseless_output(protocol, n), state_info["references"][name])}
            assert info[name]["overlap_with_reference"] > 1 - 1e-10, (key, name)
        summary["states"][key] = {"label": state_info["label"], "gate_order_of_gates_same_couplings": [list(p) for p in state_info["gate_order"]],
                                  "protocols": info, "coupling_errors": {}, "decoherence": {}}
        print(key, {k: (v["duration_tau0"], v["two_body_phases"], v["native_three_body_gates"]) for k, v in info.items()}, flush=True)

    # coherent coupling errors, no decoherence
    rng = np.random.default_rng(COUPLING_ERROR_SEED)
    for key, state_info in states.items():
        result = {"eps": COUPLING_ERROR_EPS.tolist(), "realisations": args.realisations}
        uncoupled = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in state_info["couplings"]]
        runs = [(name, p, ()) for name, p in state_info["protocols"].items() if not name.endswith("native_ccz")]
        runs.append(("analog_with_crosstalk", state_info["protocols"]["analog"], uncoupled))
        for name, protocol, extra_pairs in runs:
            psi_ideal = analog_vs_gates.noiseless_output(protocol, n)
            mean_infidelity = []
            for eps in COUPLING_ERROR_EPS:
                draws = [1 - overlap(psi_ideal, analog_vs_gates.noiseless_output(protocol, n, analog_vs_gates.draw_coupling_errors(protocol, n, eps, rng, extra_pairs)))
                         for _ in range(args.realisations)]
                mean_infidelity.append(float(np.mean(draws)))
            n_phases = analog_vs_gates.count_interactions(protocol)[0] + len(extra_pairs)
            result[name] = {"mean_infidelity": mean_infidelity, "two_body_phases_with_errors": n_phases,
                            "ratio_to_formula_at_smallest_eps": mean_infidelity[0] / ((np.pi / 4) ** 2 * n_phases * COUPLING_ERROR_EPS[0] ** 2)}
        json.dump(result, open(os.path.join(folder, f"coupling_errors_{key}.json"), "w"), indent=1)
        summary["states"][key]["coupling_errors"] = {k: v["ratio_to_formula_at_smallest_eps"] for k, v in result.items() if isinstance(v, dict)}
        print(key, "coupling errors, ratio to (pi/4)^2 n eps^2:",
              {k: round(v, 3) for k, v in summary["states"][key]["coupling_errors"].items()}, flush=True)

    # decoherence
    for noise_model in args.noise_models:
        for key, state_info in states.items():
            result = {"noise_model": noise_model, "definition": noise_registry.describe_noise_model(noise_model), "kappa_tau0": KAPPA_TAU0.tolist(),
                      "substeps": args.substeps, "checks": {}}
            for name, protocol in state_info["protocols"].items():
                psi = analog_vs_gates.noiseless_output(protocol, n)
                fidelity, negativity = [], {cut: [] for cut in noise_registry.AME44_CUT_QUBITS}
                for kappa_tau0 in KAPPA_TAU0:
                    rho = analog_vs_gates.noisy_output(protocol, n, noise_model, kappa_tau0, args.substeps)
                    fidelity.append(float(np.real(psi.conj() @ rho @ psi)))
                    for cut, qubits in noise_registry.AME44_CUT_QUBITS.items():
                        negativity[cut].append(noise_registry.log_negativity(rho, n, qubits))
                rho_fine = analog_vs_gates.noisy_output(protocol, n, noise_model, KAPPA_TAU0[-1], 2 * args.substeps)
                result["checks"][f"{name}_splitting_change_in_F"] = abs(float(np.real(psi.conj() @ rho_fine @ psi)) - fidelity[-1])
                result[name] = {"fidelity": fidelity, "log_negativity": negativity,
                                "duration_tau0": summary["states"][key]["protocols"][name]["duration_tau0"]}
            if noise_model == "dephasing":
                exact = ((1 + np.exp(-KAPPA_TAU0)) / 2) ** n
                result["checks"]["analog_deviation_from_exact_dephasing"] = float(np.max(np.abs(np.array(result["analog"]["fidelity"]) - exact)))
            weakest = 1 - result["analog"]["fidelity"][0]
            summary_entry = {"infidelity_relative_to_analog_at_weakest_noise": {p: (1 - result[p]["fidelity"][0]) / weakest for p in state_info["protocols"]},
                 "kappa_tau0_at_F_0.99": {p: kappa_tau0_at_fidelity(0.99, KAPPA_TAU0, result[p]["fidelity"]) for p in state_info["protocols"]},
                 "largest_splitting_change_in_F": max(v for k, v in result["checks"].items() if k.endswith("splitting_change_in_F"))}
            result["summary"] = summary_entry
            summary["states"][key]["decoherence"][noise_model] = summary_entry
            json.dump(result, open(os.path.join(folder, f"decoherence_{key}_{file_tag(noise_model)}.json"), "w"), indent=1)
            print(f"{key:20s} {noise_model:21s} infidelity relative to analog: "
                  + ", ".join(f"{k} {v:.2f}" for k, v in summary_entry["infidelity_relative_to_analog_at_weakest_noise"].items())
                  + f" | splitting dF {summary_entry['largest_splitting_change_in_F']:.1e}"
                  + (f" | exact-dephasing dev {result['checks']['analog_deviation_from_exact_dephasing']:.1e}" if noise_model == "dephasing" else ""),
                  flush=True)
            json.dump(summary, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    print("wrote", folder)


if __name__ == "__main__":
    main()
