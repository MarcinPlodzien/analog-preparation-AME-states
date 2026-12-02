#!/usr/bin/env python3
"""Tables II and III of the paper (Sec. IV 'Analog versus gate-based preparation', Appendix C 'Gate circuits of the
comparison') for the non-stabilizer AME(4,4) state.

Table II, simulated protocols: number of two-body phases, duration in units of tau_0 (tau0 in the code) and the
integrated spectral width w. The protocols are rebuilt from their definitions in ameq/analog_vs_gates.py on the common
hardware model (Ising couplings of at most J0 per pair, tau_0 = pi/(4 J0) = one controlled-Z time, instantaneous
single-qubit gates) and scheduled as soon as possible:
    analog, all couplings      the 15 couplings of data/ame44_nonstabilizer_couplings.json at once, duration 1
    analog, qubit budget       the same evolution with the summed coupling of every qubit limited to J0, duration 4
    gates on disjoint pairs    the 15 couplings as two-qubit ZZ phases at full strength, in the order stored in
                               data/derived/analog_vs_gates/summary.json (gate_order_of_gates_same_couplings)
    C, compiled                circuit of Fig. 12 of Casas et al., Quantum Sci. Technol. 11, 025011 (2026), with each
                               controlled-controlled-Z gate compiled into six CNOT gates
    C, native CCZ              the same circuit with each controlled-controlled-Z gate as one three-body operation
                               of duration tau_0 (no two-body width, printed as --)
For each diagonal evolution of duration t the width is (E_max - E_min) t of the dimensionless Hamiltonian, which for
a two-qubit phase at full strength is 2|J| times its duration; w is the sum over the protocol.
The phase counts and durations are compared with the stored simulation summary (the script stops on a mismatch).

Table III: noise strength kappa tau_0, in units of 1e-4, at which the fidelity falls to F = 0.99, for the analog
evolution with all couplings and for the compiled circuit C, read from summary.json -> decoherence -> <model> ->
kappa_tau0_at_F_0.99 (written by scripts/generate_noise_simulation_data.py).

Input: data/ame44_nonstabilizer_couplings.json, data/derived/analog_vs_gates/summary.json. Output: printed tables.
Usage: python scripts/table2_table3_analog_vs_gates.py
"""
import json
import os

import _common as common
import numpy as np

from ameq import analog_vs_gates, data_io

NOISE = ["dephasing", "depolarizing", "amplitude damping", "bit flip", "collective dephasing"]


def main():
    summary = json.load(open(os.path.join(common.DERIVED_DIR, "analog_vs_gates", "summary.json")))
    stored = summary["states"]["ame44_nonstabilizer"]
    entry = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    n = entry["n_qubits"]
    couplings = data_io.coupling_dict(entry, "couplings")
    budget = analog_vs_gates.largest_coupling_sum_per_qubit(n, couplings)
    gate_order = [tuple(pair) for pair in stored["gate_order_of_gates_same_couplings"]]
    protocols = [
        ("analog, all couplings", "analog", analog_vs_gates.analog_protocol(n, couplings)),
        ("analog, qubit budget", "analog_per_qubit_budget", analog_vs_gates.analog_protocol(n, couplings, budget)),
        ("gates on disjoint pairs", "gates_same_couplings",
         analog_vs_gates.gate_protocol_same_couplings(n, couplings, gate_order)),
        ("C, compiled", "casas_fig12_compiled", analog_vs_gates.casas_fig12_circuit(n)),
        ("C, native CCZ", "casas_fig12_native_ccz", analog_vs_gates.casas_fig12_circuit(n, "native")),
    ]
    print("Table II: simulated protocols (non-stabilizer AME(4,4) state)")
    print(f"{'protocol':26s} {'two-body phases':>16s} {'duration':>9s} {'w':>6s}")
    for name, key, protocol in protocols:
        _, duration = analog_vs_gates.schedule_as_soon_as_possible(protocol, n)
        two_body, three_body = analog_vs_gates.count_interactions(protocol)[:2]
        ref = stored["protocols"][key]
        assert (two_body, three_body) == (ref["two_body_phases"], ref["native_three_body_gates"]), key
        assert abs(duration - ref["duration_tau0"]) < 1e-12, key
        width = analog_vs_gates.integrated_width(protocol)
        phases = f"{two_body}" + (f"+{three_body}" if three_body else "")
        print(f"{name:26s} {phases:>16s} {duration:9g} {('--' if width is None else f'{width:.4g}'):>6s}")

    print("\nTable III: noise strength kappa tau_0 (units of 1e-4) at F = 0.99, from the stored simulation summary")
    print("(recomputed by verify/from_scratch/check_table_III_analog_decoherence.py and check_circuit_C_tables_II_III.py)")
    print(f"{'noise':22s} {'analog evolution':>17s} {'circuit C':>11s}")
    for model in NOISE:
        k = stored["decoherence"][model]["kappa_tau0_at_F_0.99"]
        print(f"{model:22s} {k['analog'] * 1e4:17.2g} {k['casas_fig12_compiled'] * 1e4:11.2g}")


if __name__ == "__main__":
    main()
