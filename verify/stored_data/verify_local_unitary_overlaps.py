#!/usr/bin/env python3
"""Comparison of the states of the paper with known states from the literature by the overlap maximised over
single-party unitaries, F_LU = max |<phi| U_1 x ... x U_n |psi>|^2 (the maximised overlap of Sec. III A),
computed by alternating polar decompositions (Appendix A) from many random starts. Standalone: numpy + json, the state builder, the circuit of Casas et al. (2026)
and the optimiser are those of verify/stored_data/verify_all_states_from_scratch.py (no code shared with ameq).

Known references (built here):
  * non-stabilizer AME(4,4) of Casas et al. (2026) from their circuit (gate by gate) and from their 2-unitary U[Lambda_{2,2}];
  * five-qubit code state |0_L> (AME(5,2)) and (|0>|0_L> + |1>|1_L>)/sqrt2 (AME(6,2));
  * AME(4,4) graph state of Casas et al. (2026) as a CZ circuit;  GF(4) minimal-support AME(4,4) state;
  * AME(4,3) state (1/3) sum |i, j, i+j, i+2j>;  five-qutrit ring graph state;  six-qutrit circulant graph state.
A FAIL is reported only where the paper claims local equivalence (or where it is forced by uniqueness: AME(5,2),
AME(6,2), AME(4,3)); the other overlaps are informational, since an overlap below one after finitely many restarts
does not prove inequivalence. Writes outputs/lu_overlaps.json (data/derived/ with --overwrite). 
Usage: python verify/stored_data/verify_local_unitary_overlaps.py [--restarts 200] [--overwrite]
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
from functools import reduce

import numpy as np

from verify_all_states_from_scratch import DATA, build_party_tensor, casas_circuit_state, local_unitary_overlap

H2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def casas_two_unitary_state():
    F = np.kron(H2, H2)
    FF = np.kron(F, F)
    CZ = np.diag([1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1]).astype(complex)
    lam = np.array([1, 1, -1j, 1j, 1j, 1j, 1, -1, 1j, -1, 1, 1j, 1j, -1, -1, -1j])
    return ((CZ @ FF @ np.diag(lam) @ FF @ CZ) / 4).reshape(4, 4, 4, 4)


def five_qubit_code():
    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
    pauli_string = lambda s: reduce(np.kron, [paulis[c] for c in s])
    generators = [pauli_string("XZZXI"[-k:] + "XZZXI"[:-k]) for k in range(4)]
    projector = reduce(lambda A, B: A @ B, [(np.eye(32) + g) / 2 for g in generators])
    code_zero = projector[:, 0] / np.linalg.norm(projector[:, 0])
    return code_zero.astype(complex), (pauli_string("XXXXX") @ code_zero).astype(complex)


def cz_graph_state(n_qubits, edges, parties):
    x = np.arange(2 ** n_qubits)
    bits = [(x >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
    psi = ((-1.0) ** sum(bits[i] * bits[j] for i, j in edges) / 2 ** (n_qubits / 2)).astype(complex)
    order = [q for p in parties for q in p]
    d = 2 ** len(parties[0])
    return np.transpose(psi.reshape((2,) * n_qubits), order).reshape((d,) * len(parties))


def minimal_support_gf4():
    gf4_multiply = lambda a, b: 0 if a == 0 or b == 0 else [1, 2, 3][([0, 0, 1, 2][a] + [0, 0, 1, 2][b]) % 3]
    tensor = np.zeros((4,) * 4, complex)
    for i in range(4):
        for j in range(4):
            tensor[i, j, i ^ j, i ^ gf4_multiply(2, j)] = 0.25
    return tensor


def latin_ame43():
    tensor = np.zeros((3,) * 4, complex)
    for i in range(3):
        for j in range(3):
            tensor[i, j, (i + j) % 3, (i + 2 * j) % 3] = 1 / 3
    return tensor


def qutrit_graph_state(n, weights):
    levels = np.array(list(itertools.product(range(3), repeat=n)))
    phases = sum(w * levels[:, a] * levels[:, b] for (a, b), w in weights.items())
    return (np.exp(2j * np.pi / 3 * phases) / 3 ** (n / 2)).reshape((3,) * n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restarts", type=int, default=200)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    states_by_label = {}
    for fn in sorted(glob.glob(os.path.join(DATA, "*.json"))):
        for e in json.load(open(fn)).get("states", []):
            states_by_label[e["label"]] = e
    tensor_of = lambda label: build_party_tensor(states_by_label[label])[0]
    code_zero, code_one = five_qubit_code()
    casas_edges = [(1, 2), (5, 7), (0, 3), (4, 6), (0, 4), (1, 6), (2, 5), (3, 7)]
    family44 = json.load(open(os.path.join(DATA, "ame44_family.json")))
    parties_44 = [[0, 1], [2, 3], [4, 5], [6, 7]]
    qutrit_ring5 = qutrit_graph_state(5, {(i, (i + 1) % 5): 1 for i in range(5)})
    qutrit_circulant6 = qutrit_graph_state(6, {tuple(sorted((i, (i + s) % 6))): 1 for i in range(6) for s in (2, 3)})   # weights (0,1,1)
    cases = [  # (state label, its tensor, reference name, reference tensor, equivalence expected?)
        ("AME(4,4) non-stabilizer, 15 couplings", tensor_of("AME(4,4) non-stabilizer, 15 couplings"), "Casas et al. (2026) circuit", casas_circuit_state(), True),
        ("Casas et al. (2026) circuit", casas_circuit_state(), "Casas et al. (2026) 2-unitary U[Lambda]", casas_two_unitary_state(), True),
        ("AME(5,2) ring", tensor_of("AME(5,2) ring"), "five-qubit code |0_L>", code_zero.reshape((2,) * 5), True),
        ("AME(6,2) circulant", tensor_of("AME(6,2) circulant"), "(|0>|0_L> + |1>|1_L>)/sqrt2",
         (np.concatenate([code_zero, code_one]) / np.sqrt(2)).reshape((2,) * 6), True),
        ("AME(4,4) graph of Casas et al. (2026)", tensor_of("AME(4,4) graph of Casas et al. (2026)"), "CZ graph state of Casas et al. (2026)",
         cz_graph_state(8, casas_edges, parties_44), True),
        ("AME(4,4) ring", tensor_of("AME(4,4) ring"), "CZ graph state of Casas et al. (2026)", cz_graph_state(8, casas_edges, parties_44), False),
        ("AME(4,4) family, theta=0 (|G''>)", cz_graph_state(8, [tuple(e) for e in family44["graph_edges"]], parties_44),
         "GF(4) minimal-support state", minimal_support_gf4(), False),
    ]
    for label in [l for l in states_by_label if l.startswith("AME(4,3)")]:
        cases.append((label, tensor_of(label), "(1/3) sum |i,j,i+j,i+2j>", latin_ame43(), True))
    for label in [l for l in states_by_label if l.startswith("AME(5,3)")]:
        cases.append((label, tensor_of(label), "five-qutrit ring graph state", qutrit_ring5, False))
    for label in [l for l in states_by_label if l.startswith("AME(6,3)")]:
        cases.append((label, tensor_of(label), "six-qutrit circulant graph (shifts 2, 3)", qutrit_circulant6, False))

    results, fail, t0 = [], False, time.time()
    print(f"{'state':<44s} {'reference':<38s} {'F_LU':>16s}  result")
    for label, psi, ref, phi, expect in cases:
        restarts = args.restarts
        fidelity_lu = local_unitary_overlap(psi, phi, restarts=restarts)
        ok = (fidelity_lu > 1 - 1e-9) if expect else None
        fail |= ok is False
        results.append({"state": label, "reference": ref, "F_LU": fidelity_lu, "restarts": restarts, "equivalence_expected": expect,
                    "result": "PASS" if ok else ("FAIL" if ok is False else "info")})
        print(f"{label:<44s} {ref:<38s} {fidelity_lu:16.13f}  {results[-1]['result']}   ({time.time() - t0:.0f} s)", flush=True)
    path = os.path.join(DATA, "derived", "lu_overlaps.json") if args.overwrite else os.path.join(outputs_dir(), "lu_overlaps.json")
    json.dump({"method": "alternating polar decomposition (Appendix A 2), verify/stored_data/verify_local_unitary_overlaps.py", "results": results},
              open(path, "w"), indent=1)
    print("saved", path)
    sys.exit(1 if fail else 0)


def outputs_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs")
    os.makedirs(d, exist_ok=True)
    return d


if __name__ == "__main__":
    main()
