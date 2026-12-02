#!/usr/bin/env python3
"""Moments m_2 and m_4 (Tr I^2 and Tr I^4 in the code) of the AME(4,8) states for the three pairings AB|CD, AC|BD,
AD|BC of the parties (twelve qubits, parties of three consecutive qubits).

Paper items: Sec. III B and Appendix B 3 (the AME(4,8) state of Fig. 5 has m_2 = 832 for all
orderings and m_4 = 1648, 1600, 2240 when A is paired with B, C, D) and Sec. III B (m_2 = 832 differs
from the value 314 of the non-stabilizer AME(4,8) state psi_C8 of Casas et al. (2026), so the states are not locally
equivalent). Also listed: the AME(4,8) graph state (Appendix E 1), the family member of Fig. 6 with J_16 = -1/2
(labelled "theta = pi/8", theta = (pi/4)|J_16|), the state of the two-party Pauli-string Hamiltonian whose ZZ terms
are the initial couplings of the search for the state of Fig. 5 (Appendix A 2), and psi_C8, built here from the two-unitary matrix
U = CZ F D_Lambda F CZ of Casas et al. (2026) applied to two maximally entangled pairs.
Different moments prove that two states are not related by single-party unitaries. Dense 4096 x 4096 matrices; the
two-party state is propagated with a Chebyshev expansion (verify/stored_data/verify_two_party_evolution.py). The script compares
every value with the expected one and prints the result.
Inputs: data/ame_graph_states.json, ame48_family.json, ame48_ising832.json, ame48_two_qudit_hamiltonian.json.
Output: printed only.  Usage: python scripts/check_ame48_moments.py
"""
import json
import os
import sys

import _common as common
import numpy as np

sys.path.insert(0, os.path.join(common.ROOT, "verify", "stored_data"))
from verify_two_party_evolution import two_party_state  # noqa: E402

LOCAL_DIM = 8
EXPECTED_INVARIANTS = {"graph state": (4096, (4096, 4096, 4096)), "family, theta = pi/8": (3072, (4096, 4096, 4096)),
          "Ising, m2 = 832": (832, (1648, 1600, 2240)), "two-party Hamiltonian": (314, (731, 742, 710)),
          "psi_C8, Casas et al. (2026)": (314, (383, 383, 566))}


def ising_state(couplings, n_qubits=12):
    x = np.arange(2 ** n_qubits); z = 1 - 2 * ((x[:, None] >> (n_qubits - 1 - np.arange(n_qubits))) & 1)
    return np.exp(-1j * np.pi / 4 * sum(J * z[:, i] * z[:, j] for i, j, J in couplings)) / 2 ** (n_qubits / 2)


def casas_c8_state():
    """psi_C8 from U[Lambda_222] = CZ (F_2^{x3})^{x2} D[Lambda_222] (F_2^{x3})^{x2} CZ, phases copied from Casas et al. (2026)."""
    P, M, I = 1, -1, 1j
    lambda_phases = np.array([P, P, I, P, -I, M, I, P, -I, M, M, M, I, -I, P, M, I, I, -I, -I, P, -I, -I, I, -I, P, M, I, M, P, I, M,
                  M, P, M, I, M, P, I, -I, P, P, -I, M, M, P, I, -I, M, M, M, M, M, P, -I, P, M, M, M, M, I, I, -I, M])
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2); F3 = np.kron(np.kron(hadamard, hadamard), hadamard); FF = np.kron(F3, F3)
    CZ = np.diag([(-1) ** bin(k & l).count("1") for k in range(8) for l in range(8)]).astype(complex)
    U = CZ @ FF @ np.diag(lambda_phases) @ FF @ CZ; bell = np.zeros((8,) * 4, complex)
    for i in range(8):
        for j in range(8): bell[i, j, i, j] = 1 / 8
    return (U @ bell.reshape(64, 64)).reshape(-1)


def invariant_matrix_factorwise(state):
    """I(U) = S24 (U^dag x U^dag) S24 (U x U), U = d psi with rows (A,B), applied factor by factor."""
    D = LOCAL_DIM ** 4; scaled_state_matrix = LOCAL_DIM * state.reshape(LOCAL_DIM * LOCAL_DIM, LOCAL_DIM * LOCAL_DIM)
    swap_rows = lambda M: M.reshape(LOCAL_DIM, LOCAL_DIM, LOCAL_DIM, LOCAL_DIM, D).transpose(0, 3, 2, 1, 4).reshape(D, D)
    X = swap_rows(np.kron(scaled_state_matrix, scaled_state_matrix)).reshape(LOCAL_DIM * LOCAL_DIM, LOCAL_DIM * LOCAL_DIM, D); Ud = scaled_state_matrix.conj().T
    X = (Ud @ X.reshape(LOCAL_DIM * LOCAL_DIM, -1)).reshape(LOCAL_DIM * LOCAL_DIM, LOCAL_DIM * LOCAL_DIM, D); X = np.matmul(Ud, X)
    return swap_rows(X.reshape(D, D))


def trace_I2_and_I4_three_pairings(psi):
    tensor = psi.reshape((LOCAL_DIM,) * 4); out = []
    for perm in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]:
        I = invariant_matrix_factorwise(np.transpose(tensor, perm)); I2 = I @ I
        out.append((np.trace(I2).real, np.sum(I2 * I2.T).real))
    return out


def main():
    load_json = lambda f: json.load(open(os.path.join(common.DATA_DIR, f)))
    graph_entry = next(e for e in load_json("ame_graph_states.json")["states"] if e["label"] == "AME(4,8) graph")
    states = {"graph state": ising_state(graph_entry["couplings"]),
              "family, theta = pi/8": ising_state(load_json("ame48_family.json")["states"][0]["couplings"]),
              "Ising, m2 = 832": ising_state(load_json("ame48_ising832.json")["states"][0]["couplings"]),
              "two-party Hamiltonian": two_party_state(load_json("ame48_two_qudit_hamiltonian.json"))[0],
              "psi_C8, Casas et al. (2026)": casas_c8_state()}
    ok_all, signatures = True, {}
    print(f"{'state':26s} {'m_2 (AB|CD, AC|BD, AD|BC)':32s} {'m_4':30s} expected")
    for name, psi in states.items():
        values = trace_I2_and_I4_three_pairings(psi); expected_I2, expected_I4 = EXPECTED_INVARIANTS[name]
        ok = all(abs(a - expected_I2) < 1e-6 for a, _ in values) and all(abs(b - p) < 0.5 for (_, b), p in zip(values, expected_I4))
        ok_all &= ok; signatures[name] = (round(values[0][0], 4),) + tuple(sorted(round(b, 2) for _, b in values))
        print(f"{name:26s} {', '.join(f'{a:.4f}' for a, _ in values):32s} {', '.join(f'{b:.2f}' for _, b in values):30s} "
              f"{expected_I2}; {', '.join(map(str, expected_I4))}  {'PASS' if ok else 'FAIL'}")
    distinct = len(set(signatures.values())) == len(signatures)
    print(f"invariants pairwise different, also under relabelling the parties: {distinct}")
    sys.exit(0 if ok_all and distinct else 1)


if __name__ == "__main__":
    main()
