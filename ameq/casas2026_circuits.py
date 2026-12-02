"""The 8-qubit circuits of Casas et al., Quantum Sci. Technol. 11, 025011 (2026), for the
non-stabilizer AME(4,4) state (Appendix C of the paper).

scripts/generate_noise_simulation_data.py uses casas_fig12_native_gates, casas_fig5_native_gates and ideal_output as an
independent cross-check of the gate lists in ameq.analog_vs_gates, which carries the noisy simulations of the paper.

Circuit of Fig. 5 of Casas et al. (2026) (casas_fig5_native_gates; qubit 0 most significant, start |0>^8):
    H on q0..q3; CNOT(q, q+4) for q = 0..3; CZ(1,3), CZ(0,2); H on q0..q3; S on q0, q1, q2;
    controlled-phase(-pi/2) on (0,1); CZ(2,3); controlled-phase(+pi/2) on (0,3); CCZ(0,1,2); CCZ(0,2,3);
    H on q0..q3; CZ(1,3), CZ(0,2).
casas_fig12_native_gates is the shorter circuit of Fig. 12 of Casas et al. (2026) for the same state.
A gate is a tuple (qubits, 256 x 256 operator, is_entangling).
Dense 256 x 256 matrices, numpy.
"""
from __future__ import annotations

import numpy as np

N_QUBITS = 8
HADAMARD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S_GATE = np.diag([1, 1j])


def single_qubit_operator(unitary, qubit):
    return np.kron(np.kron(np.eye(2 ** qubit), unitary), np.eye(2 ** (N_QUBITS - 1 - qubit)))


def diagonal_operator(phase_function):
    x = np.arange(2 ** N_QUBITS)
    bits = (x[:, None] >> (N_QUBITS - 1 - np.arange(N_QUBITS))) & 1
    return np.diag(np.array([phase_function(b) for b in bits], complex))


def cnot(control, target):
    x = np.arange(2 ** N_QUBITS)
    bits = (x >> (N_QUBITS - 1 - np.array([control, target])[:, None])) & 1
    y = x ^ (bits[0] << (N_QUBITS - 1 - target))
    M = np.zeros((2 ** N_QUBITS, 2 ** N_QUBITS))
    M[y, x] = 1
    return M


def cz(a, b):
    return diagonal_operator(lambda bb: (-1) ** (bb[a] & bb[b]))


def controlled_phase(a, b, angle):
    return diagonal_operator(lambda bb: np.exp(1j * angle * (bb[a] & bb[b])))


def ccz(a, b, c):
    return diagonal_operator(lambda bb: (-1) ** (bb[a] & bb[b] & bb[c]))


def casas_fig5_native_gates():
    """Circuit of Fig. 5 of Casas et al. (2026) as a list of (qubits, 256x256 operator, is_entangling)."""
    return ([((q,), single_qubit_operator(HADAMARD, q), 0) for q in range(4)] + [((q, q + 4), cnot(q, q + 4), 1) for q in range(4)]
            + [((1, 3), cz(1, 3), 1), ((0, 2), cz(0, 2), 1)] + [((q,), single_qubit_operator(HADAMARD, q), 0) for q in range(4)]
            + [((q,), single_qubit_operator(S_GATE, q), 0) for q in range(3)]
            + [((0, 1), controlled_phase(0, 1, -np.pi / 2), 1), ((2, 3), cz(2, 3), 1), ((0, 3), controlled_phase(0, 3, np.pi / 2), 1),
               ((0, 1, 2), ccz(0, 1, 2), 1), ((0, 2, 3), ccz(0, 2, 3), 1)]
            + [((q,), single_qubit_operator(HADAMARD, q), 0) for q in range(4)] + [((1, 3), cz(1, 3), 1), ((0, 2), cz(0, 2), 1)])


def ideal_output(gates) -> np.ndarray:
    """Noiseless output state of a gate list, starting from |0>^8."""
    psi = np.zeros(2 ** N_QUBITS, complex)
    psi[0] = 1
    for _, U, _ in gates:
        psi = U @ psi
    return psi


def casas_fig12_native_gates():
    """Circuit of Fig. 12 of Casas et al. (2026) for the same non-graph AME(4,4) state (their appendix "Another
    representation of the non-graph AME(4,4) state"): |U[Lambda]> = (CZ22 x CZ22)(H^{x8}) |D[Lambda]>.
    Bell pairs (q, q+4); S on q0, q1, q2; controlled-phase(-pi/2) on (0,1); CZ(2,3); controlled-phase(+pi/2) on (0,3);
    CCZ(0,1,2); CCZ(0,2,3); H on all eight qubits; CZ(0,2), CZ(1,3), CZ(4,6), CZ(5,7)."""
    return ([((q,), single_qubit_operator(HADAMARD, q), 0) for q in range(4)] + [((q, q + 4), cnot(q, q + 4), 1) for q in range(4)]
            + [((q,), single_qubit_operator(S_GATE, q), 0) for q in range(3)]
            + [((0, 1), controlled_phase(0, 1, -np.pi / 2), 1), ((2, 3), cz(2, 3), 1), ((0, 3), controlled_phase(0, 3, np.pi / 2), 1),
               ((0, 1, 2), ccz(0, 1, 2), 1), ((0, 2, 3), ccz(0, 2, 3), 1)]
            + [((q,), single_qubit_operator(HADAMARD, q), 0) for q in range(8)]
            + [((0, 2), cz(0, 2), 1), ((1, 3), cz(1, 3), 1), ((4, 6), cz(4, 6), 1), ((5, 7), cz(5, 7), 1)])
