"""States: amplitudes of the Ising evolution, graph states, qudit (qutrit) evolutions and reference AME states.

Supports Sec. II B and Sec. II A of the paper.

Ising evolution for the time tau_0, amplitudes of the final state:
    psi_J(x) = 2^{-N/2} exp(-i (pi/4) sum_{i<j} J_ij z_i z_j),   z_i = 1 - 2 x_i,
with qubit 0 the most significant bit of x. Graph states are the case J_ij = 1 on the edges
(up to single-qubit Z rotations, which do not matter for any quantity in this package).

Qudit evolution (Appendix E 4): n qudits of dimension d start in the
uniform superposition and acquire two-qudit phases,  psi(x) = d^{-n/2} exp(-i sum_{a<b} phi_ab(x_a, x_b)).
The density-density special case is phi_ab(x_a, x_b) = theta_ab x_a x_b; for qutrits the paper writes
theta_ab = (2 pi/3) K_ab with the dimensionless qutrit couplings K_ab.

Coupling dictionaries (`couplings`) map (i, j) -> J_ij with i < j; values are in paper units.
n_qubits = N qubits; n_qudits, local_dim = n qudits of dimension d.
"""
from __future__ import annotations

import itertools

import numpy as np


# ------------------------------------------------------------------------------------------------
# computational basis helpers
# ------------------------------------------------------------------------------------------------
def basis_z_table(n_qubits: int) -> np.ndarray:
    """(2^N, N) integer array of z_i = 1 - 2 x_i, qubit 0 most significant."""
    x = np.arange(2 ** n_qubits)
    return 1 - 2 * ((x[:, None] >> (n_qubits - 1 - np.arange(n_qubits))) & 1)


def basis_bits_table(n_qubits: int) -> np.ndarray:
    """(2^N, N) integer array of bits x_i, qubit 0 most significant."""
    x = np.arange(2 ** n_qubits)
    return (x[:, None] >> (n_qubits - 1 - np.arange(n_qubits))) & 1


def z_products_table(n_qubits: int, qubit_groups) -> np.ndarray:
    """(len(qubit_groups), 2^N) array of the products prod_{i in group} z_i, one row per group (a tuple of qubits)."""
    z_values = basis_z_table(n_qubits)
    return np.stack([np.prod(z_values[:, list(group)], axis=1) for group in qubit_groups])


def ising_energies(n_qubits: int, couplings: dict) -> np.ndarray:
    """Ising energies E(x) = sum_{i<j} J_ij z_i z_j of all 2^N configurations (diagonal of the Ising Hamiltonian)."""
    z_values = basis_z_table(n_qubits)
    energies = np.zeros(2 ** n_qubits)
    for (i, j), v in couplings.items():
        energies = energies + v * z_values[:, i] * z_values[:, j]
    return energies


# ------------------------------------------------------------------------------------------------
# Ising evolution and graph states
# ------------------------------------------------------------------------------------------------
def ising_evolution_state(n_qubits: int, couplings: dict, time_fraction: float = 1.0) -> np.ndarray:
    """Amplitudes of exp(-i (pi/4) t H)|+>^N, H = sum J_ij Z_i Z_j (the Ising evolution);
    time_fraction = t/tau_0, the time in units of the duration tau_0 of the evolution."""
    return np.exp(-1j * (np.pi / 4) * time_fraction * ising_energies(n_qubits, couplings)) / 2 ** (n_qubits / 2)


def graph_state(n_qubits: int, edges) -> np.ndarray:
    """|G> = prod_{(i,j) in E} CZ_ij |+>^N, amplitudes 2^{-N/2} (-1)^{sum_E x_i x_j}."""
    bits = basis_bits_table(n_qubits)
    phase = np.zeros(2 ** n_qubits, dtype=int)
    for i, j in edges:
        phase += bits[:, i] * bits[:, j]
    return ((-1.0) ** phase / np.sqrt(2 ** n_qubits)).astype(complex)


# ------------------------------------------------------------------------------------------------
# qudit phase evolution (qutrit evolution of the paper for d = 3)
# ------------------------------------------------------------------------------------------------
def qudit_phase_state(n_qudits: int, local_dim: int, phase_tables: dict, time_fraction: float = 1.0) -> np.ndarray:
    """psi(x) = d^{-n/2} exp(-i t sum_{a<b} phi_ab(x_a, x_b)), t = time_fraction; phase_tables[(a, b)] is a (d, d) real array.
    Qudit 0 is the most significant digit."""
    digits = np.array(list(itertools.product(range(local_dim), repeat=n_qudits)))
    phi = np.zeros(local_dim ** n_qudits)
    for (a, b), table in phase_tables.items():
        phi = phi + np.asarray(table)[digits[:, a], digits[:, b]]
    return np.exp(-1j * time_fraction * phi) / local_dim ** (n_qudits / 2)


def density_density_phase_tables(local_dim: int, theta: dict) -> dict:
    """Phase tables of the density-density evolution phi_ab(x_a, x_b) = theta_ab x_a x_b."""
    levels = np.arange(local_dim)
    return {k: v * np.outer(levels, levels) for k, v in theta.items()}


# ------------------------------------------------------------------------------------------------
# qubit permutations (party grouping)
# ------------------------------------------------------------------------------------------------
def to_party_order(psi: np.ndarray, parties) -> np.ndarray:
    """Reorder the qubits so that the parties become consecutive blocks in the given order.
    parties: list of lists of qubit indices, e.g. [[0, 3], [1, 5], [2, 6], [4, 7]]."""
    order = [q for p in parties for q in p]
    n_qubits = len(order)
    if order == list(range(n_qubits)):
        return np.asarray(psi)
    return np.transpose(np.asarray(psi).reshape((2,) * n_qubits), order).reshape(-1)


# ------------------------------------------------------------------------------------------------
# reference (target) states of Casas et al., Quantum Sci. Technol. 11, 025011 (2026)
# ------------------------------------------------------------------------------------------------
def bell_pairs_13_24(local_dim: int) -> np.ndarray:
    """|Phi>_13 |Phi>_24 on four qudits, flat vector with party order (1, 2, 3, 4)."""
    psi = np.zeros((local_dim,) * 4, dtype=complex)
    for i in range(local_dim):
        for j in range(local_dim):
            psi[i, j, i, j] = 1.0 / local_dim
    return psi.reshape(-1)


def two_unitary_ame44_nonstabilizer() -> np.ndarray:
    """2-unitary U[Lambda_{2,2}] = CZ_{2,2} (F2 x F2)^{x2} D[Lambda] (F2 x F2)^{x2} CZ_{2,2} of Casas et al. (2026)"""
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    F22 = np.kron(H, H)
    cz22 = np.diag([1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1]).astype(complex)
    lam = np.array([1, 1, -1j, 1j, 1j, 1j, 1, -1, 1j, -1, 1, 1j, 1j, -1, -1, -1j])
    FF = np.kron(F22, F22)
    return cz22 @ FF @ np.diag(lam) @ FF @ cz22


def ame44_nonstabilizer_state() -> np.ndarray:
    """Non-stabilizer AME(4,4) state |U> = (U_12 x 1_34)|Phi>_13|Phi>_24 of Casas et al. (2026) as 8 qubits,
    party k = qubits (2k, 2k+1); moments m_2 = 64, m_4 = 160 (Sec. III A)."""
    U = two_unitary_ame44_nonstabilizer()
    return (U @ bell_pairs_13_24(4).reshape(16, 16)).reshape(-1)


_P, _M, _I = 1, -1, 1j
# diagonal phases Lambda_{2,2,2} of Casas et al. (2026) that define the non-stabilizer AME(4,8) state
LAMBDA_222_DIAGONAL_PHASES = np.array([_P, _P, _I, _P, -_I, _M, _I, _P, -_I, _M, _M, _M, _I, -_I, _P, _M,
                                       _I, _I, -_I, -_I, _P, -_I, -_I, _I, -_I, _P, _M, _I, _M, _P, _I, _M,
                                       _M, _P, _M, _I, _M, _P, _I, -_I, _P, _P, -_I, _M, _M, _P, _I, -_I,
                                       _M, _M, _M, _M, _M, _P, -_I, _P, _M, _M, _M, _M, _I, _I, -_I, _M])


def ame48_nonstabilizer_state() -> np.ndarray:
    """Non-stabilizer AME(4,8) state of Casas et al. (2026) (m_2 = Tr I^2 = 314), 12 qubits, party k = qubits 3k..3k+2."""
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    F3 = np.kron(np.kron(H, H), H)
    cz = np.diag([(-1) ** bin(k & l).count("1") for k in range(8) for l in range(8)]).astype(complex)
    FF = np.kron(F3, F3)
    U = cz @ FF @ np.diag(LAMBDA_222_DIAGONAL_PHASES) @ FF @ cz
    return (U @ bell_pairs_13_24(8).reshape(64, 64)).reshape(-1)


# AME(4,4) graph of Casas et al. (2026) (edges = CZ bonds), parties (q0 q1)(q2 q3)(q4 q5)(q6 q7)
CASAS2026_AME44_GRAPH_EDGES = [(1, 2), (5, 7), (0, 3), (4, 6), (0, 4), (1, 6), (2, 5), (3, 7)]
