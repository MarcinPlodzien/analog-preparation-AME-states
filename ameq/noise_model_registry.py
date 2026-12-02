"""Registry of Markovian noise models and their exact action on N-qubit density matrices.

Implements the master equation of Sec. III G 'Decoherence' (Lindblad form) and the noise models of Table I
(dephasing, depolarizing, amplitude damping, bit flip, collective dephasing; T1 + T2 is simulated as well but not
shown in the paper). Used by the simulations of Sec. III G (Fig. 8) and Sec. IV (Fig. 9, Tables II and III).

Every model is a Lindblad dissipator D[rho] = sum_k g_k kappa (L_k rho L_k^dag - {L_k^dag L_k, rho}/2) with a single
rate kappa (time unit: tau_0, one CZ time). Two kinds:
  local      : the same single-qubit jump operators on every qubit, independently. The channel for a time step dt
               is the exact single-qubit map exp(L dt) (4x4 Liouville matrix) applied to every qubit.
  collective : one jump operator L = sum_i l(Z_i), diagonal in the computational basis. The channel is exact:
               rho_xy -> rho_xy exp(-g kappa dt |l_x - l_y|^2 / 2).
Conventions (chosen so that kappa is the decay rate of the single-qubit coherence where applicable):
  dephasing         L = Z,          g = 1/2   coherence  ~ e^{-kappa t}
  amplitude damping L = sigma^-,    g = 1     population ~ e^{-kappa t}, coherence ~ e^{-kappa t/2}
  depolarizing      L = X, Y, Z,    g = 1/4   Bloch vector ~ e^{-kappa t}
  bit flip          L = X,          g = 1/2   y, z Bloch components ~ e^{-kappa t}
  T1 + T2           amplitude damping (g = 1/2) + dephasing (g = 1/4): coherence ~ e^{-kappa t/2}, population e^{-kappa t/2}
  collective deph.  L = sum_i Z_i,  g = 1/2   single-qubit coherence ~ e^{-kappa t}, correlated between qubits
To add a model, add an entry to NOISE_MODELS.
The noise strength enters through the dimensionless product kappa * tau_0.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

PAULI_X = np.array([[0, 1], [1, 0]], complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], complex)
PAULI_Z = np.array([[1, 0], [0, -1]], complex)
SIGMA_MINUS = np.array([[0, 1], [0, 0]], complex)          # sigma^-: |1> -> |0>  (|0> = ground state, as in the circuit start)

NOISE_MODELS = {
    "dephasing":             {"kind": "local", "jumps": [(0.5, PAULI_Z)]},
    "depolarizing":          {"kind": "local", "jumps": [(0.25, PAULI_X), (0.25, PAULI_Y), (0.25, PAULI_Z)]},
    "amplitude damping":     {"kind": "local", "jumps": [(1.0, SIGMA_MINUS)]},
    "bit flip":              {"kind": "local", "jumps": [(0.5, PAULI_X)]},
    "T1 + T2":               {"kind": "local", "jumps": [(0.5, SIGMA_MINUS), (0.25, PAULI_Z)]},
    "collective dephasing":  {"kind": "collective", "rate": 0.5, "l": np.array([1.0, -1.0])},   # L = sum_i Z_i
}


def describe_noise_model(noise_model: str) -> dict:
    """JSON-serialisable description of a noise model."""
    model = NOISE_MODELS[noise_model]
    if model["kind"] == "local":
        return {"kind": "local", "jumps": [{"rate_over_kappa": g, "L": np.round(L, 12).tolist().__repr__()}
                                           for g, L in model["jumps"]]}
    return {"kind": "collective", "rate_over_kappa": model["rate"], "l(z)": model["l"].tolist()}


def _single_qubit_lindbladian(jumps) -> np.ndarray:
    """Row-major vectorisation, vec(A rho B) = (A kron B^T) vec(rho)."""
    I = np.eye(2)
    S = np.zeros((4, 4), complex)
    for g, L in jumps:
        LdL = L.conj().T @ L
        S += g * (np.kron(L, L.conj()) - 0.5 * np.kron(LdL, I) - 0.5 * np.kron(I, LdL.T))
    return S


def local_channel_superoperator(noise_model: str, kappa_dt: float) -> np.ndarray:
    """Exact single-qubit channel exp(L dt) for kappa*dt = kappa_dt, as a 2x2x2x2 tensor S[a,b,c,d]: rho'_ab = S_abcd rho_cd."""
    return expm(_single_qubit_lindbladian(NOISE_MODELS[noise_model]["jumps"]) * kappa_dt).reshape(2, 2, 2, 2)


def _collective_dephasing_factor(noise_model: str, n_qubits: int, kappa_dt: float) -> np.ndarray:
    model = NOISE_MODELS[noise_model]
    x = np.arange(2 ** n_qubits)
    bits = (x[:, None] >> (n_qubits - 1 - np.arange(n_qubits))) & 1
    lam = model["l"][bits].sum(axis=1)
    return np.exp(-0.5 * model["rate"] * kappa_dt * np.abs(lam[:, None] - lam[None, :]) ** 2)


def noise_channel(noise_model: str, n_qubits: int, kappa_dt: float):
    """Returns a function rho -> channel(rho) for a time step with kappa*dt = kappa_dt."""
    if NOISE_MODELS[noise_model]["kind"] == "collective":
        factor = _collective_dephasing_factor(noise_model, n_qubits, kappa_dt)
        return lambda rho: rho * factor
    superoperator = local_channel_superoperator(noise_model, kappa_dt)

    def apply(rho):
        for q in range(n_qubits):
            r = rho.reshape(2 ** q, 2, 2 ** (n_qubits - 1 - q), 2 ** q, 2, 2 ** (n_qubits - 1 - q))
            rho = np.einsum("abcd,icjkdl->iajkbl", superoperator, r).reshape(2 ** n_qubits, 2 ** n_qubits)
        return rho
    return apply


def noisy_analog_evolution(n_qubits: int, ising_energies: np.ndarray, noise_model: str, kappa_tau: float, n_steps: int = 64):
    """Noisy analog evolution exp(-i (pi/4) diag(E)) |+>^N for the time tau_0 with kappa*tau_0 = kappa_tau,
    symmetric (Strang) splitting into n_steps steps; ising_energies = diagonal E(x) of the Ising Hamiltonian. Returns (rho, ideal psi)."""
    half = np.exp(-1j * (np.pi / 4) / n_steps / 2 * (ising_energies[:, None] - ising_energies[None, :]))
    rho = np.full((2 ** n_qubits, 2 ** n_qubits), 2.0 ** -n_qubits, complex)
    apply_noise = noise_channel(noise_model, n_qubits, kappa_tau / n_steps)
    for _ in range(n_steps):
        rho = apply_noise(rho * half) * half
    psi = np.exp(-1j * (np.pi / 4) * ising_energies) / 2 ** (n_qubits / 2)
    return rho, psi


# balanced cuts of four parties of two qubits each, A = (0, 1), B = (2, 3), C = (4, 5), D = (6, 7): qubits of S in S|S-bar
# (the qubits that are partially transposed in log_negativity)
AME44_CUT_QUBITS = {"AB|CD": (0, 1, 2, 3), "AC|BD": (0, 1, 4, 5), "AD|BC": (0, 1, 6, 7)}


def log_negativity(rho: np.ndarray, n_qubits: int, transposed_qubits) -> float:
    """log2 of the trace norm of the partial transpose of rho with respect to the given qubits."""
    r = rho.reshape((2,) * (2 * n_qubits))
    perm = list(range(2 * n_qubits))
    for q in transposed_qubits:
        perm[q], perm[n_qubits + q] = n_qubits + q, q
    ev = np.linalg.eigvalsh(r.transpose(perm).reshape(2 ** n_qubits, 2 ** n_qubits))
    return float(np.log2(np.abs(ev).sum()))
