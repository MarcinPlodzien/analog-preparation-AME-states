"""Analog versus gate-based preparation of the same state on one common hardware model.

Supports Sec. IV 'Analog versus gate-based preparation' of the paper (Table II of simulated protocols, Fig. 9 of the
infidelity under dephasing, Table III of the noise strength at F = 0.99, Appendix C 'Gate circuits of the comparison')
and the noisy analog simulations of Sec. III G 'Decoherence' (Fig. 8). The code writes tau0 for the paper's tau_0.

Hardware model (identical for every preparation protocol)
---------------------------------------------------------
* Qubits interact only through two-body Ising couplings J_ij Z_i Z_j, each of strength at most J0 per pair.
  The time unit tau0 = pi / (4 J0) is the duration of one controlled-Z gate. A two-body phase
  exp(-i (pi/4) J Z_i Z_j) therefore takes the time |J| tau0 when the coupling runs at full strength.
* Single-qubit gates are instantaneous and noiseless.
* Every qubit, idle or not, decoheres continuously under one Lindblad noise model of ameq.noise_model_registry at the
  rate kappa; the noise strength is the dimensionless product kappa * tau0.
* Optional coherent coupling error: every two-body phase, whatever its duration, receives an extra
  exp(-i (pi/4) eps xi Z_i Z_j) with xi drawn from a standard normal distribution, the error of Eq. (36) applied
  to each phase (for a phase of duration tau0 an absolute coupling error eps in units of J0).

A preparation protocol is a list of two kinds of operations:
  SingleQubitGate(qubit, unitary)                          instantaneous
  DiagonalEvolution(qubits, phases, duration, coupled_pairs)
      the diagonal unitary exp(-i phases) (one phase per computational basis state) built up uniformly over the
      time `duration` (units of tau0); `coupled_pairs` lists the two-body couplings it contains, which is where
      coherent coupling errors act.
Every entangling operation used here is diagonal in the computational basis once its single-qubit parts are
separated off, so these two kinds are sufficient.

Protocols are scheduled as soon as possible on a time grid of tau0/2 (all durations are multiples of 1/2) and
simulated as density matrices: in every half slot the diagonal evolution and the exact noise channel alternate in
a symmetric (Strang) splitting with `substeps` steps. Qubit 0 is the most significant bit, as in the rest of ameq.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .noise_model_registry import noise_channel
from .states import basis_z_table

HADAMARD = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def phase_gate(angle: float) -> np.ndarray:
    """diag(1, e^{i angle}); angle = pi/2 is the S gate, pi/4 the T gate."""
    return np.diag([1, np.exp(1j * angle)]).astype(complex)


@dataclass(eq=False)            # eq=False: operations are compared (and hashed) by identity
class SingleQubitGate:
    qubit: int
    unitary: np.ndarray


@dataclass(eq=False)
class DiagonalEvolution:
    qubits: tuple
    phases: np.ndarray
    duration: float
    coupled_pairs: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------
# Gates expressed in the hardware model
# ------------------------------------------------------------------------------------------------
def zz_phase(n_qubits, a, b, coupling):
    """exp(-i (pi/4) J Z_a Z_b) with J = coupling, produced at full strength J0 in the time |J| tau0."""
    z = basis_z_table(n_qubits)
    phases = (np.pi / 4) * coupling * z[:, a] * z[:, b]
    return [DiagonalEvolution((a, b), phases, abs(coupling), [(a, b)])]


def analog_evolution(n_qubits, couplings: dict, duration=1.0):
    """exp(-i (pi/4) sum_ij J_ij Z_i Z_j) with all couplings switched on together for the time `duration`.
    duration = 1: every coupling J_ij at strength |J_ij| J0 (equal maximal coupling per pair);
    duration = s: every coupling reduced to J_ij J0 / s for s times longer (the same final state)."""
    z = basis_z_table(n_qubits)
    phases = np.zeros(2 ** n_qubits)
    for (i, j), value in couplings.items():
        phases = phases + (np.pi / 4) * value * z[:, i] * z[:, j]
    qubits = tuple(sorted({q for pair in couplings for q in pair}))
    return [DiagonalEvolution(qubits, phases, duration, list(couplings))]


def controlled_phase(n_qubits, a, b, theta):
    """diag(1, 1, 1, e^{i theta}) on qubits (a, b) = single-qubit phases times exp(-i (pi/4) J Z_a Z_b), J = -theta/pi.
    Controlled-Z (theta = pi) takes tau0, controlled-S (theta = pi/2) takes tau0/2."""
    return ([SingleQubitGate(a, phase_gate(theta / 2)), SingleQubitGate(b, phase_gate(theta / 2))]
            + zz_phase(n_qubits, a, b, -theta / np.pi))


def controlled_z(n_qubits, a, b):
    return controlled_phase(n_qubits, a, b, np.pi)


def cnot(n_qubits, control, target):
    return [SingleQubitGate(target, HADAMARD)] + controlled_z(n_qubits, control, target) + [SingleQubitGate(target, HADAMARD)]


def ccz_as_native_three_body_gate(n_qubits, a, b, c):
    """Controlled-controlled-Z counted as one operation of duration tau0. Two-body hardware cannot do this; it is
    used only as an optimistic reference for the circuits."""
    bits = (1 - basis_z_table(n_qubits)) // 2
    return [DiagonalEvolution((a, b, c), np.pi * bits[:, a] * bits[:, b] * bits[:, c], 1.0, [])]


def ccz_compiled_into_cnots(n_qubits, a, b, c):
    """Textbook decomposition of controlled-controlled-Z into 6 CNOT and 7 T gates."""
    t, t_dag = phase_gate(np.pi / 4), phase_gate(-np.pi / 4)
    return (cnot(n_qubits, b, c) + [SingleQubitGate(c, t_dag)] + cnot(n_qubits, a, c) + [SingleQubitGate(c, t)]
            + cnot(n_qubits, b, c) + [SingleQubitGate(c, t_dag)] + cnot(n_qubits, a, c)
            + [SingleQubitGate(b, t), SingleQubitGate(c, t)] + cnot(n_qubits, a, b)
            + [SingleQubitGate(a, t), SingleQubitGate(b, t_dag)] + cnot(n_qubits, a, b))


def hadamards(qubits):
    return [SingleQubitGate(q, HADAMARD) for q in qubits]


# ------------------------------------------------------------------------------------------------
# Preparation protocols
# ------------------------------------------------------------------------------------------------
def analog_protocol(n_qubits, couplings, duration=1.0):
    """|+>^N followed by one analog evolution with all couplings at once (our protocol)."""
    return hadamards(range(n_qubits)) + analog_evolution(n_qubits, couplings, duration)


def gate_protocol_same_couplings(n_qubits, couplings, gate_order):
    """|+>^N followed by the same couplings applied one pair at a time as two-qubit ZZ gates, in `gate_order`.
    All ZZ terms commute, so the final state equals that of the analog protocol exactly."""
    return hadamards(range(n_qubits)) + [op for pair in gate_order for op in zz_phase(n_qubits, *pair, couplings[pair])]


def casas_fig12_circuit(n_qubits=8, ccz="compiled"):
    """Circuit of Fig. 12 of Casas et al., Quantum Sci. Technol. 11, 025011 (2026), for the non-stabilizer AME(4,4)
    state: Bell pairs (q, q+4), S on q0..q2, the diagonal non-Clifford unitary, H on all qubits, CZ_{2,2} x CZ_{2,2}.
    ccz = "compiled" (6 CNOT each) or "native" (optimistic reference)."""
    three_body = ccz_compiled_into_cnots if ccz == "compiled" else ccz_as_native_three_body_gate
    n = n_qubits
    return (hadamards(range(4)) + [op for q in range(4) for op in cnot(n, q, q + 4)]
            + [SingleQubitGate(q, phase_gate(np.pi / 2)) for q in range(3)]
            + controlled_phase(n, 0, 1, -np.pi / 2) + controlled_z(n, 2, 3) + controlled_phase(n, 0, 3, np.pi / 2)
            + three_body(n, 0, 1, 2) + three_body(n, 0, 2, 3)
            + hadamards(range(8)) + controlled_z(n, 0, 2) + controlled_z(n, 1, 3) + controlled_z(n, 4, 6)
            + controlled_z(n, 5, 7))


def casas_fig5_circuit(n_qubits=8, ccz="compiled"):
    """Circuit of Fig. 5 of Casas et al. (2026) for the same state: Bell pairs, CZ_{2,2}, H, the diagonal
    non-Clifford unitary, H, CZ_{2,2}."""
    three_body = ccz_compiled_into_cnots if ccz == "compiled" else ccz_as_native_three_body_gate
    n = n_qubits
    return (hadamards(range(4)) + [op for q in range(4) for op in cnot(n, q, q + 4)]
            + controlled_z(n, 1, 3) + controlled_z(n, 0, 2) + hadamards(range(4))
            + [SingleQubitGate(q, phase_gate(np.pi / 2)) for q in range(3)]
            + controlled_phase(n, 0, 1, -np.pi / 2) + controlled_z(n, 2, 3) + controlled_phase(n, 0, 3, np.pi / 2)
            + three_body(n, 0, 1, 2) + three_body(n, 0, 2, 3)
            + hadamards(range(4)) + controlled_z(n, 1, 3) + controlled_z(n, 0, 2))


def largest_coupling_sum_per_qubit(n_qubits, couplings):
    """max_i sum_j |J_ij|: the duration of the analog evolution when every qubit's summed coupling is limited to J0,
    and a lower bound on the duration of any sequence of the same ZZ gates."""
    return max(sum(abs(v) for pair, v in couplings.items() if q in pair) for q in range(n_qubits))


def shortest_gate_order(n_qubits, couplings, trials=20000, seed=0):
    """Order of the ZZ gates with the shortest as-soon-as-possible schedule, by random search; stops at the lower
    bound largest_coupling_sum_per_qubit. Returns (order, duration, lower_bound)."""
    rng = np.random.default_rng(seed)
    pairs = list(couplings)
    bound = largest_coupling_sum_per_qubit(n_qubits, couplings)
    best_order, best_duration = None, np.inf
    for _ in range(trials):
        order = [pairs[i] for i in rng.permutation(len(pairs))]
        qubit_free_at = np.zeros(n_qubits)
        for a, b in order:
            start = max(qubit_free_at[a], qubit_free_at[b])
            qubit_free_at[a] = qubit_free_at[b] = start + abs(couplings[(a, b)])
        if qubit_free_at.max() < best_duration:
            best_order, best_duration = order, qubit_free_at.max()
            if best_duration <= bound + 1e-12:
                break
    return best_order, best_duration, bound


# ------------------------------------------------------------------------------------------------
# Scheduling and simulation
# ------------------------------------------------------------------------------------------------
def schedule_as_soon_as_possible(protocol, n_qubits):
    """Places every operation as early as its qubits allow, on a grid of tau0/2.
    Returns (slots, total_duration). slots[k] = (single-qubit gates applied at the time k/2,
    list of (evolution, fraction of its phases built up during [k/2, (k+1)/2]))."""
    qubit_free_at = np.zeros(n_qubits)
    gates_at_slot = defaultdict(list)
    evolutions = []
    for op in protocol:
        if isinstance(op, DiagonalEvolution) and abs(2 * op.duration - round(2 * op.duration)) > 1e-12:
            raise ValueError(f"duration {op.duration} is not a multiple of tau0/2")
        if isinstance(op, SingleQubitGate):
            gates_at_slot[int(round(2 * qubit_free_at[op.qubit]))].append(op)
        else:
            qubits = list(op.qubits)
            start = qubit_free_at[qubits].max()
            end = start + op.duration
            qubit_free_at[qubits] = end
            evolutions.append((int(round(2 * start)), int(round(2 * end)), op))
    n_slots = int(round(2 * qubit_free_at.max()))
    slots = [(gates_at_slot.get(k, []),
              [(op, 1.0 / (2 * op.duration)) for start, end, op in evolutions if start <= k < end])
             for k in range(n_slots + 1)]
    return slots, float(qubit_free_at.max())


def _apply_single_qubit_to_vector(psi, unitary, q, n_qubits):
    p = psi.reshape(2 ** q, 2, 2 ** (n_qubits - 1 - q))
    return np.einsum("ab,ibj->iaj", unitary, p).reshape(-1)


def _apply_single_qubit_to_density_matrix(rho, unitary, q, n_qubits):
    r = rho.reshape(2 ** q, 2, 2 ** (n_qubits - 1 - q), 2 ** q, 2, 2 ** (n_qubits - 1 - q))
    r = np.einsum("ab,ibjkcl,dc->iajkdl", unitary, r, unitary.conj())
    return r.reshape(2 ** n_qubits, 2 ** n_qubits)


def _phases_in_slot(active_evolutions, n_qubits, coupling_errors=None):
    total = np.zeros(2 ** n_qubits)
    for op, fraction in active_evolutions:
        total = total + fraction * op.phases
        if coupling_errors is not None and op in coupling_errors:
            total = total + fraction * coupling_errors[op]
    return total


def noiseless_output(protocol, n_qubits, coupling_errors=None):
    """Final state vector without decoherence, starting from |0>^N. coupling_errors (from draw_coupling_errors)
    adds coherent coupling errors."""
    slots, _ = schedule_as_soon_as_possible(protocol, n_qubits)
    psi = np.zeros(2 ** n_qubits, complex)
    psi[0] = 1
    for gates, active in slots:
        for g in gates:
            psi = _apply_single_qubit_to_vector(psi, g.unitary, g.qubit, n_qubits)
        if active:
            psi = psi * np.exp(-1j * _phases_in_slot(active, n_qubits, coupling_errors))
    return psi


def noisy_output(protocol, n_qubits, noise_model, kappa_tau0, substeps=4):
    """Final density matrix when every qubit decoheres under `noise_model` at kappa * tau0 = kappa_tau0 during the
    whole schedule (idle qubits included), starting from |0>^N."""
    slots, _ = schedule_as_soon_as_possible(protocol, n_qubits)
    rho = np.zeros((2 ** n_qubits, 2 ** n_qubits), complex)
    rho[0, 0] = 1
    noise_step = noise_channel(noise_model, n_qubits, kappa_tau0 / 2 / substeps) if kappa_tau0 > 0 else None
    for k, (gates, active) in enumerate(slots):
        for g in gates:
            rho = _apply_single_qubit_to_density_matrix(rho, g.unitary, g.qubit, n_qubits)
        if k == len(slots) - 1:                      # the last entry only carries the final single-qubit gates
            break
        phases = _phases_in_slot(active, n_qubits) / substeps
        half_step = np.exp(-0.5j * (phases[:, None] - phases[None, :]))
        for _ in range(substeps):
            rho = rho * half_step
            if noise_step is not None:
                rho = noise_step(rho)
            rho = rho * half_step
    return rho


def draw_coupling_errors(protocol, n_qubits, eps, rng, extra_pairs=()):
    """One random realisation of coherent coupling errors: an extra phase (pi/4) eps xi Z_a Z_b for every coupled
    pair of every diagonal evolution. extra_pairs (e.g. the uncoupled pairs of an analog evolution, to model
    crosstalk) are added to the first evolution. Returns {evolution: extra phase vector}."""
    z = basis_z_table(n_qubits)
    errors = {}
    first = True
    for op in protocol:
        if not isinstance(op, DiagonalEvolution) or not op.coupled_pairs:
            continue
        pairs = list(op.coupled_pairs) + (list(extra_pairs) if first else [])
        first = False
        errors[op] = sum((np.pi / 4) * eps * rng.standard_normal() * z[:, a] * z[:, b] for a, b in pairs)
    return errors


def count_interactions(protocol):
    """(number of two-body phases, number of native three-body gates)."""
    two_body = sum(len(op.coupled_pairs) for op in protocol if isinstance(op, DiagonalEvolution))
    three_body = sum(1 for op in protocol if isinstance(op, DiagonalEvolution) and len(op.qubits) == 3
                     and not op.coupled_pairs)
    return two_body, three_body


def integrated_width(protocol):
    """Integrated spectral width w of Table II: the sum over the diagonal evolutions of (E_max - E_min) x duration of
    the dimensionless Hamiltonian, in units of tau_0.

    A DiagonalEvolution stores its accumulated phases phi(x) = (pi/4) E(x) t, so (max - min) phi * 4/pi is the
    integrated width of that piece. Returns None for a protocol with a native three-body gate."""
    total = 0.0
    for op in protocol:
        if isinstance(op, DiagonalEvolution):
            if not op.coupled_pairs:          # native three-body gate: no two-body width
                return None
            total += (op.phases.max() - op.phases.min()) * 4 / np.pi
    return total
