"""Fast checks of the parts of ameq used for Secs. III F, III G and IV and for Eq. (27) (pytest).

Noise channels of Table I (trace preservation, single-qubit decay laws, the exact dephasing formula of Sec. III G);
logarithmic negativity of known states (Eq. (41)); the overlap maximised over single-party unitaries, Eq. (27), on a
state with a known partner; the gate circuits of Appendix C (unitarity, numbers of gates, output state); the qudit
state builder of Eq. (32); the Table IV readers of ameq and of scripts/; the stored summary of the simulations of
Sec. IV (numbers that the default checks do not recompute).
"""
import json
import os
import sys

import numpy as np
import pytest
from scipy.linalg import expm

from ameq import analog_vs_gates as avg
from ameq import casas2026_circuits as circuits
from ameq import data_io
from ameq import noise_model_registry as noise
from ameq.local_unitary_fidelity import haar_unitary, local_unitary_fidelity
from ameq.loss import ame_residual
from ameq.paper_states import COUPLING_TOL, exact_couplings, final_state, table_iv_states
from ameq.states import ame44_nonstabilizer_state, density_density_phase_tables, ising_energies, qudit_phase_state

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
TABLE_I = ["dephasing", "depolarizing", "amplitude damping", "bit flip", "collective dephasing"]
PLUS = np.full((2, 2), 0.5, complex)
ONE = np.diag([0.0, 1.0]).astype(complex)


def random_density_matrix(n_qubits, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2 ** n_qubits,) * 2) + 1j * rng.normal(size=(2 ** n_qubits,) * 2)
    rho = a @ a.conj().T
    return rho / np.trace(rho)


@pytest.mark.parametrize("model", TABLE_I)
def test_noise_channel_preserves_trace_hermiticity_and_positivity(model):
    rho = random_density_matrix(3, 1)
    out = noise.noise_channel(model, 3, 0.37)(rho)
    assert np.trace(out) == pytest.approx(1, abs=1e-13)
    assert np.abs(out - out.conj().T).max() < 1e-13
    assert np.linalg.eigvalsh(out).min() > -1e-13


def test_single_qubit_decay_laws_of_table_I():
    """kappa is the decay rate of the coherence (dephasing, collective dephasing), of the excited population
    (amplitude damping) and of the Bloch vector (depolarizing; y and z components for the bit flip)."""
    t = 0.37
    decay = np.exp(-t)
    assert noise.noise_channel("dephasing", 1, t)(PLUS)[0, 1] == pytest.approx(0.5 * decay, abs=1e-14)
    assert noise.noise_channel("collective dephasing", 1, t)(PLUS)[0, 1] == pytest.approx(0.5 * decay, abs=1e-14)
    damped = noise.noise_channel("amplitude damping", 1, t)
    assert damped(ONE)[1, 1] == pytest.approx(decay, abs=1e-14)
    assert damped(PLUS)[0, 1] == pytest.approx(0.5 * np.exp(-t / 2), abs=1e-14)
    assert noise.noise_channel("depolarizing", 1, t)(PLUS)[0, 1] == pytest.approx(0.5 * decay, abs=1e-14)
    assert noise.noise_channel("depolarizing", 1, t)(ONE)[1, 1] == pytest.approx(0.5 + 0.5 * decay, abs=1e-14)
    flipped = noise.noise_channel("bit flip", 1, t)
    assert flipped(ONE)[1, 1] == pytest.approx(0.5 + 0.5 * decay, abs=1e-14)
    assert flipped(PLUS)[0, 1] == pytest.approx(0.5, abs=1e-14)             # the x component does not decay


@pytest.mark.parametrize("model", ["depolarizing", "amplitude damping", "bit flip"])
def test_two_qubit_channel_equals_liouvillian_exponential(model):
    """The channel on two qubits against the exponential of the 16 x 16 Liouvillian built from the jump operators."""
    jumps = noise.NOISE_MODELS[model]["jumps"]
    identity = np.eye(2)
    liouvillian = np.zeros((16, 16), complex)
    for g, L in jumps:
        for full in (np.kron(L, identity), np.kron(identity, L)):
            LdL = full.conj().T @ full
            liouvillian += g * (np.kron(full, full.conj()) - 0.5 * np.kron(LdL, np.eye(4)) - 0.5 * np.kron(np.eye(4), LdL.T))
    rho = random_density_matrix(2, 2)
    expected = (expm(0.3 * liouvillian) @ rho.reshape(-1)).reshape(4, 4)
    assert np.abs(noise.noise_channel(model, 2, 0.3)(rho) - expected).max() < 1e-13


def test_dephased_analog_evolution_follows_the_exact_formula():
    """Sec. III G: F = [(1 + e^{-kappa tau_0})/2]^N for any couplings, here on four qubits."""
    energies = ising_energies(4, {(0, 1): 1.0, (1, 2): -0.5, (0, 3): 0.25, (2, 3): 1.0})
    for kappa in (1e-3, 0.2):
        rho, psi = noise.noisy_analog_evolution(4, energies, "dephasing", kappa)
        assert np.real(psi.conj() @ rho @ psi) == pytest.approx(((1 + np.exp(-kappa)) / 2) ** 4, abs=1e-13)
    rho, psi = noise.noisy_analog_evolution(4, energies, "amplitude damping", 0.0)
    assert np.real(psi.conj() @ rho @ psi) == pytest.approx(1, abs=1e-13)


def test_log_negativity_of_known_states():
    """E_N = 1 for a Bell pair, 0 for a product state, and 4 across every balanced cut of the AME(4,4) state of
    Fig. 2, i.e. the negativity (2^{E_N} - 1)/2 = 15/2 of Sec. III G."""
    bell = np.zeros(4)
    bell[[0, 3]] = 1 / np.sqrt(2)
    assert noise.log_negativity(np.outer(bell, bell), 2, (0,)) == pytest.approx(1, abs=1e-12)
    assert noise.log_negativity(np.kron(PLUS, ONE), 2, (0,)) == pytest.approx(0, abs=1e-12)
    psi = final_state(table_iv_states()[0])
    rho = np.outer(psi, psi.conj())
    for qubits in noise.AME44_CUT_QUBITS.values():
        assert (2 ** noise.log_negativity(rho, 8, qubits) - 1) / 2 == pytest.approx(7.5, abs=1e-9)


def test_maximised_overlap_finds_a_known_local_unitary_partner():
    """Eq. (27): a state rotated by Haar-random single-party unitaries has maximised overlap one with the original,
    and the overlap without the maximisation is small."""
    rng = np.random.default_rng(11)
    psi = final_state(table_iv_states()[0]).reshape((4,) * 4)
    phi = psi
    for party in range(4):
        phi = np.moveaxis(np.tensordot(haar_unitary(4, rng), phi, axes=([1], [party])), 0, party)
    assert abs(np.vdot(phi, psi)) ** 2 < 0.5
    best, unitaries = local_unitary_fidelity(psi.reshape(-1), phi.reshape(-1), 4, 4, restarts=100, stop_at=1 - 1e-12)
    assert best == pytest.approx(1, abs=1e-9)
    assert max(np.abs(u @ u.conj().T - np.eye(4)).max() for u in unitaries) < 1e-12


def test_gate_circuits_of_appendix_C():
    """Both gate lists: every operator unitary, 4 CNOT + 4 or 2 CZ + 2 controlled-phase + 2 CCZ, and an output that is
    AME and equal, up to single-qubit unitaries, to the state of Eq. (25)."""
    target = ame44_nonstabilizer_state()
    for gates, two_qubit in ((circuits.casas_fig12_native_gates(), 11), (circuits.casas_fig5_native_gates(), 11)):
        for _, operator, _ in gates:
            assert np.abs(operator @ operator.conj().T - np.eye(256)).max() < 1e-12
        assert sum(len(qubits) == 2 for qubits, _, _ in gates) == two_qubit
        assert sum(len(qubits) == 3 for qubits, _, _ in gates) == 2
        output = circuits.ideal_output(gates)
        assert ame_residual(output, 4, 4) < 1e-12
        best, _ = local_unitary_fidelity(output, target, 4, 4, restarts=200, stop_at=1 - 1e-12)
        assert best == pytest.approx(1, abs=1e-9)


def test_protocols_of_table_II_prepare_the_reference_states():
    """The scheduled protocols of ameq.analog_vs_gates reproduce the state of Fig. 2 (analog and gate versions) and
    the output of the independent gate list (circuit C, compiled and with native controlled-controlled-Z gates)."""
    row = table_iv_states()[0]
    couplings = row["couplings"]
    reference = final_state(row)
    order, _, _ = avg.shortest_gate_order(8, couplings)
    budget = avg.largest_coupling_sum_per_qubit(8, couplings)
    for protocol in (avg.analog_protocol(8, couplings), avg.analog_protocol(8, couplings, budget),
                     avg.gate_protocol_same_couplings(8, couplings, order)):
        assert abs(np.vdot(reference, avg.noiseless_output(protocol, 8))) ** 2 == pytest.approx(1, abs=1e-10)
    circuit_output = circuits.ideal_output(circuits.casas_fig12_native_gates())
    for ccz in ("compiled", "native"):
        output = avg.noiseless_output(avg.casas_fig12_circuit(8, ccz), 8)
        assert abs(np.vdot(circuit_output, output)) ** 2 == pytest.approx(1, abs=1e-10)
    rho = avg.noisy_output(avg.analog_protocol(8, couplings), 8, "dephasing", 2e-3)
    assert np.real(reference.conj() @ rho @ reference) == pytest.approx(((1 + np.exp(-2e-3)) / 2) ** 8, abs=1e-12)


def test_qudit_builder_gives_the_qutrit_states_of_table_IV():
    """Eq. (32): amplitudes 3^{-n/2} exp(-i (2 pi/3) sum K_ij x_i x_j); AME(3,3) from K_12 = K_23 = 1."""
    unit = 2 * np.pi / 3
    psi = qudit_phase_state(3, 3, density_density_phase_tables(3, {(0, 1): unit, (1, 2): unit}))
    x = np.indices((3,) * 3).reshape(3, -1)
    assert np.abs(psi - np.exp(-1j * unit * (x[0] * x[1] + x[1] * x[2])) / 3 ** 1.5).max() < 1e-14
    assert ame_residual(psi, 3, 3) < 1e-12
    for entry in data_io.load_data_file("qutrits_density_density.json")["states"]:
        state, n, d = data_io.build_state(entry)
        assert d == 3 and ame_residual(state, n, d) < 1e-6


def test_table_IV_readers_agree_and_reject_wrong_couplings():
    """scripts/_paper_states.py returns the couplings of ameq.paper_states; a stored coupling off the values of
    Table IV by more than COUPLING_TOL is an error."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from _paper_states import table_states
    for row, script_row in zip(table_iv_states(), table_states(), strict=True):
        assert script_row["fixed"] == row["couplings"] and script_row["free"] == row["free"]
        assert script_row["n"] == row["n_sites"] and script_row["m"] == row["sites_per_party"]
    exact = exact_couplings({(0, 2): 1.0 - 0.5 * COUPLING_TOL, (1, 3): -0.5, (0, 1): 0.3}, 2, 2.0, (1, -1, 0.5, -0.5))
    assert exact == ({(0, 2): 1.0, (1, 3): -0.5}, [])
    with pytest.raises(ValueError):
        exact_couplings({(0, 2): 1.0 - 5e-4}, 2, 2.0, (1, -1, 0.5, -0.5))
    with pytest.raises(ValueError):
        exact_couplings({(0, 2): 1.0}, 2, 2.0, (1, -1), free=[(1, 3)])


def test_stored_summary_of_section_IV():
    """Numbers of Sec. IV that the default checks read from data/derived/analog_vs_gates/summary.json and do not
    recompute: the two schedules of duration 4 tau_0 tolerate about four times less noise than the analog
    evolution, and Eq. (37) describes the compiled circuit C (ratio of the simulated mean infidelity to Eq. (37))."""
    with open(os.path.join(ROOT, "data", "derived", "analog_vs_gates", "summary.json")) as f:
        stored = json.load(f)["states"]["ame44_nonstabilizer"]
    for model in TABLE_I:
        ratios = stored["decoherence"][model]["infidelity_relative_to_analog_at_weakest_noise"]
        for schedule in ("analog_per_qubit_budget", "gates_same_couplings"):
            assert 3.5 < ratios[schedule] < 5.0
    assert stored["coupling_errors"]["casas_fig12_compiled"] == pytest.approx(1, abs=0.05)
    assert stored["coupling_errors"]["analog"] == pytest.approx(1, abs=0.05)


def test_every_script_with_a_main_guard_imports():
    """Each script of scripts/ and verify/ that is protected by `if __name__ == "__main__"` is executed up to that
    guard, which runs all its imports and its module-level definitions (a wrong import path fails here)."""
    import glob
    import runpy
    scripts = sorted(glob.glob(os.path.join(ROOT, "scripts", "**", "*.py"), recursive=True)
                     + glob.glob(os.path.join(ROOT, "verify", "**", "*.py"), recursive=True))
    guarded = []
    for path in scripts:
        with open(path) as f:
            if '__name__ == "__main__"' in f.read():
                guarded.append(path)
    assert len(guarded) >= 30
    helper_folders = (os.path.join(ROOT, "scripts"), os.path.join(ROOT, "verify"))
    for path in guarded:
        argv, search_path = sys.argv[:], sys.path[:]
        # every script must find its helper modules through its own path set-up: drop the folders that the test
        # configuration added and forget helper modules imported earlier
        for name, module in list(sys.modules.items()):
            if str(getattr(module, "__file__", "") or "").startswith(helper_folders):
                del sys.modules[name]
        try:
            sys.argv = [path]
            sys.path[:] = [os.path.dirname(path)] + [p for p in search_path if not p.startswith(helper_folders)]
            runpy.run_path(path, run_name="imported_by_the_test")
        finally:
            sys.argv, sys.path[:] = argv, search_path


def test_couplings_equal_the_transcribed_table_IV_pair_by_pair():
    """The couplings returned by ameq.paper_states equal, pair by pair and with their signs, the table transcribed
    from the paper in verify/from_scratch/common.py (a unit coupling stored with the wrong sign gives a locally
    equivalent state, so only this comparison detects it), and the tabulated couplings give AME states."""
    from ameq.loss import ame_loss
    sys.path.insert(0, os.path.join(ROOT, "verify", "from_scratch"))
    from common import PAPER_TABLE_IV
    rows = table_iv_states()
    assert len(rows) == len(PAPER_TABLE_IV) == 14
    for row, (label, n, d, norm, groups, free) in zip(rows, PAPER_TABLE_IV):
        tabulated = {(i - 1, j - 1): float(value) for value, pairs in groups.items() for i, j in pairs}
        assert (row["n"], row["d"]) == (n, d), label
        assert row["couplings"] == tabulated, label
        assert row["free"] == sorted((i - 1, j - 1) for i, j in free), label
        assert row["norm_paper"] == norm, label
        state = final_state(dict(row, couplings=tabulated))
        assert ame_loss(state, n, d) < 1e-12, label

