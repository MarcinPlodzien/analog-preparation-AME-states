"""Fast checks of the core library and of the exact verifier (pytest, CPU only).

Covers: the loss L_AME vanishes on AME graph states; the closed-form gradient of L_AME equals automatic
differentiation (Appendix A); the fast tensor-network m_2 = Tr I^2 equals the dense echo-operator
value; m_2 = 64, m_4 = 160 of the fifteen-coupling non-stabilizer AME(4,4) state (Sec. III A); the exact
verifier of verify/stored_data/verify_exact_couplings.py; the standalone builder of verify/ agrees with ameq; grouped moments; the Ising AME(4,8) state (m_2 = 832).
Run from the repository root: python -m pytest -q tests
"""
import itertools
import os

os.environ["JAX_PLATFORMS"] = "cpu"          # CPU only; set before jax is imported (also done in conftest.py)

import jax  # noqa: E402
import jax.numpy as jnp
import numpy as np
import pytest

from ameq import data_io
from ameq.local_unitary_invariants import trace_I_squared, trace_I_squared_dense, trace_I_squared_grouped, trace_I_squared_grouped_fast, trace_I_power_dense
from ameq.loss import ame_loss, closed_form_loss_gradient, make_jax_ame_loss, ame_residual
from ameq.stabilizer_renyi_entropy import stabilizer_renyi_entropy
from ameq.states import CASAS2026_AME44_GRAPH_EDGES, graph_state, ising_evolution_state, z_products_table

import verify_all_states_from_scratch
import verify_exact_couplings


def test_loss_vanishes_on_graph_ame_states():
    for N, n, d, edges in [(8, 4, 4, CASAS2026_AME44_GRAPH_EDGES), (5, 5, 2, [(i, (i + 1) % 5) for i in range(5)])]:
        psi = graph_state(N, edges)
        assert ame_loss(psi, n, d) < 1e-14
        assert ame_residual(psi, n, d) < 1e-14
        assert float(make_jax_ame_loss(n, d)[0](jnp.asarray(psi))) < 1e-14
    assert ame_loss(ising_evolution_state(8, {}), 4, 4) == pytest.approx(1.0)        # product state: L = 1


def test_closed_form_gradient_equals_autodiff():
    N, n, d = 8, 4, 4
    pairs = list(itertools.combinations(range(N), 2))
    ZZ = jnp.asarray(z_products_table(N, pairs), jnp.float64)
    ame_loss_fn, _ = make_jax_ame_loss(n, d)
    couplings = np.random.default_rng(1).uniform(-2, 2, len(pairs))
    gradient_autodiff = np.asarray(jax.grad(lambda couplings: ame_loss_fn(jnp.exp(-1j * np.pi / 4 * (couplings @ ZZ)) / 16))(jnp.asarray(couplings)))
    gradient_closed_form = closed_form_loss_gradient(couplings, pairs, n, d, N)
    assert np.max(np.abs(gradient_autodiff - gradient_closed_form)) < 1e-12 * max(1, np.max(np.abs(gradient_autodiff)))


@pytest.mark.parametrize("d", [2, 3, 4])
def test_fast_invariant_equals_dense(d):
    rng = np.random.default_rng(d)
    for _ in range(3):
        psi = rng.normal(size=d ** 4) + 1j * rng.normal(size=d ** 4)
        psi /= np.linalg.norm(psi)
        fast = float(trace_I_squared(jnp.asarray(psi), d))
        assert fast == pytest.approx(float(trace_I_squared_dense(jnp.asarray(psi), d)), rel=1e-10)
        assert fast == pytest.approx(trace_I_power_dense(psi, d, 2), rel=1e-10)


def test_ame44_nonstabilizer_state_values():
    e = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    psi, n, d = data_io.build_state(e)
    assert ame_residual(psi, n, d) < 1e-14
    assert float(trace_I_squared(jnp.asarray(psi), d)) == pytest.approx(64, abs=1e-8)
    assert trace_I_power_dense(psi, d, 4) == pytest.approx(160, abs=1e-8)


def test_stabilizer_renyi_entropy_of_known_states():
    """The diagnostic M2 stored in the data files vanishes for a graph state and is positive for the state of Fig. 2."""
    assert stabilizer_renyi_entropy(graph_state(8, CASAS2026_AME44_GRAPH_EDGES))["M2"] == pytest.approx(0, abs=1e-10)
    e = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    assert stabilizer_renyi_entropy(data_io.build_state(e)[0])["M2"] > 1


def test_exact_verifier_nonstabilizer_passes_and_11_bond_graph_fails():
    e = data_io.load_data_file("ame44_nonstabilizer_couplings.json")["states"][0]
    four_j = verify_exact_couplings.four_times_couplings(e)
    assert verify_exact_couplings.is_exactly_ame(8, e["parties"], four_j)[0]
    unit_couplings = [c for c in e["couplings"] if abs(c[2]) == 1]
    assert len(unit_couplings) == 11
    eleven = verify_exact_couplings.four_times_couplings({"label": "eleven unit couplings", "couplings": unit_couplings})
    assert not verify_exact_couplings.is_exactly_ame(8, e["parties"], eleven)[0]
    assert verify_exact_couplings.four_times_couplings({"label": "off the grid", "couplings": [[0, 1, 0.2]]}) is None


def test_standalone_builder_agrees_with_ameq():
    """Every stored state, of every (n, d): the builder of verify/stored_data against ameq.data_io."""
    seen = set()
    for _, e in data_io.all_states():
        t, n, d = verify_all_states_from_scratch.build_party_tensor(e)
        psi, _, _ = data_io.build_state(e)
        assert np.abs(t.reshape(-1) - psi).max() < 1e-14
        seen.add((n, d))
    assert seen == {(4, 3), (5, 3), (6, 3), (4, 4), (5, 4), (6, 4), (4, 8), (5, 2), (6, 2)}


def test_grouped_invariant_fast_equals_dense_and_reduces_to_four_parties():
    rng = np.random.default_rng(3)
    psi = rng.normal(size=2 ** 6) + 1j * rng.normal(size=2 ** 6)
    psi /= np.linalg.norm(psi)
    for blocks in ([(0,), (1,), (2,), (3, 4, 5)], [(0, 1), (2,), (3, 4), (5,)]):
        assert trace_I_squared_grouped_fast(psi, [2] * 6, blocks) == pytest.approx(trace_I_squared_grouped(psi, [2] * 6, blocks), rel=1e-10)
    phi = rng.normal(size=81) + 1j * rng.normal(size=81)
    phi /= np.linalg.norm(phi)
    assert trace_I_squared_grouped(phi, [3] * 4, [(0,), (1,), (2,), (3,)]) == pytest.approx(trace_I_power_dense(phi, 3, 2), rel=1e-10)


def test_new_ame48_states_from_data():
    """The Ising AME(4,8) state of Fig. 5 (Sec. III B) and the state of the two-party Hamiltonian whose ZZ terms were
    its initial couplings are AME, with m_2 = 832 and 314; the non-stabilizer AME(4,8) state of Casas et al. (2026)
    has m_2 = 314 (Sec. III B)."""
    import json
    import os
    from verify_two_party_evolution import ame_residual, trace_I_squared, two_party_state
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    def load(name):
        with open(os.path.join(root, "data", name)) as f:
            return json.load(f)

    e = load("ame48_ising832.json")["states"][0]
    x = np.arange(4096); z = 1 - 2 * ((x[:, None] >> (11 - np.arange(12))) & 1)
    psi = np.exp(-1j * np.pi / 4 * sum(J * z[:, i] * z[:, j] for i, j, J in e["couplings"])) / 64
    assert ame_residual(psi) < 1e-12 and abs(trace_I_squared(psi) - 832) < 1e-6
    psi, hermiticity_error, _ = two_party_state(load("ame48_two_qudit_hamiltonian.json"))
    assert hermiticity_error < 1e-12 and ame_residual(psi) < 1e-6 and abs(trace_I_squared(psi) - 314) < 1e-6
    from ameq.states import ame48_nonstabilizer_state
    psi = ame48_nonstabilizer_state()
    assert ame_residual(psi) < 1e-12 and abs(trace_I_squared(psi) - 314) < 1e-6
