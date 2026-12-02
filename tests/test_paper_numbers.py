"""Key numbers of the paper recomputed from the data in data/ with ameq.

Table IV: AME property and norms of all fourteen rows; Eq. (24) and Sec. III A: (m_2, m_4) = (64, 160) for the state
of Fig. 2, (208, 256) for the Latin-square state of Fig. 4, 256 for the graph states, 192 for the family at
J_25 = 1/2, Eq. (29) along the family; Sec. III B: m_2 = 832 for the state of Fig. 5; Table II: phases, durations and
widths of the five protocols; Appendix F 2: m_2 = 108 of the AME(4,6) state.
"""
import os
import sys

import numpy as np
import pytest

from ameq import analog_vs_gates as avg
from ameq.local_unitary_invariants import grouped_moments
from ameq.loss import ame_residual
from ameq.paper_states import final_state, table_iv_states

ROWS = {row["label"]: row for row in table_iv_states()}
ORDERS = {"AB|CD": (0, 1, 2, 3), "AC|BD": (0, 2, 1, 3), "AD|BC": (0, 3, 1, 2)}


def moments(psi, d, order=(0, 1, 2, 3), powers=(2, 4)):
    return grouped_moments(np.asarray(psi).reshape((d,) * 4).transpose(order).reshape(-1), (d, d, d, d), powers)


@pytest.mark.parametrize("label", list(ROWS))
def test_table_IV_row_is_AME_and_norm(label):
    row = ROWS[label]
    assert ame_residual(final_state(row), row["n"], row["d"]) < 1e-10
    rng = np.random.default_rng(3)
    if row["free"]:
        free = {p: rng.uniform(-1, 1) for p in row["free"]}
        assert ame_residual(final_state(row, free), row["n"], row["d"]) < 1e-10
    norm = np.sqrt(sum(v * v for v in row["couplings"].values())) * (2 / 3 if row["d"] == 3 else 1)
    assert norm == pytest.approx(row["norm_paper"], abs=0.005)


@pytest.mark.parametrize("label,m2,m4", [("AME(4,4), Fig. 2", 64, 160), ("AME(4,4), Latin square, Fig. 4", 208, 256),
                                         ("AME(4,4) ring graph", 256, 256), ("AME(4,4), family, Fig. 3", 256, 256)])
def test_ame44_moments_all_pairings(label, m2, m4):
    psi = final_state(ROWS[label])
    for order in ORDERS.values():
        m = moments(psi, 4, order)
        assert m[2].real == pytest.approx(m2, abs=1e-8)
        assert m[4].real == pytest.approx(m4, abs=1e-8)


def test_family_curve_eq_29():
    row = ROWS["AME(4,4), family, Fig. 3"]
    for J in (0.5, 1 / 3, -0.2, 0.71):
        m = moments(final_state(row, {row["free"][0]: J}), 4)
        assert m[2].real == pytest.approx(256 - 64 * np.sin(np.pi * J) ** 2, abs=1e-8)
        assert m[4].real == pytest.approx(256 - 64 * np.sin(2 * np.pi * J) ** 2, abs=1e-8)


def test_ame48_fig5_m2_832():
    m = moments(final_state(ROWS["AME(4,8), Fig. 5"]), 8, powers=(2,))
    assert m[2].real == pytest.approx(832, abs=1e-6)


def test_table_II_protocols():
    row = ROWS["AME(4,4), Fig. 2"]
    couplings, n = row["couplings"], 8
    budget = avg.largest_coupling_sum_per_qubit(n, couplings)
    order = [(0, 7), (2, 4), (3, 6), (0, 5), (1, 3), (3, 5), (2, 5), (0, 6), (4, 7), (3, 7), (4, 6), (0, 3), (2, 6), (5, 7), (1, 4)]
    expected = [(avg.analog_protocol(n, couplings), (15, 0), 1, 18), (avg.analog_protocol(n, couplings, budget), (15, 0), 4, 18),
                (avg.gate_protocol_same_couplings(n, couplings, order), (15, 0), 4, 26),
                (avg.casas_fig12_circuit(n), (23, 0), 14, 44), (avg.casas_fig12_circuit(n, "native"), (11, 2), 5.5, None)]
    for protocol, phases, duration, width in expected:
        assert tuple(avg.count_interactions(protocol)[:2]) == phases
        assert avg.schedule_as_soon_as_possible(protocol, n)[1] == pytest.approx(duration)
        w = avg.integrated_width(protocol)
        assert (w is None) if width is None else (w == pytest.approx(width))


def test_ame46_m2_108():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ame46_latin_square"))
    from latin46_state import latin46
    psi = np.asarray(latin46()).reshape(-1)
    assert moments(psi, 6, powers=(2,))[2].real == pytest.approx(108, abs=1e-8)
