"""Replay the three preparations of the Latin-square AME(4,6) state (Appendices F 2, F 3 of the paper) and check the
numbers of evolutions, the overlap with the target, the balanced reductions and the population outside the code."""

from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/ame46_latin_square"
sys.path.insert(0, str(SCRIPTS))

from replay_ame46_protocols import replay_all


@pytest.fixture(scope="module")
def routes():
    """Replay of the three stored sequences, shared by the tests."""
    return replay_all()


@pytest.mark.parametrize("route,counts,area", [
    ("six_level_qudit", (1, 16, 510), 3.3970007356474645),
    ("separate_qubit_qutrit", (1, 48, 49), 2.39583001329),
    ("qubits_only", (2, 195, 881), 10.430574953689648),
])
def test_ame46_sequence(routes, route, counts, area):
    """Numbers of evolutions and drive operations, largest integrated coupling, overlap, AME cuts and leakage."""
    actual = routes[route]
    assert (actual["pair_evolutions"], actual["ab_evolutions"], actual["ab_drives"]) == counts
    assert actual["peak_ab_coupling"] == pytest.approx(area, abs=1e-10, rel=0)
    assert actual["target_overlap"] == pytest.approx(1, abs=1e-12, rel=0)
    assert actual["unitary_entry_error"] < 1e-12
    assert actual["state_entry_error"] < 1e-12
    assert actual["ame_cut_error"] < 1e-12
    assert actual["state_leakage_probability"] < 1e-24
    if route == "qubits_only":
        assert actual["worst_case_code_leakage_probability"] < 1e-24
