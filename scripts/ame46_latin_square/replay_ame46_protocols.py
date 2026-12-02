"""Rebuild the three preparations of the Latin-square AME(4,6) state (Appendices F 2 and F 3 of the paper).

The three implementations are the six-level qudit (K = 16 coupling evolutions), the qubit and qutrit (K = 48) and
three qubits per party (195 evolutions on A and B after two for the Bell pairs, 197 in all). Each record gives
integrated drive and coupling strengths in units hbar = 1. The replay forms the local propagators with SciPy expm
and applies each diagonal coupling evolution through its computational-basis energies. It checks U96 up to a global
phase, the state made with the prepared Bell pairs, the balanced reductions, and the population outside the qubit
code, and prints the evolution counts quoted in Appendix F 2.

Run: python scripts/ame46_latin_square/replay_ame46_protocols.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from latin46_state import latin46


DATA = Path(__file__).resolve().parents[2] / "data/derived/ame46_latin_square"
CODE = np.array([0, 1, 2, 4, 5, 6])
CUTS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def read_record(directory, name):
    """Return the area record stored in directory/name."""
    return json.loads((directory / name).read_text())


def qutrit_generators():
    """Return lambda_1 through lambda_8 in the drive convention."""
    identity = np.eye(3)
    edges = [np.outer(identity[i], identity[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    symmetric = [edge + edge.T for edge in edges]
    antisymmetric = [-1j * (edge - edge.T) for edge in edges]
    return np.array([symmetric[0], antisymmetric[0], np.diag([1, -1, 0]),
                     symmetric[1], antisymmetric[1], symmetric[2], antisymmetric[2],
                     np.diag([1, 1, -2]) / np.sqrt(3)])


def tensor_product(matrices):
    """Return the product on the ordered tensor factors."""
    operator = np.ones((1, 1), dtype=complex)
    for matrix in matrices:
        operator = np.kron(operator, matrix)
    return operator


def qudit_rotation(record):
    """Replay the six level phases and the adjacent two-level rotations."""
    rotation = np.diag(np.exp(1j * np.asarray(record["phase_shifts"])))
    for step in record["two_level_rotations"]:
        i, j = step["levels"]
        generator = np.zeros((6, 6), dtype=complex)
        generator[j, i] = step["area"] * np.exp(1j * step["phase"])
        generator[i, j] = generator[j, i].conjugate()
        rotation = expm(-1j * generator) @ rotation
    return rotation


def replay_qudit(record):
    """Rebuild U on A,B for the six-level qudit sequence."""
    x, y = np.repeat([0, 1], 3), np.tile(np.arange(3), 2)
    z = 1 - 2 * x
    diagonal = {"Z": z, "n": y, "n^2": y**2, "Zn": z * y, "Zn^2": z * y**2}
    unitary = np.eye(36, dtype=complex)
    for layer, rotations in enumerate(record["rotations"]):
        unitary = tensor_product(qudit_rotation(rotation) for rotation in rotations) @ unitary
        if layer < record["K"]:
            energies = np.zeros(36)
            for name, area in record["evolutions"][layer].items():
                left, right = (item.rsplit("_", 1)[0] for item in name.split())
                energies += area * np.kron(diagonal[left], diagonal[right])
            unitary = np.exp(-1j * energies)[:, None] * unitary
    return unitary


def replay_strict(record):
    """Rebuild U on A,B for separate qubit and qutrit sites."""
    qutrit = qutrit_generators()
    qa, ta, qb, tb = np.indices((2, 3, 2, 3)).reshape(4, 36)
    diagonal = {"ZA": 1 - 2 * qa, "nA": ta, "nA2": ta**2,
                "ZB": 1 - 2 * qb, "nB": tb, "nB2": tb**2}
    unitary = np.eye(36, dtype=complex)
    bases = (PAULI, qutrit, PAULI, qutrit)
    for layer, fields in enumerate(record["drive_areas"]):
        areas = np.split(fields, (3, 11, 14))
        drives = (expm(-1j * np.einsum("i,ijk->jk", area, basis))
                  for area, basis in zip(areas, bases, strict=True))
        unitary = tensor_product(drives) @ unitary
        if layer < record["K"]:
            energies = sum(area * diagonal[left] * diagonal[right]
                           for (left, right), area in zip(record["coupling_operators"],
                                                          record["coupling_areas"][layer], strict=True))
            unitary = np.exp(-1j * energies)[:, None] * unitary
    return unitary


def replay_qubits(record):
    """Rebuild a six-qubit propagator from drive or Ising layers."""
    z = 1 - 2 * ((np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1)
    unitary = np.eye(64, dtype=complex)
    for entry in record["layers"]:
        if "drives" in entry:
            factors = [np.eye(2)] * 6
            for qubit, x, y, z_area in entry["drives"]:
                factors[qubit] = expm(-1j * np.einsum("i,ijk->jk", (x, y, z_area), PAULI))
            unitary = tensor_product(factors) @ unitary
        else:
            energies = sum(area * z[:, first] * z[:, second]
                           for first, second, area in entry["zz"])
            unitary = np.exp(-1j * energies)[:, None] * unitary
    return unitary


def mixed_bell_pairs(record):
    """Replay the common pair evolution and both partner basis corrections."""
    z, n = np.repeat([1, -1], 3), np.tile(np.arange(3), 2)
    areas = record["coupling_areas"]
    pair = np.exp(-1j * (areas["ZZ"] * np.outer(z, z) + areas["nn"] * np.outer(n, n))) / 6
    qudit_correction = qudit_rotation(record["six_level_partner_correction"])
    fields = record["split_site_partner_correction"]
    qubit_correction = expm(-1j * np.einsum("i,ijk->jk", fields["pauli_areas"], PAULI))
    qutrit_correction = expm(-1j * np.einsum("i,ijk->jk", fields["gell_mann_areas"], qutrit_generators()))
    return pair @ qudit_correction.T, pair @ np.kron(qubit_correction, qutrit_correction).T


def phase_error(actual, target):
    """Return maximum entry error after removing the target-relative phase."""
    phase = np.angle(np.vdot(target, actual))
    return float(np.max(np.abs(actual - np.exp(1j * phase) * target)))


def state_checks(unitary, pair, encoding):
    """Apply the physical propagator to two pairs and measure the three cuts."""
    dim = len(pair)
    tensor = np.einsum("abij,ic,jd->abcd", unitary.reshape((dim,) * 4), pair, pair, optimize=True)
    logical = tensor[np.ix_(*([encoding] * 4))]
    residual = max(
        np.max(np.abs(marginal @ marginal.conj().T - np.eye(36) / 36))
        for order in CUTS
        for marginal in (logical.transpose(order).reshape(36, 36),)
    )
    leakage = tensor.copy()
    leakage[np.ix_(*([encoding] * 4))] = 0
    return {
        "target_overlap": float(abs(np.vdot(latin46(), logical))),
        "state_entry_error": phase_error(logical, latin46()),
        "ame_cut_error": float(residual),
        "state_leakage_probability": float(np.linalg.norm(leakage)**2),
    }


def replay_all(directory=DATA):
    """Return evolution counts, largest coupling strengths and endpoint checks for all implementations."""
    qudit = read_record(directory, "qudit_K16_sequence.json")
    strict = read_record(directory, "strict_K48_damped_polished.json")
    qubits = read_record(directory, "qubit_U96_from_strict_K48.json")
    bell = read_record(directory, "qubit_bell_exact_K2.json")
    qubit_u96 = replay_qubits(qubits)
    qudit_pair, strict_pair = mixed_bell_pairs(read_record(directory, "mixed_bell_sequence.json"))
    qubit_pair = replay_qubits(bell)[:, 0].reshape(8, 8)
    target_u96 = 6 * latin46().reshape(36, 36)
    qudit_u96, strict_u96 = replay_qudit(qudit), replay_strict(strict)
    indices = (8 * CODE[:, None] + CODE[None, :]).ravel()
    unused = np.setdiff1d(np.arange(64), indices)
    result = {}
    for label, unitary, pair, encoding in (
        ("six_level_qudit", qudit_u96, qudit_pair, np.arange(6)),
        ("separate_qubit_qutrit", strict_u96, strict_pair, np.arange(6)),
        ("qubits_only", qubit_u96, qubit_pair, CODE),
    ):
        code_indices = indices if label == "qubits_only" else np.arange(36)
        result[label] = state_checks(unitary, pair, encoding)
        result[label]["unitary_entry_error"] = phase_error(
            unitary[np.ix_(code_indices, code_indices)], target_u96)
    result["six_level_qudit"].update(
        pair_evolutions=1, ab_evolutions=len(qudit["evolutions"]),
        ab_drives=sum(len(rotation["two_level_rotations"]) for layer in qudit["rotations"] for rotation in layer),
        peak_ab_coupling=float(max(abs(area) for layer in qudit["evolutions"] for area in layer.values())),
    )
    result["separate_qubit_qutrit"].update(
        pair_evolutions=1, ab_evolutions=len(strict["coupling_areas"]),
        ab_drives=len(strict["drive_areas"]),
        peak_ab_coupling=float(np.max(np.abs(strict["coupling_areas"]))),
    )
    result["qubits_only"].update(
        pair_evolutions=sum("zz" in entry for entry in bell["layers"]),
        ab_evolutions=sum("zz" in entry for entry in qubits["layers"]),
        ab_drives=sum("drives" in entry for entry in qubits["layers"]),
        peak_ab_coupling=max(abs(area) for entry in qubits["layers"]
                             for _, _, area in entry.get("zz", ())),
        worst_case_code_leakage_probability=float(np.linalg.norm(
            qubit_u96[np.ix_(unused, indices)], ord=2)**2),
    )
    return result


def main():
    """Print a JSON report of the replays with the evolution counts of Appendix F 2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps(replay_all(args.data), indent=2))


if __name__ == "__main__":
    main()
