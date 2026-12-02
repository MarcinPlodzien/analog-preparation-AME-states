"""Encode each qutrit of the two-site U96 sequence in two qubits (Appendix F 3 of the paper).

The qutrit basis 00, 01, 10 is ordered 01, 00, 10 for adjacent Givens
rotations. Those adjacent states differ in one bit, so each rotation
uses one controlled single-bit drive with one Ising evolution. The
diagonal operators Z, n, n² in the strict protocol are affine in the
encoded Z operators, including a fixed extension on the unused bit
pattern. Thus each diagonal coupling evolution maps to one Ising evolution and
local Z fields. The two qutrit rotations run in parallel.

Run: python compile_strict_to_qubits.py <strict_K48_damped_polished.json> <output.json>
The output uses the drive/Ising record format of compile_qubit_U96.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from compile_qubit_U96 import CODE, QUBITS, Sequence, bit
from polish_strict_U96 import generators


GRAY_ORDER = (1, 0, 2)


def conditional_rotation(sequence, offset, lower, upper, area, phase):
    """Rotate two neighboring Gray-ordered states, using one ZZ evolution."""
    if lower ^ upper not in (1, 2):
        raise ValueError("the two codewords must differ in one bit")
    target = 0 if lower ^ upper == 2 else 1
    control = 1 - target
    if bit(lower, target, 2):
        phase = -phase
    sign = (-1) ** bit(lower, control, 2)
    target += offset
    control += offset
    sequence.drive(target, z=-phase / 2)
    sequence.drive(target, y=-np.pi / 4)
    sequence.drive(target, z=area / 2)
    sequence.z_product([control, target], sign * area / 2)
    sequence.drive(target, y=np.pi / 4)
    sequence.drive(target, z=phase / 2)


def qutrit_rotation(matrix, offset):
    """Decompose the qutrit unitary into a diagonal and three Givens rotations."""
    work = matrix[np.ix_(GRAY_ORDER, GRAY_ORDER)].copy()
    rotations = []
    for row, column in ((2, 0), (1, 0), (2, 1)):
        top, bottom = work[row - 1:row + 1, column]
        phase = np.angle(bottom) - np.angle(top)
        area = np.arctan2(abs(bottom), abs(top))
        cosine = np.cos(area)
        sine = np.exp(1j * phase) * np.sin(area)
        givens = np.array([[cosine, sine.conjugate()], [-sine, cosine]])
        work[row - 1:row + 1] = givens @ work[row - 1:row + 1]
        rotations.append((GRAY_ORDER[row - 1], GRAY_ORDER[row], area, phase + np.pi / 2))
    phases = np.empty(3)
    phases[list(GRAY_ORDER)] = np.angle(np.diag(work))
    sequence = Sequence()
    sequence.layers.append({"drives": [
        [offset, 0, 0, (phases[2] - phases[0]) / 2],
        [offset + 1, 0, 0, (phases[1] - phases[0]) / 2],
    ]})
    for lower, upper, area, phase in reversed(rotations):
        conditional_rotation(sequence, offset, lower, upper, area, phase)
    return sequence.layers


def parallel_rotations(left, right):
    """Combine disjoint two-qubit rotations in a common schedule."""
    combined = []
    for a, b in zip(left, right, strict=True):
        kind, = a
        combined.append({kind: a[kind] + b[kind]})
    return combined


def compile_protocol(record):
    """Translate the drive and coupling strengths to six-qubit drive and Ising records."""
    sequence = Sequence()
    gell_mann = generators()[1]
    states = np.arange(2**QUBITS)
    q_a, a_high, a_low, q_b, b_high, b_low = (
        (states >> shift) & 1 for shift in range(QUBITS - 1, -1, -1)
    )
    diagonal = {
        "ZA": 1 - 2 * q_a, "ZB": 1 - 2 * q_b,
        "nA": 2 * a_high + a_low, "nB": 2 * b_high + b_low,
        "nA2": 4 * a_high + a_low, "nB2": 4 * b_high + b_low,
    }
    for layer, fields in enumerate(record["drive_areas"]):
        q_a, t_a, q_b, t_b = np.split(fields, (3, 11, 14))
        sequence.layers.append({"drives": [[0, *q_a], [3, *q_b]]})
        rot_a = expm(-1j * np.einsum("i,ijk->jk", t_a, gell_mann))
        rot_b = expm(-1j * np.einsum("i,ijk->jk", t_b, gell_mann))
        sequence.layers.extend(parallel_rotations(qutrit_rotation(rot_a, 1),
                                                  qutrit_rotation(rot_b, 4)))
        if layer < record["K"]:
            energies = sum(
                area * diagonal[left] * diagonal[right]
                for area, (left, right) in zip(record["coupling_areas"][layer],
                                               record["coupling_operators"], strict=True)
            )
            sequence.diagonal(list(range(QUBITS)), energies, max_order=2)
    return sequence.layers


def main():
    """Compile and save a new six-qubit drive and Ising record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strict_sequence", type=Path)
    parser.add_argument("qubit_sequence", type=Path)
    args = parser.parse_args()
    record = json.loads(args.strict_sequence.read_text())
    layers = compile_protocol(record)
    evolutions = sum("zz" in entry for entry in layers)
    output = {
        "source": args.strict_sequence.name,
        "encoding": CODE,
        "evolution_count": evolutions,
        "drive_layer_count": len(layers) - evolutions,
        "layers": layers,
    }
    with args.qubit_sequence.open("x") as destination:
        json.dump(output, destination, separators=(",", ":"))
    print(f"{evolutions} Ising evolutions, {len(layers) - evolutions} drive layers")


if __name__ == "__main__":
    main()
