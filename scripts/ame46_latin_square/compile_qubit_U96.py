"""Compile the qudit U96 sequence into six-qubit drives and pairwise Ising evolutions (supporting record).

Each rotation stores the coefficients of X, Y, Z in the integrated drive strength
(hbar = 1); each Ising evolution stores the integrated coefficients of Z_i Z_j.
Qubits 0–2 encode party A, and qubits 3–5 encode B, in most-significant
bit order. The unused levels of each party are 011 and 111.

Run: python compile_qubit_U96.py qudit_K16_sequence.json data/<output>.json
The compiler uses NumPy and only expands six-bit diagonal phase tables.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


CODE = (0, 1, 2, 4, 5, 6)
QUBITS = 6
OPERATORS = ("Z", "n", "n^2", "Zn", "Zn^2")


def bit(value, qubit, width):
    """Return the bit at qubit (counting from the most significant bit)."""
    return (value >> (width - 1 - qubit)) & 1


class Sequence:
    """Accumulate single-qubit drives and commuting Ising evolutions."""

    def __init__(self):
        self.layers = []

    def drive(self, qubit, x=0, y=0, z=0):
        """Append exp[-i (x X + y Y + z Z)] on one qubit."""
        self.layers.append({"drives": [[qubit, x, y, z]]})

    def ising(self, couplings):
        """Append one evolution with integrated pairwise Ising couplings."""
        self.layers.append({"zz": couplings})

    def cnot(self, control, target):
        """Implement controlled X, up to a state-independent phase."""
        hadamard = np.pi / (2 * np.sqrt(2))
        self.drive(target, x=hadamard, z=hadamard)
        self.layers.append({"drives": [
            [control, 0, 0, -np.pi / 4],
            [target, 0, 0, -np.pi / 4],
        ]})
        self.ising([[min(control, target), max(control, target), np.pi / 4]])
        self.drive(target, x=hadamard, z=hadamard)

    def z_product(self, qubits, angle):
        """Implement exp[-i angle prod_j Z_j] using parity on the last qubit."""
        if angle == 0 or not qubits:
            return
        if len(qubits) == 2:
            self.ising([[min(qubits), max(qubits), angle]])
            return
        *controls, target = qubits
        for control in controls:
            self.cnot(control, target)
        self.drive(target, z=angle)
        for control in reversed(controls):
            self.cnot(control, target)

    def diagonal(self, qubits, energies, max_order=4):
        """Implement exp(-i energies) for a diagonal of known polynomial order."""
        states = range(2 ** len(qubits))
        fields, couplings = [], []
        for order in range(1, min(max_order, len(qubits)) + 1):
            for indices in combinations(range(len(qubits)), order):
                signs = [(-1) ** sum(bit(s, j, len(qubits)) for j in indices)
                         for s in states]
                angle = float(np.dot(signs, energies) / len(states))
                if abs(angle) < 1e-15:
                    continue
                support = [qubits[j] for j in indices]
                if order == 1:
                    fields.append([support[0], 0, 0, angle])
                elif order == 2:
                    couplings.append([*support, angle])
                else:
                    self.z_product(support, angle)
        if fields:
            self.layers.append({"drives": fields})
        if couplings:
            self.ising(couplings)

    def two_level(self, offset, levels, area, phase):
        """Implement the qudit two-level rotation on two encoded levels."""
        lower, upper = (CODE[level] for level in levels)
        differing = [j for j in range(3) if bit(lower ^ upper, j, 3)]
        target, *flips = differing
        for flip in flips:
            self.cnot(offset + target, offset + flip)
        if bit(lower, target, 3):
            phase = -phase
            for flip in flips:
                lower ^= 1 << (2 - flip)

        # In the transformed basis, the other two bits select a single pair.
        # Expand their projector as a product of (I +/- Z)/2 factors.
        controls = [j for j in range(3) if j != target]
        axis = offset + target
        self.drive(axis, z=-phase / 2)
        self.drive(axis, y=-np.pi / 4)
        for order in range(3):
            for subset in combinations(controls, order):
                sign = (-1) ** sum(bit(lower, j, 3) for j in subset)
                self.z_product([*(offset + j for j in subset), axis], area * sign / 4)
        self.drive(axis, y=np.pi / 4)
        self.drive(axis, z=phase / 2)
        for flip in reversed(flips):
            self.cnot(axis, offset + flip)


def compile_protocol(record):
    """Translate a qudit record to six-qubit drive and Ising strengths."""
    sequence = Sequence()
    levels = np.arange(8)
    x, y = levels // 4, levels % 4
    # At the unused qutrit code 11, use the polynomial extension of n and n²
    # from the code states: n = b_low + 2 b_high and n² = b_low + 4 b_high.
    z = 1 - 2 * x
    n_squared = y + 2 * (y // 2)
    operators = dict(zip(OPERATORS, (z, y, n_squared, z * y, z * n_squared)))

    for layer, rotations in enumerate(record["rotations"]):
        for rotation in rotations:
            offset = {"A": 0, "B": 3}[rotation["party"]]
            energies = np.zeros(8)
            energies[list(CODE)] = -np.asarray(rotation["phase_shifts"])
            for base in (0, 4):
                energies[base + 3] = energies[base + 1] + energies[base + 2] - energies[base]
            sequence.diagonal(list(range(offset, offset + 3)), energies)
            for step in rotation["two_level_rotations"]:
                sequence.two_level(offset, step["levels"], step["area"], step["phase"])
        if layer < record["K"]:
            energies = np.zeros((8, 8))
            for name, area in record["evolutions"][layer].items():
                left, right = (factor.rsplit("_", 1)[0] for factor in name.split())
                energies += area * np.outer(operators[left], operators[right])
            sequence.diagonal(list(range(QUBITS)), energies.ravel())
    return sequence.layers


def main():
    """Read the qudit record, compile its drives, and save a new record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qudit_sequence", type=Path)
    parser.add_argument("qubit_sequence", type=Path)
    args = parser.parse_args()
    record = json.loads(args.qudit_sequence.read_text())
    layers = compile_protocol(record)
    evolutions = sum("zz" in entry for entry in layers)
    output = {
        "source": args.qudit_sequence.name,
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
