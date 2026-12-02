"""Write the three-qubit-per-party Bell-pair preparation using two Ising evolutions (Appendix F 3 of the paper).

The six sites are the qubits of parties A and C in most-significant-bit
order. Drive and coupling coefficients include duration and use hbar = 1.
Run with an unused output JSON path as the sole argument.
"""

import json
from math import acos, pi, sqrt
from pathlib import Path
import sys


def bell_layers():
    """Return the physical Hamiltonian layers for one encoded Bell pair."""
    hadamard = pi / (2 * sqrt(2))
    target_hadamards = [[q, hadamard, 0, hadamard] for q in range(3, 6)]
    return [
        # Prepare |+> on qubit 0 and give code 10 weight 1/3 on qubit 1.
        # The X rotations around the first evolution convert Z_1 Z_2 to Z_1 Y_2.
        {"drives": [[0, 0, pi / 4, 0], [1, 0, acos(sqrt(2 / 3)), 0],
                    [2, pi / 4, 0, 0]]},
        {"zz": [[1, 2, pi / 8]]},
        {"drives": [[2, -pi / 4, 0, 0]]},
        # Complete the Y rotation of qubit 2 that is conditional on qubit 1=0.
        {"drives": [[2, 0, pi / 8, 0], *target_hadamards]},
        # Three parallel controlled X operations copy the populated code words.
        {"drives": [[q, 0, 0, -pi / 4] for q in range(6)]},
        {"zz": [[q, q + 3, pi / 4] for q in range(3)]},
        {"drives": target_hadamards},
    ]


def main():
    """Save the exact gate areas in chronological order."""
    layers = bell_layers()
    record = {"encoding": [0, 1, 2, 4, 5, 6], "evolution_count": 2,
              "drive_layer_count": 5, "layers": layers}
    path = Path(sys.argv[1])
    with path.open("x") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    print(f"Saved two-evolution Bell preparation to {path}")


if __name__ == "__main__":
    main()
