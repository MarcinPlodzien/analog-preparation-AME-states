"""Write the qubit-and-qutrit Bell-pair evolution and the partner basis corrections (Appendices F 2 and F 3).

The input is a product with uniform six-level amplitudes. The evolution under
Z⊗Z and n⊗n produces a maximally entangled pair. A partner correction
brings it to sum_a |a,a>/sqrt(6). Drive strengths are integrated over the duration with hbar=1.

Run: python make_mixed_bell_sequence.py <new-output.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np


def adjacent_rotations(unitary):
    """Return level phases and chronological inverse Givens rotations."""
    work = unitary.copy()
    elimination = []
    for column in range(len(work) - 1):
        for row in range(len(work) - 1, column, -1):
            top, bottom = work[row - 1:row + 1, column]
            if abs(bottom) <= 1e-15:
                continue
            area = np.arctan2(abs(bottom), abs(top))
            phase = np.angle(bottom) - np.angle(top)
            sine = np.exp(1j * phase) * np.sin(area)
            cosine = np.cos(area)
            eliminator = np.array([[cosine, sine.conjugate()], [-sine, cosine]])
            work[row - 1:row + 1] = eliminator @ work[row - 1:row + 1]
            elimination.append({"levels": [row - 1, row], "area": float(area),
                                "phase": float((phase + np.pi / 2) % (2 * np.pi))})
    return {"phase_shifts": np.angle(np.diag(work)).tolist(),
            "two_level_rotations": elimination[::-1]}


def bell_record():
    """Return the physical controls for the two realizations of one pair."""
    z, n = np.repeat([1, -1], 3), np.tile(np.arange(3), 2)
    zz_area, nn_area = np.pi / 4, 2 * np.pi / 3
    energies = zz_area * np.outer(z, z) + nn_area * np.outer(n, n)
    correction = np.exp(1j * energies) / np.sqrt(6)
    root = np.sqrt(3)
    diagonal = 1 / 2 - 3 / (4 * root)
    qutrit_areas = np.pi * np.array([-1 / (2 * root), 0, diagonal / 2,
                                   -1 / (2 * root), 0, 1 / 2 + 1 / (4 * root),
                                   0, diagonal / (2 * root)])
    return {
        "initial_state": "uniform product over the six levels of each party",
        "coupling_areas": {"ZZ": zz_area, "nn": nn_area},
        "split_site_partner_correction": {
            "pauli_areas": [np.pi / 4, 0, 0],
            "gell_mann_areas": qutrit_areas.tolist(),
        },
        "six_level_partner_correction": adjacent_rotations(correction),
    }


def main():
    """Save the shared Bell-pair evolution and the two physical correction schedules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as destination:
        json.dump(bell_record(), destination, indent=2)
        destination.write("\n")


if __name__ == "__main__":
    main()
