"""Polish the qubit-and-qutrit AME(4,6) sequence (K = 48, Appendix F 2 of the paper) by Levenberg–Marquardt.

In units hbar=1, each layer is a product of four single-site evolutions
on sites qA, tA, qB, tB with Pauli and Gell-Mann generators, followed by
a coupling evolution of the 13 diagonal couplings in search_strict_U96.py.
The real and imaginary entries of U(p) - exp(i phi) U96 form the residual.
The Jacobian uses products of the prefix and suffix propagators and the
Fréchet derivatives of the single-site exponentials.

Run from this directory:
  python polish_strict_U96.py strict_K48.npz data/strict_K48_polished
Writes a new .npz checkpoint and a .json record in the named basis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares

from latin46_state import latin46


COUPLING_OPERATORS = (
    ("ZA", "ZB"), ("ZA", "nB"), ("ZA", "nB2"),
    ("nA", "ZB"), ("nA2", "ZB"), ("nA", "nB"), ("nA", "nB2"),
    ("nA2", "nB"), ("nA2", "nB2"), ("ZA", "nA"), ("ZA", "nA2"),
    ("ZB", "nB"), ("ZB", "nB2"),
)
DRIVES = 22
DIM = 36


def generators():
    """Return the Pauli and standard Gell-Mann generators in search order."""
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    gell_mann = np.zeros((8, 3, 3), dtype=complex)
    for index, (lower, upper) in zip((0, 3, 5), ((0, 1), (0, 2), (1, 2))):
        gell_mann[index, lower, upper] = gell_mann[index, upper, lower] = 1
        gell_mann[index + 1, lower, upper] = -1j
        gell_mann[index + 1, upper, lower] = 1j
    gell_mann[2] = np.diag([1, -1, 0])
    gell_mann[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    return pauli, gell_mann, pauli, gell_mann


def coupling_terms():
    """Return the diagonals of the 13 coupling operators, in file order."""
    qa, ta, qb, tb = np.indices((2, 3, 2, 3)).reshape(4, DIM)
    operators = {"ZA": 1 - 2 * qa, "ZB": 1 - 2 * qb, "nA": ta, "nB": tb,
                 "nA2": ta**2, "nB2": tb**2}
    return np.array([operators[left] * operators[right] for left, right in COUPLING_OPERATORS])


def tensor_product(factors):
    """Return the Kronecker product in site order qA, tA, qB, tB."""
    q_a, t_a, q_b, t_b = factors
    return np.kron(np.kron(q_a, t_a), np.kron(q_b, t_b))


def propagate_local(areas, basis, gradient):
    """Return a site propagator and optionally its derivatives over areas."""
    energies, vectors = np.linalg.eigh(np.einsum("k,kab->ab", areas, basis))
    adjoint = vectors.conj().T
    unitary = (vectors * np.exp(-1j * energies)) @ adjoint
    if not gradient:
        return unitary, None
    average = (energies[:, None] + energies[None, :]) / 2
    split = (energies[:, None] - energies[None, :]) / 2
    divided_difference = -1j * np.exp(-1j * average) * np.sinc(split / np.pi)
    derivative = vectors @ ((adjoint @ basis @ vectors) * divided_difference) @ adjoint
    return unitary, derivative


class Protocol:
    """Propagate the strict control sequence and differentiate its endpoint."""

    def __init__(self, rounds):
        self.rounds = rounds
        self.drive_size = (rounds + 1) * DRIVES
        self.basis = generators()
        self.diagonal = coupling_terms()
        self.target = 6 * latin46().reshape(DIM, DIM)

    def endpoint(self, parameters, gradient=False):
        """Return the final unitary and optionally dU/dp for each area."""
        fields = parameters[:self.drive_size].reshape(self.rounds + 1, DRIVES)
        couplings = parameters[self.drive_size:].reshape(self.rounds, len(COUPLING_OPERATORS))
        prefix = np.eye(DIM, dtype=complex)
        segments = []
        for layer, drives in enumerate(fields):
            local_fields = np.split(drives, (3, 11, 14))
            propagators, derivatives = zip(*(
                propagate_local(areas, basis, gradient)
                for areas, basis in zip(local_fields, self.basis)
            ))
            rotation = tensor_product(propagators)
            if gradient:
                segments.append((prefix, rotation, propagators, derivatives))
            prefix = rotation @ prefix
            if layer < self.rounds:
                phase = np.exp(-1j * (couplings[layer] @ self.diagonal))
                prefix = phase[:, None] * prefix
                if gradient:
                    segments.append((prefix, phase))
        if not gradient:
            return prefix, None

        jacobian = np.empty((len(parameters), DIM, DIM), dtype=complex)
        suffix = np.eye(DIM, dtype=complex)
        for index in range(len(segments) - 1, -1, -1):
            layer, is_evolution = divmod(index, 2)
            if is_evolution:
                evolved, phase = segments[index]
                start = self.drive_size + layer * len(COUPLING_OPERATORS)
                jacobian[start:start + len(COUPLING_OPERATORS)] = suffix @ (
                    -1j * self.diagonal[:, :, None] * evolved
                )
                suffix = suffix * phase[None, :]
            else:
                before, rotation, propagators, derivatives = segments[index]
                start = layer * DRIVES
                for site, derivative in enumerate(derivatives):
                    for local_derivative in derivative:
                        factors = list(propagators)
                        factors[site] = local_derivative
                        jacobian[start] = suffix @ tensor_product(factors) @ before
                        start += 1
                suffix = suffix @ rotation
        return prefix, jacobian

    def residual(self, parameters):
        """Return real and imaginary parts of the phase-aligned mismatch."""
        endpoint, _ = self.endpoint(parameters[:-1])
        residual = endpoint - np.exp(1j * parameters[-1]) * self.target
        return np.concatenate((residual.real.ravel(), residual.imag.ravel()))

    def jacobian(self, parameters):
        """Return the residual Jacobian, including the fitted target phase."""
        _, derivative = self.endpoint(parameters[:-1], gradient=True)
        phase_derivative = -1j * np.exp(1j * parameters[-1]) * self.target
        derivative = np.concatenate((derivative, phase_derivative[None, :, :]))
        derivative = derivative.reshape(len(parameters), DIM**2).T
        return np.concatenate((derivative.real, derivative.imag))


def damped_fit(protocol, initial, max_evaluations):
    """Fit with a damped normal equation to suppress redundant directions."""
    parameters = initial.copy()
    residual = protocol.residual(parameters)
    norms = [float(np.linalg.norm(residual))]
    damping = 1e-5
    for _ in range(max_evaluations - 1):
        if norms[-1] < 5e-13:
            break
        jacobian = protocol.jacobian(parameters)
        curvature = jacobian.T @ jacobian
        diagonal = np.diag_indices_from(curvature)
        curvature[diagonal] += damping
        update = solve(curvature, -jacobian.T @ residual, assume_a="pos")
        proposal = parameters + update
        proposed_residual = protocol.residual(proposal)
        norm = float(np.linalg.norm(proposed_residual))
        print(f"Damping {damping:.2e}, proposed residual {norm:.6e}", flush=True)
        if norm < norms[-1]:
            parameters, residual = proposal, proposed_residual
            norms.append(norm)
            damping = max(damping / 10, 1e-12)
        else:
            damping *= 10
    return parameters, residual, norms


def main():
    """Read the best stored start, fit the endpoint, and record the controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_stem", type=Path)
    parser.add_argument("--max-nfev", type=int, default=40)
    parser.add_argument("--check-jacobian", action="store_true")
    parser.add_argument("--solver", choices=("damped-lm", "minpack"), default="damped-lm")
    args = parser.parse_args()
    with np.load(args.input) as data:
        rounds = int(data["K"])
        initial = data["p"][0]
    protocol = Protocol(rounds)
    unitary, _ = protocol.endpoint(initial)
    angle = np.angle(np.vdot(protocol.target, unitary))
    initial = np.append(initial, angle)
    print(f"K={rounds}, before fit {np.linalg.norm(protocol.residual(initial)):.6e}", flush=True)

    if args.check_jacobian:
        direction = np.random.default_rng(96).normal(size=len(initial))
        direction /= np.linalg.norm(direction)
        step = 1e-5
        finite_difference = (protocol.residual(initial + step * direction)
                             - protocol.residual(initial - step * direction)) / (2 * step)
        predicted = protocol.jacobian(initial) @ direction
        np.testing.assert_allclose(predicted, finite_difference, rtol=0, atol=1e-8)
        print(f"Directional derivative max error {np.max(abs(predicted - finite_difference)):.6e}")
        return

    data_path = args.output_stem.with_suffix(".npz")
    sequence_path = args.output_stem.with_suffix(".json")
    if data_path.exists() or sequence_path.exists():
        parser.error("output files must be new")
    if args.solver == "minpack":
        fit = least_squares(protocol.residual, initial, jac=protocol.jacobian, method="lm",
                            gtol=1e-14, ftol=1e-14, xtol=1e-14, max_nfev=args.max_nfev)
        fitted, residual = fit.x, fit.fun
        norms = [np.linalg.norm(protocol.residual(initial)), np.linalg.norm(residual)]
    else:
        fitted, residual, norms = damped_fit(protocol, initial, args.max_nfev)
    parameters = fitted[:-1]
    print(f"After fit {np.linalg.norm(residual):.6e}", flush=True)
    with data_path.open("xb") as destination:
        np.savez(destination, p_polished=parameters, p_input=initial[:-1], K=rounds,
                 phase=fitted[-1], phase_input=initial[-1], residual=residual,
                 residual_norms=norms, max_nfev=args.max_nfev, solver=args.solver)
    sequence_record = {
        "K": rounds,
        "site_order": ["qA", "tA", "qB", "tB"],
        "drive_basis": [["X", "Y", "Z"], list(range(1, 9)),
                        ["X", "Y", "Z"], list(range(1, 9))],
        "coupling_operators": COUPLING_OPERATORS,
        "drive_areas": parameters[:protocol.drive_size].reshape(rounds + 1, DRIVES).tolist(),
        "coupling_areas": parameters[protocol.drive_size:].reshape(rounds, len(COUPLING_OPERATORS)).tolist(),
    }
    with sequence_path.open("x") as destination:
        json.dump(sequence_record, destination, indent=1)


if __name__ == "__main__":
    main()
