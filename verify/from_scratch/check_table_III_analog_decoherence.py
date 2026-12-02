#!/usr/bin/env python3
"""From-scratch check of the analog column of Table III and of Fig. 8 (Secs. III G and IV, Appendix C).

Model: master equation Eq. (40) with tau_0 = 1,
    d rho/dt = -i (pi/4)[H, rho] + kappa sum_k g_k (L_k rho L_k^dag - {L_k^dag L_k, rho}/2),
H = sum J_ij Z_i Z_j with the fifteen couplings of Fig. 2 (read from data/ame44_nonstabilizer_couplings.json), initial
state |+><+|^8, and the jump operators and rates of Table I: dephasing Z_i (1/2); depolarizing X_i, Y_i, Z_i (1/4
each); amplitude damping sigma^-_i = |0><1| (1); bit flip X_i (1/2); collective dephasing sum_i Z_i (1/2).
Integration (default): symmetric splitting with 128 steps. In each step the diagonal Hamiltonian acts for half a step,
the noise of every qubit acts for a full step as the exact single-qubit channel exp(h kappa D_q) (a 4 x 4 matrix
exponential; the channels of different qubits commute), and the Hamiltonian acts for the second half step.
Collective dephasing commutes with H and is applied exactly. With --rk4 the master equation is integrated instead by
the fourth-order Runge-Kutta method with 160 steps on the 256 x 256 density matrix, with no splitting; the two
integrators share only the definition of the model.
Claims checked:
* Table III, analog column: kappa tau_0 at which F = <psi_J|rho|psi_J> (Eq. (39)) falls to 0.99, in units of 1e-4,
  rounded as in the paper (25, 19, 30, 37, 25); found by the secant method on 1 - F = 0.01;
* Sec. III G: dephasing gives F = [(1 + e^{-kappa tau_0})/2]^8; the other models reach F = 0.99 and F = 0.9 at noise
  strengths within a factor of two of that of dephasing;
* Eq. (41): negativity N = 15/2 on every balanced cut of the AME state; Fig. 8(b): the relative decrease of N at
  kappa tau_0 = 1e-2 follows the infidelity of Fig. 8(a), ratio (1 - N/(15/2)) / (1 - F) between 0.8 and 1.2.
Only numpy and the matrix exponential of SciPy.
Run: python verify/from_scratch/check_table_III_analog_decoherence.py [--rk4]

"""
import argparse

import numpy as np

from scipy.linalg import expm

from common import Report, row

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--rk4", action="store_true", help="fourth-order Runge-Kutta integration (much longer)")
USE_RK4 = parser.parse_args().rk4

N = 8
J = row("AME(4,4), Fig. 2")["J"]
rep = Report("Table III (analog evolution) and Fig. 8, recomputed with the master equation Eq. (40)")
z = 1 - 2 * np.indices((2,) * N).reshape(N, -1)
E = np.pi / 4 * sum(v * z[i - 1] * z[j - 1] for (i, j), v in J.items())
psi_target = np.exp(-1j * E) / 16
rho0 = np.full((256, 256), 1 / 256, complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Zp = np.diag([1, -1]).astype(complex)
Sm = np.array([[0, 1], [0, 0]], complex)
MODELS = {"dephasing": [(Zp, .5)], "depolarizing": [(X, .25), (Y, .25), (Zp, .25)], "amplitude damping": [(Sm, 1.)],
          "bit flip": [(X, .5)], "collective dephasing": None}
TABLE_III = {"dephasing": 25, "depolarizing": 19, "amplitude damping": 30, "bit flip": 37, "collective dephasing": 25}
Mz = z.sum(0)
dH = E[:, None] - E[None, :]


def left(op, q, t):
    """op acting on qubit q of the ket index of rho (tensor with 2N binary axes)."""
    return np.moveaxis(np.tensordot(op, t, axes=([1], [q])), 0, q)


def right(op, q, t):
    """rho op^dag on qubit q: op^* acting on the bra index."""
    return np.moveaxis(np.tensordot(op.conj(), t, axes=([1], [N + q])), 0, N + q)


def rhs(rho, kappa, model):
    """Right-hand side of Eq. (40); H is diagonal, so the commutator is (E_x - E_y) rho_xy."""
    out = -1j * dH * rho
    if model is None:        # collective dephasing, L = sum_i Z_i (diagonal), g = 1/2
        return out + kappa * 0.5 * (-0.5 * (Mz[:, None] - Mz[None, :]) ** 2) * rho
    t = rho.reshape((2,) * (2 * N))
    acc = np.zeros_like(t)
    for op, g in model:
        LdL = op.conj().T @ op
        for q in range(N):
            acc += g * (right(op, q, left(op, q, t)) - 0.5 * (left(LdL, q, t) + right(LdL, q, t)))
    return out + kappa * acc.reshape(256, 256)


def qubit_channel(model, kappa, h):
    """exp(h kappa D) for the single-qubit dissipator D of `model`, as a tensor C[a, b, a', b'] acting on the ket
    index a' and the bra index b' of one qubit: rho_ab -> sum C[a, b, a', b'] rho_a'b'."""
    D = np.zeros((4, 4), complex)                                   # row-major vectorisation: (a, b) -> 2a + b
    for op, g in model:
        LdL = op.conj().T @ op
        D += g * (np.kron(op, op.conj()) - 0.5 * (np.kron(LdL, np.eye(2)) + np.kron(np.eye(2), LdL.T)))
    return expm(h * kappa * D).reshape(2, 2, 2, 2)


def evolve_split(kappa, model, steps=128):
    """Symmetric splitting of Eq. (40) (see the module docstring)."""
    h = 1.0 / steps
    half = np.exp(-1j * dH * h / 2)
    if model is None:                                               # collective dephasing commutes with H
        return np.exp(-1j * dH) * np.exp(-kappa * 0.25 * (Mz[:, None] - Mz[None, :]) ** 2) * rho0
    C = qubit_channel(model, kappa, h)
    rho = rho0.copy()
    for _ in range(steps):
        t = (half * rho).reshape((2,) * (2 * N))
        for q in range(N):
            t = np.moveaxis(np.tensordot(C, t, axes=([2, 3], [q, N + q])), (0, 1), (q, N + q))
        rho = half * t.reshape(256, 256)
    return rho


def evolve_rk4(kappa, model, steps=160):
    """Fourth-order Runge-Kutta integration of Eq. (40)."""
    rho, h = rho0.copy(), 1.0 / steps
    for _ in range(steps):
        k1 = rhs(rho, kappa, model)
        k2 = rhs(rho + h / 2 * k1, kappa, model)
        k3 = rhs(rho + h / 2 * k2, kappa, model)
        k4 = rhs(rho + h * k3, kappa, model)
        rho = rho + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


evolve = evolve_rk4 if USE_RK4 else evolve_split


def fidelity(rho):
    return float(np.real(psi_target.conj() @ rho @ psi_target))


def negativity(rho, S):
    """Eq. (41): sum of |negative eigenvalues| of the partial transpose over the parties in S (parties = qubit pairs)."""
    t = rho.reshape((4,) * 8)
    perm = list(range(8))
    for p in S:
        perm[p], perm[4 + p] = perm[4 + p], perm[p]
    ev = np.linalg.eigvalsh(t.transpose(perm).reshape(256, 256))
    return float(-ev[ev < 0].sum())


CUTS = [(0, 1), (0, 2), (0, 3)]
rep.compare("noiseless evolution: F", 1.0, fidelity(evolve(0.0, MODELS["dephasing"])), 1e-7)
pure = np.outer(psi_target, psi_target.conj())
for S in CUTS:
    rep.compare(f"negativity of the AME state, cut {'ABCD'[S[0]]}{'ABCD'[S[1]]}", 7.5, negativity(pure, S), 1e-9)
k_test = 3e-3
rep.compare("dephasing: F at kappa tau_0 = 3e-3 vs [(1+e^-kt)/2]^8", ((1 + np.exp(-k_test)) / 2) ** 8,
            fidelity(evolve(k_test, MODELS["dephasing"])), 1e-7)


def threshold(model, infidelity):
    """kappa tau_0 at which 1 - F equals `infidelity` (secant method, started from the weak-noise slope)."""
    slope = (1 - fidelity(evolve(1e-4, model))) / 1e-4
    a, b = 0.8 * infidelity / slope, 1.2 * infidelity / slope
    fa, fb = 1 - fidelity(evolve(a, model)) - infidelity, 1 - fidelity(evolve(b, model)) - infidelity
    for _ in range(8):
        c = b - fb * (b - a) / (fb - fa)
        a, fa = b, fb
        b = c
        fb = 1 - fidelity(evolve(b, model)) - infidelity
        if abs(fb) < 1e-9:
            break
    return b


at_099, at_09 = {}, {}
for name, model in MODELS.items():
    at_099[name] = threshold(model, 0.01)
    rep.compare(f"Table III, analog, {name}: kappa tau_0 at F = 0.99 (1e-4)", TABLE_III[name], at_099[name] * 1e4, 0.5)
    at_09[name] = threshold(model, 0.1)
    rho = evolve(1e-2, model)
    neg = np.mean([negativity(rho, S) for S in CUTS])
    ratio = (1 - neg / 7.5) / (1 - fidelity(rho))
    print(f"{name}: kappa tau_0 at F = 0.99: {at_099[name]:.6e}, at F = 0.9: {at_09[name]:.6e}; "
          f"at 1e-2: 1 - F = {1 - fidelity(rho):.5f}, 1 - N/7.5 = {1 - neg / 7.5:.5f}")
    rep.compare(f"Fig. 8, {name}: (1 - N/(15/2)) / (1 - F) at kappa tau_0 = 1e-2 between 0.8 and 1.2", True,
                bool(0.8 < ratio < 1.2), 0)
for name in MODELS:
    if name != "dephasing":
        for label, values in (("0.99", at_099), ("0.9", at_09)):
            r = values[name] / values["dephasing"]
            rep.compare(f"Sec. III G, {name}: noise strength at F = {label} within a factor of two of dephasing", True,
                        bool(0.5 < r < 2.0), 0)
rep.finish()
