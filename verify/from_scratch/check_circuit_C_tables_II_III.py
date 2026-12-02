#!/usr/bin/env python3
"""From-scratch check of Table II (circuit rows), the circuit column of Table III and Appendix C.

The circuit C of Casas et al., Quantum Sci. Technol. 11, 025011 (2026), their Fig. 12, is entered gate by
gate from Fig. 10(a) of the paper. Hardware model of Sec. IV and Appendix C: a controlled-Z gate is a ZZ phase of
duration tau_0 at |J| = 1, a controlled-Phi gate (Phi = diag(1, i)) a ZZ phase of duration tau_0/2, a CNOT is H CZ H on
the target, single-qubit gates are instantaneous, the single-qubit phases of each controlled-phase gate act before its
ZZ phase, and every gate starts as soon as the preceding gates on its qubits have ended. A controlled-controlled-Z gate
is compiled into six CNOT and seven T gates [Fig. 10(b)] or kept native (duration tau_0).
Claims checked:
* Table II: compiled C has 23 two-body phases, duration 14 tau_0 and integrated width w = 44 (sum of 2|J| times the
  duration of each two-body phase); with native controlled-controlled-Z gates 11 + 2 phases and 5.5 tau_0;
* Appendix C: C prepares Z_1 X_3 |AME(4,4)> with the state of Eqs. (25), (26), whose moments are (64, 160), Eq. (24);
* Table III, circuit column: kappa tau_0 at F = 0.99 (units 1e-4) under the five noise models of Table I, all qubits
  decohering during the whole circuit by Eq. (40); fidelity with the noiseless circuit output;
* Fig. 9: for weak dephasing the infidelity of C is 14 times that of the analog evolution, the ratio of the durations
  (the slope of the analog infidelity is 4, from F = [(1 + e^{-kappa tau_0})/2]^8; tolerance 0.5).
Integration of the noise part (default): between two gates the Hamiltonian is diagonal, and each interval is
integrated by a symmetric splitting with 24 steps per tau_0, in which the noise of every qubit acts as the exact
single-qubit channel (as in check_table_III_analog_decoherence.py); dephasing and collective dephasing commute with
the diagonal Hamiltonian and are exact. With --rk4 every interval is integrated by the fourth-order Runge-Kutta method
instead, which takes much longer. --no-noise stops after the pure-state part.
Only numpy and the matrix exponential of SciPy.
Run: python verify/from_scratch/check_circuit_C_tables_II_III.py [--no-noise | --rk4]
"""
import sys

import numpy as np
from scipy.linalg import expm

from common import Report, echo_moments

rep = Report("Circuit C of Casas et al. (2026): Table II, Table III and Appendix C, recomputed")
N = 8
H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Tg = np.diag([1, np.exp(1j * np.pi / 4)]); Phi = np.diag([1, 1j])
# ---- the circuit of Fig. 10(a), column by column (qubits 1..8) ----
def circuit(native_ccz):
    g = [("1q", q, H1) for q in (1, 2, 3, 4)]
    g += [("cnot", c, t) for c, t in ((1, 5), (2, 6), (3, 7), (4, 8))]
    g += [("1q", q, Phi) for q in (1, 2, 3)]
    g += [("cphi", 1, 2, -1), ("cz", 3, 4)]                     # controlled-Phi^dagger (1->2), CZ(3,4)
    g += [("cphi", 1, 4, +1)]                                   # controlled-Phi (1->4)
    for a, b, c in ((1, 2, 3), (1, 3, 4)):
        if native_ccz: g += [("ccz", a, b, c)]
        else:          # Fig. 10(b): a ctrl, b ctrl, c target-line
            g += [("cnot", b, c), ("1q", c, Tg.conj().T), ("cnot", a, c), ("1q", c, Tg), ("cnot", b, c), ("1q", c, Tg.conj().T),
                  ("cnot", a, c), ("1q", b, Tg), ("1q", c, Tg), ("cnot", a, b), ("1q", a, Tg), ("1q", b, Tg.conj().T), ("cnot", a, b)]
    g += [("1q", q, H1) for q in range(1, 9)]
    g += [("cz", 1, 3), ("cz", 5, 7), ("cz", 2, 4), ("cz", 6, 8)]
    return g
# ---- expand into primitive operations: instantaneous 1q unitaries and timed ZZ phases ----
def primitives(gates):
    """Returns list of ('u', q, U) and ('zz', i, j, J, duration). CZ = e^{-i pi/4 Z_i}e^{-i pi/4 Z_j} then ZZ phase J=-1, tau_0
    (exactly diag(1,1,1,-1) up to a global phase); controlled-Phi^{s} = e^{-i s pi/8 Z_i}e^{-i s pi/8 Z_j} then J=-s for tau_0/2."""
    Rz = lambda a: np.diag([np.exp(-1j * a), np.exp(1j * a)])
    out = []
    for g in gates:
        if g[0] == "1q": out.append(("u", g[1], g[2]))
        elif g[0] == "cz":   out += [("u", g[1], Rz(np.pi / 4)), ("u", g[2], Rz(np.pi / 4)), ("zz", g[1], g[2], -1.0, 1.0)]
        elif g[0] == "cnot": out += [("u", g[2], H1), ("u", g[1], Rz(np.pi / 4)), ("u", g[2], Rz(np.pi / 4)), ("zz", g[1], g[2], -1.0, 1.0), ("u", g[2], H1)]
        elif g[0] == "cphi": s = g[3]; out += [("u", g[1], Rz(s * np.pi / 8)), ("u", g[2], Rz(s * np.pi / 8)), ("zz", g[1], g[2], -s, 0.5)]
        elif g[0] == "ccz":  out.append(("ccz", g[1], g[2], g[3], 1.0))
    return out
def schedule(prims):
    """ASAP: each primitive starts when the previous primitives on its qubits have ended."""
    free = {q: 0.0 for q in range(1, N + 1)}; timed = []
    for p in prims:
        qs = [p[1]] if p[0] == "u" else list(p[1:3] if p[0] == "zz" else p[1:4])
        t0 = max(free[q] for q in qs); dur = 0.0 if p[0] == "u" else p[-1]
        for q in qs: free[q] = t0 + dur
        timed.append((t0, p))
    return timed, max(free.values())
# ---- pure-state check of the gate identities and of the output state ----
def apply_u(psi, q, U):
    t = psi.reshape((2,) * N); t = np.moveaxis(np.tensordot(U, t, axes=([1], [q - 1])), 0, q - 1); return t.reshape(-1)
z = 1 - 2 * np.indices((2,) * N).reshape(N, -1); bits = (1 - z) // 2
def apply_zz(psi, i, j, J, dur): return psi * np.exp(-1j * np.pi / 4 * J * dur * z[i - 1] * z[j - 1])
def apply_ccz(psi, a, b, c): return psi * (1 - 2 * bits[a - 1] * bits[b - 1] * bits[c - 1])
def run_pure(prims):
    psi = np.zeros(2 ** N, complex); psi[0] = 1
    for p in prims:
        if p[0] == "u": psi = apply_u(psi, p[1], p[2])
        elif p[0] == "zz": psi = apply_zz(psi, *p[1:])
        else: psi = apply_ccz(psi, *p[1:4])
    return psi
for native in (True, False):
    g = circuit(native); pr = primitives(g); timed, T = schedule(pr)
    nzz = sum(p[0] == "zz" for p in pr); nccz = sum(p[0] == "ccz" for p in pr)
    w = sum(2 * abs(p[3]) * p[4] for p in pr if p[0] == "zz")
    if native:
        rep.compare("Table II, C native CCZ: two-body phases", 11, nzz, 0)
        rep.compare("Table II, C native CCZ: three-body operations", 2, nccz, 0)
        rep.compare("Table II, C native CCZ: duration (tau_0)", 5.5, T, 1e-12)
    else:
        rep.compare("Table II, C compiled: two-body phases", 23, nzz, 0)
        rep.compare("Table II, C compiled: duration (tau_0)", 14, T, 1e-12)
        rep.compare("Table II, C compiled: w", 44, w, 1e-12)
psi_nat = run_pure(primitives(circuit(True))); psi_cmp = run_pure(primitives(circuit(False)))
rep.compare("compiled CCZ reproduces the native output: |<nat|cmp>|^2", 1.0, abs(np.vdot(psi_nat, psi_cmp)) ** 2, 1e-10)
# Eqs. (25), (26): (U_AME x 1_CD)|Omega>_AC|Omega>_BD, U_AME = C H4 D_Lambda H4 C, Lambda as printed
Lam = np.array([1, 1, -1j, 1j, 1j, 1j, 1, -1, 1j, -1, 1, 1j, 1j, -1, -1, -1j])
k = np.arange(16); a1, a2, b1, b2 = (k >> 3) & 1, (k >> 2) & 1, (k >> 1) & 1, k & 1
C = np.diag((-1.0) ** (a1 * b1 + a2 * b2)); H4 = np.kron(np.kron(H1, H1), np.kron(H1, H1))
U_AME = C @ H4 @ np.diag(Lam) @ H4 @ C
rep.compare("U_AME of Eq. (26) is unitary: max |U U^dag - 1|", 0.0, np.abs(U_AME @ U_AME.conj().T - np.eye(16)).max(), 1e-12)
psi_casas = (U_AME / 4).reshape(-1)       # amplitudes = U_AME/4 with rows (A,B), columns (C,D)
Z1X3 = np.array(psi_casas); Z1X3 = apply_u(apply_u(Z1X3, 1, np.diag([1, -1])), 3, np.array([[0, 1], [1, 0]]))
rep.compare("App. C: |<Z1 X3 AME(4,4)|C output>|^2", 1.0, abs(np.vdot(Z1X3, psi_nat)) ** 2, 1e-10)
m = echo_moments(psi_casas, (4, 4, 4, 4))
rep.compare("Eq. (25) state: m_2", 64, m[2], 1e-9)
rep.compare("Eq. (25) state: m_4", 160, m[4], 1e-9)
m = echo_moments(psi_nat, (4, 4, 4, 4))
rep.compare("circuit output: m_2", 64, m[2], 1e-9)
rep.compare("circuit output: m_4", 160, m[4], 1e-9)
if "--no-noise" in sys.argv:
    rep.finish()
# ---- noisy simulation (Eq. (40)), event-driven over the ASAP schedule ----
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zp = np.diag([1, -1]).astype(complex); Sm = np.array([[0, 1], [0, 0]], complex)
MODELS = {"dephasing": [(Zp, .5)], "depolarizing": [(X, .25), (Y, .25), (Zp, .25)], "amplitude damping": [(Sm, 1.)], "bit flip": [(X, .5)], "collective dephasing": None}
TABLE = {"dephasing": 1.8, "depolarizing": 1.2, "amplitude damping": 1.8, "bit flip": 1.8, "collective dephasing": 1.8}
Mz = z.sum(0)
def L_(op, q, t): return np.moveaxis(np.tensordot(op, t, axes=([1], [q])), 0, q)
def R_(op, q, t): return np.moveaxis(np.tensordot(op.conj(), t, axes=([1], [N + q])), 0, N + q)
def dissip(rho, model):
    if model is None: return 0.5 * (-0.5 * (Mz[:, None] - Mz[None, :]) ** 2) * rho
    t = rho.reshape((2,) * (2 * N)); acc = np.zeros_like(t)
    for op, gk in model:
        LdL = op.conj().T @ op
        for q in range(N): acc += gk * (R_(op, q, L_(op, q, t)) - 0.5 * (L_(LdL, q, t) + R_(LdL, q, t)))
    return acc.reshape(2 ** N, 2 ** N)
def qubit_channel(model, kappa, h):
    """exp(h kappa D) of the single-qubit dissipator of `model` as a tensor C[a, b, a', b'] (ket a', bra b')."""
    D = np.zeros((4, 4), complex)
    for op, gk in model:
        LdL = op.conj().T @ op
        D += gk * (np.kron(op, op.conj()) - 0.5 * (np.kron(LdL, np.eye(2)) + np.kron(np.eye(2), LdL.T)))
    return expm(h * kappa * D).reshape(2, 2, 2, 2)
def evolve_segment_split(rho, E, dt, kappa, model, nsteps):
    """One interval with the diagonal Hamiltonian E: symmetric splitting, exact single-qubit channels."""
    dE = E[:, None] - E[None, :]
    if model is None:      # collective dephasing commutes with the diagonal Hamiltonian
        return np.exp(-1j * dE * dt) * np.exp(-kappa * 0.25 * (Mz[:, None] - Mz[None, :]) ** 2 * dt) * rho
    h = dt / nsteps; half = np.exp(-1j * dE * h / 2); Cq = qubit_channel(model, kappa, h)
    for _ in range(nsteps):
        t = (half * rho).reshape((2,) * (2 * N))
        for q in range(N): t = np.moveaxis(np.tensordot(Cq, t, axes=([2, 3], [q, N + q])), (0, 1), (q, N + q))
        rho = half * t.reshape(2 ** N, 2 ** N)
    return rho
def evolve_segment_rk4(rho, E, dt, kappa, model, nsteps):
    h = dt / nsteps; dE = E[:, None] - E[None, :]
    f = lambda r: -1j * dE * r + kappa * dissip(r, model)
    for _ in range(nsteps):
        k1 = f(rho); k2 = f(rho + h / 2 * k1); k3 = f(rho + h / 2 * k2); k4 = f(rho + h * k3); rho = rho + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho
evolve_segment = evolve_segment_rk4 if "--rk4" in sys.argv else evolve_segment_split
def run_noisy(native, kappa, model, steps_per_tau=24):
    pr = primitives(circuit(native)); timed, T = schedule(pr)
    events = sorted(set([t for t, _ in timed] + [t + (p[-1] if p[0] != "u" else 0) for t, p in timed]))
    rho = np.zeros((2 ** N, 2 ** N), complex); rho[0, 0] = 1
    done = [False] * len(timed)
    for ia, t in enumerate(events):
        # instantaneous unitaries scheduled at t, in circuit order, before the phases that start at t
        for k, (ts, p) in enumerate(timed):
            if not done[k] and p[0] == "u" and abs(ts - t) < 1e-12:
                t4 = rho.reshape((2,) * (2 * N)); t4 = L_(p[2], p[1] - 1, t4); t4 = R_(p[2], p[1] - 1, t4); rho = t4.reshape(rho.shape); done[k] = True
        if ia + 1 == len(events): break
        t_next = events[ia + 1]
        E = np.zeros(2 ** N)
        for ts, p in timed:
            if p[0] == "zz" and ts <= t + 1e-12 and ts + p[4] >= t_next - 1e-12: E += np.pi / 4 * p[3] * z[p[1] - 1] * z[p[2] - 1]
            if p[0] == "ccz" and ts <= t + 1e-12 and ts + p[4] >= t_next - 1e-12:
                E += np.pi * bits[p[1] - 1] * bits[p[2] - 1] * bits[p[3] - 1] / p[4]
        rho = evolve_segment(rho, E, t_next - t, kappa, model, max(2, int(round(steps_per_tau * (t_next - t)))))
    return rho, T
psi_ref = psi_cmp
r0, T = run_noisy(False, 0.0, MODELS["dephasing"])
rep.compare("noise code at kappa = 0: F", 1.0, np.real(psi_ref.conj() @ r0 @ psi_ref), 1e-5)
fidC = lambda kap, model: float(np.real(psi_ref.conj() @ run_noisy(False, kap, model)[0] @ psi_ref))
for name, model in MODELS.items():
    ks = 1e-5; slope = (1 - fidC(ks, model)) / ks
    a, b = 0.008 / slope, 0.012 / slope; fa = 1 - fidC(a, model) - 0.01; fb = 1 - fidC(b, model) - 0.01
    for _ in range(5):
        c = b - fb * (b - a) / (fb - fa); a, fa = b, fb; b = c; fb = 1 - fidC(b, model) - 0.01
        if abs(fb) < 1e-9: break
    rep.compare(f"Table III, circuit C, {name}: kappa tau_0 at F = 0.99 (1e-4)", TABLE[name], b * 1e4, 0.05)
    if name == "dephasing":
        rep.compare("Fig. 9: weak-dephasing infidelity ratio circuit / analog (analog slope 4)", 14, slope / 4.0, 0.5)
        print(f"weak-dephasing slope (1-F)/(kappa tau_0) of C: {slope:.2f}", flush=True)
rep.finish()
