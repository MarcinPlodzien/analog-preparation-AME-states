#!/usr/bin/env python3
"""Standalone verification of every state of the paper, from the coupling files in data/ only.

Supports the AME property of every state in the paper (Sec. III, Appendix E, Table IV), the moments m_2, m_4 quoted there, and the maximised overlap between the
fifteen-coupling non-stabilizer AME(4,4) state and the state of Casas et al. (2026) (Sec. III A).

Shares no code with ameq/; numpy + json only, every formula written out again.
For each state in data/*.json:
  1. build the amplitudes from the couplings,
        qubits : psi(x) = 2^{-N/2} exp(-i (pi/4) sum_{i<j} J_ij z_i z_j),  z = 1 - 2x, qubit 0 most significant
        qudits : psi(x) = d^{-n/2} exp(-i sum_{a<b} phi_ab(x_a, x_b))       (stored phase tables)
  2. for every balanced cut S (floor(n/2) parties; for even n the cuts containing party 0) compute rho_S by an
     explicit partial trace (np.einsum over the traced party indices), its eigenvalues (Schmidt weights) and
     r_S = || rho_S - 1/d^|S| ||_F; report r = max_S r_S (the residual Delta of the paper) and min/max Schmidt weight times d^|S|;
  3. four parties: U = d psi as a d^2 x d^2 matrix; U, its realignment U^R and its partial transpose U^Gamma
     must all be unitary (2-unitarity, Goyeneche et al., PRA 92, 032316 (2015)); report max ||M M^dag - 1||_F;
  4. four parties: the moments m_2 = Tr I^2 and m_4 = Tr I^4 of the echo operator I(U) = S24 (U^dag x U^dag) S24 (U x U) and an explicit dense swap
     matrix S24; compared with the values stated in the paper;
  5. the non-stabilizer AME(4,4) target of Casas et al. (2026) is built gate by gate from their 8-qubit circuit and its
     overlap with the fifteen-coupling state (data label 'AME(4,4) non-stabilizer, 15 couplings') is maximised over single-party unitaries (alternating polar decomposition,
     200 restarts).
Prints one PASS/FAIL table; exits with status 1 on any FAIL.
Criteria: r < 1e-6;  2-unitarity defect < 1e-6;  |Tr I^2 - paper| < 1e-6;  F_LU > 1 - 1e-9. An expected value whose
label is not found among the stored states is a failure.

Usage:  python verify/stored_data/verify_all_states_from_scratch.py [--only marginals|lu] [--skip-d8-invariants] [--restarts 200]
Most of the run time goes into the dense 4096 x 4096 echo operators of the d = 8 states.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")

# moments m_2 stated in the paper (m_2 = 64 and m_4 = 160 of the fifteen-coupling state, graph states d^4, family
# curves m_2 = 256 - 64 sin^2(pi J) and 4096 - 1024 sin^2(pi J) at J = -1/2 and J = -1/5); every AME(4,3) state: 9.
# The keys are the labels in data/*.json.
EXPECTED_TRACE_I2 = {
    "AME(4,4) graph of Casas et al. (2026)": 256, "AME(4,4) ring": 256, "AME(4,8) graph": 4096,
    "AME(4,4) non-stabilizer, 15 couplings": 64,
    "AME(4,4) family, theta=pi/8": 192, "AME(4,4) family, theta=pi/20": 216 + 8 * np.sqrt(5),
    "AME(4,8) family, theta=pi/8": 3072,
    "AME(4,4) Latin square, 13 couplings": 208, "AME(4,8) Ising evolution, m_2 = 832": 832,
}
# fourth moments for the pairing AB|CD: Eq. (24), the Latin-square state (Sec. III A) and the state of Fig. 5
EXPECTED_TRACE_I4 = {"AME(4,4) non-stabilizer, 15 couplings": 160, "AME(4,4) Latin square, 13 couplings": 256,
                     "AME(4,8) Ising evolution, m_2 = 832": 1648}
AME44_NONSTABILIZER_LABEL = "AME(4,4) non-stabilizer, 15 couplings"


# ------------------------------------------------------------------------------------------------
# 1. states
# ------------------------------------------------------------------------------------------------
def build_party_tensor(entry):
    """Return (tensor with one index per party, n, d)."""
    n, d = entry["n_parties"], entry["local_dim"]
    if entry["kind"] == "ising":
        n_qubits = entry["n_qubits"]
        psi = np.ones(2 ** n_qubits, dtype=complex) / np.sqrt(2.0 ** n_qubits)
        x = np.arange(2 ** n_qubits)
        z = [1 - 2 * ((x >> (n_qubits - 1 - q)) & 1) for q in range(n_qubits)]
        phase = np.zeros(2 ** n_qubits)
        for i, j, J in entry["couplings"]:
            phase += J * z[i] * z[j]
        psi = psi * np.exp(-1j * np.pi / 4 * phase)
        order = [q for p in entry["parties"] for q in p]          # group the qubits of each party
        t = np.transpose(psi.reshape((2,) * n_qubits), order)
        return t.reshape((d,) * n), n, d
    if entry["kind"] == "qudit_phase":
        phase = np.zeros((d,) * n)
        for a, b, tab in entry["phase_tables"]:
            tab = np.asarray(tab, float)
            shape = [1] * n
            shape[a], shape[b] = d, d
            phase = phase + tab.reshape(shape)                      # broadcast phi_ab(x_a, x_b)
        return np.exp(-1j * phase) / d ** (n / 2), n, d
    raise ValueError(entry["kind"])


# ------------------------------------------------------------------------------------------------
# 2. marginals by explicit partial trace
# ------------------------------------------------------------------------------------------------
def balanced_cuts(n):
    k = n // 2
    return [S for S in itertools.combinations(range(n), k) if n % 2 or 0 in S]


def reduced_density_matrix(t, S):
    """rho_S[s, s'] = sum_{rest} psi[s, rest] psi*[s', rest]  via einsum over the traced indices."""
    n = t.ndim
    lo = "abcdefghijkl"[:n]
    up = "".join(c.upper() if p in S else c for p, c in enumerate(lo))
    out = "".join(lo[p] for p in S) + "".join(lo[p].upper() for p in S)
    r = np.einsum(f"{lo},{up}->{out}", t, t.conj())
    D = t.shape[0] ** len(S)
    return r.reshape(D, D)


def check_marginals(t, n, d):
    worst, wmin, wmax = 0.0, np.inf, -np.inf
    for S in balanced_cuts(n):
        rho = reduced_density_matrix(t, S)
        D = len(rho)
        lam = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
        worst = max(worst, np.linalg.norm(rho - np.eye(D) / D))
        wmin, wmax = min(wmin, lam.min() * D), max(wmax, lam.max() * D)
    return worst, wmin, wmax


# ------------------------------------------------------------------------------------------------
# 3. 2-unitarity
# ------------------------------------------------------------------------------------------------
def two_unitarity_defect(t, d):
    U = d * t.reshape(d * d, d * d)                                # rows (A, B), columns (C, D)
    T = U.reshape(d, d, d, d)                                      # T[a, b, c, e] = <ab|U|ce>
    UR = np.einsum("kilj->klij", T).reshape(d * d, d * d)          # <kl|U^R|ij> = <ki|U|lj>
    UG = np.einsum("kjil->klij", T).reshape(d * d, d * d)          # <kl|U^G|ij> = <kj|U|il>
    one = np.eye(d * d)
    return max(np.linalg.norm(M @ M.conj().T - one) for M in (U, UR, UG))


# ------------------------------------------------------------------------------------------------
# 4. invariant
# ------------------------------------------------------------------------------------------------
def swap_qudits_2_and_4(d):
    D = d ** 4
    S = np.zeros((D, D))
    for a, b, c, e in itertools.product(range(d), repeat=4):
        S[((a * d + e) * d + c) * d + b, ((a * d + b) * d + c) * d + e] = 1.0   # |a b c e> -> |a e c b>
    return S


def trace_I2_and_I4(t, d):
    U = d * t.reshape(d * d, d * d)
    UU = np.kron(U, U)
    S = swap_qudits_2_and_4(d)
    I = S @ UU.conj().T @ S @ UU
    tr2 = np.real(np.sum(I * I.T))                                 # Tr I^2
    I2 = I @ I
    tr4 = np.real(np.sum(I2 * I2.T))                               # Tr I^4
    return tr2, tr4


# ------------------------------------------------------------------------------------------------
# 5. Casas et al. (2026) circuit and LU-optimised overlap
# ------------------------------------------------------------------------------------------------
HADAMARD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S_GATE = np.diag([1, 1j])


def apply_single_qubit_gate(psi, G, q):
    return np.moveaxis(np.tensordot(G, psi, axes=([1], [q])), 0, q)


def apply_diagonal_phase(psi, f, qs):
    """multiply by the phase f(bits of qs)"""
    out = psi.copy()
    for bits in itertools.product((0, 1), repeat=len(qs)):
        idx = [slice(None)] * psi.ndim
        for q, b in zip(qs, bits):
            idx[q] = b
        out[tuple(idx)] *= f(bits)
    return out


def apply_cnot(psi, c, t):
    out = psi.copy()
    idx1 = [slice(None)] * psi.ndim
    idx1[c] = 1
    sub = out[tuple(idx1)]
    tt = t if t < c else t - 1
    out[tuple(idx1)] = np.flip(sub, axis=tt)
    return out


def casas_circuit_state():
    """Casas et al., Quantum Sci. Technol. 11, 025011 (2026), circuit AME4_4_F_2_2, on |0>^8, qubit 0 most significant."""
    psi = np.zeros((2,) * 8, complex)
    psi[(0,) * 8] = 1
    cz = lambda b: (-1) ** (b[0] & b[1])
    cs = lambda ph: (lambda b: np.exp(1j * ph * (b[0] & b[1])))
    ccz = lambda b: (-1) ** (b[0] & b[1] & b[2])
    for q in range(4):
        psi = apply_single_qubit_gate(psi, HADAMARD, q)
    for q in range(4):
        psi = apply_cnot(psi, q, q + 4)
    psi = apply_diagonal_phase(psi, cz, (1, 3))
    psi = apply_diagonal_phase(psi, cz, (0, 2))
    for q in range(4):
        psi = apply_single_qubit_gate(psi, HADAMARD, q)
    for q in range(3):
        psi = apply_single_qubit_gate(psi, S_GATE, q)
    psi = apply_diagonal_phase(psi, cs(-np.pi / 2), (0, 1))                   # controlled-S^dagger
    psi = apply_diagonal_phase(psi, cz, (2, 3))
    psi = apply_diagonal_phase(psi, cs(np.pi / 2), (0, 3))                    # controlled-S
    psi = apply_diagonal_phase(psi, ccz, (0, 1, 2))
    psi = apply_diagonal_phase(psi, ccz, (0, 2, 3))
    for q in range(4):
        psi = apply_single_qubit_gate(psi, HADAMARD, q)
    psi = apply_diagonal_phase(psi, cz, (1, 3))
    psi = apply_diagonal_phase(psi, cz, (0, 2))
    return psi.reshape(4, 4, 4, 4)                                 # parties (q0 q1)(q2 q3)(q4 q5)(q6 q7)


def local_unitary_overlap(psi, phi, restarts=200, sweeps=500, tol=1e-14, seed=1):
    """max over U_1..U_n of |<phi|U_1 x ... x U_n|psi>|^2 by alternating polar decompositions."""
    n, d = psi.ndim, psi.shape[0]
    rng = np.random.default_rng(seed)

    def apply(unitaries, x, skip=None):
        for k, U in enumerate(unitaries):
            if k != skip:
                x = np.moveaxis(np.tensordot(U, x, axes=([1], [k])), 0, k)
        return x

    best = 0.0
    for r in range(restarts):
        unitaries = []
        for _ in range(n):
            if r == 0:
                unitaries.append(np.eye(d, dtype=complex))
            else:
                q, rr = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
                unitaries.append(q * (np.diag(rr) / abs(np.diag(rr))))
        prev = -1.0
        for _ in range(sweeps):
            for k in range(n):
                x = apply(unitaries, psi, skip=k)
                rest = [j for j in range(n) if j != k]
                M = np.tensordot(phi.conj(), x, axes=(rest, rest))  # M[a, b]: <phi|U|psi> = sum_ab M[a,b] U_k[a,b]
                W, _, Vh = np.linalg.svd(M)
                unitaries[k] = (W @ Vh).conj()                             # maximises |sum M * U_k|
            overlap = abs(np.vdot(phi, apply(unitaries, psi))) ** 2
            if overlap - prev < tol:
                break
            prev = overlap
        best = max(best, overlap)
        if best > 1 - 1e-12:
            break                                                   # the largest possible value is reached
    return best


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["marginals", "lu"], default=None)
    ap.add_argument("--skip-d8-invariants", action="store_true", help="skip the dense 4096x4096 invariants (d = 8)")
    ap.add_argument("--restarts", type=int, default=200)
    args = ap.parse_args()
    run_marginal_checks = args.only in (None, "marginals")
    run_invariant_and_lu_checks = args.only in (None, "lu")

    entries = []
    for file_name in sorted(glob.glob(os.path.join(DATA, "*.json"))):
        file_data = json.load(open(file_name))
        for entry in file_data.get("states", []):
            entries.append((os.path.basename(file_name), entry))

    rows, fail = [], False
    met_m2, met_m4, met_overlap, skipped = set(), set(), set(), set()
    t0 = time.time()
    for file_name, entry in entries:
        tensor, n, d = build_party_tensor(entry)
        row = {"state": entry["label"], "nd": f"({n},{d})"}
        ok = True
        if np.abs(np.linalg.norm(tensor) - 1) > 1e-12:
            ok = False
        if run_marginal_checks:
            r, wmin, wmax = check_marginals(tensor, n, d)
            row.update(r=r, wmin=wmin, wmax=wmax)
            ok &= r < 1e-6
            if n == 4:
                two_unitarity = two_unitarity_defect(tensor, d)
                row["u2"] = two_unitarity
                ok &= two_unitarity < 1e-6
        if run_invariant_and_lu_checks and n == 4 and not (d == 8 and args.skip_d8_invariants):
            tr2, tr4 = trace_I2_and_I4(tensor, d)
            row.update(tr2=tr2, tr4=tr4)
            expected = EXPECTED_TRACE_I2.get(entry["label"], 9 if entry["label"].startswith("AME(4,3)") else None)
            if expected is not None:
                ok &= abs(tr2 - expected) < 1e-6
                met_m2.add(entry["label"])
            if entry["label"] in EXPECTED_TRACE_I4:
                ok &= abs(tr4 - EXPECTED_TRACE_I4[entry["label"]]) < 1e-6
                met_m4.add(entry["label"])
        elif n == 4:
            skipped.add(entry["label"])
        if run_invariant_and_lu_checks and entry["label"] == AME44_NONSTABILIZER_LABEL:
            fidelity_lu = local_unitary_overlap(tensor, casas_circuit_state(), restarts=args.restarts)
            row["FLU"] = fidelity_lu
            ok &= fidelity_lu > 1 - 1e-9
            met_overlap.add(entry["label"])
        row["ok"] = ok
        fail |= not ok
        rows.append(row)
        print(f"  checked {entry['label']:<42s} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)

    format_or_dash = lambda v, fmt: (fmt % v) if v is not None else "-"
    print(f"\n{'state':<42s} {'(n,d)':>7s} {'r':>9s} {'min w':>7s} {'max w':>7s} {'2-unit.':>9s} "
          f"{'Tr I^2':>12s} {'Tr I^4':>12s} {'F_LU':>16s}  result")
    for row in rows:
        print(f"{row['state']:<42s} {row['nd']:>7s} {format_or_dash(row.get('r'), '%9.1e')} {format_or_dash(row.get('wmin'), '%7.4f')} "
              f"{format_or_dash(row.get('wmax'), '%7.4f')} {format_or_dash(row.get('u2'), '%9.1e')} {format_or_dash(row.get('tr2'), '%12.6f')} "
              f"{format_or_dash(row.get('tr4'), '%12.6f')} {format_or_dash(row.get('FLU'), '%16.13f')}  {'PASS' if row['ok'] else 'FAIL'}")
    print(f"\n{sum(row['ok'] for row in rows)}/{len(rows)} PASS"
          + ("" if not run_invariant_and_lu_checks else "   (F_LU: fifteen-coupling state vs Casas et al. (2026) target built gate by gate from their circuit)"))
    if run_invariant_and_lu_checks:        # every expected value must have been compared with a state found in data/
        missing = sorted((set(EXPECTED_TRACE_I2) - met_m2 - skipped) | (set(EXPECTED_TRACE_I4) - met_m4 - skipped)
                         | ({AME44_NONSTABILIZER_LABEL} - met_overlap))
        if missing:
            fail = True
            print(f"FAIL: no stored state carries the label of these expected values: {missing}")
    print("Criteria: r < 1e-6, 2-unitarity defect < 1e-6, |Tr I^2 - paper| < 1e-6, |Tr I^4 - paper| < 1e-6, F_LU > 1 - 1e-9."
          " min w / max w: smallest / largest Schmidt weight times d^|S| (1 for AME).")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
