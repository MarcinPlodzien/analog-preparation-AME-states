#!/usr/bin/env python3
"""Exact local-equivalence certificate (standalone: numpy + json + fractions only).

Claim (supports Sec. III A): the fifteen-coupling state of the Ising evolution (|psi_Fig2> below; the
name is a fixed key, the couplings are those of the figure of the non-stabilizer AME(4,4) state) and the non-stabilizer AME(4,4) state of Casas et al. (2026)
are related by single-party unitaries,
    (U_A x U_B x U_C x U_D) |psi_Fig2> = zeta^k |psi_C>,     zeta = e^{i pi/8}.
All entries of the four unitaries (data/exact_lu_certificate.json) lie in the cyclotomic field Q(zeta). The script
works in exact rational arithmetic in Q(zeta) = Q[x]/(x^8 + 1) (elements: 8 Fraction coefficients of 1..zeta^7) and
checks
  (i)   U_p U_p^dagger = 1 exactly for each party p,
  (ii)  the amplitudes of |psi_Fig2> are zeta^{k(x)}/16 (couplings multiples of 1/2, read from data/),
  (iii) |psi_C> = (U[Lambda] x 1)|Phi>_13|Phi>_24 with U[Lambda] = CZ (F x F)^{x2} D[Lambda] (F x F)^{x2} CZ built
        exactly (F x F has entries +-1/2; all entries of U[Lambda] are Gaussian rationals),
  (iv)  (U_A x U_B x U_C x U_D)|psi_Fig2> - zeta^k |psi_C> = 0 exactly, entry by entry.
The numerical unitaries from the LU-fidelity optimisation are also compared with the exact ones.
Usage: python verify/stored_data/verify_local_unitary_certificate_exact.py     Exit status 1 on failure.
"""
import itertools
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
ZETA = np.exp(1j * np.pi / 8)

# ---------------------------------------------------------------- exact arithmetic in Q(zeta), zeta^8 = -1
ZERO = (Fr(0),) * 8
ONE = (Fr(1),) + (Fr(0),) * 7


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scale(a, c):
    return tuple(x * c for x in a)


def mul(a, b):
    r = [Fr(0)] * 16
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    r[i + j] += x * y
    return tuple(r[k] - r[k + 8] for k in range(8))


def conj(a):                                   # zeta^k -> zeta^{-k} = -zeta^{8-k}
    r = [Fr(0)] * 8
    r[0] = a[0]
    for k in range(1, 8):
        r[8 - k] -= a[k]
    return tuple(r)


def zeta_power(k):
    k %= 16
    r = [Fr(0)] * 8
    if k < 8:
        r[k] = Fr(1)
    else:
        r[k - 8] = Fr(-1)
    return tuple(r)


def to_complex(a):
    return sum(float(c) * ZETA ** k for k, c in enumerate(a))


HALF = (Fr(1, 2),) + (Fr(0),) * 7
INV_SQRT2 = mul(HALF, add(zeta_power(2), zeta_power(14)))       # 1/sqrt2   = (zeta^2 - zeta^6)/2
COS_PI_8 = mul(HALF, add(zeta_power(1), zeta_power(15)))        # cos(pi/8) = (zeta - zeta^7)/2
SIN_PI_8 = mul(HALF, add(zeta_power(3), zeta_power(13)))        # sin(pi/8) = (zeta^3 - zeta^5)/2
MODULI = {"1": ONE, "1/2": HALF, "1/sqrt2": INV_SQRT2, "cos": COS_PI_8, "sin": SIN_PI_8,
          "cos/sqrt2": mul(COS_PI_8, INV_SQRT2), "sin/sqrt2": mul(SIN_PI_8, INV_SQRT2)}
IMAG_UNIT = zeta_power(4)                                   # i = zeta^4


def parse_entry(s):
    if s == "0":
        return ZERO
    m, k = s.split("*zeta^")
    return mul(MODULI[m], zeta_power(int(k)))


def gaussian_rational(z):
    """exact element for a complex number with small dyadic real and imaginary parts (checked)."""
    re, im = Fr(round(z.real * 64), 64), Fr(round(z.imag * 64), 64)
    assert abs(float(re) - z.real) < 1e-12 and abs(float(im) - z.imag) < 1e-12
    return add(scale(ONE, re), scale(IMAG_UNIT, im))


def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[__import__("functools").reduce(add, (mul(A[i][k], B[k][j]) for k in range(m)), ZERO) for j in range(p)]
            for i in range(n)]


# ---------------------------------------------------------------- the two states
def ame44_nonstabilizer_state_exact():
    e = json.load(open(os.path.join(DATA, "ame44_nonstabilizer_couplings.json")))["states"][0]
    assert e["parties"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    N = 8
    x = np.arange(256)
    z = [1 - 2 * ((x >> (N - 1 - q)) & 1) for q in range(N)]
    k = np.zeros(256, dtype=np.int64)
    for i, j, v in e["couplings"]:
        t = Fr(v) * 2
        assert t.denominator == 1, "couplings must be multiples of 1/2"
        k -= int(t) * z[i] * z[j]
    return {idx: scale(zeta_power(int(k[np.ravel_multi_index(idx, (4,) * 4)])), Fr(1, 16))
            for idx in itertools.product(range(4), repeat=4)}


def casas_state_exact():
    """exact (U[Lambda] x 1)|Phi>_13|Phi>_24 ; amplitude[(ij),(kl)] = U[(ij),(kl)] / 4."""
    h = [[1, 1], [1, -1]]                                          # sqrt2 * H
    F4 = [[Fr(h[a // 2][b // 2] * h[a % 2][b % 2], 2) for b in range(4)] for a in range(4)]   # H x H: entries +-1/2
    FF = [[scale(ONE, F4[a // 4][b // 4] * F4[a % 4][b % 4]) for b in range(16)] for a in range(16)]
    cz = [1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1]
    lam = [1, 1, -1j, 1j, 1j, 1j, 1, -1, 1j, -1, 1, 1j, 1j, -1, -1, -1j]
    CZ = [[scale(ONE, Fr(cz[a])) if a == b else ZERO for b in range(16)] for a in range(16)]
    D = [[gaussian_rational(lam[a]) if a == b else ZERO for b in range(16)] for a in range(16)]
    U = matmul(matmul(matmul(matmul(CZ, FF), D), FF), CZ)
    return {(i, j, k, l): scale(U[4 * i + j][4 * k + l], Fr(1, 4)) for i, j, k, l in itertools.product(range(4), repeat=4)}


def main():
    certificate = json.load(open(os.path.join(DATA, "exact_lu_certificate.json")))
    unitaries = [[[parse_entry(s) for s in row] for row in certificate["unitaries_exact"][f"U{p}"]] for p in range(4)]
    phase_power = certificate["global_phase_zeta_power"]
    ok_all = True

    for p, unitary in enumerate(unitaries):                                     # (i) exact unitarity
        ok = all(sum_ == (ONE if a == b else ZERO) for a in range(4) for b in range(4)
                 for sum_ in [__import__("functools").reduce(add, (mul(unitary[a][c], conj(unitary[b][c])) for c in range(4)), ZERO)])
        print(f"(i)   U_{'ABCD'[p]} exactly unitary: {ok}")
        ok_all &= ok

    tensor = ame44_nonstabilizer_state_exact()                                             # (ii)
    for p in range(4):                                             # apply U_p on party p, exactly
        new = {}
        for idx in itertools.product(range(4), repeat=4):
            acc = ZERO
            for b in range(4):
                src = list(idx)
                src[p] = b
                acc = add(acc, mul(unitaries[p][idx[p]][b], tensor[tuple(src)]))
            new[idx] = acc
        tensor = new
    casas_tensor = casas_state_exact()                                              # (iii)
    zk = zeta_power(phase_power)
    diff_zero = all(tensor[idx] == mul(zk, casas_tensor[idx]) for idx in tensor)        # (iv)
    print(f"(iv)  (U_A x U_B x U_C x U_D)|psi_Fig2> = zeta^{phase_power} |psi_C> exactly: {diff_zero}")
    ok_all &= diff_zero
    vals = np.array([to_complex(casas_tensor[idx]) for idx in sorted(casas_tensor)])
    print(f"      check: |psi_C| has norm {np.linalg.norm(vals):.15f}; all 256 amplitudes have modulus 1/16: "
          f"{bool(np.allclose(abs(vals), 1 / 16))}")

    worst = 0.0                                                    # numerical unitaries vs exact (up to a phase)
    for p in range(4):
        unitary_numeric = np.array(certificate["unitaries_numeric"][f"U{p}"]["re"]) + 1j * np.array(certificate["unitaries_numeric"][f"U{p}"]["im"])
        unitary_exact = np.array([[to_complex(e) for e in row] for row in unitaries[p]])
        ph = np.vdot(unitary_exact.reshape(-1), unitary_numeric.reshape(-1))
        worst = max(worst, np.abs(unitary_numeric - unitary_exact * ph / abs(ph)).max())
    print(f"      numerical LU-optimised unitaries differ from the exact ones (up to a phase) by at most {worst:.1e}")
    print("\nRESULT:", "PASS (exact local-unitary equivalence)" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
