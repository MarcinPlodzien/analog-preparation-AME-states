#!/usr/bin/env python3
"""Free couplings, family curves and grouped moments quoted in the text (plain numpy, couplings from data/ through
scripts/_paper_states.py, qubits and qutrits numbered from 1 in the printout as in the paper).

1. Sec. III A: the eleven couplings +-1 of the state of Fig. 2 alone give a graph
   state with S_vN = 3 on the cut AB|CD; with the four couplings +-1/2 every balanced cut has S_vN = 4.
2. Sec. III A and Appendix E: scan of the uncoupled pairs of qubits in different
   parties of the nine-edge AME(4,4) graph state (15 pairs: 12 keep the state AME at J = 1/2, 0.3, -0.71, i.e. are
   free; 6 of them leave m_2 = 256, 6 change it) and of the 13-edge AME(4,8) graph state (41 pairs: 30 free, 10 leave
   m_2 = 4096, 20 change it); the largest loss of the AME(4,4) pair (6,8) over J in [-1, 1] (0.044).
3. Family curves (Figs. 3(d) and 6(d)): m_2 = 256 - 64 sin^2(pi J_25),
   m_4 = 256 - 64 sin^2(2 pi J_25) and m_2 = 4096 - 1024 sin^2(pi J_16), compared with the moments of the states on a
   grid of the free coupling.
4. Appendix E 3: grouped second moment of the AME(5,4) state of
   Fig. 11(a) for the grouping (A)(B)|(C)(DE) (21 at J_13 = 0, 45/2 at J_13 = 1/2; m_2^2 not a power of two,
   so not a stabilizer state), and of the AME(6,4) state of Fig. 11(b) for (AB)(C)|(DE)(F)
   (4096 at zero free couplings, 3072 with one of them at 1/2, 2304 with both), with the fit
   m_2 = 4096 [1 - sin^2(pi J_28)/4] [1 - sin^2(pi J_10,11)/4].
5. Appendix E 4: the qutrit states of Fig. 13 stay AME for free couplings 0, 1/2, 0.37; the
   grouped moments of AME(5,3) for (A)(C)|(B)(DE): m_2 = 9 along the family, m_4 from 9 at K_12 = 0 to 715/243 at
   K_12 = 1/2; the moments of AME(4,3) do not change with its free coupling.
Echo operator for a grouping into blocks b1 b2 | b3 b4: U = sqrt(D1 D2) psi with rows (b1 b2) and columns (b3 b4),
I(U) = S_col (U^dag x U^dag) S_row (U x U), where S swaps the second block between the two copies; m_k = Tr I^k.

Usage: python scripts/check_free_couplings_and_grouped_moments.py   (exit status 1 if a statement fails)
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paper_states import table_states  # noqa: E402

T = {s["title"]: s for s in table_states()}


def entry(key):
    """Couplings {(i, j): value} with sites numbered from 1, and the list of free pairs (numbered from 1)."""
    s = [v for k, v in T.items() if key in k][0]
    return {(i + 1, j + 1): v for (i, j), v in s["fixed"].items()}, [(i + 1, j + 1) for i, j in s["free"]]


def with_free(J, free, vals):
    out = dict(J)
    for p, v in zip(free, vals):
        if v != 0: out[p] = v
    return out


def ising_state(N, J):
    """The Ising evolution: psi_x = 2^{-N/2} exp(-i (pi/4) sum J_ij z_i z_j), qubit 1 = most significant bit."""
    x = np.arange(2 ** N)
    z = [1 - 2 * ((x >> (N - 1 - i)) & 1) for i in range(N)]
    ph = np.zeros(2 ** N)
    for (i, j), v in J.items(): ph += v * z[i - 1] * z[j - 1]
    return np.exp(-1j * np.pi / 4 * ph) / 2 ** (N / 2)


def qutrit_state(n, K):
    """The qutrit evolution: psi_x = 3^{-n/2} exp(-i (2 pi/3) sum K_ij x_i x_j)."""
    x = np.indices((3,) * n).reshape(n, -1)
    ph = np.zeros(3 ** n)
    for (i, j), v in K.items(): ph += v * x[i - 1] * x[j - 1]
    return np.exp(-1j * 2 * np.pi / 3 * ph) / 3 ** (n / 2)


def reduced(psi, n, d, S):
    t = psi.reshape((d,) * n); rest = [k for k in range(n) if k not in S]
    M = np.transpose(t, list(S) + rest).reshape(d ** len(S), -1)
    return M @ M.conj().T


def balanced_cuts(n):
    cuts = list(itertools.combinations(range(n), n // 2))
    return [c for c in cuts if 0 in c] if n % 2 == 0 else cuts


def residual(psi, n, d):
    """Largest Hilbert-Schmidt distance of a balanced reduced state from the maximally mixed state."""
    return max(np.linalg.norm(reduced(psi, n, d, S) - np.eye(d ** len(S)) / d ** len(S)) for S in balanced_cuts(n))


def loss(psi, n, d):
    """L_AME: mean normalised excess purity of the balanced cuts."""
    k = n // 2; e = []
    for S in balanced_cuts(n):
        r = reduced(psi, n, d, S); p = np.real(np.vdot(r, r)); e.append((p - d ** -k) / (1 - d ** -k))
    return float(np.mean(e))


def entropy(psi, n, d, S):
    w = np.linalg.eigvalsh(reduced(psi, n, d, S)); w = w[w > 1e-14]
    return float(-(w * np.log2(w)).sum())


def grouped_moments(psi, n, d, blocks, kmax=2):
    """[m_1, ..., m_kmax] (real parts) of the echo operator for the grouping blocks = (b1, b2, b3, b4) of parties."""
    t = psi.reshape((d,) * n); order = [p for b in blocks for p in b]
    dims = [d ** len(b) for b in blocks]; r1, r2, c1, c2 = dims; R, C = r1 * r2, c1 * c2
    U = np.sqrt(R) * np.transpose(t, order).reshape(R, C)
    K = np.kron(U, U)
    PK = K.reshape(r1, r2, r1, r2, C * C).transpose(0, 3, 2, 1, 4).reshape(R * R, C * C)     # S_row (U x U)
    W = K.conj().T @ PK
    I = W.reshape(c1, c2, c1, c2, C * C).transpose(0, 3, 2, 1, 4).reshape(C * C, C * C)      # S_col W
    I2 = I @ I
    m = [np.trace(I), np.trace(I2), np.sum(I2 * I.T), np.sum(I2 * I2.T)][:kmax]
    return [float(np.real(x)) for x in m]


def pow2_or_zero(v):
    """True if v is zero or a power of two (the values allowed for a stabilizer state)."""
    return abs(v) < 1e-7 or abs(np.log2(abs(v)) - round(np.log2(abs(v)))) < 1e-6


B4 = ((0,), (1,), (2,), (3,))
FAILED = []


def expect(statement, condition):
    """Record a statement of the paper; the script exits with status 1 if any of them is false."""
    print(f"   [{'ok' if condition else 'FAIL'}] {statement}")
    if not condition:
        FAILED.append(statement)


print("== 1. AME(4,4) state of Fig. 2: graph state of the eleven couplings +-1 ==")
J44, _ = entry(r"AME$(4,4)$, Fig.~\ref{fig:graphs}")
J11 = {p: v for p, v in J44.items() if abs(v) == 1}
for name, J in (("eleven couplings +-1", J11), ("all fifteen couplings", J44)):
    psi = ising_state(8, J)
    entropies = [entropy(psi, 4, 4, S) for S in ((0, 1), (0, 2), (0, 3))]
    print(f"   {name}: S_vN of AB|CD, AC|BD, AD|BC =", [round(s, 6) for s in entropies])
    if name.startswith("eleven"):
        expect("Sec. III A: the eleven couplings +-1 alone give S_vN = 3 on the cut AB|CD", abs(entropies[0] - 3) < 1e-9)
    else:
        expect("Sec. III A: with all fifteen couplings every balanced cut has S_vN = 4", max(abs(s - 4) for s in entropies) < 1e-9)

print("== 2. free couplings of the graph states ==")


def scan(key, N, n, d, m, expected):
    """Uncoupled pairs of qubits in different parties: which keep the state AME, and which of those change m_2.
    expected = (pairs, free, m_2 unchanged, m_2 changed) as stated in the paper."""
    base, _ = entry(key); party = lambda q: (q - 1) // m
    pairs = [(i, j) for i, j in itertools.combinations(range(1, N + 1), 2) if party(i) != party(j) and (i, j) not in base]
    m20 = grouped_moments(ising_state(N, base), n, d, B4)[1]
    keep, change, same = [], [], []
    for p in pairs:
        if all(loss(ising_state(N, {**base, p: v}), n, d) < 1e-10 for v in (0.5, 0.3, -0.71)):
            keep.append(p); m2 = grouped_moments(ising_state(N, {**base, p: 0.5}), n, d, B4)[1]
            (change if abs(m2 - m20) > 1e-6 else same).append((p, round(m2, 4)))
    print(f"   {key}: uncoupled inter-party pairs {len(pairs)}, free {len(keep)}, m_2 unchanged at J = 1/2: {len(same)},"
          f" changed: {len(change)}")
    print("     changed:", change); print("     unchanged:", [p for p, _ in same])
    expect(f"{key}: {expected[0]} uncoupled pairs, {expected[1]} free, {expected[2]} leave m_2 unchanged, "
           f"{expected[3]} change it", (len(pairs), len(keep), len(same), len(change)) == expected)
    return base


base44 = scan(r"AME$(4,4)$, Fig.~\ref{fig:families}", 8, 4, 4, 2, (15, 12, 6, 6))
print("   AME(4,4) pair (6,8): largest loss over J in [-1, 1]:",
      round(max(loss(ising_state(8, {**base44, (6, 8): v}), 4, 4) for v in np.linspace(-1, 1, 41)), 6))
base48 = scan(r"AME$(4,8)$, Fig.~\ref{fig:family48}", 12, 4, 8, 3, (41, 30, 10, 20))

print("== 3. family curves ==")
dev2 = dev4 = dev48 = 0.0
for J in np.linspace(-1, 1, 21):
    m = grouped_moments(ising_state(8, {**base44, (2, 5): J}), 4, 4, B4, 4)
    dev2 = max(dev2, abs(m[1] - (256 - 64 * np.sin(np.pi * J) ** 2))); dev4 = max(dev4, abs(m[3] - (256 - 64 * np.sin(2 * np.pi * J) ** 2)))
for J in np.linspace(-1, 1, 9):
    m = grouped_moments(ising_state(12, {**base48, (1, 6): J}), 4, 8, B4)
    dev48 = max(dev48, abs(m[1] - (4096 - 1024 * np.sin(np.pi * J) ** 2)))
print(f"   AME(4,4): largest deviation from m_2 curve {dev2:.1e}, from m_4 curve {dev4:.1e} (21 values of J_25)")
print(f"   AME(4,8): largest deviation from m_2 curve {dev48:.1e} (9 values of J_16)")
expect("Eq. (29) and the m_4 curve of Sec. III A, Eq. (E1)", max(dev2, dev4, dev48) < 1e-6)

print("== 4. AME(5,4), grouping (A)(B)|(C)(DE) ==")
J54, f54 = entry(r"AME$(5,4)$")
for f in (0, .5, -.5, 1, .3, .77):
    psi = ising_state(10, with_free(J54, f54, [f])); m = grouped_moments(psi, 5, 4, ((0,), (1,), (2,), (3, 4)))
    print(f"   J_13 = {f:5}: residual {residual(psi, 5, 4):.1e}  m1 = {m[0]:.6f}  m2 = {m[1]:.6f}  m2^2 power of two: {pow2_or_zero(m[1] ** 2)}")
    expect(f"AME(5,4) at J_13 = {f}: AME, and Eq. (23) violated", residual(psi, 5, 4) < 1e-9 and not pow2_or_zero(m[1] ** 2))
    if f in (0, .5):
        expect(f"AME(5,4) at J_13 = {f}: grouped m_2 = {21 if f == 0 else 22.5}", abs(m[1] - (21 if f == 0 else 22.5)) < 1e-9)
print("== 4. AME(6,4), grouping (AB)(C)|(DE)(F) ==")
J64, f64 = entry(r"AME$(6,4)$")
for f in ((0, 0), (.5, 0), (0, .5), (.5, .5), (.3, 0), (0, .3), (.3, .8), (1, 1)):
    psi = ising_state(12, with_free(J64, f64, f)); m = grouped_moments(psi, 6, 4, ((0, 1), (2,), (3, 4), (5,)))
    fit = 4096 * (1 - np.sin(np.pi * f[0]) ** 2 / 4) * (1 - np.sin(np.pi * f[1]) ** 2 / 4)
    print(f"   (J_28, J_10,11) = {f}: residual {residual(psi, 6, 4):.1e}  m2 = {m[1]:.4f}  fit {fit:.4f}  m2^2 power of two: {pow2_or_zero(m[1] ** 2)}")
    expect(f"AME(6,4) at {f}: AME, grouped m_2 equal to the fit of Appendix E 3", residual(psi, 6, 4) < 1e-9 and abs(m[1] - fit) < 1e-6)

print("== 5. qutrits ==")
for key, n in ((r"AME$(4,3)$", 4), (r"AME$(5,3)$", 5), (r"AME$(6,3)$", 6)):
    K, fr = entry(key)
    for f in ((0,), (.5,), (.37,)) if fr else ((),):
        psi = qutrit_state(n, with_free(K, fr, f))
        print(f"   AME({n},3) free = {f}: residual {residual(psi, n, 3):.1e}  loss {loss(psi, n, 3):.1e}")
        expect(f"AME({n},3) with free couplings {f} is AME", residual(psi, n, 3) < 1e-9)
K53, f53 = entry(r"AME$(5,3)$")
print("   AME(5,3) grouped moments m1..m4, (A)(C)|(B)(DE) and (A)(B)|(C)(DE); 715/243 =", round(715 / 243, 6))
for f in (0, .5, .25, .1, 1, 1.5):
    psi = qutrit_state(5, with_free(K53, f53, [f]))
    print(f"     K_12 = {f:4}:", np.round(grouped_moments(psi, 5, 3, ((0,), (2,), (1,), (3, 4)), 4), 6),
          np.round(grouped_moments(psi, 5, 3, ((0,), (1,), (2,), (3, 4)), 4), 6))
K43, f43 = entry(r"AME$(4,3)$")
print("   AME(4,3) moments m1..m4 for free = 0, 0.5, 0.37:",
      [list(np.round(grouped_moments(qutrit_state(4, with_free(K43, f43, [f])), 4, 3, B4, 4), 6)) for f in (0, .5, .37)])
print("== summary ==")
print("   all statements hold" if not FAILED else f"   {len(FAILED)} statements FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
