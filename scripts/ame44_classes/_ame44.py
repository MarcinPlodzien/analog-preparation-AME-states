"""Shared plain-numpy helpers for the AME(4,4) scripts of this folder (no ameq, no JAX).

Conventions (as in the paper): eight qubits q1..q8, qubit q1 is the most significant bit of a configuration, the
parties are A = (q1, q2), B = (q3, q4), C = (q5, q6), D = (q7, q8). A state is stored as a 4 x 4 x 4 x 4 array
psi[a, b, c, d] over the levels of the four ququarts.

Contents
  * the nine-edge AME(4,4) graph state of the figure 'Continuous family of AME(4,4) states' and the Ising
    evolution with couplings J_ij (qubits numbered from 1),
        psi_J(x) = 2^{-4} exp(-i (pi/4) sum_{i<j} J_ij z_i z_j),   z_i = 1 - 2 x_i      (the Ising evolution);
  * the AME test on the three balanced cuts and the moments m_k = Tr[I(U)^k] of the echo operator
        I(U) = S_24 (U^dag x U^dag) S_24 (U x U),   U = 4 psi reshaped to (A B) x (C D)  (Sec. II D; m_2, m_4 are written Tr I^2, Tr I^4 in parts of the code);
  * the overlap maximised over single-party unitaries, by alternating polar decompositions (Appendix A);
  * the Latin-square AME(4,4) state |psi_Latin> = (1/4) sum_ij |i,j>|Phi_ij> of Hontarenko and Zyczkowski (2026)
    (cells of Eq. (F2), Appendix F 1, transcribed from Fig. 2 of that reference) and the GF(4)
    stabilizer AME(4,4) state (1/4) sum_{x,y} |x, y, x+y, x+eta y> used as a control;
  * the replica form of the moments, m_k = d^{4k} <psi|^{(x)2k} Sigma_A x Sigma_B x Sigma_C x Sigma_D |psi>^{(x)2k}.
"""
import itertools

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# Ising evolution on eight qubits (qubits numbered from 1 as in the paper)
# ---------------------------------------------------------------------------------------------------------------
party = [0, 0, 1, 1, 2, 2, 3, 3]                                    # party of qubit q_{i+1}
pairs = [(i, j) for i in range(1, 9) for j in range(i + 1, 9) if party[i - 1] != party[j - 1]]   # 24 inter-party pairs
X = np.array(list(itertools.product([0, 1], repeat=8)))             # all 256 configurations, q1 most significant
Z = 1 - 2 * X                                                       # z_i = +-1
edges = [(1, 3), (1, 8), (2, 4), (2, 6), (3, 6), (3, 7), (4, 5), (4, 8), (5, 7)]   # nine-edge AME(4,4) graph


def state(Jd):
    """Final state of the Ising evolution for the couplings {(i, j): J_ij} (qubits from 1), as psi[a, b, c, d]."""
    ph = sum(v * Z[:, i - 1] * Z[:, j - 1] for (i, j), v in Jd.items())
    return (np.exp(-1j * np.pi / 4 * ph) / 16).reshape(4, 4, 4, 4)


cuts = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]                   # pairings AB|CD, AC|BD, AD|BC
idx = np.arange(256).reshape(4, 4, 4, 4)
P = np.zeros((256, 256))                                            # S_24: swaps the second party between copies
P[idx.transpose(0, 3, 2, 1).ravel(), idx.ravel()] = 1


def res(psi):
    """Largest entry of rho_S - 1/16 over the three balanced cuts (zero for an AME state)."""
    return max(np.abs((M := np.transpose(psi, o).reshape(16, 16)) @ M.conj().T - np.eye(16) / 16).max() for o in cuts)


def mom(psi):
    """(m_2, m_3, m_4), rounded to 4 digits, for the three pairings AB|CD, AC|BD, AD|BC."""
    out = []
    for o in cuts:
        U = 4 * np.transpose(psi, o).reshape(16, 16); UU = np.kron(U, U); I = P @ UU.conj().T @ P @ UU; I2 = I @ I
        out.append((round(np.trace(I2).real, 4), round(np.trace(I2 @ I).real, 4), round(np.trace(I2 @ I2).real, 4)))
    return out


def overlap_max(a, b, starts=40, maxsweep=3000, seed=0):
    """max over U_A..U_D of |<a| U_A x U_B x U_C x U_D |b>|^2 by alternating polar decompositions: with three
    unitaries fixed, the overlap is Tr(U_k M_k) and the optimal U_k is the unitary polar factor of M_k^*.
    Stops a start when the overlap changes by less than 1e-13, and stops early once 1 - 1e-9 is reached.
    Returns (best overlap rounded to 10 digits, number of starts used)."""
    rng = np.random.default_rng(seed); best = 0
    for s in range(starts):
        Us = [np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0] for _ in range(4)]
        prev = -1
        for sw in range(maxsweep):
            for k in range(4):
                bb = b
                for m in range(4):
                    if m != k: bb = np.moveaxis(np.tensordot(Us[m], bb, axes=([1], [m])), 0, m)
                M = np.tensordot(np.moveaxis(a.conj(), k, 0), np.moveaxis(bb, k, 0), axes=([1, 2, 3], [1, 2, 3]))
                W, S, Vh = np.linalg.svd(M.conj()); Us[k] = W @ Vh
            ov = np.sum(S) ** 2
            if abs(ov - prev) < 1e-13: break
            prev = ov
        best = max(best, ov)
        if best > 1 - 1e-9: break
    return round(best, 10), s + 1


# ---------------------------------------------------------------------------------------------------------------
# Latin-square AME(4,4) state of Hontarenko and Zyczkowski (2026) and the GF(4) stabilizer AME(4,4) state
# ---------------------------------------------------------------------------------------------------------------
d = 4
_LETTER = {'A': 0, 'B': 1, 'C': 2, 'D': 3}       # the letters A..D of the fourth party in Fig. 2 of the reference
_s = 1 / np.sqrt(2)
# cell (i, j) -> list of (amplitude, 'kL'), k = level of C, L = letter of the level of D
cells = {(0, 0): [(1, '0A')], (0, 1): [(1, '1C')], (0, 2): [(_s, '2B'), (_s, '3D')], (0, 3): [(_s, '2B'), (-_s, '3D')],
         (1, 0): [(1, '2D')], (1, 1): [(1, '3B')], (1, 2): [(_s, '0C'), (-_s, '1A')], (1, 3): [(_s, '0C'), (_s, '1A')],
         (2, 0): [(_s, '1B'), (_s, '3C')], (2, 1): [(_s, '0D'), (-_s, '2A')],
         (2, 2): [(-.5, '0B'), (-.5, '1D'), (-.5, '2C'), (.5, '3A')], (2, 3): [(.5, '0B'), (-.5, '1D'), (.5, '2C'), (.5, '3A')],
         (3, 0): [(_s, '1B'), (-_s, '3C')], (3, 1): [(_s, '0D'), (_s, '2A')],
         (3, 2): [(.5, '0B'), (.5, '1D'), (-.5, '2C'), (.5, '3A')], (3, 3): [(-.5, '0B'), (.5, '1D'), (.5, '2C'), (.5, '3A')]}


def latin_square_state():
    """|psi_Latin> = (1/4) sum_ij |i, j> |Phi_ij> as a real 4x4x4x4 array (36 nonzero amplitudes)."""
    T = np.zeros((d,) * 4)
    for (i, j), terms in cells.items():
        for c, kl in terms: T[i, j, int(kl[0]), _LETTER[kl[1]]] += c
    return T / d


def gf4_stabilizer_state():
    """(1/4) sum_{x,y in GF(4)} |x, y, x + y, x + eta y>, eta^2 + eta + 1 = 0; GF(4) = {0, 1, w, w^2} -> 0..3,
    addition = XOR, multiplication table `mul`."""
    mul = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]])
    cl = np.zeros((d,) * 4)
    for x in range(4):
        for y in range(4): cl[x, y, x ^ y, x ^ mul[2, y]] = 1 / 4
    return cl


def is_ame(psi):
    """Largest entry of rho_S - 1/16 over the three balanced cuts."""
    r = []
    for order in cuts:
        M = np.transpose(psi, order).reshape(16, 16); r.append(np.abs(M @ M.conj().T - np.eye(16) / 16).max())
    return max(r)


def moments(psi, order=(0, 1, 2, 3), ks=(2, 3, 4)):
    """[m_k for k in ks], rounded to 6 digits, for the pairing given by `order` (dense echo operator)."""
    U = d * np.transpose(psi, order).reshape(16, 16)
    UU = np.kron(U, U)                       # rows (a b a' b'), columns (c e c' e')
    I = P @ UU.conj().T @ P @ UU
    return [np.trace(np.linalg.matrix_power(I, k)).real.round(6) for k in ks]


# ---------------------------------------------------------------------------------------------------------------
# Replica form of the moments (Appendix B 3)
# ---------------------------------------------------------------------------------------------------------------
def trace_perms(k):
    """For each party X, the map from the 2k factors psi (replica (l, s), l = factor of I^k, s = copy) to the
    factors psi* they are contracted with in Tr[I(U)^k], I = S_D (U^dag x U^dag) S_B (U x U).
    A is the identity, B exchanges s, C shifts l -> l + 1 (mod k), D does both."""
    links = {X: {} for X in 'ABCD'}
    for l in range(k):
        for s in range(2):
            links['A'][(l, s)] = (l, s)              # output a of U(l, s) goes straight to U^dag(l, s)
            links['B'][(l, s)] = (l, 1 - s)          # output b is swapped between the copies by S_B
            ln = (l + 1) % k                         # inputs c, e of U(l+1, s) come from U^dag(l, s); the trace closes
            links['C'][(ln, s)] = (l, s)
            links['D'][(ln, s)] = (l, 1 - s)         # input e is swapped between the copies by S_D
    return links


def perm_moment(psi, links, k):
    """m_k = d^{4k} <psi|^{(x)2k} Sigma_A x ... x Sigma_D |psi>^{(x)2k} by one einsum over 4k amplitudes."""
    d_ = psi.shape[0]; n = 2 * k
    Ulabels = [(l, s) for l in range(k) for s in range(2)]
    letters = iter('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
    lab = {}
    terms = []; ops = []
    for Xp in 'ABCD':
        for u in Ulabels: lab[(Xp, u)] = next(letters)
    for u in Ulabels:
        terms.append(''.join(lab[(Xp, u)] for Xp in 'ABCD')); ops.append(psi)
    for v in Ulabels:
        sub = ''
        for Xp in 'ABCD':
            u = [uu for uu, vv in links[Xp].items() if vv == v][0]; sub += lab[(Xp, u)]
        terms.append(sub); ops.append(psi.conj())
    return d_ ** (2 * n) * np.einsum(','.join(terms) + '->', *ops, optimize='greedy')
