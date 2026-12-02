#!/usr/bin/env python3
"""From-scratch check of the Latin-square AME(4,4) state and of the local-unitary overlaps of Sec. III A
(Eqs. (25)-(27), (F1), (F2)).

(a) The Latin-square state |psi_Latin> = (1/4) sum_ij |i,j>|Phi_ij> of Eq. (F1), with the sixteen cells of Eq. (F2)
    (Fig. 2 of Hontarenko and Zyczkowski (2026), arXiv:2610.17170), is AME with 36 nonzero amplitudes and (m_2, m_4) = (208, 256).
(b) The thirteen couplings of Table IV (data/ame44_latin_square_couplings.json) prepare it up to unitaries within
    the parties: the overlap of Eq. (27), maximised over U_A, ..., U_D, equals one.
(c) The fifteen couplings of Fig. 2 prepare the state |AME(4,4)> of Eqs. (25), (26), the state of Casas et al. (2026), in the same sense.
(d) Control: the Latin-square state and the state of Fig. 2 have different moments, so their maximised overlap
    stays below one.
Overlap maximisation (Appendix A 2): one single-party unitary at a time is replaced by the unitary factor of the polar
decomposition of its overlap matrix, from random Haar starts (numpy.random.default_rng(11)).
Only numpy.
Run: python verify/from_scratch/check_latin_square_and_lu_overlaps.py
"""
import numpy as np

from common import Report, ame_residual, echo_moments, qubit_state, row

rng = np.random.default_rng(11)
rep = Report("Latin-square AME(4,4) state and maximised local-unitary overlaps")
s2 = 1 / np.sqrt(2)
CELLS = {(0, 0): {(0, 0): 1}, (0, 1): {(1, 2): 1}, (1, 0): {(2, 3): 1}, (1, 1): {(3, 1): 1},
         (0, 2): {(2, 1): s2, (3, 3): s2}, (0, 3): {(2, 1): s2, (3, 3): -s2},
         (1, 2): {(0, 2): s2, (1, 0): -s2}, (1, 3): {(0, 2): s2, (1, 0): s2},
         (2, 0): {(1, 1): s2, (3, 2): s2}, (3, 0): {(1, 1): s2, (3, 2): -s2},
         (2, 1): {(0, 3): s2, (2, 0): -s2}, (3, 1): {(0, 3): s2, (2, 0): s2},
         (2, 2): {(0, 1): -.5, (1, 3): -.5, (2, 2): -.5, (3, 0): .5}, (2, 3): {(0, 1): .5, (1, 3): -.5, (2, 2): .5, (3, 0): .5},
         (3, 2): {(0, 1): .5, (1, 3): .5, (2, 2): -.5, (3, 0): .5}, (3, 3): {(0, 1): -.5, (1, 3): .5, (2, 2): .5, (3, 0): .5}}
latin = np.zeros((4, 4, 4, 4))
for (i, j), cell in CELLS.items():
    for (k, l), a in cell.items():
        latin[i, j, k, l] = a / 4
G = np.array([[sum(CELLS[a].get(kl, 0) * CELLS[b].get(kl, 0) for kl in CELLS[a]) for b in sorted(CELLS)] for a in sorted(CELLS)])
rep.compare("Eq. (F2): the sixteen cells are orthonormal, max |G - 1|", 0.0, np.abs(G - np.eye(16)).max(), 1e-12)
rep.compare("Latin-square state: nonzero amplitudes", 36, int(np.count_nonzero(latin)), 0)
rep.compare("Latin-square state: AME residual", 0.0, ame_residual(latin), 1e-12)
m = echo_moments(latin.reshape(-1), (4, 4, 4, 4))
rep.compare("Latin-square state: m_2", 208, m[2], 1e-9)
rep.compare("Latin-square state: m_4", 256, m[4], 1e-9)


def haar(d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / abs(np.diag(r)))


def apply_local(Us, S):
    """(U_A x U_B x U_C x U_D) applied to a (4, 4, 4, 4) tensor."""
    T = S
    for q, U in enumerate(Us):
        T = np.moveaxis(np.tensordot(U, T, axes=([1], [q])), 0, q)
    return T


def max_lu_overlap(phi, psi, starts=200, sweeps=400):
    """max over U_A..U_D of |<phi| U_A x U_B x U_C x U_D |psi>|^2, Eq. (27), for four parties of dimension 4."""
    P, S = phi.reshape(4, 4, 4, 4), psi.reshape(4, 4, 4, 4)
    best = 0.0
    for _ in range(starts):
        Us = [haar(4) for _ in range(4)]
        for _ in range(sweeps):
            for p in range(4):
                others = [U if q != p else np.eye(4) for q, U in enumerate(Us)]
                T = apply_local(others, S)
                M = np.tensordot(np.moveaxis(T, p, 0), np.moveaxis(P.conj(), p, 0), axes=([1, 2, 3], [1, 2, 3]))
                u, _, vh = np.linalg.svd(M)
                Us[p] = (u @ vh).conj().T          # maximises |Tr(U_p M)|
        best = max(best, abs(np.vdot(P, apply_local(Us, S))) ** 2)
        if best > 1 - 1e-12:
            break
    return best


s13 = qubit_state(row("AME(4,4), Latin")["J"], 8)
s15 = qubit_state(row("AME(4,4), Fig. 2")["J"], 8)
rep.compare("Eq. (27): Latin-square state vs thirteen couplings (Table IV)", 1.0, max_lu_overlap(latin, s13), 1e-9)
Lam = np.array([1, 1, -1j, 1j, 1j, 1j, 1, -1, 1j, -1, 1, 1j, 1j, -1, -1, -1j])
H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
k = np.arange(16)
C = np.diag((-1.0) ** (((k >> 3) & 1) * ((k >> 1) & 1) + ((k >> 2) & 1) * (k & 1)))
H4 = np.kron(np.kron(H1, H1), np.kron(H1, H1))
casas = ((C @ H4 @ np.diag(Lam) @ H4 @ C) / 4).reshape(-1)      # Eqs. (25), (26): amplitudes U_AME / 4
rep.compare("Eq. (27): |AME(4,4)> of Eq. (25) vs fifteen couplings of Fig. 2", 1.0, max_lu_overlap(casas, s15), 1e-9)
control = max_lu_overlap(latin, s15, starts=60)
rep.compare("control: Latin-square state vs Fig. 2 state stays below one", True, control < 0.999, 0)
print(f"control overlap: {control:.4f}")
rep.finish()
