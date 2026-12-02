"""Local-unitary invariants of four-party states: the moments m_k of the echo operator (Sec. II D and Appendix B of the paper),
    I(U) = S_24 (U^dag x U^dag) S_24 (U x U),     U = d * psi reshaped to d^2 x d^2,     m_k = Tr[I(U)^k]
(rows: parties 1, 2; columns: parties 3, 4), S_24 swaps the second and fourth tensor factor of U x U.
The moments are unchanged by single-party unitaries (Rather et al. (2023)). The code calls m_2 and m_4 'Tr I^2' and
'Tr I^4'. A second moment m_2 < d^4 excludes local equivalence to a stabilizer state (the stabilizer criterion).

trace_I_squared       : tensor-network contraction of eight copies of the state (no d^4 x d^4 matrix; jax, differentiable)
trace_I_squared_dense : the d^4 x d^4 echo operator built explicitly (check; numpy or jax)
trace_I_power_dense   : Tr[I(U)^k] for any power k (numpy; e.g. Tr I^4 = 160 for the non-stabilizer AME(4,4) state)
local_dim = d is the dimension of each of the four parties.
"""
from __future__ import annotations

import numpy as np


def trace_I_squared(psi, local_dim: int):
    """Tr[I(U)^2] by contracting
        B[x, y] = Ud[x1, x4, y1, y4] Ud[x3, x2, y3, y2],   A[y, z] = U[y1, y2, z1, z2] U[y3, y4, z3, z4],
        Tr I^2 = sum B[x,y] A[y,z] B[z,w] A[w,x],     Ud[a, b, f, g] = conj U[f, g, a, b].
    Works with jax or numpy arrays (uses jax.numpy)."""
    import jax.numpy as jnp
    U = local_dim * psi.reshape(local_dim, local_dim, local_dim, local_dim)
    Ud = jnp.conj(jnp.transpose(U, (2, 3, 0, 1)))
    return jnp.real(jnp.einsum("adeh,cbgf,efij,ghkl,ilmp,kjon,mnab,opcd->",
                               Ud, Ud, U, U, Ud, Ud, U, U, optimize="optimal"))


def swap_qudits_2_and_4(local_dim: int) -> np.ndarray:
    """Permutation matrix |a b c e> -> |a e c b> on four qudits."""
    idx = np.arange(local_dim ** 4).reshape(local_dim, local_dim, local_dim, local_dim)
    perm = np.transpose(idx, (0, 3, 2, 1)).reshape(-1)
    S = np.zeros((local_dim ** 4, local_dim ** 4))
    S[perm, np.arange(local_dim ** 4)] = 1
    return S


def invariant_matrix(psi, local_dim: int) -> np.ndarray:
    """The d^4 x d^4 echo operator I(U) (numpy)."""
    U = local_dim * np.asarray(psi).reshape(local_dim * local_dim, local_dim * local_dim)
    UU = np.kron(U, U)
    S = swap_qudits_2_and_4(local_dim)
    return S @ UU.conj().T @ S @ UU


def trace_I_power_dense(psi, local_dim: int, power: int = 2) -> float:
    """Moment m_k = Tr[I(U)^k] from the dense matrix (numpy)."""
    I = invariant_matrix(psi, local_dim)
    return float(np.real(np.trace(np.linalg.matrix_power(I, power))))


def trace_I_squared_dense(psi, local_dim: int):
    """Tr[I(U)^2] from the dense matrix (jax, differentiable)."""
    import jax.numpy as jnp
    U = local_dim * psi.reshape(local_dim * local_dim, local_dim * local_dim)
    UU = jnp.kron(U, U)
    S = jnp.asarray(swap_qudits_2_and_4(local_dim)).astype(UU.dtype)
    I = S @ UU.conj().T @ S @ UU
    return jnp.real(jnp.trace(I @ I))


# ------------------------------------------------------------------------------------------------
# grouped moments for five and six parties (Appendix B 5)
# ------------------------------------------------------------------------------------------------
def _swap_factors_2_and_4(dim_a: int, dim_b: int) -> np.ndarray:
    """Permutation matrix on (dim_a dim_b dim_a dim_b) swapping the 2nd and 4th factors (dimension dim_b)."""
    n = dim_a * dim_b * dim_a * dim_b
    P = np.zeros((n, n))
    for i in range(dim_a):
        for j in range(dim_b):
            for k in range(dim_a):
                for l in range(dim_b):
                    P[((i * dim_b + l) * dim_a + k) * dim_b + j, ((i * dim_b + j) * dim_a + k) * dim_b + l] = 1
    return P


def _grouped_state_matrix(psi, party_dims, blocks):
    n = len(party_dims)
    T = np.asarray(psi).reshape(party_dims)
    order = [q for b in blocks for q in b]
    p, q, r, s = [int(np.prod([party_dims[i] for i in b])) for b in blocks]
    return np.transpose(T, order).reshape(p * q, r * s) * np.sqrt(p * q), (p, q, r, s)


def trace_I_squared_grouped(psi, party_dims, blocks) -> float:
    """Tr I^2 after grouping the parties into four blocks (b1, b2 | b3, b4) of dimensions d1, d2, d3, d4 (grouped moment m_2);
    party_dims lists the dimension of every party:
    U = sqrt(d1 d2) psi as a (d1 d2) x (d3 d4) matrix (rows: first two blocks), so that U U^dag = 1 for an AME state with
    d1 d2 <= d3 d4; I(U) = S_B (U^dag x U^dag) S_D (U x U), S_D (S_B) swapping the 2nd and 4th factors of dimension d2 (d4).
    In the code p, q, r, s = d1, d2, d3, d4.
    A product of single-party unitaries is a product of block unitaries, so Tr I^2 is a local-unitary invariant.
    Dense algorithm with d^4-size matrices, ~4096 x 4096 for the
    AME(5,4) and AME(6,4) groupings (A)(B)|(C)(DE) and (AB)(C)|(DE)(F). See trace_I_squared_grouped_fast for the same number."""
    M, (p, q, r, s) = _grouped_state_matrix(psi, party_dims, blocks)
    UU = np.kron(M, M)
    I = _swap_factors_2_and_4(r, s) @ np.kron(M.conj().T, M.conj().T) @ _swap_factors_2_and_4(p, q) @ UU
    return float(np.real(np.trace(I @ I)))


def trace_I_squared_grouped_fast(psi, party_dims, blocks) -> float:
    """Same as trace_I_squared_grouped, with the swaps applied as index permutations and U^dag x U^dag factor by factor."""
    M, (p, q, r, s) = _grouped_state_matrix(psi, party_dims, blocks)
    D = r * s * r * s
    X = np.kron(M, M).reshape(p, q, p, q, D).transpose(0, 3, 2, 1, 4).reshape(p * q, p * q, D)   # S_D (U x U)
    Md = M.conj().T                                                                               # (r s) x (p q)
    X = (Md @ X.reshape(p * q, -1)).reshape(r * s, p * q, D)                                      # (U^dag x 1) ...
    X = np.matmul(Md, X)                                                                          # (1 x U^dag) ...
    I = X.reshape(r, s, r, s, D).transpose(0, 3, 2, 1, 4).reshape(D, D)                         # S_B ...
    return float(np.real(np.sum(I * I.T)))


# four blocks of parties for the grouped invariant, by number of parties
PARTY_GROUPINGS = {5: [(0,), (1,), (2,), (3, 4)], 6: [(0, 1), (2,), (3, 4), (5,)]}   # (A)(B)|(C)(DE), (AB)(C)|(DE)(F)


def grouped_moments(psi, block_dims, powers=(2, 4)) -> dict:
    """Moments m_k = Tr I(U)^k of the grouped echo operator, Eqs. (19), (20) and (B10) of the paper.

    psi: flat state whose parties are already ordered and merged into four consecutive blocks of dimensions
    block_dims = (D1, D2, D3, D4); U = sqrt(D1 D2) psi as a (D1 D2) x (D3 D4) matrix; the exchanges act on block 2
    (output side of U) and on block 4 (input side). For four parties of dimension d use block_dims = (d, d, d, d).
    powers: subset of {1, 2, 3, 4}. Returns {k: complex m_k} (real up to rounding for the states of the paper).
    The dense operator has (D1 D2)^2 rows, so this is practical up to D1 D2 = 64."""
    D1, D2, D3, D4 = block_dims
    U = np.sqrt(D1 * D2) * np.asarray(psi).reshape(D1 * D2, D3 * D4)
    out_perm = np.arange((D1 * D2) ** 2).reshape(D1, D2, D1, D2).transpose(0, 3, 2, 1).reshape(-1)
    in_perm = np.arange((D3 * D4) ** 2).reshape(D3, D4, D3, D4).transpose(0, 3, 2, 1).reshape(-1)
    I = np.kron(U.conj().T, U.conj().T)[in_perm] @ np.kron(U, U)[out_perm]
    result = {}
    I2 = I @ I if (3 in powers or 4 in powers) else None
    for k in powers:
        if k == 1:
            result[1] = np.trace(I)
        elif k == 2:
            result[2] = np.sum(I * I.T)                 # Tr A^2 = sum_ij A_ij A_ji
        elif k == 3:
            result[3] = np.sum(I2 * I.T)
        elif k == 4:
            result[4] = np.sum(I2 * I2.T)
    return result

