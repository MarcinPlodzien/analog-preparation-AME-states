"""The loss L_AME, the residual Delta and the closed-form gradient (Sec. II C, Appendix A).

Balanced cuts: the subsets S of floor(n/2) parties; for even n only cuts containing party 0
are kept (S and its complement have the same spectrum).

    rho_S = M_S M_S^dagger                     reduced state from the amplitude matrix M_S (Sec. II C)
    e_S   = (Tr rho_S^2 - d^-|S|) / (1 - d^-|S|)   excess purity
    L_AME = mean_S e_S                         the loss L_AME
    Delta = max_S || rho_S - 1/d^|S| ||_HS     the residual Delta (Appendix A; AME iff Delta < 1e-6).
                                               Called r in the code (ame_residual); ||.||_HS = Frobenius norm.
    dL/dJ_ij = -(pi/4) sum_x z_i z_j g(x)      gradient of L_AME through the amplitudes (closed_form_loss_gradient);
                                               it equals the gradient of the explicit purity formula of the paper
                                               and the automatic-differentiation gradient (tests/test_core.py).

States are flat vectors with consecutive parties of equal dimension d = local_dim (see states.to_party_order);
n_parties = n, n_qubits = N.
"""
from __future__ import annotations

import itertools

import numpy as np


def balanced_cuts(n_parties: int) -> list[tuple[int, ...]]:
    """Subsets of floor(n/2) parties; for even n only those containing party 0."""
    k = n_parties // 2
    cuts = list(itertools.combinations(range(n_parties), k))
    if n_parties % 2 == 0:
        cuts = [c for c in cuts if 0 in c]
    return cuts


def _cut_matrix(state_tensor, cut, n_parties):
    """Amplitude matrix M_S (Sec. II C): rows = configurations of the parties in S, columns = the rest."""
    rest = tuple(p for p in range(n_parties) if p not in cut)
    d = state_tensor.shape[0]
    return np.transpose(state_tensor, tuple(cut) + rest).reshape(d ** len(cut), -1)


# ------------------------------------------------------------------------------------------------
# numpy versions (evaluation, figures)
# ------------------------------------------------------------------------------------------------
def excess_purities(psi, n_parties: int, local_dim: int) -> np.ndarray:
    """Excess purity e_S for every balanced cut (normalised state assumed)."""
    state_tensor = np.asarray(psi).reshape((local_dim,) * n_parties)
    k = n_parties // 2
    out = []
    for cut in balanced_cuts(n_parties):
        M = _cut_matrix(state_tensor, cut, n_parties)
        rho = M @ M.conj().T
        out.append((np.real(np.vdot(rho, rho)) - local_dim ** -k) / (1 - local_dim ** -k))
    return np.array(out)


def ame_loss(psi, n_parties: int, local_dim: int) -> float:
    """The loss L_AME: mean excess purity over the balanced cuts."""
    return float(np.mean(excess_purities(psi, n_parties, local_dim)))


def ame_residual(psi, n_parties: int, local_dim: int) -> float:
    """Residual Delta (r in the code): worst Hilbert-Schmidt (Frobenius) distance of a balanced marginal from the maximally mixed state."""
    state_tensor = np.asarray(psi).reshape((local_dim,) * n_parties)
    worst = 0.0
    for cut in balanced_cuts(n_parties):
        M = _cut_matrix(state_tensor, cut, n_parties)
        rho = M @ M.conj().T
        worst = max(worst, float(np.linalg.norm(rho - np.eye(len(rho)) / len(rho))))
    return worst


def closed_form_loss_gradient(couplings: np.ndarray, pairs, n_parties: int, local_dim: int, n_qubits: int) -> np.ndarray:
    """dL_AME/dJ_ij for the Ising evolution with couplings J (paper units) on `pairs`, by the chain rule through the
    amplitudes: d psi(x)/dJ_ij = -i (pi/4) z_i z_j psi(x) and d Tr rho_S^2 / d psi*(x) = 2 (rho_S M_S)(x), so
    dL/dJ_ij = -(pi/4) sum_x z_i z_j g(x) with g(x) = sum_S c 4 Im[psi*(x) (rho_S M_S)(x)].
    The parties must be consecutive blocks of log2(d) qubits."""
    from .states import z_products_table
    ZZ = z_products_table(n_qubits, pairs).astype(float)
    psi = np.exp(-1j * np.pi / 4 * (np.asarray(couplings) @ ZZ)) / 2 ** (n_qubits / 2)
    state_tensor = psi.reshape((local_dim,) * n_parties)
    cuts = balanced_cuts(n_parties)
    k = n_parties // 2
    g = np.zeros(2 ** n_qubits)
    c = 1.0 / (len(cuts) * (1 - local_dim ** -k))
    for cut in cuts:
        perm = tuple(cut) + tuple(q for q in range(n_parties) if q not in cut)
        M = np.transpose(state_tensor, perm).reshape(local_dim ** k, -1)
        rho = M @ M.conj().T
        rhoM = np.transpose((rho @ M).reshape((local_dim,) * n_parties), np.argsort(perm)).reshape(-1)
        g += c * 4 * np.imag(psi.conj() * rhoM)                 # g(x): derivative of the purities through psi(x)
    return -(np.pi / 4) * ZZ @ g                                  # chain rule to the couplings


# ------------------------------------------------------------------------------------------------
# jax version (optimisation)
# ------------------------------------------------------------------------------------------------
def make_jax_ame_loss(n_parties: int, local_dim: int):
    """Returns (ame_loss_of_state, purities) as jax functions of a flat state: ame_loss_of_state(psi) = L_AME
    (normalisation divided out),
    purities(psi) = unnormalised Tr rho_S^2 per balanced cut. Differentiable and jit-able."""
    import jax.numpy as jnp

    cuts = balanced_cuts(n_parties)
    k = n_parties // 2
    maximally_mixed_purity = float(local_dim) ** (-k)
    perms = [tuple(c) + tuple(q for q in range(n_parties) if q not in c) for c in cuts]

    def purities(psi):
        state_tensor = psi.reshape((local_dim,) * n_parties)
        out = []
        for perm in perms:
            M = jnp.transpose(state_tensor, perm).reshape(local_dim ** k, -1)
            G = M @ M.conj().T
            out.append(jnp.real(jnp.sum(jnp.abs(G) ** 2)))        # Tr rho^2 = sum_ab |rho_ab|^2
        return jnp.stack(out)

    def ame_loss_of_state(psi):
        nrm2 = jnp.real(jnp.vdot(psi, psi))
        p = purities(psi) / nrm2 ** 2
        return jnp.mean((p - maximally_mixed_purity) / (1.0 - maximally_mixed_purity))

    return ame_loss_of_state, purities
