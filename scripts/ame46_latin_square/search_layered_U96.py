"""Search for the six-level qudit sequence preparing the Latin-square AME(4,6) state psi96 (Appendix F 2; long run).

After the first evolution has created |Omega>_AC |Omega>_BD, psi96 needs U96 = 6 psi96 (a 36x36
real orthogonal matrix) acting on parties A and B, up to single-party unitaries before and after.
We look for U96 as a sequence of K coupling evolutions of a qubit-qutrit density-density/Ising Hamiltonian
between A and B, separated by single-party rotations:

    U = (R_A^K x R_B^K) exp(-i H_K) ... (R_A^1 x R_B^1) exp(-i H_1) (R_A^0 x R_B^0),
    H_k = sum_{alpha,beta} J^k_{alpha beta} O_alpha^A (x) O_beta^B,
    O in {Z, n, n^2, Z n, Z n^2}  (qubit Z, qutrit number operator n = diag(0,1,2), level a = 3x+y),

so every H_k is diagonal: Ising (ZZ), qubit-qutrit (Z n) and qutrit-qutrit density-density (n n, n^2 n,
...) couplings between the two six-level parties, 25 couplings per evolution. The R are arbitrary
single-party unitaries (local rotations of one qubit+qutrit party). The outer rotations R^0, R^K
absorb the local freedom, so the loss is the infidelity 1 - |Tr(U96^T U)|/36 directly.
CPU only. Usage: python search_layered_U96.py <K> <nstarts> <seed> <out.npz>
With --trajectory-weight, penalize departures from a declining AME loss
envelope and upward transitions at sampled points within each coupling evolution.
"""
import argparse
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from latin46_state import latin46

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("rounds", type=int)
parser.add_argument("starts", type=int)
parser.add_argument("random_seed", type=int)
parser.add_argument("output", type=Path)
parser.add_argument("--warm", type=Path)
parser.add_argument("--trajectory-weight", type=float, default=0)
parser.add_argument("--maxiter", type=int, default=20000)
args = parser.parse_args()
K, nstarts, seed, out = args.rounds, args.starts, args.random_seed, args.output
if min(K, nstarts, args.maxiter) < 1 or args.trajectory_weight < 0:
    parser.error("rounds, starts and maxiter must be positive; the weight must be nonnegative")
if out.suffix != ".npz" or out.exists():
    parser.error("output must be a new .npz file")
U96 = jnp.array(6 * latin46().reshape(36, 36))

x = np.repeat([0, 1], 3); y = np.tile([0, 1, 2], 2)          # level a = 3x + y
Z = 1 - 2 * x; n = y
single = np.array([Z, n, n**2, Z * n, Z * n**2], float)      # diagonal single-party operators
diagops = jnp.array([np.kron(a, b) for a in single for b in single])   # 25 x 36 (diagonals)

def herm(p):
    """Build a Hermitian generator from the upper triangle and diagonal."""
    iu = jnp.triu_indices(6, 1)
    M = jnp.zeros((6, 6), complex).at[iu].set(p[:15] + 1j * p[15:30])
    return M + M.conj().T + jnp.diag(p[30:36])

NR = 72                       # parameters of R_A x R_B
NP = (K + 1) * NR + K * 25

def rotation(parameters):
    """Return the combined product of the two single-qudit rotations."""
    return jnp.kron(jax.scipy.linalg.expm(-1j * herm(parameters[:36])),
                    jax.scipy.linalg.expm(-1j * herm(parameters[36:])))


def ame_loss(unitary):
    """Return the mean normalized excess purity for the state U/6."""
    state = unitary.reshape(6, 6, 6, 6) / 6
    # The AB|CD purity is exactly 1/36 for any unitary.
    purity_excess = 0.0
    for cut in ((0, 2, 1, 3), (0, 3, 1, 2)):
        reshaped = state.transpose(cut).reshape(36, 36)
        marginal = reshaped @ reshaped.conj().T
        purity_excess += jnp.sum(jnp.abs(marginal - jnp.eye(36) / 36)**2)
    return purity_excess / (3 * (1 - 1 / 36))


sample_fractions = jnp.arange(1, 5) / 4
progress = (jnp.arange(K)[:, None] + sample_fractions).ravel() / K
# The Bell state starts at L_AME=1/3. Suppress the late plateau while leaving
# the endpoint overlap, which fixes the state within the AME manifold, in the objective.
envelope = ((1 - progress)**2 / (1 + 60 * progress)) / 3


def build(p, trajectory):
    """Return the final unitary and the losses sampled within each coupling evolution when requested."""
    local = p[:(K + 1) * NR].reshape(K + 1, NR)
    diagonal = p[(K + 1) * NR:].reshape(K, 25) @ diagops

    def apply_round(unitary, controls):
        local_areas, energies = controls
        driven = rotation(local_areas) @ unitary
        evolved = jnp.exp(-1j * energies)[:, None] * driven
        if trajectory:
            phases = jnp.exp(-1j * sample_fractions[:, None] * energies)
            return evolved, jax.vmap(ame_loss)(phases[:, :, None] * driven)
        return evolved, None

    unitary, sampled = jax.lax.scan(apply_round, jnp.eye(36, dtype=complex),
                                    (local[:-1], diagonal))
    return rotation(local[-1]) @ unitary, sampled

def objective(p):
    """Return endpoint overlap loss plus the optional trajectory penalty."""
    terminal, sampled = build(p, args.trajectory_weight > 0)
    endpoint = 1 - jnp.abs(jnp.vdot(U96, terminal)) / 36
    if sampled is None:
        return endpoint
    sampled = sampled.ravel()
    rises = jnp.diff(jnp.concatenate((jnp.array([1 / 3]), sampled)))
    return endpoint + args.trajectory_weight * (
        jnp.mean(jnp.maximum(sampled - envelope, 0)**2)
        + jnp.mean(jnp.maximum(rises, 0)**2)
    )


value_and_gradient = jax.jit(jax.value_and_grad(objective))
evaluate = jax.jit(lambda p: build(p, True))


def scipy_objective(p):
    """Return the combined JAX value and gradient for L-BFGS-B."""
    value, gradient = value_and_gradient(p)
    return float(value), np.asarray(gradient)

rng = np.random.default_rng(seed); res = []
print(f"{K=} {nstarts=} {seed=} weight={args.trajectory_weight} devices={jax.devices()}", flush=True)
for s in range(nstarts):
    p0 = rng.normal(scale=1.0, size=NP)
    if s == 0 and args.warm:
        with np.load(args.warm) as prior:
            if int(prior["K"]) != K:
                parser.error("the warm start must have the requested number of rounds")
            p0 = prior["p"][0]
    print(f"Starting realization {s}", flush=True)
    o = minimize(scipy_objective, p0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=args.maxiter, gtol=1e-14, ftol=1e-16))
    terminal, sampled = evaluate(o.x)
    endpoint = float(1 - jnp.abs(jnp.vdot(U96, terminal)) / 36)
    print(f"K={K} realization {s}: infidelity {endpoint:.3e}, objective {o.fun:.3e}, "
          f"{o.nit} iterations, {o.message}", flush=True)
    res.append((endpoint, o.x, p0, np.asarray(sampled), o.fun, s, o.nit, str(o.message)))
    sorted_results = sorted(res, key=lambda result: result[0])
    with out.open("xb" if s == 0 else "wb") as checkpoint:
        np.savez(checkpoint, loss=[r[0] for r in sorted_results], p=[r[1] for r in sorted_results],
                 p_initial=[r[2] for r in sorted_results], loss_ame=[r[3] for r in sorted_results],
                 objective=[r[4] for r in sorted_results], realization_idx=[r[5] for r in sorted_results],
                 iterations=[r[6] for r in sorted_results], status=[r[7] for r in sorted_results],
                 K=K, random_seed=seed, trajectory_weight=args.trajectory_weight, maxiter=args.maxiter,
                 numpy_version=np.__version__, jax_version=jax.__version__,
                 warm_source=args.warm.name if args.warm else "")
