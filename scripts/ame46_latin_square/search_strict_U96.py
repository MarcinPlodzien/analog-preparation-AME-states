"""Search for the qubit-and-qutrit sequence of two-site evolutions preparing U96 (Appendix F 2 of the paper; long run).

Hardware model: each six-level party (A, B) is one qubit (x) and one qutrit (y), level a = 3x + y,
so A and B form four sites qA, tA, qB, tB. The protocol alternates

  drive layers   exp(-i h_k),  h_k = sum over sites of single-site drives
                 (qubit: X, Y, Z; qutrit: the eight Gell-Mann operators)  -> 22 drive strengths per layer
  coupling evolutions exp(-i H_k), H_k = sum of diagonal two-site couplings
                 between parties: Z_A Z_B, Z_A n_B, Z_A n_B^2, n_A Z_B, n_A^2 Z_B,
                                  n_A n_B, n_A n_B^2, n_A^2 n_B, n_A^2 n_B^2
                 within a party:  Z_A n_A, Z_A n_A^2, Z_B n_B, Z_B n_B^2      -> 13 couplings per evolution

  U = P_K Q_K P_{K-1} ... Q_1 P_0   (P = drive layer, Q = coupling evolution).

Every Hamiltonian acts on at most two sites. The loss is 1 - |Tr(U96^T U)|/36, so a vanishing loss
means U = U96 up to a global phase. This is stricter than needed: any party-local unitaries before
and after U96 would still give a state locally equivalent to psi96, but here the only local freedom
is that of the single-site drive layers P_0 and P_K.
CPU only. usage: python search_strict_U96.py <K> <nstarts> <seed> <out.npz>
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np, jax, jax.numpy as jnp, importlib.util
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
K, nstarts, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("l", os.path.join(here, "latin46_state.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
U96 = jnp.array(6 * m.latin46().reshape(36, 36))

I2, I3 = np.eye(2), np.eye(3)
X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1., -1.])
l = np.zeros((8, 3, 3), complex)
l[0][0, 1] = l[0][1, 0] = 1; l[1][0, 1] = -1j; l[1][1, 0] = 1j; l[2] = np.diag([1, -1, 0])
l[3][0, 2] = l[3][2, 0] = 1; l[4][0, 2] = -1j; l[4][2, 0] = 1j
l[5][1, 2] = l[5][2, 1] = 1; l[6][1, 2] = -1j; l[6][2, 1] = 1j; l[7] = np.diag([1, 1, -2]) / np.sqrt(3)
def site(op, which):                      # embed a single-site op into the 36-dim space of A,B
    ops = [I2, I3, I2, I3]; ops[which] = op
    out = ops[0]
    for o in ops[1:]: out = np.kron(out, o)
    return out
drives = [site(o, 0) for o in (X, Y, Zm)] + [site(o, 1) for o in l] + \
         [site(o, 2) for o in (X, Y, Zm)] + [site(o, 3) for o in l]
drives = jnp.array(np.array(drives))                      # 22 x 36 x 36
z = np.diag(Zm); n = np.arange(3.)
dq = lambda which, v: np.diag(site(np.diag(v), which)).real
Zs = [dq(0, z), dq(2, z)]; Ns = [dq(1, n), dq(3, n)]; N2 = [dq(1, n**2), dq(3, n**2)]
coup = [Zs[0]*Zs[1], Zs[0]*Ns[1], Zs[0]*N2[1], Ns[0]*Zs[1], N2[0]*Zs[1],
        Ns[0]*Ns[1], Ns[0]*N2[1], N2[0]*Ns[1], N2[0]*N2[1],
        Zs[0]*Ns[0], Zs[0]*N2[0], Zs[1]*Ns[1], Zs[1]*N2[1]]
coup = jnp.array(np.array(coup))                          # 13 x 36 (diagonals)
ND, NC = 22, 13
NP = (K + 1) * ND + K * NC

def build(p):
    U = jnp.eye(36, dtype=complex)
    for k in range(K + 1):
        h = jnp.einsum("k,kab->ab", p[k * ND:(k + 1) * ND], drives)
        U = jax.scipy.linalg.expm(-1j * h) @ U
        if k < K:
            J = p[(K + 1) * ND + NC * k:(K + 1) * ND + NC * (k + 1)]
            U = jnp.exp(-1j * (J @ coup))[:, None] * U
    return U

loss = lambda p: 1 - jnp.abs(jnp.trace(U96.T @ build(p))) / 36
f = jax.jit(loss); g = jax.jit(jax.grad(loss))
rng = np.random.default_rng(seed); res = []
for s in range(nstarts):
    p0 = rng.normal(scale=0.7, size=NP)
    o = minimize(lambda p: float(f(p)), p0, jac=lambda p: np.asarray(g(p)), method="L-BFGS-B",
                 options=dict(maxiter=30000, gtol=1e-14, ftol=1e-16))
    print(f"K={K} start {s}: infidelity {o.fun:.3e}", flush=True); res.append((o.fun, o.x))
    srt = sorted(res, key=lambda t: t[0])
    np.savez(out, loss=[t[0] for t in srt], p=np.array([t[1] for t in srt]), K=K)
