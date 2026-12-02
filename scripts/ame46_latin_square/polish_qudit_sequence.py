"""Six-level qudit sequence of 16 coupling evolutions preparing U96 (Latin-square AME(4,6), Appendix F 2 of the paper).

Input: a sequence from search_layered_U96.py (party-local rotations R^k_A x R^k_B alternating with
diagonal coupling evolutions exp(-i sum J O_A O_B), O in {Z, n, n^2, Zn, Zn^2}).
1. Polish: Levenberg-Marquardt on the residual U(p) - e^{i phi} U96 (all entries), to machine precision.
2. Drives: write every 6x6 rotation R as a product of two-level rotations between adjacent levels
   a <-> a+1 (resonant drives with integrated strength theta and phase phi) followed by single-level phase shifts:
      G_{a}(theta, phi) = exp(-i theta (e^{i phi} |a+1><a| + e^{-i phi} |a><a+1|) )  on levels (a, a+1),
   at most 15 two-level rotations per drive layer (elimination column by column, bottom-up).
3. Verify: rebuild U from the drive list alone, apply it to the Bell pairs, check U = e^{i phi} U96,
   AME on all three cuts, overlap with psi96.
Stores everything (polished parameters, the full drive list, residuals) in an .npz and a .json.
usage: python polish_qudit_sequence.py <in.npz> <out_stem>
"""
import os, sys, json
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np, jax, jax.numpy as jnp, importlib.util
from scipy.optimize import least_squares
from scipy.linalg import expm
jax.config.update("jax_enable_x64", True)
inp, stem = sys.argv[1], sys.argv[2]
d = np.load(inp); p0 = np.array(d["p"][0]); K = int(d["K"])
spec = importlib.util.spec_from_file_location("l", "latin46_state.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
psi96 = m.latin46().reshape(6, 6, 6, 6); U96 = 6 * psi96.reshape(36, 36)

x = np.repeat([0, 1], 3); y = np.tile([0, 1, 2], 2); Z = 1 - 2 * x; n = y
single = [Z, n, n**2, Z * n, Z * n**2]; NAMES = ["Z", "n", "n^2", "Zn", "Zn^2"]
diag = jnp.array([np.kron(a, b) for a in single for b in single]); NR = 72

def herm(q):
    iu = jnp.triu_indices(6, 1)
    M = jnp.zeros((6, 6), complex).at[iu].set(q[:15] + 1j * q[15:30])
    return M + M.conj().T + jnp.diag(q[30:36])
def build(p):
    U = jnp.eye(36, dtype=complex)
    for k in range(K + 1):
        r = p[k*NR:(k+1)*NR]
        U = jnp.kron(jax.scipy.linalg.expm(-1j*herm(r[:36])), jax.scipy.linalg.expm(-1j*herm(r[36:]))) @ U
        if k < K:
            J = p[(K+1)*NR + 25*k:(K+1)*NR + 25*(k+1)]; U = jnp.exp(-1j * (J @ diag))[:, None] * U
    return U
U96j = jnp.array(U96)
def resid(q):                                   # q = (p, phi)
    D = build(q[:-1]) - jnp.exp(1j * q[-1]) * U96j
    return jnp.concatenate([D.real.ravel(), D.imag.ravel()])
rj = jax.jit(resid); Jj = jax.jit(jax.jacfwd(resid))
U0 = np.array(build(jnp.array(p0))); phi0 = np.angle(np.trace(U96.T @ U0))
q0 = np.append(p0, phi0)
print("before polish: max|U - e^{i phi}U96| =", np.abs(np.array(rj(q0))).max(), flush=True)
sol = least_squares(lambda q: np.array(rj(q)), q0, jac=lambda q: np.array(Jj(q)), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
p = sol.x[:-1]; print("after polish:  max|U - e^{i phi}U96| =", np.abs(sol.fun).max(), " nfev", sol.nfev, flush=True)
np.savez(stem + "_polished_only.npz", p_polished=sol.x[:-1], p_input=p0, K=K, phi=sol.x[-1])   # saved before the decomposition into two-level rotations

# ---- decomposition of every rotation into two-level (adjacent-level) rotations, numpy only ----
def givens_decompose(R):
    """R (6x6 unitary) = diag(e^{i delta}) . G_list[-1] ... G_list[0]  with G on adjacent levels.
    Returns list of (a, theta, phi) applied in order, and the final phases delta."""
    W = R.copy(); applied = []
    for c in range(5):
        for r in range(5, c, -1):                 # zero W[r, c] using rows (r-1, r)
            a_, b_ = W[r-1, c], W[r, c]
            if abs(b_) < 1e-15: continue
            th = np.arctan2(abs(b_), abs(a_)); ph = np.angle(b_) - np.angle(a_) if abs(a_) > 1e-15 else np.angle(b_)
            # G with G @ (a_, b_)^T = (*, 0): G = [[cos, e^{-i ph} sin],[-e^{i ph} sin, cos]]
            G = np.eye(6, dtype=complex)
            G[r-1, r-1] = np.cos(th); G[r-1, r] = np.exp(-1j*ph)*np.sin(th)
            G[r, r-1] = -np.exp(1j*ph)*np.sin(th); G[r, r] = np.cos(th)
            W = G @ W; applied.append((r-1, th, ph, G))
    delta = np.angle(np.diag(W))                  # W is diagonal now
    # R = G_1^dag G_2^dag ... diag(e^{i delta}); in time order: first diag phases, then G_last^dag ... G_1^dag
    givens = []
    for (a, th, ph, G) in reversed(applied):
        Gd = G.conj().T                            # Gd = exp(-i th (e^{i ph}|a+1><a| + h.c.)) up to the sign convention below
        givens.append((a, th, ph, Gd))
    return delta, givens
def two_level_matrix(a, th, ph):
    H = np.zeros((6, 6), complex); H[a+1, a] = np.exp(1j*ph); H[a, a+1] = np.exp(-1j*ph)
    return expm(-1j * th * H)

def herm_np(q):
    M = np.zeros((6, 6), complex); iu = np.triu_indices(6, 1); M[iu] = q[:15] + 1j*q[15:30]
    return M + M.conj().T + np.diag(q[30:36])
record = {"K": K, "rotations": [], "evolutions": []}
Urebuilt = np.eye(36, dtype=complex); n_rotations = 0; maxdev = 0
for k in range(K + 1):
    r = p[k*NR:(k+1)*NR]; locs = []
    for party, qq in (("A", r[:36]), ("B", r[36:])):
        R = expm(-1j * herm_np(qq)); delta, givens = givens_decompose(R)
        # rebuild R from the two-level rotations only: first phases, then the rotations in order
        Rb = np.diag(np.exp(1j*delta)).astype(complex); plist = []
        for (a, th, ph, Gd) in givens:
            ph = ph + np.pi / 2                    # G^dag = exp(-i th (e^{i(ph+pi/2)}|a+1><a| + h.c.))
            P = two_level_matrix(a, th, ph)
            assert np.abs(P - Gd).max() < 1e-12, np.abs(P - Gd).max()
            Rb = P @ Rb; plist.append({"levels": [int(a), int(a)+1], "area": float(th), "phase": float(np.mod(ph, 2*np.pi))})
        maxdev = max(maxdev, np.abs(Rb - R).max()); n_rotations += len(plist)
        locs.append((Rb, {"party": party, "phase_shifts": [float(v) for v in delta], "two_level_rotations": plist}))
    Urebuilt = np.kron(locs[0][0], locs[1][0]) @ Urebuilt
    record["rotations"].append([locs[0][1], locs[1][1]])
    if k < K:
        J = p[(K+1)*NR + 25*k:(K+1)*NR + 25*(k+1)]
        Urebuilt = np.exp(-1j * (J @ np.array(diag)))[:, None] * Urebuilt
        record["evolutions"].append({f"{NAMES[i]}_A {NAMES[j]}_B": float(J[5*i+j]) for i in range(5) for j in range(5)})
ov = np.trace(U96.T @ Urebuilt) / 36
psi = (Urebuilt / 6).reshape(6, 6, 6, 6)
cuts = {}
for name, perm in [("AB|CD", (0,1,2,3)), ("AC|BD", (0,2,1,3)), ("AD|BC", (0,3,1,2))]:
    M = np.transpose(psi, perm).reshape(36, 36); cuts[name] = float(np.abs(M @ M.conj().T - np.eye(36)/36).max())
check = {"max_rotation_rebuild_error": float(maxdev), "two_level_rotations_total": n_rotations, "two_level_rotations_per_layer_max": 15,
         "abs_overlap_U96": float(abs(ov)), "max_abs_U_minus_phase_U96": float(np.abs(Urebuilt - ov/abs(ov)*U96).max()),
         "AME_residuals": cuts, "overlap_psi96": float(abs(np.vdot(psi96.ravel(), psi.ravel()))),
         "max_abs_coupling": float(np.abs(p[(K+1)*NR:]).max()), "source": os.path.basename(inp)}
record["check"] = check
np.savez(stem + ".npz", p_polished=p, p_input=p0, K=K, phi=sol.x[-1])
json.dump(record, open(stem + ".json", "w"), indent=1)
print(json.dumps(check, indent=1))
