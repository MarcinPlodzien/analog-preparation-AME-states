#!/usr/bin/env python3
"""Search for AME(4,4) states of the eight-qubit Ising evolution and record their local-unitary class (Appendix B 4; Sec. III A
for the Latin-square state).

Variables: the 24 couplings J_ij between qubits of different parties (parties (q1 q2)(q3 q4)(q5 q6)(q7 q8)).
State: psi_J(x) = 2^-4 exp(-i (pi/4) sum J_ij z_i z_j) (the Ising evolution). For each start the couplings are drawn
uniformly from [-1, 1) (numpy default_rng(seed)) and minimised by L-BFGS-B (SciPy, gradients by JAX autodiff,
maxiter 8000) of
  mode census : L_AME alone (mean normalised excess purity of the three balanced cuts, Sec. II C);
  mode target : L_AME + w * mean over the pairings of ((m_2 - 208)/256)^2 + ((m_4 - 256)/256)^2, the penalty that
                steers the moments towards those of the Latin-square state of Hontarenko and Zyczkowski (2026).
The moments m_2, m_3, m_4 of the echo operator are recorded for the three pairings AB|CD, AC|BD, AD|BC.
Output: it2_<mode>_<w>_<seed>.json (list of {L, ms, J} per start) in OUT_DIR (default outputs/ame44_classes/).
Stored runs (data/derived/ame44_classes/, *.out = console logs):
  census 0 80 10|11|12          -> 240 starts with the loss alone (column 'loss alone' of the table)
  target 1.0 60 1|2|3|4|5|6     -> 360 starts with the penalty (column 'steered')
  target 10.0 60 7|8|9          -> 180 further starts with a ten times larger penalty (not used in the table)
Classify the stored runs with collect_ame44_classes.py. CPU only (JAX_PLATFORMS=cpu).

Usage: python scripts/ame44_classes/run_ame44_class_search.py MODE W NSTART SEED [OUT_DIR]
"""
import os, sys, json
os.environ["JAX_PLATFORMS"] = "cpu"   # CPU only; must be set before jax is imported
import jax, jax.numpy as jnp, numpy as np, itertools
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
mode=sys.argv[1]; w=float(sys.argv[2]); nstart=int(sys.argv[3]); seed=int(sys.argv[4])
out_dir=sys.argv[5] if len(sys.argv)>5 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","outputs","ame44_classes")
os.makedirs(out_dir,exist_ok=True)
m2t,m4t=208.,256.                       # target moments: Latin-square AME(4,4) state
party=[0,0,1,1,2,2,3,3]
pairs=[(i,j) for i in range(8) for j in range(i+1,8) if party[i]!=party[j]]
X=np.array(list(itertools.product([0,1],repeat=8))); Z=1-2*X
ZZ=jnp.array(                            # z_i z_j for every configuration and inter-party pair
    np.stack([Z[:,i]*Z[:,j] for i,j in pairs]))
cuts=[(0,1,2,3),(0,2,1,3),(0,3,1,2)]
# S_24: swaps the second party between the two copies (echo operator I = S24 (U^dag x U^dag) S24 (U x U))
idx=np.arange(256).reshape(4,4,4,4); P=np.zeros((256,256)); P[idx.transpose(0,3,2,1).ravel(),idx.ravel()]=1; P=jnp.array(P)
def stats(J):
    """(L_AME, moments [[m2, m3, m4] per pairing]) of the Ising state with couplings J."""
    psi=(jnp.exp(-1j*jnp.pi/4*(J@ZZ))/16).reshape(4,4,4,4); L=0.; ms=[]
    for o in cuts:
        M=jnp.transpose(psi,o).reshape(16,16); rho=M@M.conj().T
        L=L+(jnp.sum(jnp.abs(rho)**2)-1/16)/(1-1/16)        # normalised excess purity e_S of the cut
        U=4*M; UU=jnp.kron(U,U); I=P@UU.conj().T@P@UU; I2=I@I
        ms.append(jnp.stack([jnp.trace(I2).real,jnp.trace(I2@I).real,jnp.trace(I2@I2).real]))
    return L/3, jnp.stack(ms)
def loss(J):
    L,ms=stats(J)
    if mode=="census": return L
    return L+w*jnp.mean(((ms[:,0]-m2t)/256)**2+((ms[:,2]-m4t)/256)**2)
vg=jax.jit(jax.value_and_grad(loss)); st=jax.jit(stats)
rng=np.random.default_rng(seed); out=[]
for s in range(nstart):
    J0=rng.uniform(-1,1,len(pairs))
    r=minimize(lambda x: tuple(np.asarray(v,float) for v in vg(jnp.array(x))),J0,jac=True,method="L-BFGS-B",options=dict(maxiter=8000,gtol=1e-13,ftol=1e-15))
    L,ms=st(jnp.array(r.x)); L=float(L); ms=np.asarray(ms).round(3).tolist()
    out.append(dict(L=L,ms=ms,J=r.x.tolist()))
    print(mode,w,"start",s,"L_AME",f"{L:.2e}","moments",ms,flush=True)
json.dump(out,open(os.path.join(out_dir,f"it2_{mode}_{w}_{seed}.json"),"w"))
