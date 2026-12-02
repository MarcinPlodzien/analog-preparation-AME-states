#!/usr/bin/env python3
"""No AME(4,6) state from a single diagonal evolution (Sec. III E and Appendix A 2: minimising the loss over diagonal
phases between all pairs of six-level parties did not reach an AME state; smallest stored loss 1.4e-4; long run).

Four six-level parties start in the uniform superposition (amplitudes 1/36) and acquire diagonal two-party phases;
the loss L_AME of the three balanced cuts is minimised by L-BFGS-B (SciPy, gradients by JAX autodiff, maxiter 20000)
from phases drawn uniformly from [0, 2 pi) (numpy default_rng(seed)).
  mode party        : an arbitrary 6 x 6 phase table phi_XY(a, b) for each of the six pairs of parties (all diagonal
                      two-party couplings);
  mode qubit-qutrit : each party is a qubit and a qutrit, level a = 3x + y; phases are sums of products of z = 1 - 2x,
                      n = y, n^2 of the two parties (two-body couplings of the subsystems; a subset of mode party).
Prints the loss of every start; saves the parameters of the best start as ame46_<mode>_<seed>.npy in OUT_DIR
(default outputs/ame46_latin_square/). Stored runs (data/derived/ame46_latin_square/, *.out = console logs):
  party 40 1, party 60 11 | 12 | 13 | 14  -> 280 starts, smallest loss 1.4e-4;  qubit-qutrit 40 2 -> smallest 4.4e-4.
CPU only. 
Usage: python scripts/ame46_latin_square/search_ame46_diagonal_phases.py MODE NSTART SEED [OUT_DIR]
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"   # CPU only; must be set before jax is imported
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
mode=sys.argv[1]; nstart=int(sys.argv[2]); seed=int(sys.argv[3])
out_dir=sys.argv[4] if len(sys.argv)>4 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","outputs","ame46_latin_square")
os.makedirs(out_dir,exist_ok=True)
d=6; pairs=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
a=np.arange(6); xb=a//3; yt=a%3
if mode=="party":
    npar=6*36
    def phases(p):
        P=p.reshape(6,6,6); tot=jnp.zeros((6,)*4)
        for k,(i,j) in enumerate(pairs):
            shp=[1,1,1,1]; shp[i]=6; shp[j]=6
            # put table on axes i,j
            T=P[k] if i<j else P[k].T
            tot=tot+T.reshape(shp)
        return tot
else:
    # basis functions for one pair of parties: qubit-qubit z z, qutrit-qutrit n n and n^2 combos, qubit-qutrit z n, z n^2
    z=1-2*xb; n=yt.astype(float); n2=n**2
    feats_a=[z,n,n2]; # single-subsystem diagonal functions (non-constant)
    # two-body products between a subsystem of party i and one of party j: (z,z),(z,n),(z,n2),(n,z),(n2,z),(n,n),(n,n2),(n2,n),(n2,n2)
    combos=[(0,0),(0,1),(0,2),(1,0),(2,0),(1,1),(1,2),(2,1),(2,2)]
    B=np.stack([np.outer(feats_a[u],feats_a[v]) for u,v in combos])  # 9 x 6 x 6
    B=jnp.array(B); npar=6*len(combos)
    def phases(p):
        P=p.reshape(6,len(combos)); tot=jnp.zeros((6,)*4)
        for k,(i,j) in enumerate(pairs):
            T=jnp.tensordot(P[k],B,axes=1); shp=[1,1,1,1]; shp[i]=6; shp[j]=6
            tot=tot+T.reshape(shp)
        return tot
cuts=[(0,1,2,3),(0,2,1,3),(0,3,1,2)]
def loss(p):
    # uniform superposition of 6^4 configurations with diagonal phases; L_AME over the three balanced cuts
    psi=jnp.exp(1j*phases(p))/36.0
    L=0.
    for o in cuts:
        M=jnp.transpose(psi,o).reshape(36,36); rho=M@M.conj().T
        L=L+(jnp.sum(jnp.abs(rho)**2)-1/36)/(1-1/36)
    return L/3
vg=jax.jit(jax.value_and_grad(loss))
f=lambda p: tuple(np.asarray(v,dtype=float) for v in vg(jnp.array(p)))
rng=np.random.default_rng(seed); best=(9,None)
for s in range(nstart):
    p0=rng.uniform(0,2*np.pi,npar)
    r=minimize(lambda p: f(p), p0, jac=True, method="L-BFGS-B", options=dict(maxiter=20000,gtol=1e-14,ftol=1e-16))
    if r.fun<best[0]: best=(r.fun,r.x)
    print(mode,"start",s,"loss",f"{r.fun:.3e}","best",f"{best[0]:.3e}",flush=True)
np.save(os.path.join(out_dir,f"ame46_{mode}_{seed}.npy"),best[1])   # parameters of the best start
