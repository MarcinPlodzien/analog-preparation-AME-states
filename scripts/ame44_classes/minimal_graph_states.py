#!/usr/bin/env python3
"""Smallest AME(4,4) graph states and the free couplings added to them (Sec. III A: 'An exhaustive search
over all sets of couplings J_ij in {0,1} ... shows that the smallest AME graph states have eight couplings';
Appendix A 2).

1. Tests every set of k <= 8 couplings J_ij = 1 between qubits of different parties (24 pairs) for the AME property
   (graph state up to single-qubit Z rotations, amplitudes (-1)^{sum_edges x_i x_j} / 16): no AME graph state for
   k < 8, 144 for k = 8.
2. Adds each remaining inter-party coupling to every eight-edge AME graph state at the strengths 0.3, 1/2, 0.71; a
   coupling is free when the state is AME at all three. Prints the number of free couplings and of those that give
   m_2 < 256 at J = 1/2 (non-stabilizer states), with examples.
Qubit indices here are 0-based (q1 of the paper = 0).
Plain numpy. Usage: python scripts/ame44_classes/minimal_graph_states.py
"""
import numpy as np, itertools, time
party=[0,0,1,1,2,2,3,3]
pairs=[(i,j) for i in range(8) for j in range(i+1,8) if party[i]!=party[j]]
X=np.array(list(itertools.product([0,1],repeat=8)))
Z=1-2*X
ZZ={p:Z[:,p[0]]*Z[:,p[1]] for p in pairs}
cuts=[(0,1,2,3),(0,2,1,3),(0,3,1,2)]
def amp(Jd):
    ph=sum(v*ZZ[p] for p,v in Jd.items())
    return (np.exp(-1j*np.pi/4*ph)/16).reshape(4,4,4,4)
def ame_res(psi):
    r=0
    for o in cuts:
        M=np.transpose(psi,o).reshape(16,16); r=max(r,np.abs(M@M.conj().T-np.eye(16)/16).max())
    return r
# fast graph test: for J in {0,1}, amplitude sign (-1)^{edges with both x=1} up to Z rotations
def graph_ame(edges):
    s=np.zeros(256,int)
    for (i,j) in edges: s+=X[:,i]*X[:,j]
    psi=((-1.0)**s/16).reshape(4,4,4,4)
    return ame_res(psi)<1e-9
idx=np.arange(256).reshape(4,4,4,4); P=np.zeros((256,256)); P[idx.transpose(0,3,2,1).ravel(),idx.ravel()]=1
def m2(psi,o=(0,1,2,3)):
    U=4*np.transpose(psi,o).reshape(16,16); UU=np.kron(U,U); I=P@UU.conj().T@P@UU
    return np.trace(I@I).real
t=time.time(); found={}
for k in range(1,9):
    n=0
    for E in itertools.combinations(pairs,k):
        # quick necessary condition: every qubit pair-party must touch an edge (each party needs >=1 edge)
        if len({party[i] for e in E for i in e})<4: continue
        if graph_ame(E): found.setdefault(k,[]).append(E); n+=1
    print('k',k,'AME graphs',n,'time',round(time.time()-t,1),flush=True)
    if n and k>=8: break
kmin=min(found); print('minimal edge number',kmin,'count',len(found[kmin]))
# free couplings on minimal graphs
res=[]
for E in found[kmin]:
    for p in pairs:
        if p in E: continue
        ok=True
        for Jf in (0.3,0.5,0.71):
            Jd={e:1.0 for e in E}; Jd[p]=Jf
            if ame_res(amp(Jd))>1e-9: ok=False;break
        if ok:
            Jd={e:1.0 for e in E}; Jd[p]=0.5
            res.append((E,p,[round(m2(amp(Jd),o),6) for o in cuts]))
print('free couplings on minimal graphs:',len(res))
ns=[r for r in res if min(r[2])<255.999]
print('of which non-stabilizer at J=1/2 (some m2<256):',len(ns))
for r in ns[:10]: print(r)
