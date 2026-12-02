#!/usr/bin/env python3
"""Is the partial trace right?  Plain numpy, no ameq.  Three independent methods, for qubits and qutrits:
  (A) reshape:   rho_S = Psi_S Psi_S^dag  (the method used everywhere in the paper and the package)
  (B) definition: rho_S[y, y'] = sum_ybar psi(y, ybar) conj(psi(y', ybar)), explicit loops over basis states,
                  with the position of every party digit computed by integer arithmetic (no reshape, no transpose)
  (C) operators:  rho_S is maximally mixed  <=>  <O> = 0 for every non-identity Pauli (qubits) or Weyl (qutrits)
                  operator supported on S; operators are built as explicit Kronecker-product matrices.
Checks: (1) A = B on random states, (2) textbook states with known reduced states, (3) A, B and C agree on the
paper's states built from the stored couplings.  Exit code 1 on any failure.  """
import itertools, json, os, sys
import numpy as np
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name + ("   " + info if info else ""))

def rho_reshape(psi, d, n, S):                                   # (A)
    rest = [q for q in range(n) if q not in S]
    M = np.transpose(psi.reshape([d] * n), list(S) + rest).reshape(d ** len(S), -1)
    return M @ M.conj().T
def rho_definition(psi, d, n, S):                                # (B) unit 0 is the most significant digit
    rest = [q for q in range(n) if q not in S]; w = lambda q: d ** (n - 1 - q)
    rho = np.zeros((d ** len(S),) * 2, complex)
    conf_S = list(itertools.product(range(d), repeat=len(S)))
    for yb in itertools.product(range(d), repeat=len(rest)):
        base = sum(v * w(q) for v, q in zip(yb, rest))
        col = np.array([psi[base + sum(v * w(q) for v, q in zip(y, S))] for y in conf_S])
        rho += np.outer(col, col.conj())
    return rho
def local_ops(d):                                                # Pauli (d = 2) or Weyl X^a Z^b (d = 3) matrices
    X = np.roll(np.eye(d), 1, axis=0); Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    return [np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b) for a in range(d) for b in range(d)]
def max_expectation(psi, d, n, S):                               # (C) largest |<O>| over non-identity operators on S
    ops = local_ops(d); worst = 0.0
    for idx in itertools.product(range(d * d), repeat=len(S)):
        if not any(idx): continue
        v = psi.reshape([d] * n)
        for q, i in zip(S, idx):
            if i: v = np.moveaxis(np.tensordot(ops[i], v, axes=([1], [q])), 0, q)
        worst = max(worst, abs(np.vdot(psi, v.reshape(-1))))
    return worst
def party_qubits(parties, m):                                           # party subsets -> qubit subsets
    return lambda S: [q for p in S for q in parties[p]]

rng = np.random.default_rng(0)
# (1) A = B on random states
for d, n in ((2, 6), (3, 4)):
    psi = rng.normal(size=d ** n) + 1j * rng.normal(size=d ** n); psi /= np.linalg.norm(psi)
    dev = max(np.abs(rho_reshape(psi, d, n, S) - rho_definition(psi, d, n, S)).max()
              for k in (1, 2) for S in itertools.combinations(range(n), k))
    check(f"random state d={d}, n={n}: reshape = definition on all subsets", dev < 1e-13, f"max diff {dev:.1e}")
    # (C) on a random state must NOT vanish, and must equal the largest Bloch-type component of rho from (A)
    check(f"random state d={d}: operator test detects non-mixedness", max_expectation(psi, d, n, [0, 1]) > 1e-2)
# (2) textbook states
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
check("Bell pair: rho_A = 1/2", np.allclose(rho_definition(bell, 2, 2, [0]), np.eye(2) / 2) and np.allclose(rho_reshape(bell, 2, 2, [0]), np.eye(2) / 2))
ghz = np.zeros(8); ghz[[0, 7]] = 2 ** -0.5
check("GHZ: rho_AB = (|00><00| + |11><11|)/2, not maximally mixed", np.allclose(rho_reshape(ghz, 2, 3, [0, 1]), np.diag([.5, 0, 0, .5])) and np.allclose(rho_definition(ghz, 2, 3, [0, 1]), np.diag([.5, 0, 0, .5])))
asym = np.kron(np.array([1, 0]), bell)                           # |0> (x) Bell: tells qubit 0 from qubits 1, 2
check("|0> x Bell: rho_0 pure, rho_1 mixed (ordering test)", np.allclose(rho_reshape(asym, 2, 3, [0]), np.diag([1, 0])) and np.allclose(rho_reshape(asym, 2, 3, [1]), np.eye(2) / 2)
      and np.allclose(rho_definition(asym, 2, 3, [0]), np.diag([1, 0])) and np.allclose(rho_definition(asym, 2, 3, [1]), np.eye(2) / 2))
ame43 = np.zeros(81)                                             # textbook AME(4,3): sum_ij |i, j, i+j, i+2j>/3
for i in range(3):
    for j in range(3): ame43[27 * i + 9 * j + 3 * ((i + j) % 3) + (i + 2 * j) % 3] = 1 / 3
for S in itertools.combinations(range(4), 2):
    check(f"textbook AME(4,3), cut {S}: all three methods say maximally mixed",
          np.allclose(rho_reshape(ame43, 3, 4, S), np.eye(9) / 9) and np.allclose(rho_definition(ame43, 3, 4, S), np.eye(9) / 9) and max_expectation(ame43, 3, 4, S) < 1e-13)
qutrit_ghz = np.zeros(81); qutrit_ghz[[0, 40, 80]] = 3 ** -0.5
check("qutrit GHZ: operator test says NOT maximally mixed", max_expectation(qutrit_ghz, 3, 4, [0, 1]) > 0.9)
# (3) the paper's states from the stored couplings
def ising(N, coup):
    idx = np.arange(2 ** N); z = [1 - 2 * ((idx >> (N - 1 - q)) & 1) for q in range(N)]
    return np.exp(-1j * np.pi / 4 * sum(J * z[i] * z[j] for i, j, J in coup)) / 2 ** (N / 2)
def qutrit(n, theta):
    lv = np.array(list(itertools.product(range(3), repeat=n)))
    return np.exp(-1j * sum(a * lv[:, i] * lv[:, j] for i, j, a in theta)) / 3 ** (n / 2)
ame44_entry = json.load(open(os.path.join(DATA, "ame44_nonstabilizer_couplings.json")))["states"][0]
psi = ising(8, ame44_entry["couplings"]); to_qubits = party_qubits(ame44_entry["parties"], 2)
for S in itertools.combinations(range(4), 2):
    q = to_qubits(S); A = rho_reshape(psi, 2, 8, q); B = rho_definition(psi, 2, 8, q); c = max_expectation(psi, 2, 8, q)
    check(f"non-stabilizer AME(4,4), parties {S}: A = B = 1/16 and all 255 Pauli expectations vanish",
          np.abs(A - B).max() < 1e-13 and np.abs(A - np.eye(16) / 16).max() < 1e-13 and c < 1e-13, f"max |<P>| = {c:.1e}")
wrong = [[0, 2], [1, 4], [3, 6], [5, 7]]                         # another grouping of the same qubits must fail
c = max(max_expectation(psi, 2, 8, party_qubits(wrong, 2)(S)) for S in itertools.combinations(range(4), 2))
check("same state with a different party grouping is NOT AME", c > 1e-2, f"max |<P>| = {c:.2f}")
for s in json.load(open(os.path.join(DATA, "qutrits_density_density.json")))["states"]:
    n = s["n_parties"]; psi = qutrit(n, s["theta"]); k = n // 2; worst = 0.0; c = 0.0
    for S in itertools.combinations(range(n), k):
        A = rho_reshape(psi, 3, n, S); B = rho_definition(psi, 3, n, S)
        worst = max(worst, np.abs(A - B).max(), np.abs(A - np.eye(3 ** k) / 3 ** k).max())
        if k <= 2: c = max(c, max_expectation(psi, 3, n, S))
    check(s["label"] + ": A = B = maximally mixed" + (", all Weyl expectations vanish" if k <= 2 else ""), worst < 1e-12 and c < 1e-12, f"{worst:.1e}, {c:.1e}")
print("\nALL PASS" if ok else "\nFAILURES"); sys.exit(0 if ok else 1)
