#!/usr/bin/env python3
"""Derivation of the couplings of the AME(4,8) state with m_2 = 832 (data/ame48_ising832.json, Fig. 5,
Sec. III B and Appendix A) from the Hamiltonian of the two-party Pauli-string search.

1. Keep the K = 60 largest |h_k| of data/ame48_two_qudit_hamiltonian.json (paper units, |psi> = exp(-i (pi/4) H)|+>^12).
   All of them are Z strings, so H is diagonal and psi(x) = 2^-6 exp(-i (pi/4) sum_k h_k z_S(x)) exactly.
   Minimise the loss L_AME alone (no moment penalty) over the 60 coefficients with L-BFGS (SciPy, gradients by JAX).
2. Drop the strings on more than two qubits and the couplings within a party, minimise again over the remaining
   inter-party ZZ couplings, reduce them modulo 2 into [-1, 1] and round to multiples of 1/4.
3. Check the AME property and m_2 = 832 (Tr I^2 in the code), and compare with data/ame48_ising832.json.
Output: printed only (data/ is not written).  Usage: python scripts/run_truncate_to_ising.py [--n-strings 60]
"""
import argparse
import itertools
import json
import os

import _common as common
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
N, d = 12, 8
CUT_PERMUTATIONS = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]
BASIS_INDICES = np.arange(2 ** N); Z_VALUES = 1 - 2 * ((BASIS_INDICES[:, None] >> (N - 1 - np.arange(N))) & 1)


def L_AME(psi):
    T = psi.reshape(d, d, d, d); out = 0.0
    for c in CUT_PERMUTATIONS:
        M = jnp.transpose(T, c).reshape(d * d, -1); rho = M @ M.conj().T
        out += (jnp.real(jnp.sum(jnp.abs(rho) ** 2)) - 1 / d ** 2) / (1 - 1 / d ** 2)
    return out / 3


def ame_residual(psi):
    T = np.asarray(psi).reshape(d, d, d, d)
    return max(np.linalg.norm((M := np.transpose(T, c).reshape(d * d, -1)) @ M.conj().T - np.eye(d * d) / d ** 2) for c in CUT_PERMUTATIONS)


def trace_I_squared(psi):
    U = d * np.asarray(psi).reshape(d, d, d, d); Ud = np.conj(np.transpose(U, (2, 3, 0, 1)))
    return float(jnp.real(jnp.einsum("adeh,cbgf,efij,ghkl,ilmp,kjon,mnab,opcd->", Ud, Ud, U, U, Ud, Ud, U, U, optimize="optimal")))


def minimise_loss_over_strings(strings, initial_coefficients):
    """Minimise L_AME over the coefficients of diagonal strings (lists of qubits); returns coefficients and state."""
    string_products = jnp.asarray(np.stack([np.prod(Z_VALUES[:, s], axis=1) for s in strings]), jnp.float64)
    state = lambda h: jnp.exp(-1j * (jnp.pi / 4) * (h @ string_products)) / 2 ** (N / 2)
    loss_and_grad = jax.jit(jax.value_and_grad(lambda h: L_AME(state(h))))
    lbfgs_result = minimize(lambda h: tuple(np.asarray(v, float) for v in loss_and_grad(jnp.asarray(h))), initial_coefficients, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=5000, ftol=1e-30, gtol=1e-15, maxcor=30))
    return lbfgs_result.x, np.asarray(state(jnp.asarray(lbfgs_result.x))), lbfgs_result.fun


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--n-strings", type=int, default=60, help="number K of largest strings kept"); args = ap.parse_args()
    data = json.load(open(os.path.join(common.DATA_DIR, "ame48_two_qudit_hamiltonian.json")))
    string_names = [s for s, _ in data["terms"]]; h = np.array([v for _, v in data["terms"]])
    kept = np.argsort(-np.abs(h))[:args.n_strings]
    assert all(set(string_names[k].replace("I", "")) == {"Z"} for k in kept), "kept strings are not all diagonal"
    strings = [[q for q, c in enumerate(string_names[k]) if c == "Z"] for k in kept]
    coefficients_strings, psi_strings, loss_strings = minimise_loss_over_strings(strings, h[kept])
    print(f"{args.n_strings} largest strings ({sum(len(s) == 2 for s in strings)} ZZ, {sum(len(s) > 2 for s in strings)} on 3-4 qubits), "
          f"L_AME = {loss_strings:.1e}, r = {ame_residual(psi_strings):.1e}, Tr I^2 = {trace_I_squared(psi_strings):.4f}")
    party_of = lambda q: q // 3
    inter_party_zz = [(s, v) for s, v in zip(strings, coefficients_strings) if len(s) == 2 and party_of(s[0]) != party_of(s[1])]
    pairs = [s for s, _ in inter_party_zz]
    couplings_ising, psi_ising, loss_ising = minimise_loss_over_strings(pairs, np.array([v for _, v in inter_party_zz]))
    print(f"minimisation over {len(pairs)} inter-party ZZ couplings, L_AME = {loss_ising:.1e}, r = {ame_residual(psi_ising):.1e}, Tr I^2 = {trace_I_squared(psi_ising):.4f}")
    couplings_mod2 = couplings_ising - 2 * np.round(couplings_ising / 2); couplings_quarter = np.round(4 * couplings_mod2) / 4                     # modulo 2 into [-1, 1], multiples of 1/4
    nonzero = np.abs(couplings_quarter) > 0
    zz_products = np.stack([Z_VALUES[:, i] * Z_VALUES[:, j] for (i, j), k in zip(pairs, nonzero) if k])
    psi_rounded = np.exp(-1j * np.pi / 4 * (couplings_quarter[nonzero] @ zz_products)) / 64
    print(f"rounded to multiples of 1/4: {nonzero.sum()} couplings, max rounding {np.abs(couplings_mod2 - couplings_quarter).max():.1e}, "
          f"r = {ame_residual(psi_rounded):.1e}, Tr I^2 = {trace_I_squared(psi_rounded):.6f}")
    found = {tuple(sorted(p)): float(v) for p, v, k in zip(pairs, couplings_quarter, nonzero) if k}
    stored = {(i, j): J_ for i, j, J_ in json.load(open(os.path.join(common.DATA_DIR, "ame48_ising832.json")))["states"][0]["couplings"]}
    mod2 = lambda v: v - 2 * np.floor((v + 1) / 2) if abs(abs(v) - 1) > 1e-12 else 1.0   # modulo 2 into (-1, 1]; +-1 -> 1
    equal_mod2 = {k: mod2(v) for k, v in found.items()} == {k: mod2(v) for k, v in stored.items()}
    print(f"equal modulo 2 to the stored couplings (data/ame48_ising832.json): {equal_mod2}")


if __name__ == "__main__":
    main()
