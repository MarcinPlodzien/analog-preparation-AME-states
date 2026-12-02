#!/usr/bin/env python3
"""Search for qutrit (qudit) evolutions that prepare AME(n,3) states (Appendix E 4; Sec. III C).

n qudits of dimension d start in the equal superposition of their basis states and acquire diagonal two-qudit
phases, psi(x) = d^{-n/2} exp(-i sum_{a<b} phi_ab(x_a, x_b)).
--mode density-density (default; the paper): phi_ab = theta_ab x_a x_b, i.e. the qutrit evolution
                H_3 = (2 pi/3) sum K_ij n_i n_j for the time tau_3 with K_ij = theta_ij / (2 pi/3); one parameter per
                pair. Adam (Optax, lr 0.02) + BFGS (SciPy), starts uniform in [0, 2 pi) with PRNGKey(100 + i).
                Runs for data/qutrits_density_density.json: --steps 2000 with --parties 4 --starts 8,
                --parties 5 --starts 12, --parties 6 --starts 12.
--mode tables : a free d x d phase table per pair (d^2 parameters per pair). Adam (lr 0.02, `--steps`) from uniform
                phases in [0, 2 pi) with PRNGKey(i), no BFGS. The parameters p enter as exp(+i p), so the reported
                tables are phi = -p. This mode is a generalisation that the paper does not use.
A solution is accepted when the residual Delta (r in the code) is below 1e-6. Reports m_2 (Tr I^2) for four parties.
Output: printed, and <out>/qudit_search_*.json (never written into data/).

Usage: python scripts/run_qudit_search.py [--parties 4] [--local-dim 3] [--mode density-density|tables] [--starts 8] [--steps 3000]
"""
import argparse
import itertools
import json
import os
import time

import _common as common
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.optimize import minimize

from ameq.local_unitary_invariants import trace_I_squared
from ameq.loss import make_jax_ame_loss, ame_residual


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parties", type=int, default=4, help="number of qudits n")
    ap.add_argument("--local-dim", type=int, default=3, help="qudit dimension d")
    ap.add_argument("--mode", choices=["density-density", "tables"], default="density-density")
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    common.add_output_argument(ap)
    args = ap.parse_args()
    n, local_dim = args.parties, args.local_dim
    digits = np.array(list(itertools.product(range(local_dim), repeat=n)))
    pairs = list(itertools.combinations(range(n), 2))
    if args.mode == "tables":
        pair_indices = [jnp.asarray(digits[:, i] * local_dim + digits[:, j]) for i, j in pairs]
        phase = lambda p: -sum(p[k * local_dim * local_dim:(k + 1) * local_dim * local_dim][pair_indices[k]] for k in range(len(pairs)))   # parameters enter as exp(+i p)
        n_params = len(pairs) * local_dim * local_dim
        first_seed = 0
    else:
        density_products = jnp.asarray(np.stack([digits[:, i] * digits[:, j] for i, j in pairs]), jnp.float64)
        phase = lambda p: p @ density_products
        n_params = len(pairs)
        first_seed = 100
    state = lambda p: jnp.exp(-1j * phase(p)) / local_dim ** (n / 2)
    ame_loss_fn, _ = make_jax_ame_loss(n, local_dim)
    loss = lambda p: ame_loss_fn(state(p))
    loss_and_grad = jax.jit(jax.value_and_grad(loss))
    optimizer = optax.adam(0.02)

    @jax.jit
    def adam(params):
        def body(carry, _):
            params, opt_state = carry
            g = jax.grad(loss)(params)
            updates, opt_state = optimizer.update(g, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), None
        (params, _), _ = jax.lax.scan(body, (params, optimizer.init(params)), None, length=args.steps)
        return params

    print(f"AME({n},{local_dim}) qudit evolution, mode {args.mode}: {n_params} parameters, {args.starts} starts x Adam {args.steps}", flush=True)
    solutions, t0 = [], time.time()
    for i in range(args.starts):
        p = adam(jax.random.uniform(jax.random.PRNGKey(first_seed + i), (n_params,), minval=0, maxval=2 * np.pi))
        if args.mode == "density-density":
            f = lambda q: tuple(np.asarray(v, dtype=float) for v in loss_and_grad(jnp.asarray(q)))
            p = minimize(f, np.asarray(p), jac=True, method="BFGS", options=dict(maxiter=2000, gtol=1e-13)).x
        psi = np.asarray(state(jnp.asarray(p)))
        residual_value = ame_residual(psi, n, local_dim)
        trace_I2 = float(trace_I_squared(jnp.asarray(psi), local_dim)) if n == 4 else None
        print(f"  start {i}: L_AME = {float(loss(jnp.asarray(p))):.1e}, r = {residual_value:.1e}{' (AME)' if residual_value < 1e-6 else ''}"
              + (f", Tr I^2 = {trace_I2:.4f}" if trace_I2 is not None else "") + f"  ({time.time() - t0:.0f} s)", flush=True)
        if residual_value < 1e-6:
            p = np.asarray(p)
            if args.mode == "tables":
                phase_tables = [[i_, j_, (-p[k * local_dim * local_dim:(k + 1) * local_dim * local_dim].reshape(local_dim, local_dim)).tolist()] for k, (i_, j_) in enumerate(pairs)]
            else:
                phase_tables = [[i_, j_, (p[k] * np.outer(np.arange(local_dim), np.arange(local_dim))).tolist()] for k, (i_, j_) in enumerate(pairs)]
            solutions.append({"start": i, "r": residual_value, "trI2": trace_I2, "phase_tables": phase_tables})
    print(f"done | AME in {len(solutions)}/{args.starts}")
    path = os.path.join(common.output_dir(args.out), f"qudit_search_n{n}_d{local_dim}_{args.mode}.json")
    json.dump({"args": vars(args), "convention": "psi(x) = d^{-n/2} exp(-i sum phi_ab(x_a, x_b))", "solutions": solutions},
              open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
