#!/usr/bin/env python3
"""Search for the couplings J_ij of a single Ising evolution that prepares an AME(n, 2^m) state of n parties of m qubits
(Appendix A 2; Secs. III A and III C).

Ising evolution: psi_J = exp(-i (pi/4) sum_{i<j} J_ij Z_i Z_j)|+>^N at t = tau_0.
Objective: the loss L_AME (mean normalised excess purity of the balanced cuts), optionally + ((m_2 - target)/d^4)^2,
a penalty on the second moment m_2 (Tr I^2 in the code; four parties only).
All N(N-1)/2 couplings are free. Each start: Adam (Optax) with learning rate 0.01 for `--steps` steps from couplings
drawn uniformly from [-2, 2], then, if L < 1e-3, BFGS (SciPy) on L_AME; a solution is accepted when the residual
Delta (r in the code; largest Hilbert-Schmidt distance of a balanced reduced state from the maximally mixed state) is
below 1e-6. Couplings within a party (single-party unitaries) are then removed and Delta and M2 are recomputed (M2,
the stabilizer Renyi entropy, is a diagnostic not used in the paper).
The optimiser works with phases phi_ij = (pi/4) J_ij in radians, to which Adam's learning rate refers; results are
reported in paper units J_ij. Runs of the paper (default seed 11):
    AME(4,4):  --parties 4 --qubits-per-party 2 --starts 4  --steps 1500   (starts 1 and 3 reach m_2 = 64)
    AME(5,4):  --parties 5 --qubits-per-party 2 --starts 16 --steps 3000   (12 of 16 reach Delta < 1e-6)
    AME(6,4):  --parties 6 --qubits-per-party 2 --starts 48 --steps 6000   (8 of 48; hours, not rerun)
The stored solutions are data/ame44_nonstabilizer_couplings.json, ame54_solutions.json and ame64_solutions.json.
The class census of AME(4,4) states (Appendix B 4) is scripts/ame44_classes/.
Output: JSON with all accepted solutions in paper units (outputs/search_n{n}_m{m}.json; never written into data/).
Usage: python scripts/run_ising_evolution_search.py --parties 4 --qubits-per-party 2 --starts 4 --steps 1500 [--target 64] [--bfgs-iters 2000]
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
from ameq.stabilizer_renyi_entropy import stabilizer_renyi_entropy
from ameq.states import z_products_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parties", type=int, default=4)
    ap.add_argument("--qubits-per-party", type=int, default=2, help="qubits per party m (d = 2^m)")
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bfgs-iters", type=int, default=2000)
    ap.add_argument("--target", type=float, default=None, help="target Tr I^2 (four parties); default: L_AME only")
    ap.add_argument("--seed", type=int, default=11)
    common.add_output_argument(ap)
    args = ap.parse_args()
    n, m = args.parties, args.qubits_per_party
    N, d = n * m, 2 ** m
    pairs = list(itertools.combinations(range(N), 2))
    ZZ = jnp.asarray(z_products_table(N, pairs), jnp.float64)
    ame_loss_fn, _ = make_jax_ame_loss(n, d)
    invariant = (lambda psi: trace_I_squared(psi, d)) if n == 4 else (lambda psi: jnp.nan)
    ising_state = lambda phases: jnp.exp(-1j * (phases @ ZZ)) / 2 ** (N / 2)       # ph = (pi/4) J

    def loss(phases):
        # loss L_AME, optionally with the moment penalty ((m_2 - target)/d^4)^2 (m_2 = Tr I^2, four parties)
        psi = ising_state(phases)
        loss_value = ame_loss_fn(psi)
        if args.target is not None:
            loss_value = loss_value + ((invariant(psi) - args.target) / d ** 4) ** 2
        return loss_value

    optimizer = optax.adam(0.01)

    @jax.jit
    def adam(phases):
        def body(carry, _):
            phases, opt_state = carry
            gradient = jax.grad(loss)(phases)
            updates, opt_state = optimizer.update(gradient, opt_state, phases)
            return (optax.apply_updates(phases, updates), opt_state), None
        (phases, _), _ = jax.lax.scan(body, (phases, optimizer.init(phases)), None, length=args.steps)
        return phases

    loss_and_grad = jax.jit(jax.value_and_grad(lambda q: ame_loss_fn(ising_state(q))))
    print(f"AME({n},{d}) on {N} qubits: {len(pairs)} couplings, {args.starts} starts x Adam {args.steps} + BFGS, "
          f"target Tr I^2 = {args.target}", flush=True)
    prng_key = jax.random.PRNGKey(args.seed)
    solutions = []
    t0 = time.time()
    for i in range(args.starts):
        # phases uniform in [-pi/2, pi/2], i.e. couplings J_ij = (4/pi) phase uniform in [-2, 2]
        initial_phases = jax.random.uniform(jax.random.fold_in(prng_key, i), (len(pairs),), minval=-np.pi / 2, maxval=np.pi / 2)
        phases = adam(initial_phases)
        loss_after_adam = float(ame_loss_fn(ising_state(phases)))
        msg = f"  start {i}: Adam L = {loss_after_adam:.1e}"
        if loss_after_adam < 1e-3:
            f = lambda q: tuple(np.asarray(v, dtype=float) for v in loss_and_grad(jnp.asarray(q)))
            phases = minimize(f, np.asarray(phases), jac=True, method="BFGS", options=dict(maxiter=args.bfgs_iters, gtol=1e-14)).x
        psi = np.asarray(ising_state(jnp.asarray(phases)))
        residual_value = ame_residual(psi, n, d)
        msg += f", r = {residual_value:.1e}"
        if residual_value < 1e-6:                                              # residual Delta < 1e-6: AME
            couplings = {p: 4 * v / np.pi for p, v in zip(pairs, np.asarray(phases)) if p[0] // m != p[1] // m}   # paper units, inter-party
            zz_inter_party = z_products_table(N, list(couplings))
            psi_inter_party = np.exp(-1j * np.pi / 4 * (np.array(list(couplings.values())) @ zz_inter_party)) / 2 ** (N / 2)
            magic = stabilizer_renyi_entropy(psi_inter_party)
            trace_I2 = float(invariant(jnp.asarray(psi_inter_party)))
            solutions.append({"start": i, "couplings": [[int(p[0]), int(p[1]), float(v)] for p, v in couplings.items()],
                         "r": ame_residual(psi_inter_party, n, d), "M2": magic["M2"], "n_pauli_abs1": magic["n_unit_expectations"], "trI2": trace_I2})
            msg += f" (AME); intra-party couplings removed: M2 = {magic['M2']:.3f}, Tr I^2 = {trace_I2:.3f}"
        print(msg + f"  ({time.time() - t0:.0f} s)", flush=True)
    print(f"done | AME (r < 1e-6) in {len(solutions)}/{args.starts} starts")
    path = os.path.join(common.output_dir(args.out), f"search_n{n}_m{m}" + ("" if args.target is None else f"_T{args.target:g}") + ".json")
    json.dump({"args": vars(args), "units": "paper units: |psi> = exp(-i (pi/4) sum J_ij Z_i Z_j)|+>^N", "solutions": solutions}, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
