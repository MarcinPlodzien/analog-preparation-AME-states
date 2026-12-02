#!/usr/bin/env python3
"""Search for a Hamiltonian of Pauli strings acting on at most two parties that prepares an AME(4,8) state in a single
evolution (Appendix A 2 and Sec. III B of the paper).

Twelve qubits form four parties of three qubits. The state is |psi> = exp(-i (pi/4) D H)|+>^12 with
H = sum_k c_k P_k over the 24 066 Pauli strings P_k supported on at most two parties and D = --duration in units of
tau_0. The ZZ terms between parties of the Hamiltonian found here are the initial couplings of the Ising minimisation
that leads to the AME(4,8) state of Fig. 5 (scripts/run_truncate_to_ising.py). The state prepared by the Pauli-string
Hamiltonian is itself AME with m_2 = 314; it is not used further in the paper.

Loss: L_AME of Eq. (16) plus the penalty ((m_2 - target) / target)^2, which steers the second moment m_2 of the echo
operator towards --target (314, the value of the non-stabilizer AME(4,8) state of Casas et al. (2026); --target none
switches the penalty off), plus 1e7 (||psi|| - 1)^2, which keeps the minimisation where the time integration is
accurate. The search starts from Ising couplings (--warm FILE, 66 couplings per start) with all other coefficients
drawn at random with standard deviation --eps. Minimisation: Adam of Optax on --batch starts, then L-BFGS of Optax on
the best --polish of them; each polished state is recomputed with a four times finer time step.

H is applied without building a matrix. Strings that flip the same qubits are combined by a fast Walsh-Hadamard
transform into one phase vector, and the state is propagated by a Taylor series of order --order on --slices time
slices. --max-amp A bounds every coefficient by A tanh(c / A). Coefficients are in units of the coupling of a
controlled-Z gate; the coefficients of data/ame48_two_qudit_hamiltonian.json are h = D A tanh(c / A) with D = 2, A = 3.

The stored Hamiltonian was found with
  python scripts/run_pauli_evolution_search.py --max-amp 3 --duration 2 --report 10 --polish 4 --polish-iters 2000 \
      --warm data/ame48_search_warm_start.json --eps 1e-3 --batch 32 --vbatch 8 --steps 2000 --lr 3e-4 --seed 70
on a graphics processor; the AME solution is the polished start 24, row 2 of the output file. This script runs on
the CPU, where a run of that size is a long computation. A short run that exercises every step:
  python scripts/run_pauli_evolution_search.py --max-amp 3 --duration 2 --warm data/ame48_search_warm_start.json \
      --eps 1e-3 --batch 2 --vbatch 2 --steps 4 --report 2 --polish 1 --polish-iters 3 --seed 70
Outputs: <out>_adam_s<seed>.npz (all Adam end points and their losses) and <out>_s<seed>.npz (polished parameters P
and residuals r), default prefix outputs/pauli_evolution.
"""
import argparse
import itertools
import json
import os
import time

os.environ["JAX_PLATFORMS"] = "cpu"          # CPU only; set before jax is imported

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

jax.config.update("jax_enable_x64", True)

N = 12                                       # qubits
LOCAL_DIM = 8                                # dimension of a party (three qubits)
PAIRS = list(itertools.combinations(range(N), 2))
N_PAIRS = len(PAIRS)
CUTS = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]


def parse_arguments():
    """Command-line options (unknown options are an error)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="314", help="value of m_2 in the penalty, or 'none'")
    parser.add_argument("--duration", type=float, default=1.0, help="duration D of the evolution in units of tau_0")
    parser.add_argument("--slices", type=int, default=0, help="time slices (default: 16 per unit of duration)")
    parser.add_argument("--order", type=int, default=12, help="order of the Taylor series in each slice")
    parser.add_argument("--max-amp", type=float, default=0.0, help="bound A on every coefficient (0: no bound)")
    parser.add_argument("--batch", type=int, default=8, help="number of starts")
    parser.add_argument("--vbatch", type=int, default=8, help="starts evaluated together")
    parser.add_argument("--steps", type=int, default=2000, help="Adam steps")
    parser.add_argument("--report", type=int, default=10, help="Adam steps between two printed lines")
    parser.add_argument("--lr", type=float, default=3e-3, help="learning rate of Adam")
    parser.add_argument("--warm", default="", help="JSON file with Ising couplings for the starts")
    parser.add_argument("--eps", type=float, default=1e-2, help="standard deviation of the random start")
    parser.add_argument("--polish", type=int, default=4, help="number of starts refined with L-BFGS")
    parser.add_argument("--polish-iters", type=int, default=1000, help="L-BFGS iterations per start")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="", help="file that stores the Adam parameters and from which a run resumes")
    parser.add_argument("--out", default="outputs/pauli_evolution", help="prefix of the output files")
    args = parser.parse_args()
    if args.slices == 0:
        args.slices = int(np.ceil(16 * args.duration))
    return args


def two_party_terms():
    """The Pauli strings on at most two parties as dictionaries {qubit: 'X' | 'Y' | 'Z'}: the 66 two-qubit ZZ terms
    first (they receive the Ising couplings of the start), then every other string, 24 066 in total."""
    local = list(itertools.product("IXYZ", repeat=3))[1:]

    def on_party(party, string):
        return {3 * party + i: a for i, a in enumerate(string) if a != "I"}

    terms = [on_party(party, string) for party in range(4) for string in local]
    for a, b in itertools.combinations(range(4), 2):
        terms += [{**on_party(a, s), **on_party(b, t)} for s in local for t in local]
    key = lambda term: tuple(sorted(term.items()))
    zz = [{i: "Z", j: "Z"} for i, j in PAIRS]
    zz_keys = {key(term) for term in zz}
    return zz + [term for term in terms if key(term) not in zz_keys]


def term_tables(terms):
    """Index tables for the matrix-free action of H. A string P acts as
    (P v)[x] = phase (-1)^{popcount(x & z_support)} v[x ^ flip], with flip the X and Y positions, z_support the Y and Z
    positions and phase = (-i)^{number of Y}. For every flip mask the sum of its terms is a Walsh-Hadamard transform
    of the coefficients placed at their z_support."""
    x = np.arange(2 ** N)
    flip = np.zeros(len(terms), np.int64)
    z_support = np.zeros(len(terms), np.int64)
    n_y = np.zeros(len(terms), np.int64)
    for k, term in enumerate(terms):
        for qubit, pauli in term.items():
            bit = 1 << (N - 1 - qubit)
            if pauli in "XY":
                flip[k] |= bit
            if pauli in "YZ":
                z_support[k] |= bit
            if pauli == "Y":
                n_y[k] += 1
    masks, mask_id = np.unique(flip, return_inverse=True)
    return {"n_masks": len(masks), "mask_id": jnp.asarray(mask_id), "z_support": jnp.asarray(z_support),
            "phase": jnp.asarray((-1j) ** n_y), "weight": np.array([len(term) for term in terms]),
            "flipped_index": jnp.asarray(np.stack([x ^ m for m in masks]))}


def walsh_hadamard(A):
    """Unnormalised Walsh-Hadamard transform along the last axis (2^N entries)."""
    shape = A.shape
    A = A.reshape(shape[0], *([2] * N))
    for axis in range(1, N + 1):
        a0, a1 = jnp.take(A, 0, axis=axis), jnp.take(A, 1, axis=axis)
        A = jnp.stack([a0 + a1, a0 - a1], axis=axis)
    return A.reshape(shape)


def ame_loss(psi):
    """L_AME of Eq. (16) for four parties of dimension eight."""
    d = LOCAL_DIM
    T = psi.reshape(d, d, d, d)
    out = 0.0
    for cut in CUTS:
        M = jnp.transpose(T, cut).reshape(d * d, -1)
        rho = M @ M.conj().T
        out += (jnp.real(jnp.sum(jnp.abs(rho) ** 2)) - 1 / d ** 2) / (1 - 1 / d ** 2)
    return out / 3


def second_moment(psi):
    """m_2 = Tr I(U)^2 of the echo operator, Eqs. (18)-(20), for the pairing AB|CD."""
    d = LOCAL_DIM
    U = d * psi.reshape(d, d, d, d)
    Ud = jnp.conj(jnp.transpose(U, (2, 3, 0, 1)))
    return jnp.real(jnp.einsum("adeh,cbgf,efij,ghkl,ilmp,kjon,mnab,opcd->", Ud, Ud, U, U, Ud, Ud, U, U,
                               optimize="optimal"))


def residual(psi):
    """Delta of Eq. (A10): largest Hilbert-Schmidt distance of a balanced reduced state from the maximally mixed one."""
    d = LOCAL_DIM
    T = np.asarray(psi).reshape(d, d, d, d)
    worst = 0.0
    for cut in CUTS:
        M = np.transpose(T, cut).reshape(d * d, -1)
        worst = max(worst, np.linalg.norm(M @ M.conj().T - np.eye(d * d) / d ** 2))
    return worst


class PauliSearch:
    """Loss and optimisers for the coefficients c of the Pauli strings (one flat vector per start)."""

    def __init__(self, args):
        self.args = args
        self.target = None if args.target == "none" else float(args.target)
        self.tables = term_tables(two_party_terms())
        self.n_terms = len(self.tables["weight"])
        x = np.arange(2 ** N)
        z = 1 - 2 * ((x[:, None] >> (N - 1 - np.arange(N))) & 1)
        self.zz = jnp.asarray(np.stack([z[:, i] * z[:, j] for i, j in PAIRS]), jnp.float64)

    def bounded(self, c):
        """Coefficients bounded by --max-amp: A tanh(c / A)."""
        amp = self.args.max_amp
        return amp * jnp.tanh(c / amp) if amp > 0 else c

    def unbounded(self, c):
        """Inverse of `bounded`, so that the Ising couplings of the start are reproduced exactly."""
        amp = self.args.max_amp
        if amp > 0:
            return amp * jnp.arctanh(jnp.clip(c / amp, -0.999999, 0.999999))
        return c

    def initial_parameters(self, key, warm=None):
        """Random coefficients of standard deviation --eps; the ZZ part is set to the Ising couplings `warm` (or to
        uniform random values in [-2, 2]), divided by the duration."""
        args = self.args
        table = args.eps * jax.random.normal(key, (1, self.n_terms))
        if warm is not None:
            ising = jnp.asarray(warm) / args.duration
        else:
            ising = jax.random.uniform(key, (N_PAIRS,), minval=-2.0, maxval=2.0) / args.duration
        return table.at[:, :N_PAIRS].add(self.unbounded(ising)[None, :]).reshape(-1)

    def phase_vectors(self, c):
        """One phase vector per flip mask: the Walsh-Hadamard transform of the coefficients of that mask."""
        tables = self.tables
        A = jnp.zeros((tables["n_masks"], 2 ** N), jnp.complex128)
        A = A.at[tables["mask_id"], tables["z_support"]].add(c * tables["phase"])
        return walsh_hadamard(A)

    def evolve(self, parameters, slices=None, order=None):
        """exp(-i (pi/4) D H)|+>^12 by a Taylor series of the given order on each time slice."""
        args = self.args
        slices = slices or args.slices
        order = order or args.order
        dt = args.duration * (jnp.pi / 4) / slices
        phases = jax.vmap(self.phase_vectors)(self.bounded(parameters.reshape(1, self.n_terms)))[0]
        flipped_index = self.tables["flipped_index"]

        def one_slice(v, _):
            term, total = v, v
            for k in range(1, order + 1):
                term = (-1j * dt / k) * jnp.sum(phases * term[flipped_index], axis=0)
                total = total + term
            return total, None

        v0 = jnp.ones(2 ** N, jnp.complex128) / 2 ** (N / 2)
        return jax.lax.scan(jax.checkpoint(one_slice), v0, jnp.arange(slices))[0]

    def loss(self, parameters):
        """L_AME + 1e7 (||psi|| - 1)^2 + ((m_2 - target) / target)^2. The state is normalised before L_AME and m_2
        are evaluated; the error of the Taylor series appears as a norm error, which the second term keeps small."""
        psi = self.evolve(parameters)
        norm = jnp.linalg.norm(psi)
        psi = psi / norm
        value = ame_loss(psi)
        value = value + 1e7 * (norm - 1.0) ** 2
        if self.target is None:
            return value
        return value + ((second_moment(psi) - self.target) / self.target) ** 2

    def adam(self, P0, start=0):
        """Adam of Optax on all starts, --vbatch at a time; prints the best loss every --report steps."""
        args = self.args
        optimiser = optax.adam(args.lr)
        value_and_grad = jax.vmap(jax.value_and_grad(self.loss))

        @jax.jit
        def chunk(P, S):
            def body(carry, _):
                P, state = carry
                value, grad = value_and_grad(P)
                update, state = jax.vmap(optimiser.update)(grad, state, P)
                return (optax.apply_updates(P, update), state), value
            (P, S), values = jax.lax.scan(body, (P, S), None, length=args.report)
            return P, S, values[-1]

        groups = [P0[i:i + args.vbatch] for i in range(0, len(P0), args.vbatch)]
        states = [jax.vmap(optimiser.init)(g) for g in groups]
        t0 = time.time()
        for k in range(start, args.steps, args.report):
            values = []
            for index in range(len(groups)):
                groups[index], states[index], value = chunk(groups[index], states[index])
                values.append(np.asarray(value))
                if k == start and index == 0:
                    print(f"  first group: compilation and {args.report} steps took {time.time() - t0:.0f} s", flush=True)
            if args.ckpt:
                np.savez(args.ckpt + ".tmp.npz", P=np.asarray(jnp.concatenate(groups)), step=k + args.report)
                os.replace(args.ckpt + ".tmp.npz", args.ckpt)
            values = np.concatenate(values)
            P = jnp.concatenate(groups)
            psi = self.evolve(P[int(np.argmin(values))])
            psi = psi / jnp.linalg.norm(psi)
            print(f"  Adam step {k + args.report:5d}: loss min {values.min():.3e} median {np.median(values):.3e} | "
                  f"best: L_AME {float(ame_loss(psi)):.3e}, m_2 {float(second_moment(psi)):.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
        return jnp.concatenate(groups)

    def lbfgs(self, parameters):
        """L-BFGS of Optax for --polish-iters iterations."""
        optimiser = optax.lbfgs()
        value_and_grad = optax.value_and_grad_from_state(self.loss)

        @jax.jit
        def step(carry):
            p, state = carry
            value, grad = value_and_grad(p, state=state)
            update, state = optimiser.update(grad, state, p, value=value, grad=grad, value_fn=self.loss)
            return optax.apply_updates(p, update), state

        carry = (parameters, optimiser.init(parameters))
        t0 = time.time()
        loss = jax.jit(self.loss)
        for iteration in range(self.args.polish_iters):
            carry = step(carry)
            if (iteration + 1) % 500 == 0:
                print(f"    L-BFGS iteration {iteration + 1:6d}: loss {float(loss(carry[0])):.4e}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
        return carry[0]


def main():
    args = parse_arguments()
    search = PauliSearch(args)
    warm = None
    if args.warm:
        with open(args.warm) as f:
            warm = [value for value in json.load(f).values() if isinstance(value, list)]      # skip the metadata
    P0 = jnp.stack([search.initial_parameters(jax.random.PRNGKey(args.seed * 1000 + b),
                                              warm[b % len(warm)] if warm else None) for b in range(args.batch)])
    print(f"{P0.shape[1]} coefficients (all Pauli strings on at most two parties), duration {args.duration} x pi/4, "
          f"{args.slices} slices, device {jax.devices()[0]}", flush=True)
    if warm and args.duration == 1.0:      # with the other coefficients near zero the start is an Ising evolution
        ising = jnp.exp(-1j * (jnp.pi / 4) * (jnp.asarray(warm[0]) @ search.zz)) / 64
        print(f"start 0 against the Ising evolution of its couplings: max |difference| = "
              f"{float(jnp.max(jnp.abs(search.evolve(P0[0]) - ising))):.1e} (set by --eps)", flush=True)
    start = 0
    if args.ckpt and os.path.exists(args.ckpt):
        stored = np.load(args.ckpt)
        P0, start = jnp.asarray(stored["P"]), int(stored["step"])
        print(f"continuing from {args.ckpt} at Adam step {start}", flush=True)
    psi = search.evolve(P0[0])
    print(f"start 0: L_AME = {float(ame_loss(psi)):.3e}, m_2 = {float(second_moment(psi)):.3f}", flush=True)
    P = search.adam(P0, start)
    if args.warm:                           # the unmodified starting points also enter the refinement
        P = jnp.concatenate([P, P0])
    batched_loss = jax.jit(jax.vmap(search.loss))
    losses = np.concatenate([np.asarray(batched_loss(P[i:i + args.vbatch])) for i in range(0, len(P), args.vbatch)])
    order = np.argsort(losses)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(f"{args.out}_adam_s{args.seed}.npz", P=np.asarray(P), loss=losses)
    hits = []
    weight = search.tables["weight"]
    for k in order[:args.polish]:
        q = search.lbfgs(P[k])
        psi = search.evolve(q)
        psi = psi / jnp.linalg.norm(psi)
        r = residual(psi)
        print(f"  start {int(k)}: L_AME = {float(ame_loss(psi)):.2e}, residual = {r:.2e}{' (AME)' if r < 1e-6 else ''}, "
              f"m_2 = {float(second_moment(psi)):.4f}", flush=True)
        hits.append((np.asarray(q), r))
        fine = search.evolve(q, 4 * args.slices, args.order + 8)
        fine_norm = float(jnp.linalg.norm(fine))
        fine = fine / fine_norm
        fine_residual = residual(fine)
        print(f"      four times finer time step: L_AME = {float(ame_loss(fine)):.2e}, residual = {fine_residual:.2e}"
              f"{' (AME, confirmed)' if fine_residual < 1e-6 else ''}, norm error {abs(fine_norm - 1):.1e}, "
              f"|psi - psi_fine| = {float(jnp.linalg.norm(psi - fine)):.1e}", flush=True)
        coefficients = np.abs(np.asarray(search.bounded(q)))
        print("      largest |coefficient| by number of qubits: "
              + ", ".join(f"{w}: {coefficients[weight == w].max():.2f}" for w in range(1, weight.max() + 1)
                          if (weight == w).any()), flush=True)
        np.savez_compressed(f"{args.out}_s{args.seed}.npz", P=np.stack([h[0] for h in hits]),
                            r=np.array([h[1] for h in hits]))             # saved after every refined start
    if not hits:                            # no refinement requested: keep the best Adam end points
        np.savez_compressed(f"{args.out}_s{args.seed}.npz", P=np.asarray(P)[order[:4]],
                            r=np.full(min(4, len(P)), np.nan))
    print(f"done | AME states found: {sum(h[1] < 1e-6 for h in hits)}", flush=True)


if __name__ == "__main__":
    main()
