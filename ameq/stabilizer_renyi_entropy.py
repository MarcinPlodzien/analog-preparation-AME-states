"""Stabilizer Renyi entropy M2 and the Pauli-count stabilizer test (Leone, Oliviero, Hamma, PRL 128, 050402 (2022)).

Diagnostic only: the paper does not use M2 for any claim. It decides stabilizer-ness by the moments m_2 of the echo
operator (ameq.local_unitary_invariants). M2 values stored as `M2` in data/*.json are diagnostics of the prepared
frame (they are not invariant under single-party unitaries). Kept because the table and search scripts and the
tests use it.

All 4^N Pauli expectation values of a pure N-qubit state follow from one fast Walsh-Hadamard transform
per flip pattern a (Sierant et al.):
    <P_{a,b}> = i^{a.b} sum_x psi*(x XOR a) psi(x) (-1)^{b.x}.
M_2 = -log2( 2^-N sum_P <P>^4 ) vanishes iff the state is a stabilizer state, which happens iff exactly 2^N
Pauli strings have |<P>| = 1. Memory: (2^N)^2 doubles, fine up to N = 12.
"""
from __future__ import annotations

import itertools

import numpy as np


def walsh_hadamard_transform(v: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform along the last axis: out[k] = sum_x v[x] (-1)^{k.x}."""
    v = v.copy()
    h = 1
    n = v.shape[-1]
    while h < n:
        v = v.reshape(v.shape[:-1] + (n // (2 * h), 2, h))
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :], v[..., 1, :] = a + b, a - b
        v = v.reshape(v.shape[:-3] + (n,))
        h *= 2
    return v


def abs_pauli_expectations(psi: np.ndarray) -> np.ndarray:
    """|<P_{a,b}>| for all a, b, shape (2^N, 2^N) indexed [a, b] (the phase i^{a.b} drops out)."""
    D = psi.shape[0]
    x = np.arange(D)
    prod = np.stack([np.conj(psi[x ^ a]) * psi for a in range(D)])
    return np.abs(walsh_hadamard_transform(prod))


def stabilizer_renyi_entropy(psi, alphas=(2,)) -> dict:
    """{'M2': ..., 'n_unit_expectations': number of Pauli strings with |<P>| = 1, 'purity_check': 1 for a pure state}.
    alphas: Renyi indices; the result has one key 'M<alpha>' per index."""
    psi = np.asarray(psi, complex)
    psi = psi / np.linalg.norm(psi)
    D = psi.shape[0]
    abs_expectations = abs_pauli_expectations(psi)
    out = {f"M{alpha}": float(np.log2(np.sum(abs_expectations ** (2 * alpha)) / D) / (1 - alpha)) for alpha in alphas}
    out["n_unit_expectations"] = int(np.sum(np.abs(abs_expectations - 1) < 1e-9))
    out["purity_check"] = float(np.sum(abs_expectations ** 2) / D)
    return out


def stabilizer_renyi_entropy_qudits(psi, n_qudits: int, local_dim: int) -> dict:
    """Stabilizer Renyi entropy M_2 of n qudits of prime dimension d with the Weyl operators W(a, b) = X^a Z^b,
    X|j> = |j+1>, Z|j> = w^j |j>, w = e^{2 pi i/d}:  M_2 = -log2( d^-n sum_{a,b} |<W(a,b)>|^4 ).
    For fixed a, <W(a, .)> over all b is a d-ary Fourier transform of psi*(x+a) psi(x). A stabilizer state has exactly
    d^n operators with |<W>| = 1 ('n_unit_expectations')."""
    T = np.asarray(psi).reshape((local_dim,) * n_qudits)
    out = []
    for a in itertools.product(range(local_dim), repeat=n_qudits):
        shifted = np.roll(T, shift=tuple(-ai for ai in a), axis=tuple(range(n_qudits)))
        out.append(np.abs(np.fft.fftn(np.conj(shifted) * T)).reshape(-1))
    w = np.concatenate(out)
    return {"M2": float(-np.log2(np.sum(w ** 4) / local_dim ** n_qudits)), "n_unit_expectations": int(np.sum(np.abs(w - 1) < 1e-9))}
