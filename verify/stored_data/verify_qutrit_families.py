#!/usr/bin/env python3
"""Exact all-parameter qutrit AME checks and the grouped moments of the five-qutrit family.

Supports Appendix E 4: all eleven stored qutrit solutions (AME(4,3),
AME(5,3), AME(6,3)) stay AME for every value of their free couplings K_ij (exact proof over Z[omega]); the six stored
five-qutrit solutions are pairwise distinguished; for five qutrits grouped as
(A)(C)|(B)(DE) the grouped second moment stays 9 while the grouped fourth moment changes from 9 (K_12 = 0) to 715/243
(K_12 = 1/2), so the family passes through a continuum of LU classes. Optional --out FILE saves the certificate
(data/derived/qutrit_families_exact_certificate.json holds a stored copy). 

Uses numpy and standard-library integer arithmetic, independently of ameq.
Run from the package root: python verify/stored_data/verify_qutrit_families.py [--out FILE]
The endpoint certificate uses Z[omega], omega**2 + omega + 1 = 0.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import itertools as it
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
BACKGROUND = [(0, 2, 1), (0, 4, 1), (1, 2, 2), (1, 3, 1),
              (2, 3, 2), (2, 4, 1), (3, 4, 1)]


def require(condition, detail=""):
    """Stop with exit status 1 if a condition of the proof fails (also under python -O)."""
    if not condition:
        print("FAIL:", detail)
        sys.exit(1)


def cuts(n):
    return [s for s in it.combinations(range(n), n // 2) if n % 2 or 0 in s]


def cut_matrix(v, n, s):
    order = tuple(s) + tuple(k for k in range(n) if k not in s)
    return v.reshape((3,) * n).transpose(order).reshape(3 ** len(s), -1)


def exact_marginals(n, edges):
    """Prove every off-diagonal coefficient zero for all independent free phases."""
    free = [(a, b) for a, b, k in edges if abs(k - round(k)) > 1e-7]
    fixed = [(a, b, round(k)) for a, b, k in edges if (a, b) not in free]
    x = np.array(list(it.product(range(3), repeat=n)))
    base = sum(k * x[:, a] * x[:, b] for a, b, k in fixed) % 3
    exps = [x[:, a] * x[:, b] for a, b in free]
    checked = 0
    for s in cuts(n):
        bs = cut_matrix(base, n, s)
        es = [cut_matrix(e, n, s) for e in exps]
        for i in range(len(bs)):
            for j in range(i):
                counts = defaultdict(lambda: [0, 0, 0])
                for z in range(bs.shape[1]):
                    key = tuple(int(e[i, z] - e[j, z]) for e in es)
                    counts[key][int((bs[i, z] - bs[j, z]) % 3)] += 1
                for key, cnt in counts.items():
                    if len(set(cnt)) != 1:
                        raise AssertionError((n, s, i, j, key, cnt))
                checked += 1
    # Every phase has unit modulus, hence each diagonal marginal entry is 3**(-|S|).
    return {'pass': True, 'free_edges': free, 'fixed_edges': fixed,
            'offdiagonal_entries_checked': checked}


def rank_certificate():
    """Check the rank-two condition of the printed character-orthogonality proof."""
    k = np.zeros((5, 5), dtype=int)
    for i, j, v in BACKGROUND:
        k[i, j] = k[j, i] = v
    rows = []
    for s in cuts(5):
        r = [j for j in range(5) if j not in s
             and not ((0 in s and j == 1) or (1 in s and j == 0))]
        a = k[np.ix_(s, r)]
        minors = [int((a[0, i] * a[1, j] - a[0, j] * a[1, i]) % 3)
                  for i, j in it.combinations(range(len(r)), 2)]
        require(any(minors), (s, r))
        rows.append({'cut': s, 'fixed_trace_sites': r, 'minors_mod_3': minors})
    return rows


def mul(a, b):
    aa, ab = a
    ba, bb = b
    return aa @ ba - ab @ bb, aa @ bb + ab @ ba - ab @ bb


def kron(a, b):
    aa, ab = a
    ba, bb = b
    return (np.kron(aa, ba) - np.kron(ab, bb),
            np.kron(aa, bb) + np.kron(ab, ba) - np.kron(ab, bb))


def conj(a):
    aa, ab = a
    return aa - ab, -ab


def trace_square(a):
    aa, ab = a
    return (int(np.sum(aa * aa.T - ab * ab.T)),
            int(np.sum(aa * ab.T + ab * aa.T - ab * ab.T)))


def exact_endpoints():
    # Sixth roots as a+b*omega, with omega=exp(-2*pi*i/3).
    roots = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    x = np.array(list(it.product(range(3), repeat=5)))
    base = sum(k * x[:, a] * x[:, b] for a, b, k in BACKGROUND)
    pin = np.arange(729).reshape(3, 9, 3, 9).transpose(0, 3, 2, 1).ravel()
    pout = np.arange(81).reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).ravel()
    results = []
    for twice_alpha, expected in [(0, Fraction(9)), (1, Fraction(715, 243))]:
        e = (2 * base + twice_alpha * x[:, 0] * x[:, 1]) % 6
        u = tuple(np.array([roots[t][j] for t in e], dtype=object)
                  .reshape((3,) * 5).transpose(0, 2, 1, 3, 4).reshape(9, 27)
                  for j in (0, 1))
        k = kron(u, u)
        b = mul(tuple(q[:, pin] for q in k), tuple(q.T for q in conj(k)))
        b = tuple(q[:, pout] for q in b)
        # Cyclic traces on the smaller (81-dimensional) output space.
        # The scaled grouped matrix U=3*psi has omitted normalization 1/sqrt(27).
        tr2, tr4 = trace_square(b), trace_square(mul(b, b))
        require(tr2[1] == tr4[1] == 0)
        i2, i4 = Fraction(tr2[0], 3 ** 12), Fraction(tr4[0], 3 ** 24)
        require(i2 == 9 and i4 == expected, (twice_alpha, i2, i4))
        results.append({'alpha': str(Fraction(twice_alpha, 2)),
                        'grouping': '(A)(C)|(B)(DE)',
                        'TrI2': str(i2), 'TrI4': str(i4)})
    return results


def fourth_moment(v):
    u = 3 * v.reshape(9, 27)
    k = np.kron(u, u)
    pin = np.arange(729).reshape(3, 9, 3, 9).transpose(0, 3, 2, 1).ravel()
    pout = np.arange(81).reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).ravel()
    b = (k[:, pin] @ k.conj().T)[:, pout]
    return float(np.trace(np.linalg.matrix_power(b, 4)).real)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    states = json.loads((DATA / 'qutrits_density_density.json').read_text())['states']
    # BACKGROUND must be the stored couplings of the AME(5,3) state of Table IV (start 2) without its free coupling K_12
    row = next(s for s in states if s['label'] == 'AME(5,3) density-density, start 2')
    stored = {(a, b): round(t / (2 * np.pi / 3)) % 3 for a, b, t in row['theta'] if (a, b) != (0, 1)
              and abs(t / (2 * np.pi / 3) - round(t / (2 * np.pi / 3))) < 1e-7}
    require({(a, b): k for a, b, k in BACKGROUND} == {p: k for p, k in stored.items() if k}, stored)
    report = {'rank_certificate': rank_certificate(), 'all_parameter_marginals': [],
              'exact_endpoints': exact_endpoints(), 'stored_five_qutrit_fourth_moments': []}
    for state in states:
        n = state['n_parties']
        edges = [(a, b, t / (2 * np.pi / 3)) for a, b, t in state['theta']]
        report['all_parameter_marginals'].append(dict(label=state['label'], **exact_marginals(n, edges)))
        if n == 5:
            x = np.array(list(it.product(range(3), repeat=n)))
            phase = sum(t * x[:, a] * x[:, b] for a, b, t in state['theta'])
            v = np.exp(-1j * phase).reshape((3,) * 5) / np.sqrt(3 ** 5)
            report['stored_five_qutrit_fourth_moments'].append({
                'label': state['label'], 'values': [fourth_moment(v),
                                                  fourth_moment(v.transpose(0, 2, 1, 3, 4))]})
    pairs = [r['values'] for r in report['stored_five_qutrit_fourth_moments']]
    require(len(pairs) == 6)
    require(all(max(abs(a - b) for a, b in zip(x, y)) > 1e-3 for x, y in it.combinations(pairs, 2)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: rank-two proof for all 10 cuts; exact all-parameter marginals for all', len(states), 'solutions.')
    print('PASS: exact endpoint moments (9, 9) and (9, 715/243); six stored solutions distinguished.')


if __name__ == '__main__':
    main()
