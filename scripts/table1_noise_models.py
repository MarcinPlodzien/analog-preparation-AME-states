#!/usr/bin/env python3
"""Table I of the paper (Sec. III G): the noise models of the master equation Eq. (40), as implemented.

Model: d rho/dt = -i (pi/(4 tau_0))[H, rho] + kappa sum_k g_k (L_k rho L_k^dag - {L_k^dag L_k, rho}/2); the local
models act on every qubit i with the listed jump operators L and relative rates g, collective dephasing has the single
jump operator sum_i Z_i. The script prints the models of ameq/noise_model_registry.py and stops if a rate differs from
Table I. (The registry also holds a model 'T1 + T2' that the paper does not use.)
Output: printed table.   Run: python scripts/table1_noise_models.py
"""
import numpy as np

import _common  # noqa: F401  (import path and CPU-only setting)
from ameq.noise_model_registry import NOISE_MODELS, PAULI_X, PAULI_Y, PAULI_Z, SIGMA_MINUS

TABLE_I = {"dephasing": ("Z_i", [0.5]), "depolarizing": ("X_i, Y_i, Z_i", [0.25, 0.25, 0.25]),
           "amplitude damping": ("sigma^-_i", [1.0]), "bit flip": ("X_i", [0.5]), "collective dephasing": ("sum_i Z_i", [0.5])}
NAMES = (("X", PAULI_X), ("Y", PAULI_Y), ("Z", PAULI_Z), ("sigma^-", SIGMA_MINUS))


def operator_name(op):
    return next(name for name, ref in NAMES if np.allclose(op, ref))


if __name__ == "__main__":
    print("Table I: noise models of Eq. (40)")
    print(f"{'model':22s} {'L':16s} g")
    for model, (paper_ops, paper_rates) in TABLE_I.items():
        spec = NOISE_MODELS[model]
        if spec["kind"] == "local":
            ops = ", ".join(operator_name(op) + "_i" for _, op in spec["jumps"])
            rates = [g for g, _ in spec["jumps"]]
        else:
            ops, rates = "sum_i Z_i", [spec["rate"]]
        assert rates == paper_rates and ops == paper_ops, model
        print(f"{model:22s} {ops:16s} {', '.join(f'{g:g}' for g in rates)}")
