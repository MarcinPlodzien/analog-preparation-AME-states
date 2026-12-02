#!/usr/bin/env python3
"""Writes the state vector of every AME state in data/ to <name>.npz, with the index index.json.

Paper item: Data availability. No optimisation is run: Ising and qutrit states are rebuilt from the stored couplings
and phase tables with the Ising evolution, Eq. (8), or the qutrit evolution, Eq. (32), via ameq.data_io.build_state;
the AME(4,8) state of the two-party Pauli-string Hamiltonian (whose ZZ terms are the initial couplings of the search
for the AME(4,8) state of Fig. 5, Appendix A 2) is propagated from its stored Hamiltonian with
verify/stored_data/verify_two_party_evolution.py.
Each file holds psi (complex128, parties consecutive, party 0 = most significant digit, global phase as prepared),
n_parties, local_dim, label, source. Load with ameq.data_io.load_state_vector(name or label).
Inputs: data/*.json. Outputs: outputs/state_vectors/*.npz and index.json; with --overwrite the files of
data/state_vectors/ are replaced (the vectors depend only on the stored couplings, so they are reproduced up to
floating-point round-off).
Usage: python scripts/export_state_vectors.py [--overwrite] [--out DIR]
"""
import argparse
import json
import os
import re
import sys

import _common as common
import numpy as np

from ameq import data_io
from ameq.loss import ame_residual

sys.path.insert(0, os.path.join(common.ROOT, "verify", "stored_data"))
from verify_two_party_evolution import two_party_state  # noqa: E402

STATE_VECTOR_DIR = os.path.join(common.DATA_DIR, "state_vectors")


def file_slug(label):
    """File name of a state from its label: lower case, every run of other characters replaced by an underscore."""
    s = label.replace("pi/", "pi").replace("m_2 = ", "m2_")
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", s)).strip("_").lower()


def main():
    global STATE_VECTOR_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="write into data/state_vectors/")
    common.add_output_argument(parser)
    args = parser.parse_args()
    if not args.overwrite:
        STATE_VECTOR_DIR = os.path.join(common.output_dir(args.out), "state_vectors")
    os.makedirs(STATE_VECTOR_DIR, exist_ok=True)
    items = [(file_name, entry) for file_name, entry in data_io.all_states()] + [("ame48_ising832.json", entry) for entry in data_io.load_data_file("ame48_ising832.json")["states"]]
    index = []
    for file_name, entry in items:
        psi, n, d = data_io.build_state(entry)
        index.append(save_state_vector(file_slug(entry["label"]), entry["label"], file_name, psi, n, d))
    psi, _, _ = two_party_state(data_io.load_data_file("ame48_two_qudit_hamiltonian.json"))
    index.append(save_state_vector("ame_4_8_two_party_hamiltonian", "AME(4,8) two-party Hamiltonian",
                                   "ame48_two_qudit_hamiltonian.json", psi, 4, 8))
    assert len({x["name"] for x in index}) == len(index), "duplicate names"
    with open(os.path.join(STATE_VECTOR_DIR, "index.json"), "w") as f:
        json.dump({"convention": "psi[x], x = sum_k x_k d^(n-1-k), party 0 most significant; parties as consecutive "
                   "blocks (Ising states reordered by entry['parties']); normalised; global phase as prepared "
                   "(no phase fixing)", "states": index}, f, indent=1)
    print(f"{len(index)} states written to {STATE_VECTOR_DIR}")


def save_state_vector(name, label, source, psi, n, d):
    psi = np.asarray(psi, np.complex128)
    psi = psi / np.linalg.norm(psi)
    residual_value = float(ame_residual(psi, n, d))
    np.savez_compressed(os.path.join(STATE_VECTOR_DIR, name + ".npz"), psi=psi, n_parties=n, local_dim=d, label=label, source=source)
    print(f"{name:52s} n={n} d={d} dim={psi.size:5d} r={residual_value:.1e}")
    return {"name": name, "file": name + ".npz", "label": label, "source": source, "n_parties": n, "local_dim": d, "r": residual_value}


if __name__ == "__main__":
    main()
