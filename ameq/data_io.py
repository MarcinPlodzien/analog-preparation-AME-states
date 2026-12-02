"""Reading the state files of data/ (see data/README.md for the format).

Each file holds {"title", "units", ..., "states": [entry, ...]}. An entry is either
    kind "ising":        couplings [[i, j, J_ij], ...] in paper units (the Ising evolution), N qubits, parties = lists of qubits
    kind "qudit_phase":  phase_tables [[a, b, [[phi(0,0), ...], ...]], ...]; psi(x) = d^{-n/2} exp(-i sum phi_ab(x_a, x_b))
"""
from __future__ import annotations

import json
import os

import numpy as np

from .states import qudit_phase_state, ising_evolution_state, to_party_order

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data"))

STATE_FILES = ["ame_graph_states.json", "ame44_nonstabilizer_couplings.json", "ame44_family.json", "ame48_family.json",
               "ame54_solutions.json", "ame64_solutions.json", "qutrits_density_density.json"]


def load_data_file(name: str) -> dict:
    """Contents of a JSON file of data/ (or of the given path)."""
    path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(DATA_DIR, name)
    with open(path) as f:
        return json.load(f)


def all_states():
    """Yield (file name, entry) for every state in data/."""
    for file_name in STATE_FILES:
        for entry in load_data_file(file_name)["states"]:
            yield file_name, entry


def find_state(label: str) -> dict:
    """The state entry with the given label, from the files in STATE_FILES."""
    for _, entry in all_states():
        if entry["label"] == label:
            return entry
    raise KeyError(label)


def coupling_dict(entry: dict, couplings_key: str = "couplings") -> dict:
    """{(i, j): J_ij} from the coupling list couplings_key of an Ising entry."""
    return {(int(i), int(j)): float(v) for i, j, v in entry[couplings_key]}


def phase_table_dict(entry: dict) -> dict:
    """{(a, b): phi_ab as a (d, d) array} from a qudit_phase entry."""
    return {(int(a), int(b)): np.asarray(table, float) for a, b, table in entry["phase_tables"]}


def build_state(entry: dict, time_fraction: float = 1.0, couplings_key: str = "couplings"):
    """Returns (psi with consecutive parties, n_parties, local_dim); time_fraction = t/tau_0 (1: the full evolution),
    couplings_key: which coupling list of the entry to use."""
    n_parties, local_dim = entry["n_parties"], entry["local_dim"]
    if entry["kind"] == "ising":
        psi = ising_evolution_state(entry["n_qubits"], coupling_dict(entry, couplings_key), time_fraction)
        return to_party_order(psi, entry["parties"]), n_parties, local_dim
    if entry["kind"] == "qudit_phase":
        return qudit_phase_state(n_parties, local_dim, phase_table_dict(entry), time_fraction), n_parties, local_dim
    raise ValueError(entry["kind"])


STATE_VECTOR_DIR = os.path.join(DATA_DIR, "state_vectors")


def load_state_vector(name_or_label: str):
    """Stored state vector (written by scripts/export_state_vectors.py), by file name (without .npz) or state label.
    Returns (psi, n_parties, d)."""
    with open(os.path.join(STATE_VECTOR_DIR, "index.json")) as f:
        index = json.load(f)["states"]
    matches = [s for s in index if name_or_label in (s["name"], s["label"])]
    if not matches:
        raise KeyError(name_or_label)
    stored = np.load(os.path.join(STATE_VECTOR_DIR, matches[0]["file"]))
    return stored["psi"], int(stored["n_parties"]), int(stored["local_dim"])
