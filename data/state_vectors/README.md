# Stored state vectors

One file `<name>.npz` per AME state of the files listed in `ameq/data_io.py` (STATE_FILES) and the two-party AME(4,8) state (50 states; the Latin-square AME(4,4) state of `data/ame44_latin_square_couplings.json` is rebuilt from its couplings and has no stored vector), written by `scripts/export_state_vectors.py --overwrite` from the
stored couplings, phase tables and the two-party Hamiltonian (no optimisation). Index: `index.json`.

* Keys: `psi` (complex128, normalised), `n_parties`, `local_dim`, `label` (as in the source JSON), `source`.
* Ordering: `psi[x]`, `x = sum_k x_k d^(n-1-k)`, party 0 most significant; qubits of each party are grouped
  consecutively in the order of the entry's `parties` (this matters for the entry "AME(4,4) ring", whose parties are not consecutive qubits).
* Global phase as prepared.

Load in Python with `np.load("data/state_vectors/<name>.npz")["psi"]` or `ameq.data_io.load_state_vector(name_or_label)`.
`scripts/check_state_vectors.py` reads only these files, checks the AME property on every subset of at most
floor(n/2) parties (with GHZ, product and Haar controls) and draws the amplitude/phase bar plots.
