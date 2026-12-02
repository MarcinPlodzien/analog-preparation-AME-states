# Data

Couplings of every state of the paper, the search records behind its statements, and derived data for the figures.
Qubits, qutrits and parties are numbered from 0 here and from 1 in the paper (qubit `k` here is `q_{k+1}`; the free
coupling `J_25` of the paper is the pair `(1, 4)` in `ame44_family.json`).

## Conventions

* Qubit states (the Ising evolution): `|psi(J)> = exp(-i (pi/4) sum_{i<j} J_ij Z_i Z_j) |+>^N`, amplitudes
  `psi(x) = 2^{-N/2} exp(-i (pi/4) sum J_ij z_i z_j)`, `z_i = 1 - 2 x_i`, qubit 0 the most significant bit of `x`.
  `J_ij = 1` is a controlled-Z coupling up to single-qubit Z rotations, and couplings matter modulo 2.
* `parties` lists the qubits of each party; party `k` is usually qubits `k m, ..., k m + m - 1` (`m = 1, 2, 3` for
  local dimension 2, 4, 8). The entry `AME(4,4) ring` uses the parties (0,3), (1,5), (2,6), (4,7).
* Qutrit states (the qutrit evolution): `psi(x) = 3^{-n/2} exp(-i sum_{a<b} phi_ab(x_a, x_b))`. For the qutrit
  evolution of the paper `phi_ab = theta_ab x_a x_b` with `theta_ab = (2 pi / 3) K_ij` in radians; `theta` lists
  `[a, b, theta_ab]` and `phase_tables` gives `phi_ab` as 3 x 3 tables `[x_a][x_b]`.

## Format of the coupling files

Every file is `{"title", "units", "source", ..., "states": [entry, ...]}`. An entry has `label` (a fixed lookup key), `kind` (`ising` or `qudit_phase`), `n_parties`, `local_dim`,
`n_qubits`, `parties`, `couplings` (`[[i, j, J_ij], ...]`) or `phase_tables`, `manuscript` (where the state appears in
the paper) and `properties` computed with `ameq` when the file was written: `r` (the residual Delta of the paper,
largest Hilbert-Schmidt distance of a balanced reduced state from the maximally mixed state; AME if below 1e-6),
`L_AME` (the loss), `trI2`, `trI4` (the moments m_2, m_4 of the echo operator, four parties), and the diagnostics `M2`
(stabilizer Rényi entropy in the prepared frame) and `n_pauli_abs1` (number of Pauli strings with |<P>| = 1), which
the paper does not use (computed by `ameq/stabilizer_renyi_entropy.py`).

| file | content | paper |
|---|---|---|
| `ame44_nonstabilizer_couplings.json` | 15 couplings of the non-stabilizer AME(4,4) state (also the 16 couplings returned by the optimiser, `source_couplings_16`) | Fig. 2, Sec. III A |
| `ame44_latin_square_couplings.json` | 13 couplings of the Latin-square AME(4,4) state | Fig. 4, Sec. III A, Table IV |
| `ame44_family.json` | nine-edge AME(4,4) graph state (`graph_edges`) and the free coupling (`bond`); members J_25 = -1/2 and -1/5 | Fig. 3 |
| `ame48_family.json` | 13-edge AME(4,8) graph state and the free coupling J_16; member J_16 = -1/2 | Fig. 6 |
| `ame48_ising832.json` | 26 couplings of the AME(4,8) state with m_2 = 832 | Fig. 5 |
| `ame48_two_qudit_hamiltonian.json` | Hamiltonian over all 24 066 Pauli strings on at most two parties (`terms` = `[[string, h], ...]`, `|psi> = exp(-i (pi/4) H)|+>^12`); its ZZ terms between parties are the initial couplings of the m_2 = 832 search | Sec. III B |
| `ame48_search_warm_start.json` | six sets of Ising couplings, approximate solutions of the minimisation with the penalty steering m_2 towards 314, used as starts of the Pauli-string search | input of `scripts/run_pauli_evolution_search.py` |
| `ame54_solutions.json` | 12 AME(5,4) solutions (10 qubits), couplings within a party removed | solution 0: Fig. 11(a) |
| `ame64_solutions.json` | 8 AME(6,4) solutions (12 qubits) and the graph states of their rounded couplings | solution 1 (start 5): Fig. 11(b) |
| `ame_graph_states.json` | AME(5,2), AME(6,2), AME(4,4) ring (two labellings), AME(4,8) graph states | App. E 1, Table IV |
| `qutrits_density_density.json` | AME(4,3) (4 solutions), AME(5,3) (6), AME(6,3) (1) of the qutrit evolution | Fig. 13 |
| `exact_lu_certificate.json` | exact single-party unitaries (entries `modulus*zeta^k`, zeta = e^{i pi/8}) mapping the 15-coupling state onto the state of Casas et al. (2026), Eq. (25) | checked by `verify/stored_data/verify_local_unitary_certificate_exact.py` |
| `state_vectors/*.npz` | state vectors of the stored states (see `state_vectors/README.md`) | Data availability |

In the AME(4,6) sequence files the key `two_level_rotations` holds the rotations of Eq. (F9), `layers` the chronological
drive layers and Ising evolutions of the three-qubit encoding, and `evolutions` or `coupling_areas` the coupling evolutions
of Eq. (F7).

## Derived data (`derived/`)

| path | content | written by | paper |
|---|---|---|---|
| `robustness.json` | mean infidelity and loss under coupling errors (400 realisations per error strength) | `scripts/generate_coupling_error_data.py` | Fig. 7 |
| `analog_vs_gates/decoherence_<state>_<noise model>.json` | fidelity and logarithmic negativity of every protocol under each noise model | `scripts/generate_noise_simulation_data.py` | Fig. 8 (protocol `analog`), Fig. 9 (dephasing; `analog`, `casas_fig12_compiled`) |
| `analog_vs_gates/coupling_errors_<state>.json` | mean infidelity under coupling errors for every protocol | same | Sec. IV |
| `analog_vs_gates/summary.json` | durations, phase counts, noise strength at F = 0.99, coupling-error ratios | same | Tables II, III |
| `hamiltonian_norm/hamiltonian_norms.json` | norms, energy uncertainty, action and speed-limit ratio of every state of the coupling table | `scripts/hamiltonian_norm/hamiltonian_norms.py` | Sec. III D, Table IV |
| `ame44_classes/it2_<mode>_<w>_<seed>.json` | every start of the AME(4,4) class searches: loss `L`, moments `ms` (m2, m3, m4 for AB|CD, AC|BD, AD|BC), couplings `J` on the 24 inter-party pairs (lexicographic order, 0-based) | `scripts/ame44_classes/run_ame44_class_search.py` | App. B 4 |
| `ame44_classes/ame44_ising_states.csv` | the AME states among them, couplings reduced to [-1, 1), moments | `scripts/ame44_classes/collect_ame44_classes.py` | same |
| `ame44_classes/psi4.npy` | state vector of the Latin-square AME(4,4) state of Eq. (F1) | `scripts/ame44_classes/latin_square_ame44.py` | Sec. III A, App. F 1 |
| `ame46_latin_square/ame46_*.out`, `ame46_*.npy` | loss of every start and best parameters of the single diagonal evolution searches for AME(4,6) (smallest stored loss 1.4e-4, no AME state) | `scripts/ame46_latin_square/search_ame46_diagonal_phases.py` | Sec. III E, App. A 2 |
| `ame46_latin_square/layered_K16.npz`, `strict_K48.npz` | fits for the six-level qudit and qubit-and-qutrit sequences. Arrays `p` and `loss` hold the parameters and overlap losses of saved starts, sorted by loss | `search_layered_U96.py`, `search_strict_U96.py` | App. F 2 |
| `ame46_latin_square/qudit_K16_sequence.json` | six-level qudit sequence (K = 16). Apply the level phases, then the listed adjacent-level rotations for each party, then the round's coupling evolution. Level phases enter as exp(i phase) | `polish_qudit_sequence.py` | same |
| `ame46_latin_square/strict_K48_damped_polished.json` | qubit-and-qutrit sequence (K = 48). Drive strengths are ordered by site and generator. Apply drive layers and diagonal coupling evolutions in alternation, ending with a drive layer | `polish_strict_U96.py` | same |
| `ame46_latin_square/mixed_bell_sequence.json` | Bell-pair evolution for the six-level and qubit-and-qutrit encodings, with the basis corrections on the partner for each encoding | `make_mixed_bell_sequence.py` | same |
| `ame46_latin_square/strict_K48_damped_polished.npz` | refined fit parameters of the qubit-and-qutrit sequence, with the global phase | `polish_strict_U96.py` | same |
| `ame46_latin_square/qubit_bell_exact_K2.json`, `qubit_U96_from_strict_K48.json` | chronological six-qubit layers (three qubits per party). A `drives` entry holds rows of [qubit, X, Y, Z integrated strength] and a `zz` entry holds rows of [first qubit, second qubit, integrated ZZ coupling]. Qubits use zero-based indices in most-significant-bit order, with the first party on qubits 0–2 | `make_exact_bell_sequence.py`, `compile_strict_to_qubits.py` | same |
| `lu_overlaps.json` | overlaps maximised over single-party unitaries with known states | `verify/stored_data/verify_local_unitary_overlaps.py` | Sec. III A, App. A 2 |
| `qutrit_families_exact_certificate.json` | exact AME certificate of the qutrit solutions for every value of the free couplings | `verify/stored_data/verify_qutrit_families.py --out` | App. E 4 |

The scripts write into `outputs/`; the regeneration scripts replace the files in `data/derived/` only with `--overwrite`.
