# Statements and searches of the paper: where each one is computed

Figure, table, equation and section numbers refer to the paper. The scripts behind the figures and tables are listed in [README.md](README.md).

## Statements in the text

Each script prints its comparison with the paper and exits with a non-zero status on a mismatch;
`scripts/check_free_couplings_and_grouped_moments.py`, `scripts/check_ame48_moments.py` and
`scripts/ame44_classes/minimal_graph_states.py` build 4096 x 4096 matrices or scan many graphs and take longer than the
others.

| paper | statement | script |
|---|---|---|
| Sec. III A, Eq. (24) | m_2 = 64, m_4 = 160; maximised overlap with the circuit state equal to one | `scripts/check_ame44_nonstabilizer_moments.py`, `verify/stored_data/verify_local_unitary_certificate_exact.py` (exact certificate) |
| Sec. III A, III B, App. E 2, E 3, E 4 | twelve free couplings of the nine-edge graph state, six change m_2; thirty free couplings of the AME(4,8) graph state, twenty change m_2; family curves; grouped moments of AME(5,4), AME(6,4), AME(5,3) | `scripts/check_free_couplings_and_grouped_moments.py` |
| Sec. III A | family curves of m_2 and m_4 for every free coupling | `scripts/ame44_classes/family_free_couplings.py` |
| App. A 2 | a coupling is free when the loss vanishes on 201 strengths in [-1, 1] | `scripts/check_free_couplings_grid.py` |
| Sec. III A | J_25, -J_25 and 1 - J_25 locally equivalent; the other free couplings give the same family up to a relabelling of the parties | `scripts/ame44_classes/family_local_equivalence.py`, `scripts/ame44_classes/family_party_permutation.py`, `scripts/ame44_classes/family_party_permutation_all.py` |
| Sec. III A, App. F 1 | Latin-square state: m_2 = 208, m_4 = 256; locally equivalent to the thirteen-coupling state | `scripts/ame44_classes/latin_square_ame44.py`, `verify/stored_data/verify_latin_square_equivalence.py` |
| Sec. III A | smallest AME(4,4) graph states have eight couplings | `verify/from_scratch/check_minimal_ame44_graph_states.py`, `scripts/ame44_classes/minimal_graph_states.py` |
| Sec. III B, App. B 3 | m_2 = 832; m_4 = 1648, 1600, 2240; m_2 = 314 for the AME(4,8) state of Casas et al. | `scripts/check_ame48_moments.py` |
| Sec. III C, App. E 4 | qutrit states AME for every value of the free couplings; AME(3,3) | `verify/stored_data/verify_qutrit_families.py`, `scripts/check_ame33_qutrits.py` |
| Sec. III D | norms, energy uncertainty, action and the speed-limit ratios 2.6 (AME(6,4)) and 3.1 (AME(6,3)) | `scripts/hamiltonian_norm/hamiltonian_norms.py` |
| Sec. III E, App. A 2 | no AME(4,6) state from a single diagonal evolution between pairs of six-level parties | `scripts/ame46_latin_square/search_ame46_diagonal_phases.py` (stored outputs in `data/derived/ame46_latin_square/`) |
| App. F 2, F 3 | K = 16, 48 and 195 (+2) evolutions; each sequence reproduces U_96 | `scripts/ame46_latin_square/replay_ame46_protocols.py`, `tests/test_ame46_sequences.py` |
| App. A 1 | explicit loss and gradient equal automatic differentiation | `tests/test_core.py::test_closed_form_gradient_equals_autodiff` |
| App. A 2, E 3 | reduced states exactly maximally mixed, and the sum of J_ij z_i z_j an integer (up to a constant), for the states of Figs. 2, 4, 5 and 11(a) | `verify/stored_data/verify_exact_couplings.py` |
| App. B 3 | replica form of m_k for k = 2, 3 | `scripts/ame44_classes/check_replica_moments.py` |
| App. B 4 | classes of AME(4,4) states reached by the minimisation | `scripts/ame44_classes/collect_ame44_classes.py`, `scripts/ame44_classes/family_vs_latin_square.py` |

The value m_2 = 1744 quoted in Sec. III B for a second state of Casas et al. is taken from that reference; the
repository does not construct that state.

## Searches (stored results; not rerun by `reproduce.sh`)

| paper | search | command | output |
|---|---|---|---|
| Fig. 2 | AME(4,4) couplings | `scripts/run_ising_evolution_search.py --parties 4 --qubits-per-party 2 --starts 4 --steps 1500` | `data/ame44_nonstabilizer_couplings.json` |
| Fig. 11 | AME(5,4), AME(6,4) | `scripts/run_ising_evolution_search.py --parties 5 --qubits-per-party 2 --starts 16 --steps 3000`; `--parties 6 --starts 48 --steps 6000` | `data/ame54_solutions.json`, `data/ame64_solutions.json` |
| Fig. 13 | qutrits | `scripts/run_qudit_search.py --parties 4 --starts 8 --steps 2000` (n = 5, 6: `--starts 12`) | `data/qutrits_density_density.json` |
| Fig. 4, App. B 4 | AME(4,4) classes | `scripts/ame44_classes/run_ame44_class_search.py census 0 80 SEED` (SEED = 10, 11, 12) and `target 1.0 60 SEED` (1-6) | `data/derived/ame44_classes/` |
| Fig. 5, App. A 2 | Hamiltonian of Pauli strings on at most two parties, whose ZZ terms are the initial couplings of the search for the state of Fig. 5 | `scripts/run_pauli_evolution_search.py` with the options given in its docstring; the stored Hamiltonian comes from a run of this search on a graphics processor, and the script as shipped runs on the CPU. The stored result is checked by `verify/stored_data/verify_two_party_evolution.py` | `data/ame48_two_qudit_hamiltonian.json` |
| Fig. 5 | Ising couplings with m_2 = 832 | `scripts/run_truncate_to_ising.py` | `data/ame48_ising832.json` |
| App. F 2 | six-level and qubit-and-qutrit sequences | `scripts/ame46_latin_square/search_layered_U96.py 16 1 16 layered_K16.npz`, `scripts/ame46_latin_square/search_strict_U96.py 48 2 448 strict_K48.npz`, refined by `scripts/ame46_latin_square/polish_qudit_sequence.py`, `scripts/ame46_latin_square/polish_strict_U96.py` | `data/derived/ame46_latin_square/` |
