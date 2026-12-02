# Verification

Two independent sets of checks, neither of which uses the package `ameq/`. Both need only NumPy, SciPy (for the matrix
exponential) and the Python standard library. Run every command from the top-level folder of the repository.

## `from_scratch/`: the numbers of the paper

Each script compares the couplings stored in `data/*.json` with the values printed in the paper (written into the
script, with the number of the table, figure or equation of the paper), builds the states and evolutions from the
equations of the paper, and prints one table

    quantity | paper | computed | |diff| | tol | pass

with exit status 1 if any comparison fails. `common.py` holds the transcribed Table IV, the comparison of the stored
couplings with it (a stored coupling farther than 1e-7 from its tabulated value fails; the stored outputs of the
minimisation agree with the table to 1e-8), the state builders of Eqs. (8) and (32), the residual of Eq. (A10) and the
moments of Eqs. (18)-(20), (B10). The checks assume that the parties are consecutive groups of qubits, which holds for
every row of Table IV. All nine scripts run in minutes on a laptop CPU; the option `--rk4` of the two
master-equation checks takes much longer and is optional.

| script | claims checked |
|---|---|
| `check_table_IV_states.py` | all fourteen rows of Table IV: couplings in `data/` equal the table, AME with the free couplings at zero and at random values, the norm column; (m_2, m_4) = (64, 160), (208, 256), (256, 256) for all pairings; m_2 = 832 and m_4 = 1648, 1600, 2240 (Fig. 5); family curves Eq. (29), (E1); (208, 208) at J_25 = 1/3; 192 at J_25 = 1/2; Appendix D: layers of Eq. (D1), duration 3 tau_0, eps = 0.04, kappa tau_0 = 2.5e-3 |
| `check_grouped_moments_five_six_parties.py` | AME(5,4): grouped m_2 = 21 at J_13 = 0, Eq. (23) violated; the twelve stored AME(5,4) solutions have different grouped m_2 and all violate Eq. (23); AME(6,4): grouped m_2 = 4096 for the graph state and the fit of Appendix E 3 |
| `check_minimal_ame44_graph_states.py` | no AME(4,4) graph state with fewer than eight unit couplings; the ring graph of Table IV has eight (GF(2) rank test, cross-checked on the states) |
| `check_qutrits_and_speed_limit.py` | no AME(4,3) state from three couplings (grid of multiples of 1/4); AME(3,3) from K_12 = K_23 = 1; grouped moments of the AME(5,3) family; largest action/speed-limit ratios 2.6 (AME(6,4)) and 3.1 (AME(6,3)) |
| `check_latin_square_and_lu_overlaps.py` | Latin-square state of Eqs. (F1), (F2): AME, 36 amplitudes, (208, 256); maximised overlap Eq. (27) equal to one with the thirteen couplings of Fig. 4, and for the state of Fig. 2 with the circuit state of Eq. (25); control below one |
| `check_table_II_analog_and_fig7.py` | Table II analog rows (w = 18, durations 1 and 4; disjoint pairs 4 and w = 26); Eq. (37): each realisation at eps = 1e-4 and the mean of 10^4 realisations at eps = 0.003, 0.01, five states (tolerance 0.02, which separates n_c from n_c +- 1); the stored data of Fig. 7 within three standard errors |
| `check_ame46_latin_square.py` | psi_96 of Hontarenko and Życzkowski, arXiv:2610.17170 (96 entries embedded): cells, AME, two moduli, m_2 = 108 for all 24 orderings, m_4 = 264, 2511/8, 2487/8; Eq. (F4); the K = 16 sequence reproduces U_96 |
| `check_table_III_analog_decoherence.py` | master equation Eq. (40) with the five models of Table I: analog column of Table III (25, 19, 30, 37, 25), exact dephasing formula, negativity 15/2, Fig. 8(b), noise strengths within a factor of two of dephasing (Sec. III G). Exact single-qubit channels in a symmetric splitting; `--rk4` integrates with the fourth-order Runge-Kutta method instead |
| `check_circuit_C_tables_II_III.py` | circuit C from Fig. 10: Table II (23, 14, 44; 11+2, 5.5), output equals Z_1 X_3 times the state of Eq. (25), (64, 160); circuit column of Table III and the weak-dephasing ratio 14 of Fig. 9. Same integrator and `--rk4` option; `--no-noise` stops after the pure-state part |

```bash
for f in verify/from_scratch/check_*.py; do python "$f" || echo "FAILED: $f"; done
```

## `stored_data/`: every stored state

The scripts check the states in `data/` with their own builders. "Moments" are m_2, m_4 of the echo operator
(Sec. II D), written `Tr I^2`, `Tr I^4` in the code, and the residual r is the residual Delta of Eq. (A10). The
maximised overlaps are the best values found from many random starts; an overlap equal to one proves local
equivalence, whereas inequivalence is proved by different moments, not by an overlap below one.

| script | what it checks |
|---|---|
| `verify_all_states_from_scratch.py` | Rebuilds every state from its couplings; explicit partial trace (`np.einsum`) of every balanced cut, Schmidt weights and residual r; 2-unitarity of U, U^R, U^Gamma for four parties; m_2 and m_4 from the dense echo operator with an explicit swap matrix, compared with the values in the paper (a value whose state label is not found is a failure); the non-stabilizer AME(4,4) state of Casas et al. (2026) built gate by gate from their circuit and its maximised overlap with the fifteen-coupling state (Sec. III A; 200 restarts). One PASS/FAIL table, exit status 1 on any FAIL. |
| `verify_exact_couplings.py` | Exact proof of the AME property in integer arithmetic for all states whose couplings are multiples of 1/4: the graph states, the states of Figs. 2, 4 and 5, and the AME(5,4) state of Fig. 11(a) at J_13 = 0 (Appendices A 2 and E 3). Amplitudes 2^{-N/2} zeta^{k(x)}, zeta = e^{i pi/16}; an entry of a reduced state vanishes iff the counts n_j and n_{j+16} agree. Also the statement that sum J_ij z_i z_j is an integer (plus a constant 1/4 or 1/2) for every configuration. A required state that is missing or off the grid is a failure. |
| `verify_local_unitary_certificate_exact.py` | Exact local-equivalence certificate: the four unitaries of `data/exact_lu_certificate.json` are exactly unitary and map the fifteen-coupling state onto e^{-i pi/4} times the state of Casas et al. (2026), in exact rational arithmetic in Q(e^{i pi/8}). Complements the numerical maximised overlap of Sec. III A. |
| `verify_latin_square_equivalence.py` | The thirteen couplings of `data/ame44_latin_square_couplings.json` and the Latin-square AME(4,4) state of Hontarenko and Życzkowski (array transcribed from their Fig. 2; checked against their text: 36 nonzero amplitudes, stabilizer Rényi entropy ln(2048/291)). Asserts residuals, (m_2, m_4) = (208, 256) for all three pairings, maximised overlap equal to one, and a GF(4) stabilizer control (Sec. III A). |
| `verify_qutrit_families.py` | Qutrit evolution (Appendix E 4): exact all-parameter AME proof for all eleven stored qutrit solutions, including their free couplings K_ij; pairwise distinction of the six five-qutrit solutions; grouped moments of the five-qutrit family for (A)(C)\|(B)(DE): m_2 = 9 throughout, m_4 from 9 to 715/243. Optional `--out FILE` saves the certificate. |
| `verify_local_unitary_overlaps.py` | Maximised overlap (200 random starts) between each state and a known state built here: the fifteen-coupling state against the circuit of Casas et al. (2026); their circuit against their 2-unitary; AME(5,2), AME(6,2) against the five-qubit code; AME(4,4) graphs against their CZ graph state; the nine-edge graph against the GF(4) minimal-support state; every AME(4,3) solution against (1/3) sum \|i,j,i+j,i+2j>; AME(5,3), AME(6,3) against qutrit graph states (informational). Writes `outputs/lu_overlaps.json` (`--overwrite`: `data/derived/lu_overlaps.json`). |
| `verify_two_party_evolution.py` | The AME(4,8) state of the two-party Pauli Hamiltonian (`data/ame48_two_qudit_hamiltonian.json`), whose ZZ terms are the initial couplings of the search for the AME(4,8) state of Fig. 5 (Appendix A 2): strings grouped into one 64 x 64 matrix per pair of parties from explicit Kronecker products, exp(-i (pi/4) H) applied by a Chebyshev expansion; r and m_2 = 314. |
| `verify_partial_trace.py` | The partial trace itself: reshape, explicit-sum definition and Pauli/Weyl expectation values agree on random states, textbook states and the paper's states. |

Criteria: r < 1e-6; 2-unitarity defect < 1e-6; |m_2 - paper| < 1e-6; |m_4 - paper| < 1e-6; maximised overlap > 1 - 1e-9.

```bash
for f in verify_partial_trace verify_exact_couplings verify_local_unitary_certificate_exact verify_qutrit_families \
         verify_two_party_evolution verify_latin_square_equivalence verify_local_unitary_overlaps \
         verify_all_states_from_scratch; do python verify/stored_data/$f.py; done
```
