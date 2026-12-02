# Analog preparation of absolutely maximally entangled states

Code and data for the paper

> M. Płodzień, G. Rajchel-Mieldzioć, and K. Życzkowski, *Analog preparation of absolutely maximally entangled states*, [arXiv:2611.37787](https://arxiv.org/abs/2611.37787) (2026).

In an absolutely maximally entangled (AME) state of $n$ parties of dimension $d$, denoted AME(n,d), every group of at
most half of the parties is maximally entangled with the rest. These states are a resource for quantum error correction
and multiparty teleportation, and they are usually prepared by sequences of quantum gates. The paper prepares them by a
single evolution under a time-independent Hamiltonian of pairwise couplings. This repository contains the couplings of
every state, the code that finds and analyses them, the figure scripts, and independent checks of the results.

![Couplings and entanglement growth of the non-stabilizer AME(4,4) state](docs/fig_weighted_graphs_ame44.png)

*Fig. 2 of the paper. Fifteen Ising couplings between eight qubits (a, b), switched on together, prepare a non-stabilizer
AME(4,4) state. The entanglement entropy of all three balanced cuts reaches its maximum at the time* $\tau_0$ *(c), where
the loss vanishes.*

## The protocol

Each party of dimension $d=2^r$ is encoded in $r$ qubits. All $N=nr$ qubits start polarised along $x$ and evolve for the
time $\tau_0=\pi/(4J_0)$, with $J_0$ the coupling energy that corresponds to $J_{ij}=1$, into the state

```math
|\psi_J\rangle = e^{-i\frac{\pi}{4}\hat H}\,|+\rangle^{\otimes N},
\qquad
\hat H=\sum_{i \lt j} J_{ij}\,\hat Z_i\hat Z_j .
```

The couplings $J_{ij}$ are found by minimising a loss function, the mean excess purity of the balanced cuts (Eq. (16)),
which vanishes exactly on AME states. A coupling $J_{ij}=1$ acts as a controlled-Z gate up to single-qubit operators,
and couplings of fractional strength give access to states outside the stabilizer family. Qutrits evolve under the
analogous Hamiltonian of Eq. (32), with couplings $K_{ij}$ between the operators that number the basis states.

The local-unitary class of a state of four parties is identified by the moments $m_2$ and $m_4$ of the echo operator
(Eqs. (18)-(20), [Rather et al., Phys. Rev. A 108, 032412 (2023)](https://doi.org/10.1103/PhysRevA.108.032412)), and
$m_2 \lt d^4$ certifies that the state is not locally equivalent to any stabilizer state (Eq. (22)).

## States in this repository

| state | sites | couplings | remark |
|---|---|---|---|
| AME(4,4), Fig. 2 | 8 qubits | 15 | non-stabilizer, locally equivalent to the circuit state of [Casas et al. (2026)](https://doi.org/10.1088/2058-9565/ae46d6) |
| AME(4,4), Fig. 3 | 8 qubits | 9 + 1 free | continuous family, non-stabilizer for every non-integer free coupling |
| AME(4,4), Fig. 4 | 8 qubits | 13 | non-stabilizer, locally equivalent to the Latin-square state of [Hontarenko and Życzkowski](https://arxiv.org/abs/2610.17170) |
| AME(4,4), ring graph | 8 qubits | 8 | stabilizer state with the fewest unit couplings |
| AME(4,8), Fig. 5 | 12 qubits | 26 | non-stabilizer, $m_2=832$ |
| AME(4,8), Fig. 6 | 12 qubits | 13 + 1 free | continuous family, non-stabilizer for every non-integer free coupling |
| AME(5,4), Fig. 11(a) | 10 qubits | 23 + 1 free | non-stabilizer |
| AME(6,4), Fig. 11(b) | 12 qubits | 27 + 2 free | graph state with two free couplings |
| AME(5,2), AME(6,2) | 5, 6 qubits | 5, 9 | graph states |
| AME(3,3), AME(6,3) | 3, 6 qutrits | 2, 11 | qutrit graph states |
| AME(4,3), AME(5,3) | 4, 5 qutrits | 4 + 1 free, 7 + 1 free | qutrit graph states with a free coupling |
| AME(4,6), Fig. 14 | 4 six-level parties | sequence | real state of a quantum Latin square, prepared by drive layers alternating with coupling evolutions |

A free coupling can take any strength while the state stays AME. The first eleven rows are Table IV of the paper.

## Installation

Tested with Python 3.13.5 on Linux. No graphics processor is needed: the code sets `JAX_PLATFORMS=cpu`.

```bash
git clone https://github.com/MarcinPlodzien/analog-preparation-AME-states.git
cd analog-preparation-AME-states
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## First example

The following script, run from the top folder, builds the state of Fig. 2 from its stored couplings and computes the
entanglement entropy of the three balanced cuts. It needs only NumPy.

```python
import itertools, json
import numpy as np

state = json.load(open("data/ame44_nonstabilizer_couplings.json"))["states"][0]
N = state["n_qubits"]                                                 # 8 qubits, two per party
z = 1 - 2 * np.array(list(itertools.product([0, 1], repeat=N)))       # z_i = +1, -1
phase = sum(J * z[:, i] * z[:, j] for i, j, J in state["couplings"])
psi = np.exp(-1j * np.pi / 4 * phase) / 2 ** (N / 2)                  # Eq. (9)

parties = state["parties"]                                            # [[0, 1], [2, 3], [4, 5], [6, 7]]
for k in (1, 2, 3):                                                   # cuts AB|CD, AC|BD, AD|BC
    kept = parties[0] + parties[k]
    rest = [q for q in range(N) if q not in kept]
    M = psi.reshape((2,) * N).transpose(kept + rest).reshape(2 ** len(kept), -1)
    p = np.linalg.svd(M, compute_uv=False) ** 2
    print("entropy of the cut:", round(float(-np.sum(p * np.log2(p))), 10), "(maximum 4)")
```

All three entropies equal 4, the maximum for two ququarts. Every state of Table IV is available in the same way through
the package `ameq`:

```python
from ameq.paper_states import final_state, table_iv_states

for row in table_iv_states():
    psi = final_state(row)
    print(row["label"], psi.size)
```

## Notebooks

**Start with [`notebooks/00_master_notebook_all_results.ipynb`](notebooks/00_master_notebook_all_results.ipynb).** Each
notebook displays the equations with their numbers in the paper, builds the states from the stored couplings, and ends
with a table that compares the computed values with those of the paper and stops if they disagree. Executed copies and
PDFs are in `notebooks/`.

| notebook | content |
|---|---|
| [`00_master_notebook_all_results`](notebooks/00_master_notebook_all_results.ipynb) | the main implementations and results of the paper in plain NumPy and SciPy |
| [`01_single_evolution_AME_states`](notebooks/01_single_evolution_AME_states.ipynb) | the analog evolution, every state of Table IV, entropy and loss during the evolution, free couplings |
| [`02_local_unitary_invariants`](notebooks/02_local_unitary_invariants.ipynb) | moments of the echo operator, stabilizer criterion, families, Latin-square state, overlaps |
| [`03_coupling_errors_and_decoherence`](notebooks/03_coupling_errors_and_decoherence.ipynb) | coupling errors, the five noise models, comparison with the gate circuit |
| [`04_AME46_latin_square_sequence`](notebooks/04_AME46_latin_square_sequence.ipynb) | the AME(4,6) protocol, with the complete parameters of the six-level sequence of Appendix F 2 in Sec. 5 |

In notebook 00 the curves of Figs. 8 and 9 and the circuit column of Table III are read from stored simulations and
marked as stored values, unless `RECOMPUTE_NOISE = True`. The AME(4,6) sequences of the other two encodings are stored in
`data/derived/ame46_latin_square/`.

## Reproducing the paper

```bash
./reproduce.sh             # figures, tables, verify and tests
./reproduce.sh figures     # all data figures -> outputs/, named as in the paper
./reproduce.sh tables      # Tables I-III printed, LaTeX rows of Table IV -> outputs/
./reproduce.sh verify      # recomputes the numbers of the paper with NumPy and SciPy only
./reproduce.sh tests       # pytest
./reproduce.sh stored      # independent verification of every stored state
./reproduce.sh notebooks   # executes the five notebooks -> outputs/notebooks/
./reproduce.sh pdf         # PDFs of the notebooks (needs Chrome or Chromium and an internet connection)
```

These commands run on a laptop CPU in minutes. `./reproduce.sh verify --long`, which repeats the master-equation checks
with a Runge-Kutta integrator, and `RECOMPUTE_NOISE = True` take much longer. The searches that produced the stored
couplings are not rerun. Their commands are listed in [PAPER_TO_CODE.md](PAPER_TO_CODE.md), together with the script
behind each statement in the text.

### Figures

| paper | file | script | data |
|---|---|---|---|
| Fig. 1 | concept sketch | drawn in the LaTeX source of the paper | -- |
| Fig. 2 | `fig_weighted_graphs_ame44` | `scripts/fig02_ame44_nonstabilizer.py` | `data/ame44_nonstabilizer_couplings.json` |
| Fig. 3 | `fig_family44` | `scripts/fig03_ame44_family.py` | `data/ame44_family.json` |
| Fig. 4 | `fig_latin44` | `scripts/fig04_ame44_latin_square.py` | `data/ame44_latin_square_couplings.json` |
| Fig. 5 | `fig_ising832` | `scripts/fig05_ame48_m2_832.py` | `data/ame48_ising832.json` |
| Fig. 6 | `fig_family48` | `scripts/fig06_ame48_family.py` | `data/ame48_family.json` |
| Fig. 7 | `fig_coupling_error_infidelity` | `scripts/fig07_coupling_error_infidelity.py` | `data/derived/robustness.json` (from `scripts/generate_coupling_error_data.py`). The axes show 0.007 < eps < 0.13 and 3e-4 < 1 - F < 0.16; the stored point at eps = 0.003 lies below the plotted range and remains in the data |
| Fig. 8 | `fig_analog_noise_fidelity_negativity` | `scripts/fig08_analog_noise_fidelity_negativity.py` | `data/derived/analog_vs_gates/decoherence_ame44_nonstabilizer_*.json` (from `scripts/generate_noise_simulation_data.py`) |
| Fig. 9 | `fig_analog_vs_gates_decoherence` | `scripts/fig09_analog_vs_gates_decoherence.py` | `data/derived/analog_vs_gates/decoherence_ame44_nonstabilizer_dephasing.json` (same run) |
| Fig. 10 | circuit C and the compiled controlled-controlled-Z gate | drawn in the LaTeX source of the paper; gate list in `ameq/analog_vs_gates.py` (`casas_fig12_circuit`) | -- |
| Fig. 11 | `fig_graphs_54_64` | `scripts/fig11_ame54_ame64_couplings.py` | `data/ame54_solutions.json`, `data/ame64_solutions.json` |
| Fig. 12 | `fig_qutrit_model` | `scripts/fig12_qutrit_model.py` | -- |
| Fig. 13 | `fig_qutrits` | `scripts/fig13_qutrits.py` | `data/qutrits_density_density.json` |
| Fig. 14(a) | `fig_ame46_protocol` | `scripts/fig14_ame46_protocol.py` | schematic |
| Fig. 14(b) | `fig_ame46_steps` | `scripts/fig14b_ame46_steps.py` | `data/derived/ame46_latin_square/qudit_K16_sequence.json` |

### Tables

| paper | content | script | data |
|---|---|---|---|
| Table I | noise models of Eq. (40) | `scripts/table1_noise_models.py` (definitions in `ameq/noise_model_registry.py`) | -- |
| Table II | simulated protocols: two-body phases, duration, width w | `scripts/table2_table3_analog_vs_gates.py` | protocols in `ameq/analog_vs_gates.py` |
| Table III | noise strength at F = 0.99, analog evolution and circuit C | `scripts/table2_table3_analog_vs_gates.py` prints the stored values; recomputed by `verify/from_scratch/check_table_III_analog_decoherence.py` and `verify/from_scratch/check_circuit_C_tables_II_III.py` | `data/derived/analog_vs_gates/summary.json` |
| Table IV | couplings of all states and the norm of each Hamiltonian (the LaTeX rows of the table body) | `scripts/table4_couplings.py` | `data/*.json` |

## Methods

* **Search for couplings** (Appendix A): Adam ([Kingma and Ba](https://arxiv.org/abs/1412.6980)) from
  [Optax](https://github.com/google-deepmind/optax), followed by BFGS or L-BFGS-B from
  [SciPy](https://doi.org/10.1038/s41592-019-0686-2), with gradients from [JAX](https://github.com/jax-ml/jax) in double
  precision.
* **Local equivalence** (Eq. (27)): overlap with a known state maximised over single-party unitaries, and an exact
  certificate for the state of Fig. 2.
* **Coupling errors and decoherence** (Eqs. (36), (37), (40)): random coupling errors, and the Lindblad master equation
  for the 256 x 256 density matrix under the noise models of Table I.
* **Comparison with gates** (Sec. IV): the analog evolution and the gate circuit of
  [Casas et al., Quantum Sci. Technol. 11, 025011 (2026)](https://doi.org/10.1088/2058-9565/ae46d6) on one hardware model.

## Verification

* `verify/from_scratch/` recomputes the numbers of the paper without the package `ameq`. Each script prints the paper
  value next to the computed one and exits with status 1 on a failure.
* `verify/stored_data/` checks every stored state, including exact proofs of the AME property in integer arithmetic.
* `tests/` covers the key numbers of the paper and the library.

The full list is in [verify/README.md](verify/README.md). The value $m_2=1744$ quoted in Sec. III B for a second state of
Casas et al. is taken from that reference, and the repository does not construct that state.

## Layout

```
ameq/               library: states, loss, invariants, overlaps, noise models, gate circuits
scripts/            one script per figure and table, data generation, checks of statements, searches
notebooks/          five executed notebooks with PDFs
verify/             independent checks
tests/              pytest
data/               couplings (JSON), state vectors, search records, derived data
docs/               image shown in this README
PAPER_TO_CODE.md    script behind each statement and search of the paper
reproduce.sh        entry point
requirements.txt    pinned package versions
```

## Data format

Couplings are stored in `data/*.json` as lists `[[i, j, J_ij], ...]`. Qubits are numbered from 0, so qubit `k` of the code
is $q_{k+1}$ of the paper. Qutrit entries give `theta = [[a, b, theta_ab], ...]` in radians, with
$\theta_{ab}=(2\pi/3)K_{ab}$. State vectors are in `data/state_vectors/`. All conventions and files are described in
[data/README.md](data/README.md).

## Citation

```bibtex
@misc{Plodzien2026AnalogAME,
  author = {P{\l}odzie{\'n}, Marcin and Rajchel-Mieldzio{\'c}, Grzegorz and {\.Z}yczkowski, Karol},
  title  = {Analog preparation of absolutely maximally entangled states},
  year   = {2026},
  eprint = {2611.37787},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url    = {https://arxiv.org/abs/2611.37787}
}
```

Citation metadata are also in [CITATION.cff](CITATION.cff).

## Licence

MIT, see [LICENSE](LICENSE).
