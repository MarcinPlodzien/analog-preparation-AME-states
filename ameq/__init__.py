"""ameq: analog preparation of AME states by a single Ising evolution.

Companion code of the paper "Analog preparation of absolutely maximally entangled states" (M. Plodzien,
G. Rajchel-Mieldzioc, K. Zyczkowski, 2026). Docstrings refer to sections, figures, tables and equations by their numbers in the
paper.

Modules
-------
states                  amplitudes of the Ising evolution, graph states, qudit (qutrit) evolutions, reference states
loss                    the loss L_AME, the residual Delta and the closed-form gradient (Sec. II C,
                        Appendix A)
local_unitary_invariants  the moments m_k = Tr[I(U)^k] of the echo operator (Sec. II D; called Tr I^2, Tr I^4 in the code), also for grouped parties (grouped_moments)
local_unitary_fidelity  overlap maximised over single-party unitaries (Appendix A)
paper_states            the fourteen states of Table IV read from data/, and their final states
noise_model_registry    Lindblad noise models of the table of noise models (Sec. III G)
analog_vs_gates         common hardware model of Sec. IV
casas2026_circuits      gate circuits of Casas et al. (2026) for the non-stabilizer AME(4,4) state
data_io                 reading the coupling files in data/
stabilizer_renyi_entropy  stabilizer Renyi entropy M2 (diagnostic only; not used for any claim of the paper)

Conventions (used everywhere in this package)
----------------------------------------------
* Couplings are dimensionless (paper units), the Ising evolution for the time tau_0:
  |psi_J> = exp(-i (pi/4) sum_{i<j} J_ij Z_i Z_j) |+>^N. J_ij = 1 is a controlled-Z coupling.
* A state of N qubits is a flat complex vector of length 2**N; qubit 0 is the most significant bit.
* Parties are groups of qubits. Internally, parties are consecutive blocks of m qubits
  (party k = qubits k*m ... k*m+m-1); states with another grouping are permuted with
  `states.to_party_order` before any party-based computation.

CPU only: importing this package sets JAX_PLATFORMS=cpu and hides the graphics processors (CUDA_VISIBLE_DEVICES="")
before jax is imported; it has no effect if jax was imported earlier.
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"  # CPU only
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # all computations in double precision

__version__ = "1.0.0"
