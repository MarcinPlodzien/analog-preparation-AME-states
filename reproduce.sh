#!/usr/bin/env bash
# Regenerate the figures and tables of the paper and run the checks, from the stored data in data/.
#
#   ./reproduce.sh figures     Figs. 2-9, 11-14 -> outputs/<file name of the figure in the paper>.pdf
#   ./reproduce.sh tables      Tables I-III printed, LaTeX rows of Table IV -> outputs/
#   ./reproduce.sh verify      from-scratch checks of the numbers of the paper listed in verify/README.md,
#                              including both columns of Table III
#                              --long repeats the two master-equation checks with the fourth-order
#                              Runge-Kutta integrator (optional, takes much longer)
#   ./reproduce.sh stored      independent verification of every stored state (verify/stored_data/)
#   ./reproduce.sh tests       pytest
#   ./reproduce.sh notebooks   execute the five notebooks, 00 (master) first -> outputs/notebooks/
#   ./reproduce.sh pdf         PDF of every notebook in notebooks/ -> outputs/notebooks/ (needs Chrome or Chromium
#                              and an internet connection for MathJax)
#   ./reproduce.sh all         figures, tables, verify, tests
#
# Everything runs on the CPU, in minutes on a laptop, except the option --long.
set -euo pipefail
cd "$(dirname "$0")"
export JAX_PLATFORMS=cpu
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY="${PYTHON:-python}"
OUT=outputs

run() { echo; echo ">>> $*"; "$PY" "$@"; }

figures() {
  mkdir -p "$OUT"
  for script in fig02_ame44_nonstabilizer fig03_ame44_family fig04_ame44_latin_square fig05_ame48_m2_832 \
                fig06_ame48_family fig07_coupling_error_infidelity fig08_analog_noise_fidelity_negativity \
                fig09_analog_vs_gates_decoherence fig11_ame54_ame64_couplings fig12_qutrit_model fig13_qutrits \
                fig14_ame46_protocol fig14b_ame46_steps; do
    run "scripts/$script.py" --out "$OUT"
  done
  echo; echo "figures of the paper in $OUT/ (Figs. 1 and 10 are drawn in the LaTeX source of the paper)"
}

tables() {
  mkdir -p "$OUT"
  run scripts/table1_noise_models.py
  run scripts/table2_table3_analog_vs_gates.py
  run scripts/table4_couplings.py --out "$OUT/table4_couplings_rows.tex"
}

verify() {
  local integrator=()
  if [[ "${1:-}" == "--long" ]]; then integrator=(--rk4); fi
  for check in check_table_IV_states check_grouped_moments_five_six_parties check_minimal_ame44_graph_states \
               check_qutrits_and_speed_limit check_latin_square_and_lu_overlaps check_table_II_analog_and_fig7 \
               check_ame46_latin_square; do
    run "verify/from_scratch/$check.py"
  done
  run verify/from_scratch/check_table_III_analog_decoherence.py ${integrator[@]+"${integrator[@]}"}
  run verify/from_scratch/check_circuit_C_tables_II_III.py ${integrator[@]+"${integrator[@]}"}
}

stored() {
  for check in verify_partial_trace verify_exact_couplings verify_local_unitary_certificate_exact \
               verify_qutrit_families verify_two_party_evolution verify_latin_square_equivalence \
               verify_local_unitary_overlaps verify_all_states_from_scratch; do
    run "verify/stored_data/$check.py"
  done
}

tests() { echo; echo ">>> pytest"; "$PY" -m pytest -q -p no:cacheprovider tests; }

notebooks() {
  mkdir -p "$OUT/notebooks"
  for nb in notebooks/0*.ipynb; do
    echo; echo ">>> $nb"
    "$PY" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 \
          --output-dir "$OUT/notebooks" "$nb"
  done
}

pdf() { mkdir -p "$OUT/notebooks"; run notebooks/export_pdf.py --out "$OUT/notebooks"; }

case "${1:-all}" in
  figures) figures ;;
  tables) tables ;;
  verify) verify "${2:-}" ;;
  stored) stored ;;
  tests) tests ;;
  notebooks) notebooks ;;
  pdf) pdf ;;
  all) figures; tables; verify; tests
       echo; echo "Not run by 'all': the checks of the stored states (./reproduce.sh stored), the notebooks"
       echo "(./reproduce.sh notebooks), and the searches that produced the stored couplings (PAPER_TO_CODE.md)." ;;
  *) echo "usage: $0 {figures|tables|verify [--long]|stored|tests|notebooks|pdf|all}"; exit 2 ;;
esac
