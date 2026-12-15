# Tests run in the final check (14 December 2026)

Machine: Linux, 4 logical CPUs, Python 3.13.18 (`verification/environment_record.txt`).
The runs that could rewrite result files (the smoke mode and the script-level smoke tests)
were made on a **copy** of the package, so that the result files reported in the manuscript
were not overwritten.

| Test | Command | Outcome | Time | Transcript |
|---|---|---|---|---|
| Numbers of the final manuscript against the result files | `python scripts/check_manuscript_numbers.py` | **passed**: 40/40 cross-references, 403/403 numbers in the text, 1,147/1,147 entries in 18 tables, 13/13 statements about the ablation | 2 s | `logs/check_manuscript_numbers.log`, `data/results/manuscript_number_check.json` |
| Code paths of every step | `python reproduce_all.py --smoke --keep-going` | 18 steps OK (deposit check and steps 1-14, including the new steps 12b-12d); 3a, 15 and 16 skipped by design; step 17 (unit tests) **failed** on the one test below | 110 s | `logs/reproduce_all_smoke_linux_final_check_2026-12-14.log` / `.json` |
| Full unit-test suite (unit tests and script-level smoke tests) | `python -m unittest discover -s tests -p "test_*.py" -v` | 53 tests: **52 ok, 1 failure** | 54 s | `logs/unit_tests_linux_final_check_2026-12-14.log` |
| New scripts of the final check, full runs | `python scripts/check_radiation_fit_sensitivity.py`, `check_holonomy_cep_dependence.py`, `compare_unwrapped_principal.py`, `check_focused_boundaries.py` | exit 0 | 2 s, 20 s, 2 s, about 1 min | `logs/<script>.log` |
| Rerun of the transfer-operator validation (in-pulse separation) | `python scripts/validate_general_initial_conditions.py` | exit 0; 72 comparisons started before the pulse, net rotation at most 4.2e-12 rad; 9 started inside the pulse, rotated by 0.0485-0.0857 rad, deviation from the transfer-operator prediction at most 1.6e-12 rad | 18 s | `logs/validate_general_initial_conditions_linux_rerun_2026-12-14.log` |

## The failing test

`test_pinn_ablation.TestMaskedLoss.test_step_zero_reproduces_the_deposited_run` compares the loss
terms before the first optimizer update with the deposited training record of `lfspin` 1.1.1, with
`rtol = 1e-8`. On this machine one of the three terms agrees to a relative **4.8e-8**. The test
passed on the Windows machine that produced the results (`REPRODUCTION_STATUS.md`). The
difference is at the level of floating-point reordering between platforms and libraries. The
test was **not** changed, and its tolerance was not relaxed.

## Not executed in the final check

* The 20 training runs (3.6 h on the original machine) were not repeated. Their results,
  logs and trained networks are the ones produced on 14 December 2026 on Windows.
* `python reproduce_all.py --skip-training` and the full mode were not rerun on Linux. Their
  Windows transcripts are `logs/reproduce_all_skip_training.log` and
  `logs/reproduce_all_full.log`.
* The result files that the manuscript reports were not regenerated on Linux, except for the
  four new scripts. Regenerating them changes roundoff-level entries (below about 1e-12) in
  their last digit. See the Linux rerun of `validate_general_initial_conditions.py`.
