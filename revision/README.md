# AWR1129A — reproducibility package of the revision (AWR1129A-R1, 14 December 2026)

Code, configurations, results, logs, figures and trained networks behind the revision of

> N. S. Akintsov, A. P. Nevecheria, S. N. Andreev, Q.-H. Qin,
> *Rapidity-Coupled Spin Dynamics in Pulsed Laser Fields: Exact Light-Front Solutions,
> Numerical Benchmarks, and Physics-Informed Neural Networks*,
> Physical Review A, manuscript AWR1129A (Regular Article resubmitted 2026-09-25; final
> revision of 14 December 2026).

Version label: **AWR1129A-R1 (14 December 2026)**. The same label is used in the article
(Data availability), in the Supplemental Material (Sec. X C), in the responses and in the cover
letter. Release `lfspin` 1.1.1 (Zenodo 10.5281/zenodo.22932396, as cited by the authors) supports
the results carried over from the reviewed version; this package supports the analyses added
in the revision.

The manuscript snapshot contains the sources used for numerical consistency checks.

Every number that the revision adds to the article or to its Supplemental Material is computed
by a script in this package and written to `data/results/`. Nothing is typed in by hand, and
no script returns stored "expected" values in place of a calculation.

## 1. What is in the package

| Path | Content | Status |
|---|---|---|
| `lfspin_v1.1.1/` | The release deposited with the reviewed article (Zenodo 10.5281/zenodo.22932396, GitHub `NewArtY/lfspin`, tag `v1.1.1`, commit `f8eecf9`), **unmodified**; its own `MANIFEST.sha256` verifies (59 files) | existing, verified code and data |
| `original_code_as_supplied/lfspin_v1.0.0/` | The earlier release (Letter version) that was supplied with the revision task, unmodified | existing; not used by the revision scripts |
| `src/awr1129a/` | Modules written for the revision: `transfer_operator`, `cep`, `holonomy`, `units`, `radiation`, `focused_fields`, `pinn_ablation`, `paths` | new, executed and tested |
| `scripts/` | One script per analysis (table below) | new, all executed in full |
| `configs/` | One JSON configuration per analysis; `*_smoke.json` are reduced configurations for code-path tests | |
| `data/results/` | Machine-readable results (`.json`, `.csv`), each with the software versions, the hardware and a time stamp | produced by the scripts |
| `data/results/ablation_inv/` | One result file per training run of the invariant-penalty ablation | produced by the runs |
| `logs/` | Transcript of every script, of every training run, of the unit tests and of `reproduce_all.py` | |
| `figures/` | Figures of the revision (PDF and PNG) | produced by `make_revision_figures.py` |
| `checkpoints/` | Trained networks of the ablation (`*_model.pt`, PyTorch state dictionaries) | only networks that were actually trained |
| `manuscript_snapshot/` | Copy of the final LaTeX sources (`main_final.tex`, `supplement_final.tex`) with their `.aux` files, used only by `check_manuscript_numbers.py` | |
| `data/input/` | Pointer to the inputs (no external input data: the inputs are the deposited release `lfspin_v1.1.1/` and the configurations) | |
| `verification/` | `claim_traceability.csv` (claim → script → configuration → result → log), `test_results.md` (tests run in the final check), `environment_record.txt` (machines and software) | final check, 14 Dec 2026 |
| `tests/` | Unit tests (`unittest`, no extra dependency) and script-level smoke tests | all 53 pass on the Windows machine (`logs/unit_tests.log`); 52 of 53 on Linux in the final check, one platform-tolerance failure (`verification/test_results.md`) |
| `reproduce_all.py` | Driver | executed, see Sec. 4 |
| `REPRODUCTION_STATUS.md` | What was executed, when and with what outcome; generated from the logs | |
| `MANIFEST.sha256` | SHA-256 and size of every file of the package | |

Conventions (those of the article and of `lfspin`): dimensionless variables with time in
units of `1/omega_L`, lengths in `c/omega_L`, momenta in `m_e c`; metric (+,-,-,-); electron
charge `q = -1`; plane wave along +z, `eta = omega (t - z)` with `omega = 1`; normalized
potential `a = |e| A/(m_e c)`; anomaly `a_e = 0.00115965218`. Physical units are restored in
`src/awr1129a/units.py` from the CODATA constants of `scipy.constants`.

## 2. Analyses

| Script | Referee point | What it computes | Output in `data/results/` | Run time* |
|---|---|---|---|---|
| `check_units.py` | B (units) | dimensional values for 800 nm, `a0 = 0.42`; compares with the rounded target values of the task (comparison only) | `units.json`, `units_table.csv` | 5 s |
| `calculate_quantum_parameters.py` | B (QED) | maximum over phase and CEP of `chi_e`, with convergence check and the analytical bound; plane-wave field invariants | `quantum_parameters.json` | 15 s |
| `estimate_radiation_reaction.py` | B (QED) | Landau-Lifshitz orbit (closed form vs direct integration), accumulated change of kappa, photon number, net rotation with radiation reaction | `radiation_reaction.json` | 15 s |
| `validate_general_initial_conditions.py` | A1 | transfer operator for general initial momentum and spin against direct Lorentz-BMT integration, 81 comparisons (71 distinct cases) | `general_initial_conditions.json/.csv` | 25 s |
| `analyze_cep_amplitude_dependence.py` | A3 | `b_+`, `b_-`; `D = D_0 + D_a`; landmarks; check against the deposited map and against direct integration up to `a0 = 100` (at the extremal CEP values and on a scan over 49 CEP values) | `cep_amplitude.json`, `cep_amplitude_table.csv` | 1 min |
| `check_large_N_scaling.py` | B5 | large-N expansion against exact values, N = 2 ... 32 | `large_N_scaling.json/.csv` | 5 s |
| `check_energy_spin_relation.py` | B5 | energy-angle relation on reference trajectories | `energy_spin_relation.json` | 5 s |
| `analyze_holonomy_correction.py` | A4 | arbitrary-precision integration of the net rotation, 71 integrations (55 distinct cases), against the derived `K_az`, `K_op`; reproduction of the deposited residuals; independent integrator | `holonomy_correction.json`, `holonomy_correction_table.csv` | 2 min |
| `analyze_rk4_convergence.py` | C1 | observed orders (end of pulse vs trajectory), controls, per-component mechanism, roundoff tests | `rk4_convergence.json/.csv` | 1 min |
| `validate_focused_pulse.py` | A2 | focused pulse against the plane wave: scans in waist, position, momentum; attribution; CEP dependence of the net rotation; thresholds | `focused_pulse.json/.csv` | 1 min |
| `check_focused_maxwell.py` | A2 | residuals of Maxwell's equations of the focused-field model by finite differences (two variants of the model, five waists); scaling with the waist | `focused_maxwell.json` | 5 s |
| `evaluate_deposited_network.py` | A5 | polarization-level accuracy of the deposited network; recorded training times | `deposited_network_evaluation.json` | 5 s |
| `run_invariant_ablation.py` | A5 | **20 training runs**: variants A (both penalties), B (no `u.u`), C (no `S.S`), D (none) x seeds 0-4, full budget of the article (Adam 32 000 steps + L-BFGS) | `ablation_inv/*.json`, `checkpoints/*.pt`, `logs/ablation_inv_*.log` | **3.6 h** wall time (20 runs, up to eight at a time) |
| `summarize_invariant_ablation.py` | A5 | summary of the ablation (median, range, scatter, comparison with variant A at equal seed) and the table bodies of the manuscript | `invariant_ablation_summary.json`, `invariant_ablation_runs.csv`, `invariant_ablation_table.tex`, `invariant_ablation_runs_table.tex`, `invariant_ablation_paired_table.tex` | 2 s |
| `check_radiation_fit_sensitivity.py` | B (QED), final check | refits the stored net rotations with radiation reaction on every pair of the three sigma values; decides whether the linear coefficient is resolved (only N = 2 at CEP 0 and 0.7 are) | `radiation_fit_sensitivity.json` | 2 s |
| `check_holonomy_cep_dependence.py` | A4, final check | arbitrary-precision (30 digits) CEP dependence of the azimuthal angle, the full operator angle and the tilt for N = 2, 3, 4, delta = 0.5 and 1 | `holonomy_cep_dependence.json` | 20 s |
| `compare_unwrapped_principal.py` | A3, final check | unwrapped rotation angle versus the principal angular separation, D versus D_sep, N = 2 and 8 up to a0 = 300 | `unwrapped_vs_principal.json` | 2 s |
| `check_focused_boundaries.py` | A2, final check | potentials, fields and jump-condition defects at the switching surfaces (on and off axis), Maxwell residuals near the boundaries, two smooth boundaries built from the potentials (switched A and Phi; switched A with Lorenz-gauge Phi), change of kappa drift, polarization error and net rotation (Table S16) | `focused_boundaries.json/.csv` | 1 min |
| `make_revision_figures.py` | | Fig. 2 (`fig_param`) of the final article and Figs. S1-S3 (`figS_focused`, `figS_rk4`, `figS_ablation`) of the final Supplemental Material | `figures/` | 5 s |
| `check_manuscript_numbers.py` | | every number added in the revision (text and tables) and every hand-typed cross-reference against the result files | `manuscript_number_check.json` | 2 s |
| `write_reproduction_status.py` | | writes `REPRODUCTION_STATUS.md` from the logs and result files of the runs | `REPRODUCTION_STATUS.md` | 1 s |

\* wall time on the machine named in `requirements.txt` with no other load; all analyses together take about
7 minutes, the training 3.6 hours. The four scripts marked "final check" were written and run on the
Linux machine of `verification/environment_record.txt` (4 cores); their times are from that machine.

Figures of the final manuscript that are not made here (`fig1`, `fig_ellipticity`, `fig_conv`,
`fig_pinn`, `figS1`) are made by the `make_fig*.py` scripts of `lfspin_v1.1.1/` and are
byte-identical to `lfspin_v1.1.1/figs/`; `fig_param`, `figS_focused`, `figS_rk4` and
`figS_ablation` render identically to `figures/` of this package.

## 3. Installation

Python and the packages of `requirements.txt`:

    pip install -r requirements.txt

The package was run and tested with Python 3.13.1 on Windows 10 (all results). In the final
check of 14 December 2026 the new scripts, the number check, the smoke mode and the unit tests
were also run with Python 3.13.18 on Linux (`verification/test_results.md`); other versions and
platforms were not tested.

No GPU is used. No network access is needed at run time.

## 4. Reproduction commands

All commands are run from the package root.

    python reproduce_all.py --smoke            # every code path on reduced problems; about 1.5 min
    python reproduce_all.py --skip-training    # every calculation except the 20 training runs; about 7 min
    python reproduce_all.py                    # everything, including the training; about 4 h

`reproduce_all.py` first verifies `lfspin_v1.1.1/` against its manifest and stops if the release
is incomplete or altered. A failing step stops the run with a non-zero exit code. With
`--skip-training` the ablation summary, the ablation figure and the complete number check are
made only if all 20 training runs exist on disk (they do in this package); otherwise these steps
are reported as SKIPPED — a partial study is never summarized silently.

Individual steps:

    python scripts/check_units.py
    python scripts/validate_general_initial_conditions.py        [--smoke]
    python scripts/analyze_cep_amplitude_dependence.py           [--smoke]
    python scripts/check_large_N_scaling.py
    python scripts/check_energy_spin_relation.py
    python scripts/analyze_holonomy_correction.py                [--smoke]
    python scripts/calculate_quantum_parameters.py
    python scripts/estimate_radiation_reaction.py                [--smoke]
    python scripts/validate_focused_pulse.py                     [--smoke]
    python scripts/check_focused_maxwell.py
    python scripts/analyze_rk4_convergence.py                    [--smoke]
    python scripts/evaluate_deposited_network.py
    python scripts/check_radiation_fit_sensitivity.py            (after estimate_radiation_reaction.py)
    python scripts/check_holonomy_cep_dependence.py
    python scripts/compare_unwrapped_principal.py
    python scripts/check_focused_boundaries.py                   [--smoke]
    python scripts/run_invariant_ablation.py                     [--smoke] [--variants A D] [--seeds 0 1] [--workers 4]
    python scripts/summarize_invariant_ablation.py --require-complete
    python scripts/make_revision_figures.py param focused rk4 ablation
    python scripts/check_manuscript_numbers.py
    python scripts/write_reproduction_status.py

Tests:

    python -m unittest discover -s tests -p "test_*.py"          # unit tests + script smoke tests (about 1 min)
    set AWR_SKIP_SLOW=1   (PowerShell: $env:AWR_SKIP_SLOW=1; bash: export AWR_SKIP_SLOW=1)   # unit tests only (about 10 s)

Validation of the manuscript against the results, and the tables:

    python scripts/check_manuscript_numbers.py      # every number added in the revision, text and tables
    python scripts/summarize_invariant_ablation.py --require-complete   # table bodies of the ablation

### Smoke runs versus full runs

`--smoke` exercises the code on reduced problems. The scripts that have a reduced variant
(`--smoke`) then write only files whose names contain `smoke`; these never overwrite a result,
their numbers are not results, and they are not included in this archive (only the transcript
of the smoke run of the driver, `logs/reproduce_all_smoke.log` and `.json`, is kept as a record). The scripts that
take only seconds (`check_units.py`, `calculate_quantum_parameters.py`,
`check_large_N_scaling.py`, `check_energy_spin_relation.py`, `check_focused_maxwell.py`,
`evaluate_deposited_network.py`) have no reduced variant: the smoke mode and the test suite
simply run them in full, which rewrites their result files with the same numbers and a new
time stamp.

### The training runs

`run_invariant_ablation.py` starts each run as a separate single-thread process and executes
up to eight of them at a time (`configs/invariant_ablation.json`: `workers`, `threads_per_run`). A
finished run is never repeated; an interrupted run resumes from its own optimizer checkpoint.
The seed fixes the initial weights and the stream of collocation points, so runs with the same
seed and different variants start identically. Variant A with seed 0 is the training of the
deposited network; with equal seed and thread count the code path is identical to
`lfspin_v1.1.1/pinn.py` operation for operation (unit test), and the loss before the first
update agrees with the deposited training record. Trained networks differ between machines and
thread counts at the level of floating-point reordering amplified by 35 000 optimizer steps, so
a rerun reproduces the *statistics* of `data/results/ablation_inv/`, not its last digits. The
wall-clock times in the result files were measured with eight (seeds 0-3) or four (seed 4)
concurrent processes, while other calculations were running on the same machine; they are not
comparable with the times recorded with the deposited networks.

## 5. What was executed, and what was not

Executed in full on the machine named in `requirements.txt`: every script of Sec. 2, including
the 20 training runs. `reproduce_all.py` was executed with `--skip-training`, with `--smoke` and
in full mode (`logs/reproduce_all_*.log`, `logs/reproduce_all_*.json`). The full mode was run as
a single command on the package as it stands: the 20 trained networks are part of the package
and a finished run is never repeated, so its training step found nothing to do and did **not**
retrain the networks. The training itself was run once, with
`scripts/run_invariant_ablation.py`, the script that the driver calls (3.6 h). To retrain from
scratch, move `data/results/ablation_inv/` aside and run the full mode. `REPRODUCTION_STATUS.md`
records the outcome of each mode, of the training and of the test suite.

Not implemented, and therefore not part of this package:

* a network that takes the laser parameters as inputs (parameter generalization); the article
  describes it as future work only;
* a focused-field model beyond paraxial order, and electron bunches sampling the focal volume;
* spin-dependent radiation (radiative polarization) — the radiation-reaction estimate
  transports the spin with the BMT equation along the Landau-Lifshitz orbit.

Deterministic steps reproduce to the last digits printed, with one exception: the
roundoff-level errors in `rk4_convergence.json` (entries below about 1e-12 and the two roundoff
tests) depend on the processor and on the numerical libraries. The same holds for the
roundoff-level entries of `general_initial_conditions.json`: a rerun on Linux in the final check
(kept as `*_linux_rerun_2026-12-14.*`, with the new summary fields that separate the runs started
before and inside the pulse) changes some entries of order 1e-12 in their last digit; the
Windows result files, which Table S3 reports, are kept unchanged. One unit test
(`test_pinn_ablation`, loss before the first update against the deposited record) fails on Linux
by a relative 4.8e-8 against its tolerance 1e-8; see `verification/test_results.md`.

### Final check (14 December 2026)

The final scientific check added the four scripts marked "final check" in Sec. 2, separated in
`validate_general_initial_conditions.py` the runs started before the pulse from those started
inside it (summary fields only; the computation is unchanged), extended
`check_manuscript_numbers.py` to the final manuscript, and registered the new scripts in
`reproduce_all.py` (steps 3a, 12b-12d). `REPRODUCTION_STATUS.md` and the
`logs/reproduce_all_*.log` transcripts record the Windows runs made before the final check and
were not regenerated; the runs of the final check are recorded in `verification/test_results.md`.

## 6. Files that are inputs

* `lfspin_v1.1.1/physics.py`, `pinn.py`, `convergence.py` — imported by the revision modules.
* `lfspin_v1.1.1/results/*.json`, `pinn_main_model.pt` — deposited data used for comparison
  (`cep_scan.json`, `param_scan.json`, `convergence.json`, `holonomy_highprec.json`,
  `pinn_*.json`).
* `manuscript_snapshot/` — for the number check only.

If one of them is missing the corresponding script stops with a message naming the file.

## 7. License and citation

`lfspin_v1.1.1/` and `original_code_as_supplied/` carry the license of their authors
(`LICENSE` in each directory). The new revision code is distributed under the MIT license in the repository root.
