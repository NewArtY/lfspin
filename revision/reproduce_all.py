#!/usr/bin/env python3
"""Run the reproducibility package for the revision of manuscript AWR1129A.

    python reproduce_all.py --smoke           code-path test of every step (minutes)
    python reproduce_all.py --skip-training   every calculation except the network training
    python reproduce_all.py                   everything, including the 20 training runs of the
                                              invariant-penalty ablation (several hours)

Steps (each is an independent script that can also be run by hand):

    0  integrity of the deposited release lfspin v1.1.1 (SHA-256 manifest)
    1  check_units.py                           dimensional parameters           (B2)
    2  calculate_quantum_parameters.py          chi_e and its maximum            (B3)
    3  estimate_radiation_reaction.py           Landau-Lifshitz estimate         (B3)
    3a check_radiation_fit_sensitivity.py       stability of its extrapolation   (B3)   [final check; full mode only]
    4  validate_general_initial_conditions.py   transfer operator                (A1)
    5  analyze_cep_amplitude_dependence.py      CEP spread versus a0             (A3)
    6  check_large_N_scaling.py                 large-N expansion                (B5)
    7  check_energy_spin_relation.py            energy-angle relation            (B5)
    8  analyze_holonomy_correction.py           higher-order holonomy            (A4)
    9  analyze_rk4_convergence.py               observed RK4 orders              (C1)
    10 validate_focused_pulse.py                focused pulse                    (A2)
    11 check_focused_maxwell.py                 Maxwell residuals of the focused-field model (A2)
    12 evaluate_deposited_network.py            polarization-level accuracy of the deposited network (A5)
    12b check_holonomy_cep_dependence.py        CEP dependence of the order-a_e^4 holonomy         [final check]
    12c compare_unwrapped_principal.py          unwrapped angle versus principal separation        [final check]
    12d check_focused_boundaries.py             pulse boundaries of the focused-field model         [final check]
    13 run_invariant_ablation.py                20 training runs                 (A5)   [full mode only]
    14 summarize_invariant_ablation.py          ablation table                   (A5)
    15 make_revision_figures.py                 figures of the revision
    16 check_manuscript_numbers.py              numbers quoted in the manuscript against the results
    17 unit tests

Rules enforced here:
  * a step that fails stops the run with a non-zero exit code (use --keep-going to
    collect all failures instead);
  * nothing is fabricated when an input is missing: without finished training runs
    the ablation summary (step 14) and the ablation figure are reported as SKIPPED,
    and with --skip-training existing runs are summarized only if all of them exist;
  * --smoke exercises the code paths on reduced problems and writes only *_smoke
    outputs; smoke numbers are not results.

A transcript is written to logs/reproduce_all_<mode>.log and a machine-readable
status record to logs/reproduce_all_<mode>.json.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "scripts")
LOGS = os.path.join(ROOT, "logs")


def verify_deposit():
    """Check lfspin_v1.1.1 against its own MANIFEST.sha256 (lines: sha256, size, path).
    Returns (n_ok, problems)."""
    base = os.path.join(ROOT, "lfspin_v1.1.1")
    manifest = os.path.join(base, "MANIFEST.sha256")
    if not os.path.exists(manifest):
        return 0, [f"missing {os.path.relpath(manifest, ROOT)}"]
    ok, bad = 0, []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 2)
            if len(parts) != 3 or not parts[1].isdigit():
                bad.append(f"unreadable manifest line: {line[:60]}")
                continue
            digest, size, name = parts[0], int(parts[1]), parts[2].strip()
            path = os.path.join(base, name.replace("/", os.sep))
            if not os.path.exists(path):
                bad.append(f"missing {name}")
                continue
            with open(path, "rb") as g:
                data = g.read()
            if len(data) == size and hashlib.sha256(data).hexdigest().lower() == digest.lower():
                ok += 1
            else:
                bad.append(f"hash or size mismatch {name}")
    return ok, bad


def ablation_status():
    """(finished, requested) training runs of the full ablation configuration."""
    with open(os.path.join(ROOT, "configs", "invariant_ablation.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    want = len(cfg["variants"]) * len(cfg["seeds"])
    have = len(glob.glob(os.path.join(ROOT, "data", "results", cfg["tag"], cfg["tag"] + "_?_seed*.json")))
    return have, want


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true", help="reduced problems, code paths only")
    g.add_argument("--skip-training", action="store_true", help="all calculations except the network training")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step and report all failures")
    ap.add_argument("--skip-tests", action="store_true", help="do not run the unit tests at the end")
    args = ap.parse_args()
    mode = "smoke" if args.smoke else ("skip_training" if args.skip_training else "full")
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, f"reproduce_all_{mode}.log")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    record = dict(mode=mode, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=sys.version.split()[0], steps=[])
    t_all = time.time()

    with open(log_path, "w", encoding="utf-8", newline="\n") as log:
        def say(msg=""):
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

        def finish(code):
            record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            record["wall_s"] = round(time.time() - t_all, 1)
            record["exit_code"] = code
            with open(os.path.join(LOGS, f"reproduce_all_{mode}.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(record, f, indent=1)
            return code

        def step(label, cmd, skip_reason=None):
            entry = dict(step=label, command=" ".join(cmd) if cmd else None)
            if skip_reason:
                entry.update(status="SKIPPED", reason=skip_reason)
                say(f"[SKIPPED] {label}: {skip_reason}")
                record["steps"].append(entry)
                return True
            say(f"\n=== {label}: {' '.join(cmd)}")
            t0 = time.time()
            p = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            dt = time.time() - t0
            tail = "\n".join(p.stdout.rstrip().splitlines()[-12:])
            log.write(p.stdout)
            print(tail, flush=True)
            entry.update(status="OK" if p.returncode == 0 else "FAILED", returncode=p.returncode, wall_s=round(dt, 1))
            say(f"--- {label}: {entry['status']} ({dt:.0f} s)")
            record["steps"].append(entry)
            return p.returncode == 0

        say(f"AWR1129A reproducibility package, mode = {mode}, {record['started']}")
        failures = []

        n_ok, problems = verify_deposit()
        entry = dict(step="0 deposit integrity", files_verified=n_ok, problems=problems,
                     status="OK" if not problems and n_ok else "FAILED")
        record["steps"].append(entry)
        say(f"deposited release lfspin v1.1.1: {n_ok} files match MANIFEST.sha256"
            + ("" if not problems else f"; PROBLEMS: {problems}"))
        if entry["status"] != "OK":
            say("The deposited release is incomplete or modified: stopping (its code and data are inputs).")
            return finish(2)

        s = ["--smoke"] if args.smoke else []
        plan = [
            ("1 units", ["scripts/check_units.py"]),
            ("2 quantum parameter", ["scripts/calculate_quantum_parameters.py"]),
            ("3 radiation reaction", ["scripts/estimate_radiation_reaction.py", *s]),
            ("4 general initial conditions", ["scripts/validate_general_initial_conditions.py", *s]),
            ("5 CEP spread versus a0", ["scripts/analyze_cep_amplitude_dependence.py", *s]),
            ("6 large-N scaling", ["scripts/check_large_N_scaling.py"]),
            ("7 energy-spin relation", ["scripts/check_energy_spin_relation.py"]),
            ("8 holonomy correction", ["scripts/analyze_holonomy_correction.py", *s]),
            ("9 RK4 convergence", ["scripts/analyze_rk4_convergence.py", *s]),
            ("10 focused pulse", ["scripts/validate_focused_pulse.py", *s]),
            ("11 Maxwell residuals of the focused field", ["scripts/check_focused_maxwell.py"]),
            ("12 deposited network evaluation", ["scripts/evaluate_deposited_network.py"]),
            # final scientific check (2026-12-14)
            ("12b holonomy CEP dependence", ["scripts/check_holonomy_cep_dependence.py"]),
            ("12c unwrapped versus principal angle", ["scripts/compare_unwrapped_principal.py"]),
            ("12d focused-pulse boundaries", ["scripts/check_focused_boundaries.py", *s]),
        ]
        if args.smoke:
            plan.insert(3, ("3a radiation fit sensitivity", None,
                            "post-processes the full radiation-reaction result only; smoke outputs are not results"))
        else:
            plan.insert(3, ("3a radiation fit sensitivity", ["scripts/check_radiation_fit_sensitivity.py"]))
        for label, cmd, *why in plan:
            if cmd is None:
                step(label, None, why[0])
                continue
            if not step(label, cmd):
                failures.append(label)
                if not args.keep_going:
                    say(f"\nSTOPPED at step '{label}'. See {os.path.relpath(log_path, ROOT)}.")
                    return finish(1)

        # --- network training and its summary -------------------------------------------------
        if args.smoke:
            ok = step("13 ablation training (smoke budget)",
                      ["scripts/run_invariant_ablation.py", "--smoke", "--variants", "A", "D", "--workers", "2"])
            if ok:
                ok = step("14 ablation summary (smoke runs)",
                          ["scripts/summarize_invariant_ablation.py", "--config", "invariant_ablation_smoke"])
            if not ok:
                failures.append("13/14 ablation (smoke)")
        else:
            if args.skip_training:
                step("13 ablation training", None, "--skip-training was given")
            elif not step("13 ablation training", ["scripts/run_invariant_ablation.py"]):
                failures.append("13 ablation training")
            have, want = ablation_status()
            if have == want:
                if not step("14 ablation summary", ["scripts/summarize_invariant_ablation.py", "--require-complete"]):
                    failures.append("14 ablation summary")
            else:
                step("14 ablation summary", None,
                     f"only {have} of {want} training runs exist; a partial study is not summarized here "
                     "(run scripts/run_invariant_ablation.py, or scripts/summarize_invariant_ablation.py by hand "
                     "to inspect the finished runs)")
        if failures and not args.keep_going:
            say(f"\nSTOPPED: {failures}")
            return finish(1)

        # --- figures, number check, tests ------------------------------------------------------
        if args.smoke:
            step("15 figures", None, "figures are made from full results only; smoke outputs are not plotted")
            step("16 manuscript numbers", None, "the number check compares the manuscript with full results only")
        else:
            have, want = ablation_status()
            figs = ["param", "focused", "rk4"] + (["ablation"] if have == want else [])
            if not step("15 figures", ["scripts/make_revision_figures.py", *figs]):
                failures.append("15 figures")
            if have != want:
                say("          (ablation figure not made: training runs incomplete)")
            if not step("16 manuscript numbers", ["scripts/check_manuscript_numbers.py"]):
                failures.append("16 manuscript numbers")
        if args.skip_tests:
            step("17 unit tests", None, "--skip-tests was given")
        else:
            env["AWR_SKIP_SLOW"] = "1"          # the script-level smoke tests would repeat the steps above
            if not step("17 unit tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]):
                failures.append("17 unit tests")

        say("\n" + "=" * 78)
        for e in record["steps"]:
            say(f"  {e['status']:8s} {e['step']}" + (f"  ({e['wall_s']} s)" if "wall_s" in e else "")
                + (f"  -- {e['reason']}" if e.get("reason") else ""))
        say(f"total wall time {time.time() - t_all:.0f} s")
        if failures:
            say(f"FAILED STEPS: {failures}")
            return finish(1)
        say("ALL EXECUTED STEPS COMPLETED" + (" (smoke mode: code paths only, no results)" if args.smoke else ""))
        return finish(0)


if __name__ == "__main__":
    sys.exit(main())
