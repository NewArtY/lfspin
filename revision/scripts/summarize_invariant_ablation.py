#!/usr/bin/env python3
"""Summary of the invariant-penalty ablation (Report A, comment 5).

Reads every finished run of scripts/run_invariant_ablation.py and tabulates, per
variant, the median, minimum and maximum over the random initializations of

    orbital error            max |d gamma|, max |d u_i|
    spin-component error     max_mu |d S^mu|
    polarization error       max || d zeta ||, max |d Sigma|
    invariants               max |u.u - 1|, max |S.S + 1|, max |S.u|
    training time            Adam + L-BFGS wall time

The usefulness of a penalty is judged from these accuracy metrics, not from the
training loss.  The script reports only what exists on disk: a variant with fewer
finished seeds than requested is flagged, and with ``--require-complete`` the script
fails instead of summarizing a partial study.

    python scripts/summarize_invariant_ablation.py
    python scripts/summarize_invariant_ablation.py --require-complete

Outputs: data/results/invariant_ablation_summary.json, invariant_ablation_runs.csv (all runs, both stages),
         invariant_ablation_table.tex, invariant_ablation_runs_table.tex, invariant_ablation_paired_table.tex
         (table bodies in the layout of the manuscript), logs/summarize_invariant_ablation.log
"""
import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402

METRICS = [("max_err_gamma", r"$\max|\Delta\gamma|$"),
           ("max_err_u", r"$\max_i|\Delta u_i|$"),
           ("max_err_S", r"$\max_\mu|\Delta S^\mu|$"),
           ("max_err_zeta", r"$\max\|\Delta\bm{\zeta}\|$"),
           ("max_err_Sigma_deg", r"$\max|\Delta\Sigma|$ (deg)"),
           ("max_abs_uu_minus_1", r"$\max|u\!\cdot\!u-1|$"),
           ("max_abs_SS_plus_1", r"$\max|S\!\cdot\!S+1|$"),
           ("max_abs_S_dot_u", r"$\max|S\!\cdot\!u|$")]
# unit in which each metric is printed in the tables of the manuscript
UNIT = {"max_err_gamma": 1e-4, "max_err_u": 1e-4, "max_err_S": 1e-5, "max_err_zeta": 1e-5, "max_err_Sigma_deg": 1e-3,
        "max_abs_uu_minus_1": 1e-4, "max_abs_SS_plus_1": 1e-5, "max_abs_S_dot_u": 1e-5}
UNIT_TEX = {k: f"10^{{{int(round(np.log10(v)))}}}" for k, v in UNIT.items()}
LABEL = {"A": "A: both penalties", "B": r"B: no $u\!\cdot\!u$ penalty", "C": r"C: no $S\!\cdot\!S$ penalty",
         "D": "D: no penalties"}


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="invariant_ablation")
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config(args.config)
    pattern = os.path.join(paths.RESULTS, cfg["tag"], cfg["tag"] + "_?_seed*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"No ablation runs found ({os.path.relpath(pattern, paths.ROOT)}). "
                 "Run scripts/run_invariant_ablation.py first; nothing is summarized from memory.")
    runs = [json.load(open(f, encoding="utf-8")) for f in files]
    out = dict(config=cfg, n_runs_found=len(runs), n_runs_requested=len(cfg["variants"]) * len(cfg["seeds"]))
    # output names: the full study keeps the plain names; any other configuration (e.g. the smoke test)
    # writes files carrying its own tag, so that it can never overwrite the results of the full study
    base = "invariant_ablation" if cfg["tag"] == "ablation_inv" else cfg["tag"]

    with paths.Tee("summarize_" + base):
        by = {v: sorted([r for r in runs if r["variant"] == v], key=lambda r: r["seed"]) for v in cfg["variants"]}
        complete = all(len(by[v]) == len(cfg["seeds"]) for v in cfg["variants"])
        out["complete"] = complete
        print(f"{len(runs)} finished runs of {out['n_runs_requested']} requested; seeds per variant: "
              + ", ".join(f"{v}: {[r['seed'] for r in by[v]]}" for v in cfg["variants"]))
        if not complete:
            msg = "THE STUDY IS INCOMPLETE: the summary below covers the finished runs only."
            print(msg)
            if args.require_complete:
                sys.exit(msg)

        summary = {}
        for v in cfg["variants"]:
            if not by[v]:
                continue
            s = dict(n_seeds=len(by[v]), seeds=[r["seed"] for r in by[v]])
            for stage in ("final", "after_adam"):
                for key, _ in METRICS:
                    vals = np.array([r[stage][key] for r in by[v]])
                    lg = np.log10(vals)
                    s[f"{stage}:{key}"] = dict(median=float(np.median(vals)), min=float(vals.min()), max=float(vals.max()),
                                               geometric_mean=float(10 ** lg.mean()),
                                               geometric_sd_factor=float(10 ** lg.std(ddof=1)) if len(vals) > 1 else None,
                                               values=vals.tolist())
            t = np.array([r["adam_time_s"] + r["lbfgs_time_s"] for r in by[v]])
            s["training_time_s"] = dict(median=float(np.median(t)), min=float(t.min()), max=float(t.max()),
                                        adam_median=float(np.median([r["adam_time_s"] for r in by[v]])),
                                        lbfgs_median=float(np.median([r["lbfgs_time_s"] for r in by[v]])))
            s["best_adam_loss"] = [r["best_adam_loss"] for r in by[v]]
            summary[v] = s
        out["summary"] = summary
        # budget and execution conditions actually recorded in the runs
        nc = [r["lbfgs_closure_evaluations"] for r in runs]
        out["lbfgs_closure_evaluations"] = dict(min=int(min(nc)), max=int(max(nc)))
        out["torch_threads"] = sorted({int(r["torch_threads"]) for r in runs})
        out["all_values_final"] = {key: {v: [r["final"][key] for r in by[v]] for v in cfg["variants"]} for key, _ in METRICS}

        print("\nFINAL NETWORKS (after the L-BFGS polish): median [min, max] over seeds")
        hdr = f"{'variant':30s}" + "".join(f"{k:>34s}" for k, _ in METRICS)
        print(hdr)
        for v, s in summary.items():
            print(f"{v + ': ' + by[v][0]['variant_label']:30s}" + "".join(
                f"   {s['final:' + k]['median']:.2e} [{s['final:' + k]['min']:.1e},{s['final:' + k]['max']:.1e}]"
                for k, _ in METRICS))
        print("\ntraining time (s), median [min, max]; runs were executed concurrently as single-thread processes:")
        for v, s in summary.items():
            tt = s["training_time_s"]
            print(f"  {v}: {tt['median']:.0f} [{tt['min']:.0f}, {tt['max']:.0f}]  (Adam {tt['adam_median']:.0f}, L-BFGS {tt['lbfgs_median']:.0f})")

        # pairwise comparisons against the full loss, metric by metric (ratio of medians and seed-wise wins)
        cmp = {}
        if "A" in summary:
            for v in summary:
                if v == "A":
                    continue
                c = {}
                for key, _ in METRICS:
                    a, b = summary["A"]["final:" + key], summary[v]["final:" + key]
                    # seeds present in both variants: same seed = same initial weights and collocation stream
                    sa = {r["seed"]: r["final"][key] for r in by["A"]}
                    sb = {r["seed"]: r["final"][key] for r in by[v]}
                    common = sorted(set(sa) & set(sb))
                    pr = np.array([sb[k] / sa[k] for k in common])
                    c[key] = dict(ratio_of_medians=b["median"] / a["median"],
                                  ranges_overlap=bool(b["min"] <= a["max"] and a["min"] <= b["max"]),
                                  paired_seeds=common,
                                  paired_ratios=pr.tolist(),
                                  paired_geometric_mean=float(10 ** np.log10(pr).mean()),
                                  paired_min=float(pr.min()), paired_max=float(pr.max()),
                                  n_seeds_variant_better_than_A=int(sum(sb[k] < sa[k] for k in common)))
                cmp[v] = c
            out["comparison_with_A"] = cmp
            print("\nratio of medians relative to variant A (>1: worse than with both penalties); * = ranges over seeds overlap;"
                  "\n(k/n) = number of seeds for which the variant is more accurate than A at the same seed")
            print(f"{'':10s}" + "".join(f"{k:>24s}" for k, _ in METRICS))
            for v, c in cmp.items():
                print(f"{v + ' / A':10s}" + "".join(
                    f"{c[k]['ratio_of_medians']:>15.2f}{'*' if c[k]['ranges_overlap'] else ' '} "
                    f"({c[k]['n_seeds_variant_better_than_A']}/{len(c[k]['paired_seeds'])}) " for k, _ in METRICS))

        # reproduction of the deposited main network by variant A, seed 0
        dep = paths.load_deposit("pinn_main.json")["final"]
        dep_inv = paths.load_deposit("pinn_invariants.json")["main"]
        a0 = next((r for r in by.get("A", []) if r["seed"] == 0), None)
        if a0 is not None:
            out["variant_A_seed0_vs_deposit"] = dict(
                max_err_gamma=[a0["final"]["max_err_gamma"], dep["max_err_gamma_vs_ref"]],
                max_err_S=[a0["final"]["max_err_S"], dep["max_err_S_vs_ref"]],
                max_abs_uu_minus_1=[a0["final"]["max_abs_uu_minus_1"], dep["max_abs_uu_minus_1"]],
                max_abs_SS_plus_1=[a0["final"]["max_abs_SS_plus_1"], dep["max_abs_SS_plus_1"]],
                max_abs_S_dot_u=[a0["final"]["max_abs_S_dot_u"], dep_inv["max_abs_S_dot_u"]],
                note="[this rerun, deposited lfspin v1.1.1 network]; same seed and protocol, different hardware "
                     "and thread count, so agreement is expected in magnitude, not digit for digit")
            print("\nvariant A, seed 0 (this rerun) against the deposited main network of lfspin v1.1.1:")
            for k, val in out["variant_A_seed0_vs_deposit"].items():
                if k != "note":
                    print(f"  {k:22s} rerun {val[0]:.3e}   deposit {val[1]:.3e}")

        path = paths.save_result(base + "_summary", out)
        cols = ["variant", "seed", "stage"] + [k for k, _ in METRICS] + ["adam_time_s", "lbfgs_time_s", "best_adam_loss"]
        with open(os.path.join(paths.RESULTS, base + "_runs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in sorted(runs, key=lambda r: (r["variant"], r["seed"])):
                for stage in ("after_adam", "final"):
                    w.writerow([r["variant"], r["seed"], stage] + [f"{r[stage][k]:.6e}" for k, _ in METRICS]
                               + [f"{r['adam_time_s']:.1f}", f"{r['lbfgs_time_s']:.1f}", f"{r['best_adam_loss']:.6e}"])
        # LaTeX table bodies in the layout of the manuscript.  They are written for convenience; the numbers
        # typed in the manuscript are compared with the JSON summary by scripts/check_manuscript_numbers.py.
        # The layout prints plain numbers in fixed units (1e-4, 1e-5, ...), which suits trained networks only:
        # for a configuration whose values do not fit (the untrained networks of a smoke run) the tables are
        # not written, and this is said -- the JSON summary and the CSV file are complete in either case.
        def g(x, digits):
            """x with the given number of significant digits, trailing zeros kept (3.0, not 3)"""
            xr = float(f"{x:.{digits}g}")
            if xr == 0 or not (1e-3 <= abs(xr) < 1e4):
                raise ValueError(f"{x} does not fit the plain-number table format")
            dec = max(digits - 1 - int(np.floor(np.log10(abs(xr)))), 0)
            return f"{xr:.{dec}f}"

        def table_files():
            tabs = {}
            lines = ["% generated by scripts/summarize_invariant_ablation.py -- do not edit by hand",
                     "% article table: one row per metric; cells: median (min--max) over the seeds, in the unit of the row"]
            for key, lab in METRICS:
                u = UNIT[key]
                cells = []
                for v in summary:
                    m = summary[v]["final:" + key]
                    cells.append(f"{g(m['median'] / u, 2)} ({g(m['min'] / u, 2)}--{g(m['max'] / u, 2)})")
                lines.append(f"{lab} $[{UNIT_TEX[key]}]$ & " + " & ".join(cells) + r" \\")
            cells = []
            for v in summary:
                tt = summary[v]["training_time_s"]
                cells.append(f"{tt['median'] / 60:.0f} ({tt['min'] / 60:.0f}--{tt['max'] / 60:.0f})")
            lines.append("Training time (min) & " + " & ".join(cells) + r" \\")
            tabs[base + "_table.tex"] = lines
            lines = ["% generated by scripts/summarize_invariant_ablation.py -- do not edit by hand",
                     "% Supplemental Material: every run; columns: variant, seed, metrics in the units of the header, minutes"]
            for v in summary:
                for r in by[v]:
                    cells = [g(r["final"][key] / UNIT[key], 3) for key, _ in METRICS]
                    lines.append(f"{v} & {r['seed']} & " + " & ".join(cells)
                                 + f" & {(r['adam_time_s'] + r['lbfgs_time_s']) / 60:.1f}" + r" \\")
            tabs[base + "_runs_table.tex"] = lines
            if cmp:
                lines = ["% generated by scripts/summarize_invariant_ablation.py -- do not edit by hand",
                         "% ratio variant/A at equal seed: geometric mean (min--max); k/n seeds in which the variant is more accurate"]
                for key, lab in METRICS:
                    cells = []
                    for v in cmp:
                        c = cmp[v][key]
                        cells.append(f"{g(c['paired_geometric_mean'], 2)} ({g(c['paired_min'], 2)}--{g(c['paired_max'], 2)}); "
                                     f"{c['n_seeds_variant_better_than_A']}/{len(c['paired_seeds'])}")
                    lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
                tabs[base + "_paired_table.tex"] = lines
            return tabs

        written = [f"{base}_runs.csv"]
        try:
            tabs = table_files()
        except ValueError as e:
            tabs = {}
            print(f"manuscript-layout tables NOT written: {e} (the layout is meant for trained networks)")
        for name, lines in tabs.items():
            with open(os.path.join(paths.RESULTS, name), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + "\n")
            written.append(name)
        print("wrote", os.path.relpath(path, paths.ROOT) + ",", ", ".join(written))


if __name__ == "__main__":
    main()
