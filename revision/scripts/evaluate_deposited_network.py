#!/usr/bin/env python3
"""Polarization-level accuracy of the deposited main network (lfspin v1.1.1).

The article quotes the error of the network in gamma and in the components of
S^mu.  The physical observable of the article is the rest-frame polarization
vector zeta and its angle Sigma.  This script applies the evaluation procedure
of the invariant-penalty ablation (``awr1129a.pinn_ablation.evaluate``) to the
network deposited with the article -- nothing is retrained -- and records the
errors of zeta and Sigma, the three invariants and the state left at the end of
the pulse (where the exact solution returns to the initial state).

It first checks that the procedure reproduces the accuracy figures stored with
the deposit, and fails if it does not.

    python scripts/evaluate_deposited_network.py

Output: data/results/deposited_network_evaluation.json, logs/evaluate_deposited_network.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a import pinn_ablation as pa  # noqa: E402


def main():
    cfg = paths.load_config("invariant_ablation")
    dep = paths.load_deposit("pinn_main.json")
    inv = paths.load_deposit("pinn_invariants.json")["main"]
    with paths.Tee("evaluate_deposited_network"):
        model = pa.load_model(os.path.join(paths.DEPOSIT_RESULTS, "pinn_main_model.pt"), cfg)
        ev = pa.evaluate(model, cfg["a0"], cfg["N"], cfg["phi"], cfg["omega"])
        checks = dict(
            max_err_gamma=(ev["max_err_gamma"], dep["final"]["max_err_gamma_vs_ref"]),
            max_err_S=(ev["max_err_S"], dep["final"]["max_err_S_vs_ref"]),
            max_abs_uu_minus_1=(ev["max_abs_uu_minus_1"], dep["final"]["max_abs_uu_minus_1"]),
            max_abs_SS_plus_1=(ev["max_abs_SS_plus_1"], dep["final"]["max_abs_SS_plus_1"]),
            max_abs_S_dot_u=(ev["max_abs_S_dot_u"], inv["max_abs_S_dot_u"]))
        print("deposited main network (a0 = %g, N = %d, CEP = %g): this evaluation vs the stored figures"
              % (cfg["a0"], cfg["N"], cfg["phi"]))
        worst = 0.0
        for k, (a, b) in checks.items():
            worst = max(worst, abs(a / b - 1.0))
            print(f"  {k:22s} {a:.6e}   stored {b:.6e}")
        ok = worst < 1e-6
        print(f"  largest relative difference {worst:.1e} -> " + ("REPRODUCED" if ok else "NOT REPRODUCED"))
        print("additional quantities (not stored with the deposit):")
        for k in ("max_err_u", "max_err_zeta", "max_err_Sigma_rad", "max_err_Sigma_deg", "max_abs_zeta_norm_minus_1"):
            print(f"  {k:26s} {ev[k]:.6e}")
        e = ev["end_of_pulse"]
        print(f"  end of pulse: gamma - 1 = {e['gamma_minus_1']:.3e}, max |u| = {e['max_abs_u']:.3e}, "
              f"residual Sigma = {e['Sigma_rad']:.3e} rad = {np.degrees(e['Sigma_rad']):.3e} deg (exact values: 0)")
        out = dict(config=dict(a0=cfg["a0"], N=cfg["N"], phi=cfg["phi"]), evaluation=ev,
                   stored_figures={k: v[1] for k, v in checks.items()},
                   largest_relative_difference_to_stored=worst, reproduced=ok,
                   training_time_s=dict(adam=dep["adam_time_s"], lbfgs=dep["lbfgs_time_s"],
                                        threads=dep["torch_threads"]),
                   deposit_training_times_s={
                       name: dict(adam=d["adam_time_s"], lbfgs=d["lbfgs_time_s"], threads=d["torch_threads"],
                                  total_min=(d["adam_time_s"] + d["lbfgs_time_s"]) / 60.0, n_params=d["n_params"])
                       for name, d in ((n, paths.load_deposit(f"pinn_{n}.json"))
                                       for n in ("main", "ablation", "baseline", "elliptical"))})
        print("documented training times of the deposited networks (s):")
        for name, t in out["deposit_training_times_s"].items():
            print(f"  {name:11s} Adam {t['adam']:7.0f}  L-BFGS {t['lbfgs']:6.0f}  total {t['total_min']:5.1f} min  "
                  f"({t['threads']} threads, {t['n_params']} weights)")
        path = paths.save_result("deposited_network_evaluation", out)
        print("wrote", os.path.relpath(path, paths.ROOT))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
