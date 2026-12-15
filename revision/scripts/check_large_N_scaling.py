#!/usr/bin/env python3
"""Large-N behaviour of the CEP sensitivity (task item B5).

Proposed expression (to be verified, not assumed):

    Delta Sigma^max ~ [1/(1 + a0^2/4) + a_e] a0 pi^2/(16 N^2).

It is the product of (i) the envelope droop over a quarter carrier period,

    1 - b_minus = pi^2/(16 N^2) - (pi^2/32 + pi^4/768)/N^4 + O(N^-6)      (cos^2 envelope),

obtained by maximizing the carrier-ENVELOPE product f(eta)|sin(eta - eta_c)| near
its first off-centre maximum (not the carrier alone), and (ii) the slope
d Sigma/d a at a = a0, i.e. a linearization of Sigma(a) in a0 (1 - b_minus).

The script compares both steps with the exact values for N = 2 ... 32, reports
the convergence order of the error, the convergence with respect to the CEP grid,
and makes no attempt to reproduce any previously quoted number.

    python scripts/check_large_N_scaling.py

Outputs: data/results/large_N_scaling.json (+ .csv), logs/check_large_N_scaling.log
"""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, cep  # noqa: E402
from physics import A_E  # noqa: E402


def main():
    cfg = paths.load_config("cep_analysis")["large_N"]
    a0 = cfg["a0"]
    slope = 1.0 / (1.0 + a0 ** 2 / 4.0) + A_E
    rows = []
    out = dict(config=cfg, a_e=A_E, slope_dSigma_da_at_a0=slope)
    with paths.Tee("check_large_N_scaling"):
        print(f"a0 = {a0}: d Sigma/d a at a0 = {slope:.9f}")
        print(" N   1-b_minus(exact)   leading pi^2/16N^2   rel.err    with N^-4 term     rel.err   | "
              "spread exact(deg)  asymptotic(deg)  rel.err   linearized-with-exact-b  rel.err")
        for N in cfg["N_list"]:
            e = cep.b_extremes(N)
            droop = 1.0 - e["b_minus"]
            lead, nxt = cep.large_N_expansion(N)
            _, _, D = cep.spread_terms(a0, e["b_plus"], e["b_minus"])
            D_asym = slope * a0 * lead
            D_lin = slope * a0 * droop                    # linearization only, exact droop
            # CEP-grid convergence of the exact spread: b_minus from uniform grids on [0, 2 pi]
            grid_conv = {}
            for n_phi in cfg["cep_grids"]:
                phis = np.linspace(0.0, 2 * np.pi, n_phi)
                b = np.array([cep.peak_factor(N, p) for p in phis])
                grid_conv[n_phi] = float(np.degrees(cep.spread_terms(a0, b.max(), b.min())[2]))
            r = dict(N=N, b_minus=e["b_minus"], droop=droop, droop_leading=lead, droop_next=nxt,
                     rel_err_leading=lead / droop - 1.0, rel_err_next=nxt / droop - 1.0,
                     spread_exact_deg=float(np.degrees(D)), spread_asymptotic_deg=float(np.degrees(D_asym)),
                     rel_err_asymptotic=D_asym / D - 1.0, spread_linearized_deg=float(np.degrees(D_lin)),
                     rel_err_linearization=D_lin / D - 1.0, cep_grid_convergence_deg=grid_conv,
                     cep_grid_spread_range_deg=float(max(grid_conv.values()) - min(grid_conv.values())))
            rows.append(r)
            print(f"{N:3d}  {droop:.12f}   {lead:.12f}   {r['rel_err_leading']:+.2e}   {nxt:.12f}   {r['rel_err_next']:+.2e}  | "
                  f"{r['spread_exact_deg']:.8f}     {r['spread_asymptotic_deg']:.8f}    {r['rel_err_asymptotic']:+.2e}   "
                  f"{r['spread_linearized_deg']:.8f}           {r['rel_err_linearization']:+.2e}")
        # observed order of the error of the leading term: err ~ N^-p
        Ns = np.array([r["N"] for r in rows], float)
        e_lead = np.abs([r["droop_leading"] - r["droop"] for r in rows])
        e_next = np.abs([r["droop_next"] - r["droop"] for r in rows])
        sel = Ns >= 6
        out["order_of_error_leading_droop"] = float(-np.polyfit(np.log(Ns[sel]), np.log(e_lead[sel]), 1)[0])
        out["order_of_error_next_droop"] = float(-np.polyfit(np.log(Ns[sel]), np.log(e_next[sel]), 1)[0])
        out["N4_coefficient_fitted"] = float(np.mean(((np.pi ** 2 / (16 * Ns ** 2)) - (1 - np.array([r["b_minus"] for r in rows])))[sel] * Ns[sel] ** 4))
        out["N4_coefficient_predicted"] = float(np.pi ** 2 / 32 + np.pi ** 4 / 768)
        print(f"\nerror of the leading droop decreases as N^-{out['order_of_error_leading_droop']:.2f} (expected 4); "
              f"with the N^-4 term as N^-{out['order_of_error_next_droop']:.2f} (expected 6)")
        print(f"coefficient of N^-4: fitted (N >= 6) {out['N4_coefficient_fitted']:.6f}, predicted pi^2/32 + pi^4/768 = "
              f"{out['N4_coefficient_predicted']:.6f}")
        print(f"CEP-grid dependence of the exact spread (grids {cfg['cep_grids']}, all containing 0 and pi/2): "
              f"max range {max(r['cep_grid_spread_range_deg'] for r in rows):.1e} deg")
        out["verdict"] = ("The expression is the leading term of an asymptotic expansion for N >> 1 "
                          "(relative error %.1f%% at N = 8 and %.0f%% at N = 2); it is not an exact two-cycle result."
                          % (100 * abs(next(r for r in rows if r["N"] == 8)["rel_err_asymptotic"]),
                             100 * abs(next(r for r in rows if r["N"] == 2)["rel_err_asymptotic"])))
        print(out["verdict"])
        out["rows"] = rows
        path = paths.save_result("large_N_scaling", out)
        with open(os.path.join(paths.RESULTS, "large_N_scaling.csv"), "w", newline="", encoding="utf-8") as f:
            cols = ["N", "b_minus", "droop", "droop_leading", "droop_next", "rel_err_leading", "rel_err_next",
                    "spread_exact_deg", "spread_asymptotic_deg", "rel_err_asymptotic", "spread_linearized_deg",
                    "rel_err_linearization"]
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
