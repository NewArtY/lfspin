#!/usr/bin/env python3
"""CEP-induced spread of the peak polarization angle versus amplitude (Report A, comment 3).

The article's Fig. 2(b) showed the spread D(a0) = max_CEP Sigma^max - min_CEP Sigma^max
flattening for a0 <= 2 and described it as saturation through the arctangent.  Here
the spread is split exactly into the g = 2 (arctangent) part and the anomalous part,

    D = D0 + Da,   D0 = 2[arctan(a0 b+/2) - arctan(a0 b-/2)],   Da = a_e a0 (b+ - b-),

with b+- the extreme values over the CEP of the unit-amplitude peak
b(phi0) = max_eta |f(eta) cos(eta + phi0)|.

Stages
  1  b+ and b- for N = 1 ... 32 (location of the extremes in CEP is searched, not assumed)
  2  the decomposition against the deposited map (param_scan.json, built independently
     on a 49-point CEP grid): maximum deviation
  3  landmarks: maximum of D0 at a0* = 2/sqrt(b+ b-), 1/a0 decay, crossover D0 = Da,
     minimum of the total spread; anomalous fraction on the plotted range
  4  direct BMT integration up to a0 = 100 (peak of the unwrapped angle) against the formula, at the two
   extremal CEP values and, independently of the formula, on a scan over 49 CEP values
  5  table of D0, Da, D on a logarithmic amplitude grid (for the revised figure)

    python scripts/analyze_cep_amplitude_dependence.py
    python scripts/analyze_cep_amplitude_dependence.py --smoke

Outputs: data/results/cep_amplitude.json, data/results/cep_amplitude_table.csv,
         logs/analyze_cep_amplitude_dependence.log
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, cep  # noqa: E402
from physics import A_E, LaserPulse, integrate_lightfront, rest_frame_spin  # noqa: E402


def peak_angle_direct(a0, N, phi, n_dense, rtol, atol, a_e=A_E):
    """max_eta |Sigma| from the reference integrator, with the angle unwrapped along the pulse."""
    p = LaserPulse(a0, N, phi)
    sol, orb, eta = integrate_lightfront(p, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0, p.T),
                                         n_dense=n_dense, rtol=rtol, atol=atol, a_e=a_e)
    zeta = rest_frame_spin(sol.y, orb["gamma"], orb["ux"], orb["uy"], orb["uz"])
    sig = np.unwrap(np.arctan2(-zeta[0], zeta[2]))
    ax, _ = p.a(eta)
    return float(np.max(np.abs(sig))), float(np.max(np.abs(sig - cep.sigma(ax, a_e)))), float(np.max(np.abs(ax)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("cep_analysis")
    out = dict(config=cfg, a_e=A_E, smoke=args.smoke)
    name = "analyze_cep_amplitude_dependence" + ("_smoke" if args.smoke else "")

    with paths.Tee(name):
        print("1. extremes of the unit-amplitude peak b(phi0) over the CEP (cos^2 envelope)")
        ext = {}
        for N in ([2, 8] if args.smoke else cfg["N_extremes"]):
            e = cep.b_extremes(N)
            ext[N] = {k: e[k] for k in ("b_plus", "b_minus", "phi_at_b_plus", "phi_at_b_minus")}
            ext[N]["phi_at_b_minus_minus_pi_over_2"] = e["phi_at_b_minus"] - np.pi / 2
            print(f"  N={N:2d}: b+ = {e['b_plus']:.15f} at phi0 = {e['phi_at_b_plus'] % np.pi:.2e} (mod pi);  "
                  f"b- = {e['b_minus']:.15f} at phi0 - pi/2 = {ext[N]['phi_at_b_minus_minus_pi_over_2']:+.2e}")
        out["extremes"] = {str(k): v for k, v in ext.items()}

        print("2. decomposition against the deposited parametric map (lfspin v1.1.1, param_scan.json)")
        dep = paths.load_deposit("param_scan.json")
        a0g, Ng = np.array(dep["a0_grid"]), dep["N_grid"]
        dsig = np.array(dep["sigma_spread_deg"])
        m = np.array(dep["peak_factor_m"])
        worst, worst_b = 0.0, 0.0
        for j, N in enumerate(Ng):
            if N not in ext:
                continue
            _, _, D = cep.spread_terms(a0g, ext[N]["b_plus"], ext[N]["b_minus"])
            worst = max(worst, float(np.max(np.abs(np.degrees(D) - dsig[:, j]))))
            worst_b = max(worst_b, abs(m[j].max() - ext[N]["b_plus"]), abs(m[j].min() - ext[N]["b_minus"]))
        out["max_abs_deviation_from_deposit_deg"] = worst
        out["max_abs_deviation_of_b_from_deposit"] = worst_b
        print(f"  max |D0 + Da - deposited spread| over the map: {worst:.2e} deg;  max |b - deposited m|: {worst_b:.2e}")
        if args.smoke:
            ok = worst < 1e-6
            print("smoke test", "PASSED" if ok else "FAILED")
            paths.save_result("cep_amplitude_smoke", out)
            sys.exit(0 if ok else 1)

        print("3. landmarks of the spread")
        lm = {}
        lo, hi = cfg["investigated_range"]
        for N in cfg["N_decomposition"]:
            bp, bm = ext[N]["b_plus"], ext[N]["b_minus"]
            L = cep.landmarks(bp, bm)
            a = np.linspace(lo, hi, 2001)
            d0, da, d = cep.spread_terms(a, bp, bm)
            L.update(anomalous_fraction_min_on_plotted_range=float(np.min(da / d)),
                     anomalous_fraction_max_on_plotted_range=float(np.max(da / d)),
                     D_at_a0_2_deg=float(np.degrees(cep.spread_terms(2.0, bp, bm)[2])),
                     D0_at_a0_2_deg=float(np.degrees(cep.spread_terms(2.0, bp, bm)[0])),
                     Da_at_a0_2_deg=float(np.degrees(cep.spread_terms(2.0, bp, bm)[1])),
                     D0_maximum_deg=float(np.degrees(L["D0_maximum_rad"])),
                     D_total_maximum_deg=float(np.degrees(L["D_total_maximum_rad"])),
                     D_total_minimum_deg=float(np.degrees(L["D_total_minimum_rad"])),
                     D0_large_a0_coefficient=float(4.0 * (1.0 / bm - 1.0 / bp)),
                     D_is_monotonic_on_plotted_range=bool(np.all(np.diff(d) > 0)))
            for a_big in (5.0, 10.0, 30.0, 100.0, 1000.0):
                d0b, dab, db = cep.spread_terms(a_big, bp, bm)
                L[f"a0={a_big:g}"] = dict(D0_deg=float(np.degrees(d0b)), Da_deg=float(np.degrees(dab)),
                                          D_deg=float(np.degrees(db)), anomalous_fraction=float(dab / db))
            lm[N] = L
            print(f"  N={N}: D0 is maximal at a0* = {L['a0_star_D0_maximum']:.4f} ({L['D0_maximum_deg']:.4f} deg); "
                  f"total spread maximal at {L['a0_total_maximum']:.4f} ({L['D_total_maximum_deg']:.4f} deg), "
                  f"minimal at {L['a0_total_minimum']:.2f} ({L['D_total_minimum_deg']:.4f} deg); "
                  f"D0 = Da at a0 = {L['a0_crossover_D0_equals_Da']:.2f}")
            print(f"        anomalous fraction Da/D on a0 in [{lo}, {hi}]: "
                  f"{L['anomalous_fraction_min_on_plotted_range']:.4%} - {L['anomalous_fraction_max_on_plotted_range']:.4%}; "
                  f"D monotonic there: {L['D_is_monotonic_on_plotted_range']}")
        out["landmarks"] = {str(k): v for k, v in lm.items()}

        print("4. direct BMT integration against the formula (angle unwrapped), N = %d" % cfg["direct_validation"]["N"])
        dv = cfg["direct_validation"]
        N = dv["N"]
        bp, bm = ext[N]["b_plus"], ext[N]["b_minus"]
        rows = []
        a_list = sorted(set(dv["a0_list"] + [round(lm[N]["a0_star_D0_maximum"], 6)]))
        for a0 in a_list:
            pk0, dev0, am0 = peak_angle_direct(a0, N, ext[N]["phi_at_b_plus"], dv["n_dense"], dv["rtol"], dv["atol"])
            pk1, dev1, am1 = peak_angle_direct(a0, N, ext[N]["phi_at_b_minus"], dv["n_dense"], dv["rtol"], dv["atol"])
            d0, da, d = cep.spread_terms(a0, bp, bm)
            # the same at g = 2 isolates D0
            pk0g, _, _ = peak_angle_direct(a0, N, ext[N]["phi_at_b_plus"], dv["n_dense"], dv["rtol"], dv["atol"], a_e=0.0)
            pk1g, _, _ = peak_angle_direct(a0, N, ext[N]["phi_at_b_minus"], dv["n_dense"], dv["rtol"], dv["atol"], a_e=0.0)
            rows.append(dict(a0=a0, spread_direct_deg=float(np.degrees(pk0 - pk1)), spread_formula_deg=float(np.degrees(d)),
                             D0_direct_deg=float(np.degrees(pk0g - pk1g)), D0_formula_deg=float(np.degrees(d0)),
                             Da_formula_deg=float(np.degrees(da)),
                             abs_diff_deg=float(abs(np.degrees(pk0 - pk1 - d))),
                             max_pointwise_dev_Sigma_rad=float(max(dev0, dev1)),
                             peak_Sigma_max_deg=float(np.degrees(pk0)), peak_gamma=float(1 + am0 ** 2 / 2)))
            # the same without any input from the formula: the peak angle is obtained by direct integration at
            # every CEP of the grid of the deposited scan, and the extremes over the CEP are taken from those values
            phis = np.linspace(0.0, 2 * np.pi, dv["n_cep_scan"])
            pk_scan = np.array([peak_angle_direct(a0, N, ph, dv["n_dense"], dv["rtol"], dv["atol"])[0] for ph in phis])
            rows[-1].update(spread_direct_cep_scan_deg=float(np.degrees(pk_scan.max() - pk_scan.min())),
                            abs_diff_cep_scan_deg=float(abs(np.degrees(pk_scan.max() - pk_scan.min() - d))),
                            cep_at_max_peak_rad=float(phis[int(np.argmax(pk_scan))]),
                            cep_at_min_peak_rad=float(phis[int(np.argmin(pk_scan))]))
            print(f"  a0={a0:9.4f}: spread direct {rows[-1]['spread_direct_deg']:.8f} deg, formula {rows[-1]['spread_formula_deg']:.8f} "
                  f"(D0 {rows[-1]['D0_formula_deg']:.6f} + Da {rows[-1]['Da_formula_deg']:.6f});  |diff| {rows[-1]['abs_diff_deg']:.1e} deg;  "
                  f"pointwise |Sigma - formula| {rows[-1]['max_pointwise_dev_Sigma_rad']:.1e} rad;  "
                  f"scan over {dv['n_cep_scan']} CEP values: spread {rows[-1]['spread_direct_cep_scan_deg']:.8f} deg, "
                  f"|diff| {rows[-1]['abs_diff_cep_scan_deg']:.1e} deg, extremes at CEP "
                  f"{rows[-1]['cep_at_max_peak_rad']:.4f} and {rows[-1]['cep_at_min_peak_rad']:.4f} rad", flush=True)
        out["direct_validation"] = rows
        out["direct_validation_max_abs_diff_deg"] = max(r["abs_diff_deg"] for r in rows)
        out["direct_validation_cep_scan_n_phi"] = dv["n_cep_scan"]
        out["direct_validation_cep_scan_max_abs_diff_deg"] = max(r["abs_diff_cep_scan_deg"] for r in rows)
        # the smallest peak must be found at a CEP equivalent to pi/2 (mod pi), the largest at 0 (mod pi)
        out["direct_validation_cep_scan_extremes_at_expected_cep"] = bool(all(
            abs(np.sin(r["cep_at_max_peak_rad"])) < 1e-9 and abs(np.cos(r["cep_at_min_peak_rad"])) < 1e-9 for r in rows))
        print(f"  largest |direct - formula| over the amplitudes: two-CEP evaluation "
              f"{out['direct_validation_max_abs_diff_deg']:.2e} deg, {dv['n_cep_scan']}-CEP scan "
              f"{out['direct_validation_cep_scan_max_abs_diff_deg']:.2e} deg; extremes at the expected CEP: "
              f"{out['direct_validation_cep_scan_extremes_at_expected_cep']}")

        print("5. table on a logarithmic amplitude grid")
        t = cfg["a0_table"]
        n = int(round(np.log10(t["max"] / t["min"]) * t["points_per_decade"])) + 1
        a = np.logspace(np.log10(t["min"]), np.log10(t["max"]), n)
        with open(os.path.join(paths.RESULTS, "cep_amplitude_table.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["a0"] + [f"{q}_deg_N{N}" for N in cfg["N_decomposition"] for q in ("D0", "Da", "D")])
            cols = []
            for N in cfg["N_decomposition"]:
                cols += [np.degrees(x) for x in cep.spread_terms(a, ext[N]["b_plus"], ext[N]["b_minus"])]
            for i in range(n):
                w.writerow([f"{a[i]:.8e}"] + [f"{c[i]:.10e}" for c in cols])
        path = paths.save_result("cep_amplitude", out)
        print("wrote", os.path.relpath(path, paths.ROOT), "and data/results/cep_amplitude_table.csv")


if __name__ == "__main__":
    main()
