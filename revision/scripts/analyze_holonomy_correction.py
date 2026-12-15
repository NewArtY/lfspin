#!/usr/bin/env python3
"""Higher-order correction to the spin holonomy: origin and range of validity of K.

Report A, comment 4.  The article reported, for a circularly polarized two-cycle
cos^2 pulse, a relative residual -K a_e^2 a0^2 to the leading holonomy with a
fitted K = 0.09115 "close to 35/384" and no derivation.

This script tests the analytical result derived in the revised Supplemental
Material against a direct arbitrary-precision integration that makes no
expansion in the anomaly:

    azimuthal rotation of a transverse spin :  K_az = I4 / (4 A a0^2)
    angle of the full rotation operator     :  K_op = K_az - (2/9) |J|^2 / (A^2 a0^2)
    A = int l,  I4 = int l |a|^2,  J = int l a_perp,   l = a_x a_y' - a_y a_x'

and its closed form for the cos^2 envelope (K_az = 35/384 for N >= 3 at any
ellipticity and CEP, and for circular polarization at any N).

Stages
  1  reproduce the deposited value (lfspin v1.1.1, results/holonomy_highprec.json)
  2  circular polarization, N = 1 ... 16, three CEP values
  3  ellipticity scan at N = 2 and 4
  4  other envelopes (sin^4, flat top): K is envelope dependent
  5  scaling in a0 and in the anomaly: size of the next order
  6  CEP dependence of the net rotation at N = 2
  7  sensitivity to the working precision and to the step

    python scripts/analyze_holonomy_correction.py            # ~ minutes
    python scripts/analyze_holonomy_correction.py --smoke    # stage 1 only, 20 digits

Outputs: data/results/holonomy_correction.json, data/results/holonomy_correction_table.csv,
         logs/analyze_holonomy_correction.log
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from mpmath import mp, mpf, nstr, pi, atan2  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a.holonomy import run_case, closed_form_K_cos2, integrate_rotation_odefun, rotate  # noqa: E402


def row(tag, a0, delta, N, phi, a_e, envelope, dps, step=None):
    t0 = time.time()
    d = run_case(a0, delta, N, phi, a_e, envelope=tuple(envelope) if isinstance(envelope, list) else envelope,
                 dps=dps, step=step)
    p = d["predicted"]
    r = dict(stage=tag, envelope=str(envelope), a0=str(a0), delta=str(delta), N=N, phi=nstr(mpf(phi), 12),
             a_e=str(a_e), dps=dps, n_steps=d["n_steps"], wall_s=round(time.time() - t0, 2),
             quaternion_norm_defect=float(d["norm_defect"]),
             azimuth_rad=nstr(d["azimuth"], 22), operator_angle_rad=nstr(d["operator_angle"], 22),
             leading_holonomy_rad=nstr(p["leading_holonomy"], 22),
             tilt_longitudinal_rad=nstr(d["tilt_longitudinal"], 15),
             tilt_longitudinal_pred_rad=nstr(p["tilt_longitudinal"], 15),
             rho_az=float(d["rho_az"]), rho_op=float(d["rho_op"]),
             rho_az_pred=float(p["rho_az"]), rho_op_pred=float(p["rho_op"]),
             K_az=float(d["K_az"]), K_op=float(d["K_op"]),
             K_az_pred=float(p["K_az"]), K_op_pred=float(p["K_op"]))
    if envelope == "sin2":
        ka, ko = closed_form_K_cos2(delta, N, phi)
        r["K_az_closed"], r["K_op_closed"] = float(ka), float(ko)
    # deviation of the direct coefficient from the leading analytical one, in units of
    # a_e^2 a0^2: this is the (dimensionless) coefficient of the NEXT order
    x = mpf(a_e) ** 2 * mpf(a0) ** 2
    r["next_order_coeff_az"] = float((d["K_az"] - p["K_az"]) / x)
    r["next_order_coeff_op"] = float((d["K_op"] - p["K_op"]) / x)
    print(f"  {tag:14s} env={str(envelope):12s} d={str(delta):5s} N={N:2d} phi={r['phi']:14s} a0={str(a0):5s} "
          f"a_e={str(a_e):14s} K_az {r['K_az']:.10f} (pred {r['K_az_pred']:.10f})  "
          f"K_op {r['K_op']:.10f} (pred {r['K_op_pred']:.10f})  [{r['wall_s']} s]", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="stage 1 at 20 digits only (code-path test)")
    args = ap.parse_args()
    cfg = paths.load_config("holonomy_correction")
    AE, DPS = cfg["a_e_phys"], cfg["dps"]
    rows, out = [], dict(config=cfg, smoke=args.smoke)

    with paths.Tee("analyze_holonomy_correction" + ("_smoke" if args.smoke else "")):
        # ---- 1. deposited value ------------------------------------------------
        dep = paths.load_deposit("holonomy_highprec.json")
        c = cfg["reproduce_deposit"]
        print("1. reproduce the deposited arbitrary-precision value (full BMT system, mpmath odefun)")
        rep = []
        for dps in ([20] if args.smoke else c["dps_list"]):
            r = row("deposit", c["a0"], c["delta"], c["N"], c["phi"], AE, "sin2", dps)
            ref = next(x for x in dep["precision_convergence"] if x["dps"] == dps)
            r["deposit_relative_residual"] = ref["relative_residual"]
            r["deposit_net_rotation_rad"] = ref["net_rotation_rad"]
            r["abs_diff_rho_vs_deposit"] = abs(r["rho_az"] - ref["relative_residual"])
            r["rel_diff_rotation_vs_deposit"] = float(abs(abs(mpf(r["azimuth_rad"])) / mpf(ref["net_rotation_rad"]) - 1))
            print(f"     dps={dps}: rho_az = {r['rho_az']:+.16e}  deposit {ref['relative_residual']:+.16e}  "
                  f"|diff| = {r['abs_diff_rho_vs_deposit']:.1e};  rotation rel. diff {r['rel_diff_rotation_vs_deposit']:.1e}")
            rep.append(r)
            rows.append(r)
        out["reproduce_deposit"] = rep
        out["deposit_fitted_K"] = dep["coefficient_K"]
        out["thirtyfive_over_384"] = 35 / 384
        if args.smoke:
            # A 20-digit run cannot resolve the residual to better than a few 1e-20: rho is the difference of
            # two angles that agree to eight digits, and the rounding of the working precision accumulates
            # over the integration.  The full run finds |diff| = 1.8e-20 at 20 digits and exactly 0 at 30 and
            # 40 digits, so the criterion of the code-path test is 1e-18 (eleven digits of rho), not 1e-20.
            tol = 1e-18
            ok = rep[0]["abs_diff_rho_vs_deposit"] < tol
            out["smoke_tolerance"] = tol
            print(f"smoke test (|diff| < {tol:.0e} at 20 digits)", "PASSED" if ok else "FAILED")
            paths.save_result("holonomy_correction_smoke", out)
            sys.exit(0 if ok else 1)

        # ---- 2. circular polarization, pulse length and CEP --------------------
        print("2. circular polarization: pulse length and CEP")
        c = cfg["scan_circular_N"]
        for N in c["N_list"]:
            for phi in c["phi_list"]:
                rows.append(row("circular_N", c["a0"], c["delta"], N, phi, AE, "sin2", DPS))

        # ---- 3. ellipticity ----------------------------------------------------
        print("3. ellipticity")
        c = cfg["scan_ellipticity"]
        for N in c["N_list"]:
            for delta in c["delta_list"]:
                for phi in c["phi_list"]:
                    rows.append(row("ellipticity", c["a0"], delta, N, phi, AE, "sin2", DPS))

        # ---- 4. envelope shape -------------------------------------------------
        print("4. envelope shape (K is not universal)")
        for c in cfg["scan_envelope"]:
            rows.append(row("envelope", "0.42", c["delta"], c["N"], c["phi"], AE, c["envelope"], DPS))

        # ---- 5. scaling ---------------------------------------------------------
        print("5a. scaling in a0 (physical anomaly)")
        c = cfg["scaling_a0"]
        sc = [row("scaling_a0", a0, c["delta"], c["N"], c["phi"], AE, "sin2", DPS) for a0 in c["a0_list"]]
        rows += sc
        dep_a0 = {x["a0"]: x["relative_residual"] for x in dep["scaling_in_a0"]}
        for r in sc:
            if r["a0"] in dep_a0:
                r["deposit_relative_residual"] = dep_a0[r["a0"]]
                r["abs_diff_rho_vs_deposit"] = abs(r["rho_az"] - dep_a0[r["a0"]])
        print("5b. scaling in the anomaly")
        c = cfg["scaling_anomaly"]
        sa = [row("scaling_ae", c["a0"], c["delta"], c["N"], c["phi"], ae, "sin2", DPS) for ae in c["a_e_list"]]
        rows += sa
        dep_ae = {x["a_e"]: x["relative_residual"] for x in dep["scaling_in_anomaly"]}
        for r in sa:
            if r["a_e"] in dep_ae:
                r["deposit_relative_residual"] = dep_ae[r["a_e"]]
                r["abs_diff_rho_vs_deposit"] = abs(r["rho_az"] - dep_ae[r["a_e"]])
        out["max_abs_diff_rho_vs_deposit"] = max(r["abs_diff_rho_vs_deposit"] for r in rows
                                                 if "abs_diff_rho_vs_deposit" in r)

        # ---- 6. CEP dependence of the net rotation -----------------------------
        print("6. CEP dependence of the net rotation at O(a_e^4) (N = 2, elliptical)")
        c = cfg["cep_dependence"]
        mp.dps = DPS + 5
        cep = [row("cep", c["a0"], c["delta"], c["N"], nstr(2 * pi * mpf(i) / c["n_phi"], 36), AE, "sin2", DPS)
               for i in range(c["n_phi"])]
        rows += cep
        az = [abs(mpf(r["azimuth_rad"])) for r in cep]
        op = [mpf(r["operator_angle_rad"]) for r in cep]
        d2 = mpf(c["delta"]) ** 2
        lead = mpf(cep[0]["leading_holonomy_rad"])
        x = mpf(AE) ** 2 * mpf(c["a0"]) ** 2
        pred_pp_az = lead * x * 2 * (1 - d2) / (1 + d2) / 768       # peak-to-peak of the cos(2 phi)/768 term
        out["cep_dependence"] = dict(
            delta=c["delta"], N=c["N"], leading_holonomy_rad=float(lead),
            azimuth_peak_to_peak_rad=float(max(az) - min(az)),
            azimuth_peak_to_peak_predicted_rad=float(pred_pp_az),
            azimuth_peak_to_peak_relative=float((max(az) - min(az)) / lead),
            operator_angle_peak_to_peak_rad=float(max(op) - min(op)),
            operator_angle_peak_to_peak_relative=float((max(op) - min(op)) / lead))
        print(f"     azimuth: peak-to-peak over CEP {out['cep_dependence']['azimuth_peak_to_peak_rad']:.4e} rad "
              f"(predicted {out['cep_dependence']['azimuth_peak_to_peak_predicted_rad']:.4e}); "
              f"relative to the holonomy {out['cep_dependence']['azimuth_peak_to_peak_relative']:.3e}")

        # ---- 7. numerical sensitivity ------------------------------------------
        print("7. sensitivity to the step of the Taylor integrator")
        c = cfg["step_sensitivity"]
        st = [row("step", c["a0"], c["delta"], c["N"], c["phi"], AE, "sin2", DPS, step=s) for s in c["steps"]]
        for r, s in zip(st, c["steps"]):
            r["step"] = s
        rows += st
        out["step_sensitivity_max_abs_diff_rho_az"] = max(abs(r["rho_az"] - st[0]["rho_az"]) for r in st)
        out["precision_sensitivity_max_abs_diff_rho_az"] = max(abs(r["rho_az"] - rep[0]["rho_az"]) for r in rep)

        # ---- 8. independent integrator -------------------------------------------
        print("8. independent integrator: mpmath.odefun on the same equation (pointwise field only)")
        c = cfg["independent_integrator"]
        indep = []
        for case in c["cases"]:
            t0 = time.time()
            env = tuple(case["envelope"]) if isinstance(case["envelope"], list) else case["envelope"]
            d = run_case("0.42", case["delta"], case["N"], case["phi"], AE, envelope=env, dps=c["dps"])
            q = integrate_rotation_odefun(d["pulse"], AE, dps=c["dps"])
            sx = rotate(q, [mpf(1), mpf(0), mpf(0)])
            az = atan2(sx[1], sx[0])
            rec = dict(case, azimuth_taylor_rad=nstr(d["azimuth"], 24), azimuth_odefun_rad=nstr(az, 24),
                       relative_difference=float(abs(az / d["azimuth"] - 1)),
                       max_abs_quaternion_difference=float(max(abs(x - y) for x, y in zip(q, d["q"]))),
                       wall_s=round(time.time() - t0, 1))
            indep.append(rec)
            print(f"     {case}: relative difference of the azimuth {rec['relative_difference']:.2e}, "
                  f"max |dq| {rec['max_abs_quaternion_difference']:.2e}  [{rec['wall_s']} s]", flush=True)
        out["independent_integrator"] = indep

        # ---- summary -------------------------------------------------------------
        phys = [r for r in rows if r["a_e"] == AE and r["stage"] not in ("step",)]
        out["summary"] = dict(
            n_cases=len(rows),
            max_abs_K_az_minus_prediction_physical_anomaly=max(abs(r["K_az"] - r["K_az_pred"]) for r in phys),
            max_abs_K_op_minus_prediction_physical_anomaly=max(abs(r["K_op"] - r["K_op_pred"]) for r in phys),
            max_abs_closed_form_minus_quadrature=max(
                max(abs(r["K_az_closed"] - r["K_az_pred"]), abs(r["K_op_closed"] - r["K_op_pred"]))
                for r in rows if "K_az_closed" in r),
            K_az_range_over_all_cases=[min(r["K_az"] for r in phys), max(r["K_az"] for r in phys)],
            K_op_range_over_all_cases=[min(r["K_op"] for r in phys), max(r["K_op"] for r in phys)],
            next_order_coeff_az_circular_N2=[r["next_order_coeff_az"] for r in sc],
            max_quaternion_norm_defect=max(r["quaternion_norm_defect"] for r in rows))
        print("\nSUMMARY")
        for k, v in out["summary"].items():
            print(f"  {k}: {v}")
        print(f"  max |rho_az - deposited value| over the {sum('abs_diff_rho_vs_deposit' in r for r in rows)} "
              f"cases that the deposit contains: {out['max_abs_diff_rho_vs_deposit']:.2e}")

        out["rows"] = rows
        path = paths.save_result("holonomy_correction", out)
        cols = ["stage", "envelope", "a0", "delta", "N", "phi", "a_e", "dps", "K_az", "K_az_pred", "K_az_closed",
                "K_op", "K_op_pred", "K_op_closed", "rho_az", "rho_op", "azimuth_rad", "operator_angle_rad",
                "leading_holonomy_rad", "tilt_longitudinal_rad", "tilt_longitudinal_pred_rad",
                "next_order_coeff_az", "next_order_coeff_op", "n_steps", "wall_s"]
        with open(os.path.join(paths.RESULTS, "holonomy_correction_table.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT), "and data/results/holonomy_correction_table.csv")


if __name__ == "__main__":
    main()
