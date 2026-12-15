#!/usr/bin/env python3
"""Observed convergence orders of the fixed-step Runge-Kutta schemes (task item C1).

The article states that laboratory-time RK4 and light-front RK4 "converge at the
same fourth order".  Its Table II reports the error AT THE END OF THE PULSE.  This
script measures what the data show and separates

    formal order of the method        (4 for classical RK4),
    error at the end of the pulse     (the metric of Table II),
    error over the whole trajectory   (maximum over all steps),
    roundoff-limited regime           (where the error stops decreasing).

Because the transfer operator of Sec. III gives the exact spin at every phase for
ANY initial momentum, the trajectory error of the light-front scheme is measured
against the exact solution, not against another integration.

Controls that test where an end-point order above 4 comes from (nothing is assumed):
    - stop inside the pulse instead of at its end,
    - a non-integer number of cycles (the potential is then not one full period of a
      smooth periodic function, although it still vanishes at both ends),
    - other CEP values and pulse lengths,
    - inflated anomaly (the g = 2 generator is nilpotent; the anomalous part is not),
    - the end-point error per spin component, which separates an h^4 from an h^5 term.

    python scripts/analyze_rk4_convergence.py            # ~ 2-4 min
    python scripts/analyze_rk4_convergence.py --smoke

Outputs: data/results/rk4_convergence.json (+ .csv), logs/analyze_rk4_convergence.log
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a import transfer_operator as to  # noqa: E402
from physics import A_E, LaserPulse, fields, bmt_rhs  # noqa: E402
from convergence import rhs_labtime  # noqa: E402


def exact_spin(pulse, eta, u_i, S_i, a_e):
    """Exact S(eta) from the transfer operator (linear polarization)."""
    _, (dax, _) = to.volkov(pulse, eta, u_i)
    return to.transfer_operator_linear(dax, u_i, a_e) @ S_i


def _lightfront_rhs(pulse, u_i, a_e):
    kappa = u_i[0] - u_i[3]

    def rhs(eta, S):
        u4, _ = to.volkov(pulse, eta, u_i)
        Ex, Ey, Bx, By = fields(pulse, eta)
        return bmt_rhs((Ex, Ey, 0.0), (Bx, By, 0.0), u4, S, a_e) / (pulse.omega * kappa)

    return rhs


def lightfront_rk4(pulse, u_i, S_i, eta_end, n_steps, a_e):
    """Light-front RK4 of the deposit, recording the error at every step against the exact spin.

    Returns (error at eta_end, maximum error over all steps), both as
    max_mu |dS^mu| / max_mu |S_i^mu| (the normalization of the article's metric)."""
    rhs = _lightfront_rhs(pulse, u_i, a_e)
    h = eta_end / n_steps
    S = np.array(S_i, dtype=float)
    scale = np.max(np.abs(S_i))
    traj = 0.0
    for k in range(n_steps):
        eta = k * h
        k1 = rhs(eta, S)
        k2 = rhs(eta + h / 2, S + h / 2 * k1)
        k3 = rhs(eta + h / 2, S + h / 2 * k2)
        k4 = rhs(eta + h, S + h * k3)
        S = S + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj = max(traj, float(np.max(np.abs(S - exact_spin(pulse, (k + 1) * h, u_i, S_i, a_e)))))
    end = float(np.max(np.abs(S - exact_spin(pulse, eta_end, u_i, S_i, a_e))))
    return end / scale, traj / scale


def end_point_error_vector(pulse, u_i, S_i, n_steps, a_e):
    """S(T) - S_exact(T) per component for the light-front RK4."""
    rhs = _lightfront_rhs(pulse, u_i, a_e)
    h = pulse.T / n_steps
    S = np.array(S_i, dtype=float)
    for k in range(n_steps):
        eta = k * h
        k1 = rhs(eta, S)
        k2 = rhs(eta + h / 2, S + h / 2 * k1)
        k3 = rhs(eta + h / 2, S + h / 2 * k2)
        k4 = rhs(eta + h, S + h * k3)
        S = S + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return S - exact_spin(pulse, pulse.T, u_i, S_i, a_e)


def labtime_rk4(pulse, u_i, S_i, t_end, n_steps, ref):
    """Laboratory-time RK4 (ten equations) with the error at every step against a DOP853
    laboratory-time reference evaluated at the same times (dense output)."""
    h = t_end / n_steps
    y = np.array([0.0, 0.0, *u_i, *S_i], dtype=float)
    g_scale, s_scale = u_i[0], np.max(np.abs(S_i))
    traj = 0.0
    for k in range(n_steps):
        t = k * h
        k1 = rhs_labtime(t, y, pulse)
        k2 = rhs_labtime(t + h / 2, y + h / 2 * k1, pulse)
        k3 = rhs_labtime(t + h / 2, y + h / 2 * k2, pulse)
        k4 = rhs_labtime(t + h, y + h * k3, pulse)
        y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        yr = ref((k + 1) * h)
        traj = max(traj, abs(y[2] - yr[2]) / g_scale, float(np.max(np.abs(y[6:10] - yr[6:10]))) / s_scale)
    return y, traj


def orders(errs):
    e = np.asarray(errs, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(e[:-1] / e[1:]).tolist()


def fitted_order(steps, errs, lo, hi):
    """Least-squares slope of log(error) vs log(n) on the points lo < error < hi (pre-roundoff)."""
    n, e = np.asarray(steps, float), np.asarray(errs, float)
    sel = (e > lo) & (e < hi)
    if sel.sum() < 3:
        return None, int(sel.sum())
    return float(-np.polyfit(np.log(n[sel]), np.log(e[sel]), 1)[0]), int(sel.sum())


def report(tag, steps, errs, lo, hi, store):
    p, n_used = fitted_order(steps, errs, lo, hi)
    store[tag] = dict(steps=list(steps), errors=[float(x) for x in errs], pairwise_orders=orders(errs),
                      fitted_order=p, points_in_fit=n_used)
    po = " ".join(f"{x:5.2f}" for x in store[tag]["pairwise_orders"])
    print(f"  {tag:58s} fitted order {p if p is None else round(p, 3)!s:>6} ({n_used} pts) | pairwise: {po}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("rk4_convergence")
    steps = cfg["steps"][:5] if args.smoke else cfg["steps"]
    lo, hi = cfg["fit_range_error"]
    a0, N, phi, g0 = cfg["a0"], cfg["N"], cfg["phi"], cfg["gamma0"]
    c = cfg["controls"]
    suffix = "_smoke" if args.smoke else ""
    out = dict(config=cfg, smoke=args.smoke)
    store = {}

    with paths.Tee("analyze_rk4_convergence" + suffix):
        # ---- 0. the deposited table: observed orders of the published numbers -------------
        dep = paths.load_deposit("convergence.json")
        print("0. observed orders of the deposited Table II data (end of pulse)")
        for key, label in (("rk4", "deposit: lab-time RK4, end of pulse"),
                           ("lightfront", "deposit: light-front RK4, end of pulse"),
                           ("boris", "deposit: Boris-BMT, end of pulse"),
                           ("hc", "deposit: Higuera-Cary-BMT, end of pulse")):
            report(label, dep["n_steps"], dep[key], lo, 1.0 if key in ("boris", "hc") else hi, store)

        pulse = LaserPulse(a0, N, phi)
        uz0 = np.sqrt(g0 ** 2 - 1.0)
        u_s = np.array([g0, 0.0, 0.0, uz0])
        S_s = np.array([uz0, 0.0, 0.0, g0])                      # longitudinal spin of the deposit
        u_r = np.array([1.0, 0.0, 0.0, 0.0])
        S_r = np.array([0.0, 0.0, 0.0, 1.0])

        print("1. light-front RK4, surfing electron: end of pulse vs whole trajectory (exact reference)")
        res = [lightfront_rk4(pulse, u_s, S_s, pulse.T, n, A_E) for n in steps]
        report("light-front, surfing: end of pulse", steps, [r[0] for r in res], lo, hi, store)
        report("light-front, surfing: max over trajectory", steps, [r[1] for r in res], lo, hi, store)
        n_cmp = min(5, len(steps))
        out["lightfront_end_vs_deposit_max_rel_diff"] = float(np.max(np.abs(
            np.array([r[0] for r in res][:n_cmp]) / np.array(dep["lightfront"][:n_cmp]) - 1.0)))
        print(f"     (end-of-pulse errors agree with the deposited column to "
              f"{out['lightfront_end_vs_deposit_max_rel_diff']:.1e} relative for the first {n_cmp} step counts; "
              "the deposit used a DOP853 reference, here the reference is exact)")

        print("2. light-front RK4, electron initially at rest")
        res = [lightfront_rk4(pulse, u_r, S_r, pulse.T, n, A_E) for n in steps]
        report("light-front, at rest: end of pulse", steps, [r[0] for r in res], lo, hi, store)
        report("light-front, at rest: max over trajectory", steps, [r[1] for r in res], lo, hi, store)

        if not args.smoke:
            print("3. controls for the end-point order (light-front RK4, surfing electron)")
            for frac in c["intermediate_endpoints_fraction_of_T"]:
                res = [lightfront_rk4(pulse, u_s, S_s, frac * pulse.T, n, A_E) for n in steps]
                report(f"stop at eta = {frac} T (inside the pulse): end point", steps, [r[0] for r in res], lo, hi, store)
            pn = LaserPulse(a0, c["non_integer_N"], phi)        # non-integer N: control experiment only
            res = [lightfront_rk4(pn, u_s, S_s, pn.T, n, A_E) for n in steps]
            report(f"non-integer N = {c['non_integer_N']}: end of pulse", steps, [r[0] for r in res], lo, hi, store)
            for ph in c["other_cep"]:
                pp = LaserPulse(a0, N, ph)
                res = [lightfront_rk4(pp, u_s, S_s, pp.T, n, A_E) for n in steps]
                report(f"CEP = {ph:.4f}: end of pulse", steps, [r[0] for r in res], lo, hi, store)
            for NN in c["other_N"]:
                pp = LaserPulse(a0, NN, phi)
                res = [lightfront_rk4(pp, u_s, S_s, pp.T, n, A_E) for n in steps]
                report(f"N = {NN}: end of pulse", steps, [r[0] for r in res], lo, hi, store)
            for ae in [0.0] + c["inflated_anomalies"]:
                res = [lightfront_rk4(pulse, u_s, S_s, pulse.T, n, ae) for n in steps]
                report(f"anomaly a_e = {ae}: end of pulse", steps, [r[0] for r in res], lo, hi, store)
                res = [lightfront_rk4(pulse, u_r, S_r, pulse.T, n, ae) for n in steps]
                report(f"anomaly a_e = {ae}, at rest: end of pulse", steps, [r[0] for r in res], lo, hi, store)

        print("4. laboratory-time RK4, surfing electron: end of pulse vs whole trajectory")
        t1 = dep["t1"]
        y0 = np.array([0.0, 0.0, *u_s, *S_s])
        ref = solve_ivp(rhs_labtime, (0.0, t1), y0, method="DOP853", rtol=1e-13, atol=1e-15, args=(pulse,),
                        dense_output=True)
        lab_steps = steps[:4] if args.smoke else steps[:7]
        end_err, traj_err = [], []
        for n in lab_steps:
            y, tr = labtime_rk4(pulse, u_s, S_s, t1, n, ref.sol)
            # exact end state: the pulse is over, gamma and S have returned to their initial values
            eg = abs(y[2] - g0) / g0
            es = float(np.max(np.abs(y[6:10] - S_s))) / np.max(np.abs(S_s))
            end_err.append(max(eg, es))
            traj_err.append(tr)
        report("lab-time, surfing: end of pulse (exact end state)", lab_steps, end_err, lo, hi, store)
        report("lab-time, surfing: max over trajectory (DOP853 ref.)", lab_steps, traj_err, lo, hi, store)
        yr = ref.sol(t1)
        out["labtime_dop853_reference_end_error"] = float(max(abs(yr[2] - g0) / g0,
                                                              np.max(np.abs(yr[6:10] - S_s)) / np.max(np.abs(S_s))))
        print(f"     (the DOP853 laboratory-time reference itself is accurate to "
              f"{out['labtime_dop853_reference_end_error']:.1e} at the end of the pulse)")

        if not args.smoke:
            print("4b. roundoff floor of the laboratory-time scheme: phase formed as t - z vs phase carried as a variable")
            # Isolation test.  In the deposited scheme the field is evaluated at omega (t - z), the difference of
            # two numbers of order t1 ~ 2.6e3.  Here the same RK4 is repeated with the phase eta carried as an
            # eleventh integrated variable, d eta/dt = omega (1 - u_z/gamma), so that the difference is never formed.

            def rhs_phase_variable(t, y):
                g, ux, uy, uz = y[2:6]
                Ex, Ey, Bx, By = fields(pulse, y[10])
                E, B, u4 = (Ex, Ey, 0.0), (Bx, By, 0.0), (g, ux, uy, uz)
                from physics import lorentz_rhs
                return np.concatenate([[ux / g, uz / g], lorentz_rhs(E, B, u4) / g,
                                       bmt_rhs(E, B, u4, y[6:10], A_E) / g, [pulse.omega * (1.0 - uz / g)]])

            floor = {}
            for n in cfg["steps"][-3:]:
                h = t1 / n
                ya = np.array([0.0, 0.0, *u_s, *S_s], dtype=float)          # phase = t - z   (deposit)
                yb = np.array([0.0, 0.0, *u_s, *S_s, 0.0], dtype=float)     # phase integrated
                for k in range(n):
                    t = k * h
                    k1 = rhs_labtime(t, ya, pulse)
                    k2 = rhs_labtime(t + h / 2, ya + h / 2 * k1, pulse)
                    k3 = rhs_labtime(t + h / 2, ya + h / 2 * k2, pulse)
                    k4 = rhs_labtime(t + h, ya + h * k3, pulse)
                    ya = ya + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                    k1 = rhs_phase_variable(t, yb)
                    k2 = rhs_phase_variable(t + h / 2, yb + h / 2 * k1)
                    k3 = rhs_phase_variable(t + h / 2, yb + h / 2 * k2)
                    k4 = rhs_phase_variable(t + h, yb + h * k3)
                    yb = yb + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

                def end_error(y):
                    return float(max(abs(y[2] - g0) / g0, np.max(np.abs(y[6:10] - S_s)) / np.max(np.abs(S_s))))

                floor[n] = dict(phase_as_t_minus_z=end_error(ya), phase_integrated=end_error(yb),
                                final_phase_minus_T=float(yb[10] - pulse.T))
                print(f"   n = {n:5d}: end-of-pulse error with eta = t - z: {floor[n]['phase_as_t_minus_z']:.2e};  "
                      f"with eta integrated: {floor[n]['phase_integrated']:.2e}  (eta(t1) - T = {floor[n]['final_phase_minus_T']:+.1e})",
                      flush=True)
            out["labtime_roundoff_isolation"] = dict(
                per_step_count=floor, eps_times_t1=float(np.finfo(float).eps * t1),
                note="same RK4, same step counts; only the way the phase entering the field is obtained differs")
            print(f"     machine epsilon x t1 = {np.finfo(float).eps * t1:.1e}")

            print("4c. offset test: the same laboratory-time RK4 with t and z both shifted by a constant C")
            # The physics depends on t - z only, so a common offset changes nothing except the size of the two
            # numbers whose difference forms the phase.  If the rounding of that difference limits the accuracy,
            # the floor must grow in proportion to C + t1.
            offs = {}
            for C in cfg.get("offset_test_C", [0.0, 1e4, 1e5, 1e6]):
                row = {}
                for n in cfg["steps"][-3:]:
                    h = t1 / n
                    y = np.array([0.0, C, *u_s, *S_s], dtype=float)
                    for k in range(n):
                        t = C + k * h
                        k1 = rhs_labtime(t, y, pulse)
                        k2 = rhs_labtime(t + h / 2, y + h / 2 * k1, pulse)
                        k3 = rhs_labtime(t + h / 2, y + h / 2 * k2, pulse)
                        k4 = rhs_labtime(t + h, y + h * k3, pulse)
                        y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                    row[n] = float(max(abs(y[2] - g0) / g0, np.max(np.abs(y[6:10] - S_s)) / np.max(np.abs(S_s))))
                offs[C] = dict(errors=row, eps_times_scale=float(np.finfo(float).eps * (C + t1)),
                               ratio_error_to_eps_scale=float(np.median(list(row.values())) / (np.finfo(float).eps * (C + t1))))
                print(f"   C = {C:9.1e}: errors " + " ".join(f"{row[n]:.2e}" for n in row)
                      + f"   eps (C + t1) = {offs[C]['eps_times_scale']:.1e}   median error / [eps (C + t1)] = "
                      f"{offs[C]['ratio_error_to_eps_scale']:.2f}", flush=True)
            out["labtime_offset_test"] = {str(k): v for k, v in offs.items()}

        if not args.smoke:
            print("5. mechanism of the end-point order: error PER COMPONENT at the end of the pulse (electron at rest)")
            print("   e = c4 h^4 + c5 h^5: the transverse component S^1 carries the h^4 term, S^0 = S^3 the h^5 term")
            mech = {}
            comp_steps = [32, 64, 128, 256, 512]
            for NN, ae, label in ((N, 0.0, "integer N, g = 2"), (c["non_integer_N"], 0.0, "non-integer N, g = 2"),
                                  (N, A_E, "integer N, physical anomaly"), (N, 0.3, "integer N, a_e = 0.3")):
                pp = LaserPulse(a0, NN, phi)
                errs = np.array([end_point_error_vector(pp, u_r, S_r, n, ae) for n in comp_steps])
                with np.errstate(divide="ignore", invalid="ignore"):
                    o1 = np.log2(np.abs(errs[:-1, 1] / errs[1:, 1]))
                    o0 = np.log2(np.abs(errs[:-1, 0] / errs[1:, 0]))
                rec = dict(N=NN, a_e=ae, steps=comp_steps, error_S0=errs[:, 0].tolist(), error_S1=errs[:, 1].tolist(),
                           error_S3=errs[:, 3].tolist(), orders_S0=o0.tolist(), orders_S1=o1.tolist())
                if NN != int(NN):
                    # composite-Simpson (Euler-Maclaurin) end-point term of int a' d eta:
                    # -(h^4/2880) [a''''(T) - a''''(0)], with a'''' = f''''c + 6 f''c'' at the pulse edges
                    def a4(eta, NN=NN):
                        return (a0 * np.cos(eta + phi) * (-np.cos(eta / NN) / (2 * NN ** 4))
                                + 6 * a0 * (np.cos(eta / NN) / (2 * NN ** 2)) * (-np.cos(eta + phi)))
                    h0 = pp.T / comp_steps[0]
                    rec["jump_of_fourth_derivative"] = float(a4(pp.T) - a4(0.0))
                    rec["predicted_h4_term_S1_at_first_step_count"] = float(-(h0 ** 4 / 2880.0) * rec["jump_of_fourth_derivative"])
                    rec["ratio_observed_to_predicted"] = float(errs[0, 1] / rec["predicted_h4_term_S1_at_first_step_count"])
                mech[label] = rec
                print(f"   {label:30s} |dS^1|: " + " ".join("%.2e" % abs(x) for x in errs[:, 1])
                      + "   orders " + " ".join("%5.2f" % x for x in o1)
                      + (f"   Euler-Maclaurin end-point term at n={comp_steps[0]}: "
                         f"{rec['predicted_h4_term_S1_at_first_step_count']:+.3e} (observed {errs[0, 1]:+.3e})"
                         if "predicted_h4_term_S1_at_first_step_count" in rec else ""))
                print(f"   {'':30s} |dS^0|: " + " ".join("%.2e" % abs(x) for x in errs[:, 0])
                      + "   orders " + " ".join("%5.2f" % x for x in o0), flush=True)
            out["mechanism"] = mech

        out["results"] = store
        out["roundoff_floor"] = dict(
            lightfront_end=float(min(store["light-front, surfing: end of pulse"]["errors"])),
            labtime_end=float(min(store["lab-time, surfing: end of pulse (exact end state)"]["errors"])))
        print("\nSUMMARY (fitted orders on errors between %.0e and %.0e)" % (lo, hi))
        for k, v in store.items():
            print(f"  {k:58s} {v['fitted_order']}")
        path = paths.save_result("rk4_convergence" + suffix, out)
        with open(os.path.join(paths.RESULTS, "rk4_convergence" + suffix + ".csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["series", "fitted_order", "n_steps", "error", "pairwise_order_to_next"])
            for k, v in store.items():
                po = v["pairwise_orders"] + [""]
                for n, e, p in zip(v["steps"], v["errors"], po):
                    w.writerow([k, v["fitted_order"], n, f"{e:.6e}", p if p == "" else f"{p:.4f}"])
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
