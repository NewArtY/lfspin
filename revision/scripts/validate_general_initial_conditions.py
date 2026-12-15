#!/usr/bin/env python3
"""Validation of the spin transfer operator for general initial momentum and spin.

Report A, comment 1: is Sigma = 2 arctan(a_x/2) + a_e a_x restricted to an electron
initially at rest with its spin along the propagation axis?

The closed operator U = Lambda_0 exp(a_e Delta a_x K_1) (linear polarization) and
the single-angle formula valid for u_y,i = 0 are compared with a direct
integration of the coupled Lorentz and BMT equations in proper time (12
equations, no analytical input) and, independently, with the light-front
integration of the spin along the algebraic orbit.

Error metrics (maxima over the output grid of the direct solution):
  rel_S     max_mu |S_direct - U S_i| / max(1, max |S_direct|)
  rel_u     max_mu |u_direct - Lambda_0 u_i| / max gamma
  d_zeta    || zeta_direct - zeta_formula ||_2     (rest-frame polarization, rad)
  d_Sigma   | Sigma_formula - angle extracted from zeta_direct |   (u_y,i = 0 only)

Stages
  1  7 initial momenta x 4 initial spins x N = 2, 8 (physical anomaly)
  2  inflated anomalies; initial condition imposed inside the pulse
  3  special case: the operator against the closed form of the article
  4  single-angle formula: where it holds and where it fails (u_y,i != 0)
  5  constraints S.u = 0, S.S = -1 and the initial condition U = 1
  6  elliptical polarization: factorization Lambda_0 V and kappa independence of V

    python scripts/validate_general_initial_conditions.py           # ~ 1-2 min
    python scripts/validate_general_initial_conditions.py --smoke   # 3 cases

Outputs: data/results/general_initial_conditions.json (+ .csv), logs/validate_general_initial_conditions.log
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a import transfer_operator as to  # noqa: E402
from physics import LaserPulse, closed_form_spin_linear, sigma_closed_form  # noqa: E402


def signed_angle_about_y(zeta_i, zeta):
    """Sigma such that zeta = R_y(-Sigma) zeta_i, from the components in the x-z plane (unwrapped)."""
    cross_y = zeta_i[2] * zeta[0] - zeta_i[0] * zeta[2]          # (zeta_i x zeta)_y
    dot = zeta_i[0] * zeta[0] + zeta_i[2] * zeta[2]
    return -np.unwrap(np.arctan2(cross_y, dot))


def angle_between(a, b):
    """Angle between two 3-vectors, well conditioned near 0 (unlike arccos of the dot product)."""
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def compare(pulse, u_sp, zeta_i, a_e, cfg, eta_i=0.0, integrator="proper_time"):
    u_i = to.four_velocity(u_sp)
    zeta_i = np.asarray(zeta_i, float) / np.linalg.norm(zeta_i)
    S_i = to.spin_four_vector(u_i, zeta_i)
    integ = to.integrate_proper_time if integrator == "proper_time" else to.integrate_light_front
    eta, u, S = integ(pulse, u_i, S_i, eta_i, pulse.T, a_e=a_e, n_out=cfg["n_out"],
                      rtol=cfg["rtol"], atol=cfg["atol"])
    Sf = np.empty_like(S)
    uf = np.empty_like(u)
    dax = np.empty(len(eta))
    for k, e in enumerate(eta):
        uf[:, k], (dax[k], _) = to.volkov(pulse, e, u_i, eta_i)
        Sf[:, k] = to.transfer_operator_linear(dax[k], u_i, a_e) @ S_i
    zeta_d = to.rest_frame_polarization(u, S)
    zeta_f = to.rest_frame_polarization(uf, Sf)
    Su = Sf[0] * uf[0] - np.sum(Sf[1:] * uf[1:], axis=0)
    SS = Sf[0] ** 2 - np.sum(Sf[1:] ** 2, axis=0)
    rec = dict(
        kappa=float(u_i[0] - u_i[3]), gamma_i=float(u_i[0]), gamma_max=float(u[0].max()),
        rel_S=float(np.max(np.abs(Sf - S)) / max(1.0, np.max(np.abs(S)))),
        rel_u=float(np.max(np.abs(uf - u)) / np.max(u[0])),
        d_zeta=float(np.max(np.linalg.norm(zeta_d - zeta_f, axis=0))),
        formula_max_abs_S_dot_u=float(np.max(np.abs(Su))), formula_max_abs_SS_plus_1=float(np.max(np.abs(SS + 1.0))),
        net_rotation_direct_rad=float(angle_between(zeta_d[:, -1], zeta_i)),
        max_excursion_rad=float(np.max([angle_between(zeta_f[:, k], zeta_i) for k in range(zeta_f.shape[1])])))
    if abs(u_sp[1]) == 0.0:                       # single-angle formula applies
        sig = to.sigma_in_plane(dax, u_i, a_e)
        zeta_1 = np.array([to.rotation_y(-s) @ zeta_i for s in sig]).T
        rec["d_zeta_single_angle"] = float(np.max(np.linalg.norm(zeta_d - zeta_1, axis=0)))
        rec["max_abs_zeta_y_change"] = float(np.max(np.abs(zeta_d[1] - zeta_i[1])))
        if np.hypot(zeta_i[0], zeta_i[2]) > 1e-12:
            rec["d_Sigma"] = float(np.max(np.abs(signed_angle_about_y(zeta_i, zeta_d) - sig)))
        rec["Sigma_max_rad"] = float(np.max(np.abs(sig)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("general_initial_conditions")
    A_E = cfg["anomalies"]["physical"]
    rows, out = [], dict(config=cfg, smoke=args.smoke)
    name = "validate_general_initial_conditions" + ("_smoke" if args.smoke else "")

    with paths.Tee(name):
        momenta = cfg["momenta"]
        spins = cfg["spins"]
        if args.smoke:
            momenta = {k: momenta[k] for k in ("at rest", "generic")}
            spins = {k: spins[k] for k in ("z", "generic")}
            cfg = dict(cfg, N_list=[2], n_out=300)

        print("1. initial momenta x initial spins (physical anomaly); direct = full proper-time system")
        for N in cfg["N_list"]:
            pulse = LaserPulse(cfg["a0"], N, cfg["phi"])
            for mname, u_sp in momenta.items():
                for sname, z in spins.items():
                    r = compare(pulse, u_sp, z, A_E, cfg)
                    r.update(stage="grid", N=N, momentum=mname, spin=sname, a_e=A_E, eta_i=0.0,
                             integrator="proper_time")
                    rows.append(r)
                    print(f"  N={N} {mname:34s} spin {sname:8s} kappa={r['kappa']:8.4f} rel_S={r['rel_S']:.1e} "
                          f"rel_u={r['rel_u']:.1e} d_zeta={r['d_zeta']:.1e}"
                          + (f" d_Sigma={r['d_Sigma']:.1e}" if "d_Sigma" in r else ""), flush=True)
        if args.smoke:
            ok = max(r["rel_S"] for r in rows) < 1e-9 and max(r["d_zeta"] for r in rows) < 1e-9
            print("smoke test", "PASSED" if ok else "FAILED")
            out["rows"] = rows
            paths.save_result("general_initial_conditions_smoke", out)
            sys.exit(0 if ok else 1)

        print("1b. the same grid with the independent light-front integrator (N = 2)")
        pulse = LaserPulse(cfg["a0"], 2, cfg["phi"])
        for mname, u_sp in momenta.items():
            r = compare(pulse, u_sp, spins["generic"], A_E, cfg, integrator="light_front")
            r.update(stage="grid_lightfront", N=2, momentum=mname, spin="generic", a_e=A_E, eta_i=0.0,
                     integrator="light_front")
            rows.append(r)
            print(f"  {mname:34s} rel_S={r['rel_S']:.1e} d_zeta={r['d_zeta']:.1e}", flush=True)

        print("2. inflated anomalies and an initial condition imposed inside the pulse")
        for aname, a_e in cfg["anomalies"].items():
            for mname in ("at rest", "oblique in-plane", "generic"):
                for eta_frac in (0.0, cfg["inside_pulse_start_fraction"]):
                    r = compare(pulse, momenta[mname], spins["generic"], a_e, cfg, eta_i=eta_frac * pulse.T)
                    r.update(stage="anomaly_and_start", N=2, momentum=mname, spin="generic", a_e=a_e,
                             eta_i=eta_frac * pulse.T, integrator="proper_time")
                    rows.append(r)
                    print(f"  a_e={a_e:<14} {mname:18s} eta_i={eta_frac:.2f} T  rel_S={r['rel_S']:.1e} "
                          f"d_zeta={r['d_zeta']:.1e}", flush=True)

        print("3. special case: operator vs the closed form of the article (rest, spin along z)")
        eta = np.linspace(0.0, pulse.T, 4001)
        ax, _ = pulse.a(eta)
        u_rest = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_rest, [0.0, 0.0, 1.0])
        special = {}
        for aname, a_e in cfg["anomalies"].items():
            S_op = np.array([to.transfer_operator_linear(a, u_rest, a_e) @ S_i for a in ax]).T
            special[aname] = dict(
                max_abs_S_operator_minus_closed_form=float(np.max(np.abs(S_op - closed_form_spin_linear(ax, a_e)))),
                max_abs_Sigma_single_angle_minus_article=float(
                    np.max(np.abs(to.sigma_in_plane(ax, u_rest, a_e) - sigma_closed_form(ax, a_e)))))
            print(f"  a_e {aname:14s}: {special[aname]}")
        out["special_case"] = special
        out["initial_condition_U_minus_identity"] = float(
            np.max(np.abs(to.transfer_operator_linear(0.0, to.four_velocity(momenta["generic"]), A_E) - np.eye(4))))

        print("4. single-angle formula applied where it does NOT hold (u_y,i != 0)")
        fail = {}
        for mname in ("transverse out-of-plane, u_y=0.5", "generic"):
            u_i = to.four_velocity(momenta[mname])
            z = np.asarray(spins["generic"], float) / np.linalg.norm(spins["generic"])
            S_i = to.spin_four_vector(u_i, z)
            e, u, S = to.integrate_proper_time(pulse, u_i, S_i, 0.0, pulse.T, a_e=A_E, n_out=cfg["n_out"],
                                               rtol=cfg["rtol"], atol=cfg["atol"])
            dax = np.array([to.volkov(pulse, x, u_i)[1][0] for x in e])
            zeta_d = to.rest_frame_polarization(u, S)
            zeta_1 = np.array([to.rotation_y(-s) @ z for s in to.sigma_in_plane(dax, u_i, A_E)]).T
            fail[mname] = float(np.max(np.linalg.norm(zeta_d - zeta_1, axis=0)))
            print(f"  {mname:34s}: error of the single-angle form = {fail[mname]:.3e} rad "
                  f"(the full operator is accurate to {max(r['d_zeta'] for r in rows if r['momentum'] == mname):.1e})")
        out["single_angle_error_when_uy_nonzero_rad"] = fail

        print("6. elliptical polarization: S = Lambda_0 V S_i and kappa independence of the net rotation V(T)")
        c = cfg["elliptical"]
        pe = LaserPulse(cfg["a0"], c["N"], cfg["phi"], pol="elliptical", delta=c["delta"])
        ell = {}
        for mname, u_sp in cfg["momenta"].items():
            u_i = to.four_velocity(u_sp)
            z = np.asarray(spins["generic"], float) / np.linalg.norm(spins["generic"])
            S_i = to.spin_four_vector(u_i, z)
            e, u, S = to.integrate_proper_time(pe, u_i, S_i, 0.0, pe.T, a_e=c["a_e"], n_out=400,
                                               rtol=cfg["rtol"], atol=cfg["atol"])
            V = to.integrate_anomalous_rotation(pe, u_i, 0.0, pe.T, a_e=c["a_e"])
            # after the pulse Lambda_0 = 1, so S(T) = V S_i.  The rotation angle is taken from the
            # equation written in the rest frame of u_i, where it is well conditioned.
            R, angle, axis = to.integrate_rotation_rest_frame(pe, u_i, 0.0, pe.T, a_e=c["a_e"])
            b1, b2, n_rest = to.rest_frame_axes(u_i)
            ell[mname] = dict(kappa=float(u_i[0] - u_i[3]),
                              max_abs_S_final_direct_minus_V_S=float(np.max(np.abs(S[:, -1] - V @ S_i))
                                                                     / max(1.0, np.max(np.abs(S_i)))),
                              rotation_angle_V_rad=angle,
                              axis_dot_propagation_direction_in_rest_frame=float(axis @ n_rest),
                              triad=to.triad_defect(u_i))
            print(f"  {mname:34s} kappa={ell[mname]['kappa']:8.4f}  |S(T) - V S_i| = "
                  f"{ell[mname]['max_abs_S_final_direct_minus_V_S']:.1e}  angle of V = {angle:.13e} rad  "
                  f"axis.n_R = {ell[mname]['axis_dot_propagation_direction_in_rest_frame']:+.9f}", flush=True)
        angles = [v["rotation_angle_V_rad"] for v in ell.values()]
        triad_max = max(abs(x) for v in ell.values() for k, x in v["triad"].items() if k != "b1_cross_b2_dot_n")
        out["elliptical"] = dict(cases=ell, leading_holonomy_rad=float(0.5 * c["a_e"] ** 2 * abs(pe.signed_area())),
                                 rotation_angle_spread_over_momenta_rad=float(max(angles) - min(angles)),
                                 rotation_angle_relative_spread=float((max(angles) - min(angles)) / np.mean(angles)),
                                 max_triad_defect=float(triad_max),
                                 b1_cross_b2_dot_n=[v["triad"]["b1_cross_b2_dot_n"] for v in ell.values()])
        print(f"  spread of the rotation angle over the {len(angles)} initial momenta: "
              f"{out['elliptical']['rotation_angle_spread_over_momenta_rad']:.2e} rad "
              f"(relative {out['elliptical']['rotation_angle_relative_spread']:.1e}); "
              f"leading holonomy {out['elliptical']['leading_holonomy_rad']:.6e} rad")
        print(f"  (b1, b2, n_R) orthonormal to {triad_max:.1e} for every initial momentum; "
              f"(b1 x b2).n_R = {out['elliptical']['b1_cross_b2_dot_n'][0]:+.12f}")

        grid = [r for r in rows]
        out["summary"] = dict(
            n_cases=len(rows),
            max_rel_S=max(r["rel_S"] for r in grid), max_rel_u=max(r["rel_u"] for r in grid),
            max_d_zeta_rad=max(r["d_zeta"] for r in grid),
            max_d_Sigma_rad=max(r["d_Sigma"] for r in grid if "d_Sigma" in r),
            max_d_zeta_single_angle_rad=max(r["d_zeta_single_angle"] for r in grid if "d_zeta_single_angle" in r),
            max_abs_zeta_y_change_in_plane=max(r["max_abs_zeta_y_change"] for r in grid
                                               if "max_abs_zeta_y_change" in r),
            max_formula_abs_S_dot_u=max(r["formula_max_abs_S_dot_u"] for r in grid),
            max_formula_abs_SS_plus_1=max(r["formula_max_abs_SS_plus_1"] for r in grid),
            max_net_rotation_after_pulse_started_before_pulse_rad=max(r["net_rotation_direct_rad"] for r in grid
                                                 if r["eta_i"] == 0.0),
            n_cases_started_before_pulse=sum(1 for r in grid if r["eta_i"] == 0.0),
            n_cases_started_inside_pulse=sum(1 for r in grid if r["eta_i"] != 0.0),
            max_d_zeta_started_inside_pulse_rad=max((r["d_zeta"] for r in grid if r["eta_i"] != 0.0),
                                                    default=None),
            min_net_rotation_started_inside_pulse_rad=min((r["net_rotation_direct_rad"] for r in grid
                                                           if r["eta_i"] != 0.0), default=None),
            max_net_rotation_started_inside_pulse_rad=max((r["net_rotation_direct_rad"] for r in grid
                                                           if r["eta_i"] != 0.0), default=None),
            note_started_inside_pulse=("runs with eta_i > 0 start inside the pulse (Delta A != 0 at the end); "
                                       "their final rotation is nonzero and is compared with the transfer "
                                       "operator at the corresponding increment, not with zero"),
            initial_condition_U_minus_identity=out["initial_condition_U_minus_identity"])
        print("5. constraints, initial condition and SUMMARY")
        for k, v in out["summary"].items():
            print(f"  {k}: {v}")

        out["rows"] = rows
        path = paths.save_result("general_initial_conditions", out)
        cols = ["stage", "N", "momentum", "spin", "a_e", "eta_i", "integrator", "kappa", "gamma_i", "gamma_max",
                "rel_S", "rel_u", "d_zeta", "d_Sigma", "d_zeta_single_angle", "max_abs_zeta_y_change",
                "Sigma_max_rad", "max_excursion_rad", "net_rotation_direct_rad",
                "formula_max_abs_S_dot_u", "formula_max_abs_SS_plus_1"]
        with open(os.path.join(paths.RESULTS, "general_initial_conditions.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
