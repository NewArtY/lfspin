#!/usr/bin/env python3
"""Validity of the plane-wave approximation for a focused pulse (Report A, comment 2).

The conservation of kappa = gamma - u_z and the exact cancellation of the net
rotation are properties of the plane-wave model.  Here the coupled Lorentz and BMT
equations are integrated in a focused pulse (three-colour paraxial Gaussian model
with fields derived from Lorenz-gauge potentials; see awr1129a/focused_fields.py)
and compared with the plane-wave solution.

How the two solutions are matched
  - same axes: z = beam axis = propagation direction, x = polarization;
  - same definition of the polarization: pure boost with the instantaneous u;
  - compared at EQUAL LOCAL PHASE eta = t - z of the computed focused trajectory;
  - plane-wave reference R_loc: plane wave with the on-site waveform a_x(eta) of the
    focused field at the electron's INITIAL position (exact transfer operator);
    reference R_nom: the nominal pulse of the article (a0, phi0 at the focus).

Diagnostics
  delta_kappa = max |kappa - kappa_i| / kappa_i
  delta_zeta  = max || zeta_focused - zeta_plane ||          (rad)
  net rotation after the pulse (identically zero in the plane-wave model)
  geometric parameters eps = 1/(k w0), max|x|/w0, |Delta z|/z_R  (diagnostics only:
  they do not by themselves guarantee the accuracy of the spin).

Stages
  1  electron initially at rest at the focus, on axis: waist scan, N = 2 and 8, two beam models
  2  off-axis and out-of-focus initial positions
  3  attribution of the deviation: the focused field is written as the local plane wave
     plus four correction terms (longitudinal field components, transverse variation,
     longitudinal variation, E_x - B_y mismatch) which are switched on one at a time
  4  CEP dependence of the net rotation left by the focused pulse
  5  co- and counter-propagating electrons (gamma0 = 10)
  6  minimum waist for which delta_zeta stays below 1% and 10% of the CEP-induced spread

    python scripts/validate_focused_pulse.py            # ~ 5-10 min
    python scripts/validate_focused_pulse.py --smoke

Outputs: data/results/focused_pulse.json (+ .csv), logs/validate_focused_pulse.log
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, cep  # noqa: E402
from awr1129a import focused_fields as ff  # noqa: E402
from awr1129a import transfer_operator as to  # noqa: E402
from physics import A_E, LaserPulse  # noqa: E402

TWO_PI = 2.0 * np.pi


def angle(a, b):
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def run(cfg, N, w0_lam, mode, r0_spec, u_sp, zeta_i=(0.0, 0.0, 1.0), phi=None, terms=None, nominal=False):
    """One focused trajectory against the plane-wave references.  r0_spec = (x0/w0, y0/w0, z0/z_R).

    ``terms`` selects the corrections added to the local plane wave (None = full model)."""
    w0 = TWO_PI * w0_lam
    phi = cfg["phi"] if phi is None else phi
    zR0 = w0 ** 2 / 2.0
    r0 = (r0_spec[0] * w0, r0_spec[1] * w0, r0_spec[2] * zR0)
    p = ff.FocusedPulse(cfg["a0"], N, phi, w0, mode=mode, terms=terms, r_ref=r0)
    u_i = to.four_velocity(u_sp)
    zeta_i = np.asarray(zeta_i, float) / np.linalg.norm(zeta_i)
    S_i = to.spin_four_vector(u_i, zeta_i)
    r = ff.integrate_focused(p, r0, u_i, S_i, rtol=cfg["rtol"], atol=cfg["atol"], n_out=cfg["n_out"])
    zeta_f = to.rest_frame_polarization(r["u"], r["S"])

    def reference(pw):
        dz, du = 0.0, 0.0
        for k in range(len(r["tau"])):
            uf, (dax, _) = to.volkov(pw, r["eta"][k], u_i)
            Sf = to.transfer_operator_linear(dax, u_i) @ S_i
            dz = max(dz, float(np.linalg.norm(zeta_f[:, k] - to.rest_frame_polarization(uf, Sf))))
            du = max(du, float(np.max(np.abs(uf - r["u"][:, k]))) / uf[0])
        return dz, du

    d_loc, du_loc = reference(ff.LocalPlaneWave(p, r0))
    rec = dict(N=N, w0_over_lambda=w0_lam, mode=mode, eps=1.0 / w0, zR_over_lambda=zR0 / TWO_PI,
               x0_over_w0=r0_spec[0], y0_over_w0=r0_spec[1], z0_over_zR=r0_spec[2],
               kappa_i=float(u_i[0] - u_i[3]),
               delta_kappa=float(np.max(np.abs(r["kappa"] / r["kappa"][0] - 1.0))),
               delta_kappa_final=float(r["kappa"][-1] / r["kappa"][0] - 1.0),
               delta_zeta=d_loc, delta_u_rel=du_loc,
               net_rotation_rad=angle(zeta_f[:, -1], zeta_i),
               final_zeta_change=(zeta_f[:, -1] - zeta_i).tolist(),
               final_momentum_change=float(np.linalg.norm(r["u"][1:, -1] - u_i[1:])),
               final_u_change=(r["u"][:, -1] - u_i).tolist(),
               max_abs_x_over_w0=float(np.max(np.hypot(r["x"] - r0[0], r["y"] - r0[1])) / w0),
               dz_over_zR=float(np.max(np.abs(r["z"] - r0[2])) / zR0),
               left_pulse=r["left_pulse"])
    if nominal:
        d_nom, du_nom = reference(LaserPulse(cfg["a0"], N, phi))
        rec.update(delta_zeta_nominal=d_nom, delta_u_rel_nominal=du_nom)
    return rec


def fit_exponent(w, d):
    w, d = np.asarray(w, float), np.asarray(d, float)
    sel = d > 1e-10
    if sel.sum() < 3:
        return None
    return float(-np.polyfit(np.log(w[sel]), np.log(d[sel]), 1)[0])


def min_waist(w, d, target):
    """Smallest waist of the scan beyond which delta stays below target (log-log interpolation)."""
    w, d = np.asarray(w, float), np.asarray(d, float)
    if np.all(d < target):
        return dict(value=float(w[0]), note="below threshold over the whole scan (<= smallest waist tested)")
    if np.all(d >= target):
        return dict(value=None, note="threshold not reached within the scan")
    i = int(np.max(np.where(d >= target)[0]))
    if i == len(w) - 1:
        return dict(value=None, note="threshold not reached within the scan")
    lw = np.log(w[i]) + (np.log(target) - np.log(d[i])) * (np.log(w[i + 1]) - np.log(w[i])) / (np.log(d[i + 1]) - np.log(d[i]))
    return dict(value=float(np.exp(lw)), note="log-log interpolation between scan points")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("focused_pulse")
    suffix = "_smoke" if args.smoke else ""
    out = dict(config=cfg, smoke=args.smoke)
    rows = []
    rest = [0.0, 0.0, 0.0]

    with paths.Tee("validate_focused_pulse" + suffix):
        # CEP-induced spread of the peak angle in the plane-wave model: the effect of interest
        spread = {}
        for N in cfg["N_list"]:
            e = cep.b_extremes(N)
            spread[N] = float(cep.spread_terms(cfg["a0"], e["b_plus"], e["b_minus"])[2])
        out["cep_spread_rad"] = {str(k): v for k, v in spread.items()}
        print("CEP-induced spread of the peak angle (plane wave): " +
              ", ".join(f"N={N}: {v:.6f} rad = {np.degrees(v):.4f} deg" for N, v in spread.items()))

        # sanity: with no correction term the field is the local plane wave
        s = run(cfg, 2, 5, "isodiffracting", (0.3, 0.2, 0.1), [0.3, -0.4, 1.2], zeta_i=(0.36, 0.48, 0.8), terms=())
        out["plane_wave_limit_check"] = dict(delta_kappa=s["delta_kappa"], delta_zeta=s["delta_zeta"])
        print(f"plane-wave limit of the focused integrator (no correction terms): delta_kappa = {s['delta_kappa']:.1e}, "
              f"delta_zeta = {s['delta_zeta']:.1e}  -> numerical floor of the comparison")
        # sanity: the four correction terms together reproduce the full model
        a_ = run(cfg, 2, 5, "isodiffracting", (0.3, 0.2, 0.1), [0.3, -0.4, 1.2], zeta_i=(0.36, 0.48, 0.8), terms=ff.ALL_TERMS)
        b_ = run(cfg, 2, 5, "isodiffracting", (0.3, 0.2, 0.1), [0.3, -0.4, 1.2], zeta_i=(0.36, 0.48, 0.8))
        out["decomposition_is_exact_check"] = float(max(abs(a_["delta_zeta"] - b_["delta_zeta"]),
                                                        abs(a_["delta_kappa"] - b_["delta_kappa"])))
        print(f"all four correction terms vs the full model: difference {out['decomposition_is_exact_check']:.1e}")

        print("\n1. electron initially at rest at the focus, on axis (spin along z)")
        print("   N  mode            w0/lam   eps^2     delta_kappa  delta_zeta(rad)  /CEP spread  net rot.(rad)  |du|_final  max|x|/w0  dz/zR")
        waists = cfg["w0_over_lambda"][:3] if args.smoke else cfg["w0_over_lambda"]
        scan = {}
        for N in ([2] if args.smoke else cfg["N_list"]):
            for mode in (cfg["modes"][:1] if args.smoke else cfg["modes"]):
                lst = []
                for w in waists:
                    r = run(cfg, N, w, mode, (0.0, 0.0, 0.0), rest)
                    r.update(stage="rest_on_axis_focus", ratio_to_cep_spread=r["delta_zeta"] / spread[N])
                    rows.append(r)
                    lst.append(r)
                    print(f"   {N}  {mode:14s} {w:7.1f}  {r['eps'] ** 2:.2e}  {r['delta_kappa']:.3e}    {r['delta_zeta']:.3e}       "
                          f"{r['ratio_to_cep_spread']:.2e}     {r['net_rotation_rad']:.3e}      {r['final_momentum_change']:.2e}   "
                          f"{r['max_abs_x_over_w0']:.2e}  {r['dz_over_zR']:.1e}", flush=True)
                key = f"N={N}, {mode}"
                scan[key] = dict(
                    exponent_delta_zeta=fit_exponent(waists, [x["delta_zeta"] for x in lst]),
                    exponent_delta_kappa=fit_exponent(waists, [x["delta_kappa"] for x in lst]),
                    exponent_net_rotation=fit_exponent(waists, [x["net_rotation_rad"] for x in lst]),
                    min_waist={str(th): min_waist(waists, [x["delta_zeta"] for x in lst], th * spread[N])
                               for th in cfg["thresholds_fraction_of_cep_spread"]},
                    delta_zeta_times_kw0_squared=[x["delta_zeta"] / x["eps"] ** 2 for x in lst])
                print(f"      scaling with the waist: delta_zeta ~ w0^-{scan[key]['exponent_delta_zeta']:.2f}, "
                      f"delta_kappa ~ w0^-{scan[key]['exponent_delta_kappa']:.2f}; "
                      f"delta_zeta/eps^2 = {scan[key]['delta_zeta_times_kw0_squared'][0]:.3f} ... "
                      f"{scan[key]['delta_zeta_times_kw0_squared'][-1]:.3f}")
        out["rest_on_axis_scan"] = scan
        if args.smoke:
            ok = out["plane_wave_limit_check"]["delta_zeta"] < 1e-9 and rows[0]["delta_zeta"] > rows[2]["delta_zeta"]
            print("smoke test", "PASSED" if ok else "FAILED")
            out["rows"] = rows
            paths.save_result("focused_pulse_smoke", out)
            sys.exit(0 if ok else 1)

        print("\n2. other initial positions (electron initially at rest; equal-waist model; N = 2)")
        print("   position (x0/w0, y0/w0, z0/zR)   w0/lam  delta_kappa  delta_zeta(rad)  /CEP spread  net rot.(rad)  |du|_final")
        pos = {}
        for spec in ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.5, 0.0, 0.5)):
            lst = []
            for w in cfg["w0_over_lambda"]:
                r = run(cfg, 2, w, "equal_waist", spec, rest)
                r.update(stage="rest_other_positions", ratio_to_cep_spread=r["delta_zeta"] / spread[2])
                rows.append(r)
                lst.append(r)
                if w in (5, 10, 20):
                    print(f"   {str(spec):30s} {w:7.1f}  {r['delta_kappa']:.3e}    {r['delta_zeta']:.3e}       "
                          f"{r['ratio_to_cep_spread']:.2e}     {r['net_rotation_rad']:.3e}      {r['final_momentum_change']:.2e}", flush=True)
            pos[str(spec)] = dict(
                exponent_delta_zeta=fit_exponent(cfg["w0_over_lambda"], [x["delta_zeta"] for x in lst]),
                min_waist={str(th): min_waist(cfg["w0_over_lambda"], [x["delta_zeta"] for x in lst], th * spread[2])
                           for th in cfg["thresholds_fraction_of_cep_spread"]},
                gouy_cep_shift_rad=float(np.arctan(spec[2])),
                local_amplitude_factor=float(np.exp(-(spec[0] ** 2 + spec[1] ** 2)) / np.sqrt(1 + spec[2] ** 2)))
            print(f"      {str(spec):30s}: delta_zeta ~ w0^-{pos[str(spec)]['exponent_delta_zeta']:.2f}; "
                  f"local CEP shift (Gouy) {pos[str(spec)]['gouy_cep_shift_rad']:.3f} rad, "
                  f"local amplitude factor {pos[str(spec)]['local_amplitude_factor']:.3f}")
        out["other_positions"] = pos

        print("\n3. attribution of the deviation: local plane wave + ONE correction term at a time (N = 2)")
        print("   (single-term fields are not Maxwell consistent; they only show which term of the focused field acts)")
        variants = {"full model (all terms)": None,
                    "longitudinal field components (E_z, B_z) only": ("longitudinal",),
                    "transverse variation of the field only": ("transverse_variation",),
                    "longitudinal variation of the field only": ("longitudinal_variation",),
                    "E_x - B_y mismatch only": ("mismatch",)}
        attr = {}
        for spec, label in (((0.0, 0.0, 0.0), "on axis at focus"), ((0.5, 0.0, 0.0), "x0 = 0.5 w0"),
                            ((0.0, 0.5, 0.0), "y0 = 0.5 w0"), ((0.0, 0.0, 0.5), "z0 = 0.5 z_R")):
            for w in cfg["attribution_w0_over_lambda"]:
                print(f"   {label}, w0 = {w} lambda")
                recs = {}
                for vname, tm in variants.items():
                    r = run(cfg, 2, w, "isodiffracting" if (spec[0] == 0 and spec[1] == 0) else "equal_waist", spec, rest,
                            terms=tm)
                    recs[vname] = r
                    attr[f"{label}, w0={w}, {vname}"] = dict(
                        delta_kappa=r["delta_kappa"], delta_kappa_final=r["delta_kappa_final"], delta_zeta=r["delta_zeta"],
                        net_rotation_rad=r["net_rotation_rad"], final_zeta_change=r["final_zeta_change"],
                        final_u_change=r["final_u_change"])
                    print(f"      {vname:50s} delta_kappa {r['delta_kappa']:.3e}  delta_zeta {r['delta_zeta']:.3e}  "
                          f"net rotation {r['net_rotation_rad']:.3e}", flush=True)
                # additivity: the single-term end states should add up to the full one at leading order
                full = np.array(recs["full model (all terms)"]["final_zeta_change"])
                ssum = sum(np.array(v["final_zeta_change"]) for k, v in recs.items() if not k.startswith("full"))
                dk_full = recs["full model (all terms)"]["delta_kappa_final"]
                dk_sum = sum(v["delta_kappa_final"] for k, v in recs.items() if not k.startswith("full"))
                add = dict(final_zeta_change_full=full.tolist(), final_zeta_change_sum_of_terms=ssum.tolist(),
                           relative_additivity_defect_zeta=float(np.linalg.norm(full - ssum) / max(np.linalg.norm(full), 1e-300)),
                           delta_kappa_final_full=dk_full, delta_kappa_final_sum_of_terms=dk_sum)
                attr[f"{label}, w0={w}, additivity"] = add
                print(f"      additivity of the end state: |full - sum of terms| / |full| = "
                      f"{add['relative_additivity_defect_zeta']:.2e};  final delta_kappa: full {dk_full:+.3e}, sum {dk_sum:+.3e}")
        out["attribution"] = attr

        print("\n4. CEP dependence of the net rotation left by the focused pulse (rest, on axis, focus; N = 2)")
        c = cfg["cep_scan"]
        cepdep = {}
        for w in c["w0_over_lambda"]:
            phis = np.arange(c["n_phi"]) * TWO_PI / c["n_phi"]
            signed, dkap = [], []
            for ph in phis:
                w0 = TWO_PI * w
                p = ff.FocusedPulse(cfg["a0"], c["N"], ph, w0)
                u_i = to.four_velocity(rest)
                S_i = to.spin_four_vector(u_i, [0.0, 0.0, 1.0])
                r = ff.integrate_focused(p, (0.0, 0.0, 0.0), u_i, S_i, rtol=cfg["rtol"], atol=cfg["atol"], n_out=200)
                z = to.rest_frame_polarization(r["u"][:, -1], r["S"][:, -1])
                signed.append(float(np.arctan2(-z[0], z[2])))
                dkap.append(float(r["kappa"][-1] / r["kappa"][0] - 1.0))
            signed = np.array(signed)
            cepdep[str(w)] = dict(phi=phis.tolist(), net_Sigma_rad=signed.tolist(), delta_kappa_final=dkap,
                                  max_abs_rad=float(np.max(np.abs(signed))), mean_rad=float(signed.mean()),
                                  peak_to_peak_rad=float(np.ptp(signed)),
                                  max_abs_times_kw0_squared=float(np.max(np.abs(signed)) * (TWO_PI * w) ** 2),
                                  max_abs_over_cep_spread=float(np.max(np.abs(signed)) / spread[c["N"]]))
            print(f"   w0 = {w:5.1f} lambda: net Sigma over {c['n_phi']} CEP values: max |.| = {cepdep[str(w)]['max_abs_rad']:.3e} rad "
                  f"({np.degrees(cepdep[str(w)]['max_abs_rad']):.2e} deg), mean {cepdep[str(w)]['mean_rad']:+.2e}, "
                  f"peak-to-peak {cepdep[str(w)]['peak_to_peak_rad']:.3e};  max|.| (k w0)^2 = {cepdep[str(w)]['max_abs_times_kw0_squared']:.4f}")
        out["net_rotation_vs_cep"] = cepdep

        print("\n5. relativistic electrons on the axis (isodiffracting; N = 2; reference = nominal plane wave of the article)")
        g0 = cfg["surfing_gamma0"]
        uz = np.sqrt(g0 ** 2 - 1.0)
        rel = {}
        for label, usp in (("co-propagating, gamma0 = 10", [0.0, 0.0, uz]), ("counter-propagating, gamma0 = 10", [0.0, 0.0, -uz])):
            kappa = g0 - usp[2]
            # distance travelled inside the pulse in the plane-wave model: int u_z d eta / kappa
            L = usp[2] / kappa * TWO_PI * 2 * (1.0 + 0.0)            # leading estimate, |L| in units of 1/k
            lst = []
            print(f"   {label}: kappa = {kappa:.4f}, path inside the pulse ~ {abs(L) / TWO_PI:.1f} lambda; "
                  "started so that the focus is reached at mid-pulse")
            for w in cfg["surfing_w0_over_lambda"]:
                zR = (TWO_PI * w) ** 2 / 2.0
                r = run(cfg, 2, w, "isodiffracting", (0.0, 0.0, -0.5 * L / zR), usp, nominal=True)
                r.update(stage=label, path_over_zR=abs(L) / zR,
                         ratio_to_cep_spread=r["delta_zeta_nominal"] / spread[2])
                rows.append(r)
                lst.append(r)
                print(f"      w0 = {w:6.1f} lam  path/zR = {r['path_over_zR']:.3e}  delta_kappa {r['delta_kappa']:.3e}  "
                      f"delta_zeta vs nominal {r['delta_zeta_nominal']:.3e}  vs local {r['delta_zeta']:.3e}  "
                      f"net rotation {r['net_rotation_rad']:.3e}", flush=True)
            rel[label] = dict(kappa=float(kappa), path_over_lambda=float(abs(L) / TWO_PI),
                              exponent_delta_zeta_nominal=fit_exponent(cfg["surfing_w0_over_lambda"],
                                                                       [x["delta_zeta_nominal"] for x in lst]),
                              min_waist={str(th): min_waist(cfg["surfing_w0_over_lambda"],
                                                            [x["delta_zeta_nominal"] for x in lst], th * spread[2])
                                         for th in cfg["thresholds_fraction_of_cep_spread"]})
        out["relativistic"] = rel

        print("\n6. minimum waist for delta_zeta below a fraction of the CEP-induced spread")
        for key, v in scan.items():
            print(f"   rest, on axis, focus, {key}: " + "; ".join(
                f"{float(th):.0%}: {mw['value'] if mw['value'] is None else round(mw['value'], 2)} lambda ({mw['note']})"
                for th, mw in v["min_waist"].items()))
        for key, v in pos.items():
            print(f"   rest, position {key}: " + "; ".join(
                f"{float(th):.0%}: {mw['value'] if mw['value'] is None else round(mw['value'], 2)} lambda"
                for th, mw in v["min_waist"].items()))
        for key, v in rel.items():
            print(f"   {key}: " + "; ".join(
                f"{float(th):.0%}: {mw['value'] if mw['value'] is None else round(mw['value'], 1)} lambda ({mw['note']})"
                for th, mw in v["min_waist"].items()))

        out["rows"] = rows
        path = paths.save_result("focused_pulse", out)
        cols = ["stage", "N", "mode", "w0_over_lambda", "eps", "zR_over_lambda", "x0_over_w0", "y0_over_w0", "z0_over_zR",
                "kappa_i", "delta_kappa", "delta_kappa_final", "delta_zeta", "delta_zeta_nominal", "ratio_to_cep_spread",
                "net_rotation_rad", "final_momentum_change", "max_abs_x_over_w0", "dz_over_zR", "path_over_zR"]
        with open(os.path.join(paths.RESULTS, "focused_pulse.csv"), "w", newline="", encoding="utf-8") as f:
            w_ = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w_.writeheader()
            w_.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT), "and data/results/focused_pulse.csv")


if __name__ == "__main__":
    main()
