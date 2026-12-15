#!/usr/bin/env python3
"""Accumulated radiation reaction for the pulses of the article (Report B, comment 3).

A small chi_e does not by itself bound the ACCUMULATED effect of radiation, so it
is estimated separately, within classical electrodynamics, from the
Landau-Lifshitz (LL) equation.

Stages
  1  int |a'|^2 d eta for N = 2, 8 over the CEP, with the closed form
     a0^2 T (3 N^2 + 1)/(16 N^2) for the cos^2 envelope (N >= 2)
  2  verification of the adopted formula
         kappa(eta) = kappa_0 / (1 + sigma kappa_0 int_0^eta |a'|^2),   sigma = (2/3) alpha epsilon_L,
     against a direct numerical integration of the full LL equation (no use of the
     closed form), at artificially inflated sigma where the effect is resolvable
  3  physical numbers at lambda_L = 800 nm: relative change of kappa, radiated energy,
     mean number of scattered photons (2/3) alpha int |a'|^2 d eta, residual momentum
  4  net spin rotation after the pulse within LL orbit + BMT transport: fitted as
     c1 sigma + c2 sigma^2 at inflated sigma and evaluated at the physical sigma
     (radiative polarization NOT included)
  5  amplitude dependence, a0 = 0.42 ... 100 (validity of the extension of the
     CEP-spread analysis to large amplitudes)

    python scripts/estimate_radiation_reaction.py           # ~ 1 min
    python scripts/estimate_radiation_reaction.py --smoke

Outputs: data/results/radiation_reaction.json, logs/estimate_radiation_reaction.log
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, units  # noqa: E402
from awr1129a import radiation as rad  # noqa: E402
from awr1129a import transfer_operator as to  # noqa: E402
from physics import LaserPulse  # noqa: E402


def net_rotation(u, S, zeta_i):
    zeta = to.rest_frame_polarization(u, S)
    return float(np.arctan2(np.linalg.norm(np.cross(zeta, zeta_i)), zeta @ zeta_i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("physical_parameters")
    rr = cfg["radiation_reaction"]
    lam, a0 = cfg["wavelength_nm"] * 1e-9, cfg["a0"]
    sc = units.laser_scales(lam, a0)
    sigma, eps = sc["radiation_reaction_prefactor"], sc["epsilon_L"]
    g0 = cfg["surfing_gamma0"]
    out = dict(config=cfg, sigma_physical=sigma, epsilon_L=eps, smoke=args.smoke)
    name = "estimate_radiation_reaction" + ("_smoke" if args.smoke else "")

    with paths.Tee(name):
        print(f"sigma = (2/3) alpha epsilon_L = {sigma:.6e}  "
              f"[= (2/3) r_e omega_L / c = {sc['radiation_reaction_prefactor_from_r_e']:.6e}]")

        print("\n1. int |a'|^2 d eta")
        integ = {}
        for N in cfg["N_list"]:
            vals = []
            for phi in np.linspace(0.0, np.pi, 13):
                I, err = rad.rr_integral(LaserPulse(a0, N, phi))
                vals.append(I)
            closed = a0 ** 2 * 2 * np.pi * N * (3 * N ** 2 + 1) / (16 * N ** 2)
            integ[N] = dict(min_over_cep=float(min(vals)), max_over_cep=float(max(vals)), closed_form=float(closed),
                            max_abs_deviation_from_closed_form=float(max(abs(v - closed) for v in vals)),
                            quadrature_self_consistency=float(err))
            print(f"  N={N}: [{min(vals):.12f}, {max(vals):.12f}] over CEP; closed form {closed:.12f}; "
                  f"max deviation {integ[N]['max_abs_deviation_from_closed_form']:.1e}")
        out["integral_da2"] = integ

        print("\n2. closed form for kappa against direct integration of the Landau-Lifshitz equation")
        p2 = LaserPulse(a0, 2, 0.7)
        cases = {"electron initially at rest": [0.0, 0.0, 0.0],
                 "co-propagating, gamma0 = 10": [0.0, 0.0, np.sqrt(g0 ** 2 - 1.0)],
                 "counter-propagating, gamma0 = 10": [0.0, 0.0, -np.sqrt(g0 ** 2 - 1.0)],
                 "generic (0.3, -0.4, 1.2)": [0.3, -0.4, 1.2]}
        if args.smoke:
            cases = {k: cases[k] for k in list(cases)[:1]}
        verif, slopes = {}, {}
        zeta_i = np.array([0.0, 0.0, 1.0])
        for cname, usp in cases.items():
            u_i = to.four_velocity(usp)
            S_i = to.spin_four_vector(u_i, zeta_i)
            rows = []
            for s in (rr["inflated_sigma"][:1] if args.smoke else rr["inflated_sigma"]):
                r = rad.integrate_landau_lifshitz(p2, u_i, S_i, s)
                kc = rad.kappa_landau_lifshitz(u_i[0] - u_i[3], s, r["integral"])
                rows.append(dict(sigma=s, max_rel_dev_kappa=float(np.max(np.abs(r["kappa"] / kc - 1.0))),
                                 dkappa_over_kappa=float(r["kappa"][-1] / r["kappa"][0] - 1.0),
                                 net_rotation_rad=net_rotation(r["u"][:, -1], r["S"][:, -1], zeta_i),
                                 final_du=(r["u"][:, -1] - u_i).tolist(),
                                 mass_shell_defect=r["mass_shell_defect"], S_dot_u_defect=r["S_dot_u_defect"]))
                print(f"  {cname:34s} sigma={s:.0e}: max|kappa_num/kappa_closed - 1| = {rows[-1]['max_rel_dev_kappa']:.1e}, "
                      f"dkappa/kappa = {rows[-1]['dkappa_over_kappa']:+.4e}, net rotation = {rows[-1]['net_rotation_rad']:.4e} rad")
            verif[cname] = rows
            slopes[cname] = rows[-1]["net_rotation_rad"] / rows[-1]["sigma"]
        out["ll_verification"] = verif
        out["max_rel_dev_kappa_closed_form"] = max(r["max_rel_dev_kappa"] for rows in verif.values() for r in rows)
        print(f"  worst deviation of the closed form from the numerical LL solution: "
              f"{out['max_rel_dev_kappa_closed_form']:.1e}")
        if args.smoke:
            ok = out["max_rel_dev_kappa_closed_form"] < 1e-9
            print("smoke test", "PASSED" if ok else "FAILED")
            paths.save_result("radiation_reaction_smoke", out)
            sys.exit(0 if ok else 1)

        print("\n3. physical numbers (lambda_L = 800 nm)")
        phys = {}
        for N in cfg["N_list"]:
            I = integ[N]["closed_form"]
            for cname, usp in cases.items():
                k0 = to.four_velocity(usp)[0] - to.four_velocity(usp)[3]
                R = sigma * k0 * I
                phys[f"N={N}, {cname}"] = dict(kappa0=float(k0), R=float(R),
                                               relative_change_of_kappa=float(-R / (1.0 + R)))
            phys[f"N={N}, photons"] = dict(mean_number_of_scattered_photons=float(2.0 / 3.0 * units.ALPHA * I),
                                           radiated_energy_over_mc2_rest=float(sigma * I),
                                           radiated_energy_eV_rest=float(sigma * I * units.MC2_EV),
                                           single_photon_recoil_scale=float(eps))
            print(f"  N={N}: R = sigma kappa0 int|a'|^2: " + ", ".join(
                f"{c.split(',')[0]} {phys[f'N={N}, {c}']['R']:.3e}" for c in cases))
            print(f"        mean number of scattered photons (2/3) alpha int|a'|^2 = "
                  f"{phys[f'N={N}, photons']['mean_number_of_scattered_photons']:.4e}; "
                  f"radiated energy {phys[f'N={N}, photons']['radiated_energy_eV_rest']:.3e} eV "
                  f"(photon energy {sc['photon_energy_eV']:.3f} eV)")
        out["physical"] = phys

        print("\n4. net rotation after the pulse within LL orbit + BMT transport: Sigma_net = c1 sigma + c2 sigma^2")
        lin = {}
        fit_sigmas = np.array(rr["fit_sigma"])
        design = np.vstack([fit_sigmas, fit_sigmas ** 2]).T
        for N in cfg["N_list"]:
            for phi in rr["phi_list"]:
                p = LaserPulse(a0, N, phi)
                u_i = to.four_velocity([0.0, 0.0, 0.0])
                S_i = to.spin_four_vector(u_i, zeta_i)
                signed = []
                for s in fit_sigmas:
                    r = rad.integrate_landau_lifshitz(p, u_i, S_i, float(s), rtol=1e-13, atol=1e-15)
                    zeta = to.rest_frame_polarization(r["u"][:, -1], r["S"][:, -1])
                    signed.append(float(np.arctan2(-zeta[0], zeta[2])))        # zeta = (-sin Sigma, 0, cos Sigma)
                (c1, c2), *_ = np.linalg.lstsq(design, np.array(signed), rcond=None)
                resid = float(np.max(np.abs(design @ np.array([c1, c2]) - signed)))
                phys_val = float(c1 * sigma + c2 * sigma ** 2)
                lin[f"N={N}, phi={phi:.4f}"] = dict(
                    sigma=fit_sigmas.tolist(), Sigma_net_rad=signed, c1=float(c1), c2=float(c2),
                    fit_residual_rad=resid, c1_resolution=float(rr["noise_floor_rad"] / fit_sigmas.min()),
                    Sigma_net_physical_rad=phys_val, Sigma_net_physical_deg=float(np.degrees(phys_val)))
                print(f"  N={N} phi0={phi:.4f}: Sigma_net = {['%+.4e' % x for x in signed]}  c1 = {c1:+.5e}  c2 = {c2:+.4e}  "
                      f"-> physical {phys_val:+.3e} rad = {np.degrees(phys_val):+.3e} deg")
        out["net_rotation_with_radiation_reaction"] = lin
        out["net_rotation_physical_abs_rad_by_N"] = {
            str(N): max(abs(v["Sigma_net_physical_rad"]) for k, v in lin.items() if k.startswith(f"N={N},"))
            for N in cfg["N_list"]}
        out["c1_abs_by_N"] = {str(N): max(abs(v["c1"]) for k, v in lin.items() if k.startswith(f"N={N},"))
                              for N in cfg["N_list"]}
        out["c1_resolution"] = float(rr["noise_floor_rad"] / fit_sigmas.min())
        out["net_rotation_slope_other_momenta_N2_phi0.7"] = slopes
        print(f"  resolution of c1 set by the integration error (~{rr['noise_floor_rad']:.0e} rad at the smallest sigma): "
              f"{out['c1_resolution']:.1e}, i.e. {out['c1_resolution'] * sigma:.1e} rad at the physical sigma")
        print("  net/sigma for the other initial momenta (N=2, phi0=0.7, magnitude):",
              {k: f"{v:.4e}" for k, v in slopes.items()})

        print("\n5. amplitude dependence (electron initially at rest, N = 2): validity of large-a0 statements")
        amp = []
        for a in rr["large_a0_list"]:
            I = a ** 2 * 2 * np.pi * 2 * (3 * 4 + 1) / (16 * 4)
            amp.append(dict(a0=a, chi_max=float(eps * a), R=float(sigma * I),
                            photons_thomson=(float(2.0 / 3.0 * units.ALPHA * I) if a <= 1.0 else None),
                            intensity_W_per_cm2=float(units.laser_scales(lam, a)["I_ref_W_per_cm2"]),
                            forward_drift_wavelengths=float(3.0 / 32.0 * 2 * a ** 2),
                            peak_gamma=float(1.0 + a ** 2 / 2.0)))
            ph = amp[-1]["photons_thomson"]
            print(f"  a0={a:7.2f}: chi_max={amp[-1]['chi_max']:.2e}  R={amp[-1]['R']:.2e}  "
                  f"photons(Thomson, a0<=1 only)={'%.2e' % ph if ph is not None else '   n/a  '}  "
                  f"I_ref={amp[-1]['intensity_W_per_cm2']:.2e} W/cm^2  drift={amp[-1]['forward_drift_wavelengths']:.3g} lambda  "
                  f"gamma_peak={amp[-1]['peak_gamma']:.4g}")
        out["amplitude_dependence_N2"] = amp
        path = paths.save_result("radiation_reaction", out)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
