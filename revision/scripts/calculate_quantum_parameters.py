#!/usr/bin/env python3
"""Quantum nonlinearity parameter and field invariants (Report B, comment 3).

    chi_e(eta) = kappa * epsilon_L * |a_perp'(eta)|,     epsilon_L = hbar omega_L / (m_e c^2)

The characteristic estimate kappa*epsilon_L*a0 is distinguished from the actual
maximum of chi_e over the phase AND over the CEP, which is computed here with the
envelope derivative included and with a convergence check of the maximization.

For the cos^2 envelope of N >= 1 cycles the bound

    |a_x'(eta)|^2 <= a0^2 [f^2 + f'^2],   f^2 + f'^2 = s^2 (1 - 1/N^2) + s/N^2 <= 1,   s = sin^2(eta/2N),

holds for every CEP (Cauchy-Schwarz on a_x' = a0 (f' cos - f sin)), with equality
at the envelope maximum for phi0 = pi/2.  Hence chi_e <= kappa epsilon_L a0 is an
actual bound for this pulse family, not only a characteristic estimate; the script
verifies it numerically rather than assuming it.

Also evaluated: the two Lorentz invariants of the field of the plane-wave model,
E^2 - c^2 B^2 and E.B, which vanish identically; this is the statement relevant to
SPONTANEOUS vacuum pair production by the laser field alone and nothing more.

    python scripts/calculate_quantum_parameters.py

Outputs: data/results/quantum_parameters.json, logs/calculate_quantum_parameters.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, units  # noqa: E402
from awr1129a import radiation as rad  # noqa: E402
from physics import LaserPulse, fields  # noqa: E402


def main():
    cfg = paths.load_config("physical_parameters")
    lam, a0 = cfg["wavelength_nm"] * 1e-9, cfg["a0"]
    sc = units.laser_scales(lam, a0)
    eps = sc["epsilon_L"]
    g0 = cfg["surfing_gamma0"]
    kappas = {"electron initially at rest": 1.0,
              "co-propagating, gamma0 = 10": g0 - np.sqrt(g0 ** 2 - 1.0),
              "counter-propagating, gamma0 = 10": g0 + np.sqrt(g0 ** 2 - 1.0)}
    out = dict(config=cfg, epsilon_L=eps, kappas=kappas)

    with paths.Tee("calculate_quantum_parameters"):
        print(f"epsilon_L = hbar omega_L / m_e c^2 = {eps:.6e}   (lambda_L = {cfg['wavelength_nm']} nm)")
        print(f"E_ref / E_S = a0 epsilon_L = {a0 * eps:.6e}")

        res = {}
        for pol, kw in (("linear", {}), ("elliptical delta=0.5", dict(pol="elliptical", delta=0.5)),
                        ("circular", dict(pol="circular"))):
            for N in cfg["N_list"]:
                # maximum over the CEP of the maximum over the phase, at two CEP resolutions
                recs = []
                for n_phi in (cfg["n_phi_scan"], 2 * cfg["n_phi_scan"] - 1):
                    phis = np.linspace(0.0, np.pi, n_phi)
                    vals = [rad.max_field_derivative(LaserPulse(a0, N, p, **kw)) for p in phis]
                    ref = np.array([v["refined"] for v in vals])
                    grid = np.array([v["grid"] for v in vals])
                    i = int(np.argmax(ref))
                    recs.append(dict(n_phi=n_phi, max_over_phase_and_cep=float(ref.max()),
                                     min_over_cep_of_max_over_phase=float(ref.min()),
                                     phi_at_max=float(phis[i]), eta_at_max=vals[i]["eta_at_max"],
                                     grid_only_value=float(grid.max())))
                m = recs[-1]["max_over_phase_and_cep"]
                key = f"{pol}, N={N}"
                res[key] = dict(
                    max_abs_da_over_a0=m / a0, min_over_cep_over_a0=recs[-1]["min_over_cep_of_max_over_phase"] / a0,
                    phi_at_max=recs[-1]["phi_at_max"], eta_at_max_over_T=recs[-1]["eta_at_max"] / (2 * np.pi * N),
                    convergence_cep_grid=abs(recs[1]["max_over_phase_and_cep"] - recs[0]["max_over_phase_and_cep"]),
                    convergence_phase_grid=abs(recs[-1]["max_over_phase_and_cep"] - recs[-1]["grid_only_value"]),
                    exceeds_a0_by=m / a0 - 1.0,
                    chi_max={name: k * eps * m for name, k in kappas.items()},
                    chi_characteristic={name: k * eps * a0 for name, k in kappas.items()})
                print(f"\n{key}: max over phase and CEP of |a'|/a0 = {m / a0:.12f}  "
                      f"(at phi0 = {recs[-1]['phi_at_max']:.6f} rad, eta/T = {res[key]['eta_at_max_over_T']:.4f}); "
                      f"min over CEP = {res[key]['min_over_cep_over_a0']:.6f}")
                print(f"   convergence: CEP grid {res[key]['convergence_cep_grid']:.1e}, "
                      f"phase grid vs refined {res[key]['convergence_phase_grid']:.1e}; "
                      f"max|a'|/a0 - 1 = {res[key]['exceeds_a0_by']:+.2e}")
                for name, k in kappas.items():
                    print(f"   chi_max [{name:34s}] = {k * eps * m:.4e}   (characteristic kappa eps a0 = {k * eps * a0:.4e})")
        out["chi"] = res

        # analytic bound f^2 + f'^2 <= 1 for the cos^2 envelope
        bound = {}
        for N in (1, 2, 3, 8):
            eta = np.linspace(0.0, 2 * np.pi * N, 200001)
            f = np.sin(eta / (2 * N)) ** 2
            df = np.sin(eta / N) / (2 * N)
            bound[N] = float(np.max(f ** 2 + df ** 2))
        out["envelope_bound_max_f2_plus_df2"] = bound
        print("\nmax_eta [f^2 + f'^2] for the cos^2 envelope (bound on |a_x'|^2/a0^2 for any CEP):", bound)

        # field invariants of the plane-wave model (dimensionless fields; E_bar = B_bar convention)
        inv = {}
        for pol, kw in (("linear", {}), ("elliptical delta=0.5", dict(pol="elliptical", delta=0.5))):
            p = LaserPulse(a0, 2, 0.7, **kw)
            eta = np.linspace(0.0, p.T, 20001)
            Ex, Ey, Bx, By = fields(p, eta)
            inv[pol] = dict(max_abs_E2_minus_B2=float(np.max(np.abs(Ex ** 2 + Ey ** 2 - Bx ** 2 - By ** 2))),
                            max_abs_E_dot_B=float(np.max(np.abs(Ex * Bx + Ey * By))),
                            max_E2=float(np.max(Ex ** 2 + Ey ** 2)))
        out["field_invariants_plane_wave"] = inv
        print("field invariants of the plane-wave model (normalized units):", inv)

        worst = max(v["exceeds_a0_by"] for k, v in res.items() if k.startswith("linear"))
        out["linear_bound_holds"] = bool(worst <= 1e-12)
        out["summary"] = dict(
            chi_max_rest_linear=max(v["chi_max"]["electron initially at rest"] for k, v in res.items()
                                    if k.startswith("linear")),
            chi_max_surfing_linear=max(v["chi_max"]["co-propagating, gamma0 = 10"] for k, v in res.items()
                                       if k.startswith("linear")),
            chi_max_counter_linear=max(v["chi_max"]["counter-propagating, gamma0 = 10"] for k, v in res.items()
                                       if k.startswith("linear")),
            linear_max_exceeds_a0_by=worst)
        print("\nSUMMARY", out["summary"])
        path = paths.save_result("quantum_parameters", out)
        print("wrote", os.path.relpath(path, paths.ROOT))
    sys.exit(0 if out["linear_bound_holds"] else 1)


if __name__ == "__main__":
    main()
