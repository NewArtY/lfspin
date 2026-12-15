#!/usr/bin/env python3
"""Restoration of physical units for an illustrative laser (Report B, comments 1 and 2).

Computes, from CODATA constants (scipy.constants) and from the deposited data of
lfspin v1.1.1, the dimensional scales that correspond to the dimensionless
parameters of the article for lambda_L = 800 nm and a0 = 0.42:

    omega_L, hbar omega_L, epsilon_L = hbar omega_L / m_e c^2,
    E_ref = a0 m_e c omega_L / |e|,  B_ref,  I_ref = eps0 c E_ref^2 / 2,  E_ref / E_S,
    pulse support N lambda_L / c and intensity FWHM,
    actual CEP-dependent peak electric field (from a_x', envelope derivative included),
    transient kinetic energy and its CEP range, quiver amplitude and forward drift,
    laboratory crossing times.

The 800 nm wavelength is an illustration, not an experiment of the authors.  The
task-supplied approximate values are used only as consistency targets: the script
reports the relative deviation and exits nonzero if any exceeds the tolerance.

    python scripts/check_units.py

Outputs: data/results/units.json, data/results/units_table.csv, logs/check_units.log
"""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, units, cep  # noqa: E402
from awr1129a import radiation as rad  # noqa: E402
from physics import LaserPulse, orbital_solution  # noqa: E402


def main():
    cfg = paths.load_config("physical_parameters")
    lam, a0 = cfg["wavelength_nm"] * 1e-9, cfg["a0"]
    out = dict(config=cfg, constants=units.constants_record())
    rows = []

    def add(key, value, unit, note=""):
        rows.append(dict(quantity=key, value=value, unit=unit, note=note))
        out.setdefault("quantities", {})[key] = value
        print(f"  {key:46s} {value: .6e} {unit:10s} {note}")

    with paths.Tee("check_units"):
        sc = units.laser_scales(lam, a0)
        out["laser_scales"] = sc
        print(f"Illustrative laser: lambda_L = {cfg['wavelength_nm']} nm, a0 = {a0}")
        add("omega_L", sc["omega_rad_per_s"], "rad/s")
        add("optical_period", sc["period_s"] * 1e15, "fs")
        add("photon_energy", sc["photon_energy_eV"], "eV", "hbar omega_L")
        add("epsilon_L", sc["epsilon_L"], "", "hbar omega_L / m_e c^2  (NOT 1)")
        add("E_unit(a=1)", sc["E_unit_V_per_m"], "V/m", "m_e c omega_L / |e|")
        add("B_unit(a=1)", sc["B_unit_T"], "T", "m_e omega_L / |e|")
        add("E_ref", sc["E_ref_V_per_m"], "V/m", "a0 m_e c omega_L / |e|")
        add("B_ref", sc["B_ref_T"], "T", "E_ref / c")
        add("I_ref", sc["I_ref_W_per_cm2"], "W/cm^2", "eps0 c E_ref^2 / 2 (reference scale)")
        add("E_schwinger", sc["E_schwinger_V_per_m"], "V/m", "m_e^2 c^3 / (|e| hbar)")
        add("E_ref_over_E_S", sc["E_ref_over_E_schwinger"], "", "= a0 epsilon_L")
        add("length_unit_c_over_omega", sc["length_unit_m"] * 1e9, "nm")
        add("time_unit_1_over_omega", sc["time_unit_s"] * 1e15, "fs")
        add("rr_prefactor_(2/3)alpha_epsilon_L", sc["radiation_reaction_prefactor"], "")
        out["consistency_a0_epsilon_L_vs_E_over_ES"] = abs(
            sc["E_ref_over_E_schwinger"] / sc["E_ref_over_E_schwinger_equals_a0_epsilon_L"] - 1.0)

        dep_cep = paths.load_deposit("cep_scan.json")
        dep_conv = paths.load_deposit("convergence.json")
        per_N = {}
        for N in cfg["N_list"]:
            print(f"\nPulse of N = {N} cycles (cos^2 envelope)")
            T = 2 * np.pi * N
            ext = cep.b_extremes(N)
            add(f"pulse_support_N{N}", units.phase_to_seconds(T, lam) * 1e15, "fs", "N lambda_L / c (full support)")
            add(f"pulse_length_N{N}", units.phase_to_metres(T, lam) * 1e6, "um", "N lambda_L")
            add(f"fwhm_field_envelope_N{N}", units.envelope_fwhm_cycles(N, 1) * sc["period_s"] * 1e15, "fs",
                "FWHM of the vector-potential envelope")
            add(f"fwhm_intensity_envelope_N{N}", units.envelope_fwhm_cycles(N, 2) * sc["period_s"] * 1e15, "fs",
                "FWHM of the envelope squared")
            # actual peak electric field: |a'| including the envelope derivative, over CEP
            phis = np.linspace(0.0, np.pi, cfg["n_phi_scan"])
            peak = np.array([rad.max_field_derivative(LaserPulse(a0, N, p))["refined"] for p in phis]) / a0
            add(f"peak_field_over_E_ref_min_N{N}", float(peak.min()), "", "min over CEP of max|a'|/a0")
            add(f"peak_field_over_E_ref_max_N{N}", float(peak.max()), "", "max over CEP (attained at phi0 = pi/2)")
            add(f"peak_field_min_N{N}", float(peak.min()) * sc["E_ref_V_per_m"], "V/m")
            add(f"peak_field_max_N{N}", float(peak.max()) * sc["E_ref_V_per_m"], "V/m")
            # transient kinetic energy (electron initially at rest): gamma - 1 = a^2/2
            ke_max = units.kinetic_energy_eV(0.5 * (a0 * ext["b_plus"]) ** 2) / 1e3
            ke_min = units.kinetic_energy_eV(0.5 * (a0 * ext["b_minus"]) ** 2) / 1e3
            add(f"kinetic_energy_peak_max_N{N}", ke_max, "keV", "largest transient K_kin over CEP")
            add(f"kinetic_energy_peak_min_N{N}", ke_min, "keV", "smallest peak K_kin over CEP")
            g = dep_cep["scan"][f"N{N}"]["summary"]["gamma_max_range"]
            add(f"kinetic_energy_peak_min_N{N}_deposit", units.kinetic_energy_eV(g[0] - 1.0) / 1e3, "keV",
                "from deposited cep_scan.json (49-point CEP grid)")
            add(f"kinetic_energy_peak_max_N{N}_deposit", units.kinetic_energy_eV(g[1] - 1.0) / 1e3, "keV",
                "from deposited cep_scan.json")
            # excursions of the electron initially at rest (phi0 = 0 and pi/2)
            exc = {}
            for tag, phi in (("phi0=0", 0.0), ("phi0=pi/2", np.pi / 2)):
                p = LaserPulse(a0, N, phi)
                eta = np.linspace(0.0, T, 40001)
                ax, _ = p.a(eta)
                x = np.concatenate([[0.0], np.cumsum(0.5 * (ax[1:] + ax[:-1]) * np.diff(eta))])   # x = int u_x d eta / kappa
                z = float(np.trapezoid(0.5 * ax ** 2, eta))
                t_lab = float(np.trapezoid(1.0 + 0.5 * ax ** 2, eta))
                exc[tag] = dict(max_abs_x_over_lambda=float(np.max(np.abs(x)) / (2 * np.pi)),
                                final_x_over_lambda=float(x[-1] / (2 * np.pi)),
                                final_z_over_lambda=z / (2 * np.pi), lab_crossing_time_phase=t_lab)
            add(f"quiver_amplitude_N{N}", max(e["max_abs_x_over_lambda"] for e in exc.values()) * lam * 1e9, "nm",
                "max |x| of an electron initially at rest")
            add(f"forward_drift_N{N}", exc["phi0=0"]["final_z_over_lambda"] * lam * 1e9, "nm",
                "(3/32) N a0^2 lambda_L")
            add(f"forward_drift_formula_N{N}", 3.0 / 32.0 * N * a0 ** 2 * lam * 1e9, "nm")
            add(f"lab_crossing_time_rest_N{N}", units.phase_to_seconds(exc["phi0=0"]["lab_crossing_time_phase"], lam) * 1e15,
                "fs", "electron initially at rest; exceeds the pulse support by the drift")
            per_N[N] = dict(b_plus=ext["b_plus"], b_minus=ext["b_minus"], phi_at_b_minus=ext["phi_at_b_minus"],
                            excursions=exc)
        out["per_N"] = per_N

        print("\nCo-propagating ('surfing') electron of the convergence study")
        g0 = cfg["surfing_gamma0"]
        kappa = g0 - np.sqrt(g0 ** 2 - 1.0)
        add("surfing_kappa", kappa, "")
        add("surfing_kinetic_energy", units.kinetic_energy_eV(g0 - 1.0) / 1e6, "MeV")
        add("surfing_crossing_time_phase", dep_conv["t1"], "1/omega_L", "deposited convergence.json: t1")
        add("surfing_crossing_time", units.phase_to_seconds(dep_conv["t1"], lam) * 1e12, "ps")
        p = LaserPulse(a0, 2, 0.7)
        eta = np.linspace(0, p.T, 400001)
        orb = orbital_solution(p, eta, (g0, 0.0, 0.0, np.sqrt(g0 ** 2 - 1.0)))
        z_surf = float(np.trapezoid(orb["uz"] / kappa, eta))
        add("surfing_interaction_length", units.phase_to_metres(z_surf, lam) * 1e6, "um",
            "distance travelled inside the two-cycle pulse")
        add("surfing_interaction_length_in_wavelengths", z_surf / (2 * np.pi), "lambda_L")

        # ---- comparison with the task-supplied approximate targets -------------------
        print("\nConsistency with the approximate target values supplied with the revision task")
        q = out["quantities"]
        got = {
            "photon_energy_eV": q["photon_energy"], "epsilon_L": q["epsilon_L"], "E_ref_V_per_m": q["E_ref"],
            "I_ref_W_per_cm2": q["I_ref"], "E_ref_over_E_schwinger": q["E_ref_over_E_S"],
            "pulse_support_fs_N2": q["pulse_support_N2"], "pulse_support_fs_N8": q["pulse_support_N8"],
            "max_kinetic_energy_keV": q["kinetic_energy_peak_max_N2"],
            "kinetic_energy_min_keV_N2": q["kinetic_energy_peak_min_N2"],
            "kinetic_energy_min_keV_N8": q["kinetic_energy_peak_min_N8"],
            "surfing_crossing_time_ps": q["surfing_crossing_time"],
            "chi_characteristic_kappa1": a0 * q["epsilon_L"],
            "chi_characteristic_surfing": kappa * a0 * q["epsilon_L"],
        }
        tol, worst, cmp_rows = cfg["target_tolerance_relative"], 0.0, {}
        for k, target in cfg["targets"].items():
            dev = got[k] / target - 1.0
            worst = max(worst, abs(dev))
            cmp_rows[k] = dict(computed=got[k], target=target, relative_deviation=dev)
            print(f"  {k:32s} computed {got[k]:.6e}  target {target:.3e}  deviation {dev:+.2%}")
        out["target_comparison"] = cmp_rows
        out["target_comparison_worst_relative_deviation"] = worst
        ok = worst <= tol
        print(f"worst deviation {worst:.2%} (tolerance {tol:.0%}; the targets are rounded to two or three digits) -> "
              f"{'CONSISTENT' if ok else 'INCONSISTENT'}")

        out["rows"] = rows
        path = paths.save_result("units", out)
        with open(os.path.join(paths.RESULTS, "units_table.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["quantity", "value", "unit", "note"])
            w.writeheader()
            w.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT), "and data/results/units_table.csv")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
