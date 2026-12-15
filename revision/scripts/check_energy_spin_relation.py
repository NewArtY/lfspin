#!/usr/bin/env python3
"""Energy-spin relation for an electron initially at rest (task item B5).

For linear polarization, an electron initially at rest and a_x(eta_i) = 0,

    K_kin = (gamma - 1) m_e c^2 = (a_x^2 / 2) m_e c^2,
    |Sigma| = 2 arctan sqrt(K_kin / 2 m_e c^2) + a_e sqrt(2 K_kin / m_e c^2),

so the instantaneous kinetic energy and the instantaneous polarization angle are two
readings of the same quantity |a_x(eta)|; their CEP dependences are therefore the
same CEP dependence of the peak vector potential.  (K_kin denotes the kinetic energy;
it is unrelated to the holonomy coefficient K.)

The script checks both identities pointwise along trajectories of the reference
integrator, i.e. with gamma taken from the orbit and Sigma from the integrated spin,
neither being computed from a_x.

    python scripts/check_energy_spin_relation.py

Outputs: data/results/energy_spin_relation.json, logs/check_energy_spin_relation.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths, units  # noqa: E402
from awr1129a import transfer_operator as to  # noqa: E402
from physics import A_E, LaserPulse  # noqa: E402


def main():
    cfg = paths.load_config("cep_analysis")["energy_spin"]
    out = dict(config=cfg, a_e=A_E)
    rows = []
    with paths.Tee("check_energy_spin_relation"):
        u_i = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_i, [0.0, 0.0, 1.0])
        for a0, N, phi in cfg["cases"]:
            p = LaserPulse(a0, N, phi)
            # full proper-time system: gamma and S both come out of the integration
            eta, u, S = to.integrate_proper_time(p, u_i, S_i, 0.0, p.T, n_out=4001)
            zeta = to.rest_frame_polarization(u, S)
            sig = np.unwrap(np.arctan2(-zeta[0], zeta[2]))
            kin = u[0] - 1.0                                   # K_kin / m_e c^2 from the integrated orbit
            kin = np.clip(kin, 0.0, None)
            ax, _ = p.a(eta)
            sig_from_energy = 2.0 * np.arctan(np.sqrt(kin / 2.0)) + A_E * np.sqrt(2.0 * kin)
            r = dict(a0=a0, N=N, phi=phi,
                     max_abs_gamma_minus_1_minus_a2_over_2=float(np.max(np.abs(kin - ax ** 2 / 2.0))),
                     max_abs_Sigma_minus_energy_formula_rad=float(np.max(np.abs(np.abs(sig) - sig_from_energy))),
                     peak_kinetic_energy_keV=float(units.kinetic_energy_eV(kin.max()) / 1e3),
                     peak_Sigma_deg=float(np.degrees(np.max(np.abs(sig)))),
                     peaks_coincide_in_phase=bool(abs(eta[np.argmax(kin)] - eta[np.argmax(np.abs(sig))]) < 1e-12))
            rows.append(r)
            print(f"a0={a0:<5} N={N} phi0={phi:<4}: max|gamma-1-a^2/2| = {r['max_abs_gamma_minus_1_minus_a2_over_2']:.1e}, "
                  f"max||Sigma| - f(K_kin)| = {r['max_abs_Sigma_minus_energy_formula_rad']:.1e} rad, "
                  f"peak K_kin = {r['peak_kinetic_energy_keV']:.4f} keV, peak |Sigma| = {r['peak_Sigma_deg']:.4f} deg, "
                  f"same phase: {r['peaks_coincide_in_phase']}")
        out["rows"] = rows
        out["max_abs_energy_identity"] = max(r["max_abs_gamma_minus_1_minus_a2_over_2"] for r in rows)
        out["max_abs_energy_spin_relation_rad"] = max(r["max_abs_Sigma_minus_energy_formula_rad"] for r in rows)
        # sqrt amplifies the integration error of gamma near K_kin -> 0, hence the looser level
        ok = out["max_abs_energy_spin_relation_rad"] < 1e-5 and out["max_abs_energy_identity"] < 1e-9
        print("energy-spin relation", "VERIFIED" if ok else "NOT VERIFIED",
              f"(max deviations {out['max_abs_energy_identity']:.1e}, {out['max_abs_energy_spin_relation_rad']:.1e} rad; "
              "the square root amplifies the integration error of gamma where K_kin -> 0)")
        path = paths.save_result("energy_spin_relation", out)
        print("wrote", os.path.relpath(path, paths.ROOT))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
