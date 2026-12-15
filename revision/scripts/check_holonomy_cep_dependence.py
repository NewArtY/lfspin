#!/usr/bin/env python3
"""CEP dependence of the three holonomy angles at order a_e^4 (azimuthal angle, angle of the
full rotation operator, tilt of an initially longitudinal spin), by direct arbitrary-precision
integration of the anomalous rotation (no expansion in a_e), against Eq. (Kclosed) of the article.

For each (N, delta) the CEP is varied over the values of configs/holonomy_cep_dependence.json and
the script reports, for the direct integration and for the closed form:
  K_az, K_op                      (effective coefficients, -rho/(a_e^2 a0^2))
  tilt of a longitudinal spin     (polar angle acquired by an initially z-directed spin)
  azimuth of the transverse rotation vector Omega_perp in fixed laboratory axes
and their peak-to-peak variation over the CEP.

    python scripts/check_holonomy_cep_dependence.py      # ~ 5 min

Output: data/results/holonomy_cep_dependence.json, logs/check_holonomy_cep_dependence.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from mpmath import mp, mpf, atan2  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a import holonomy as hol  # noqa: E402


def main():
    cfg = paths.load_config("holonomy_cep_dependence")
    out = dict(config=cfg, cases=[])
    with paths.Tee("check_holonomy_cep_dependence"):
        print(f"a0 = {cfg['a0']}, a_e = {cfg['a_e']} (inflated), {cfg['dps']} digits")
        for N in cfg["N_list"]:
            for delta in cfg["delta_list"]:
                rows = []
                for phi in cfg["phi_list"]:
                    r = hol.run_case(cfg["a0"], delta, N, phi, a_e=cfg["a_e"], dps=cfg["dps"])
                    kaz_cf, kop_cf = hol.closed_form_K_cos2(delta, N, phi)
                    p = r["predicted"]
                    axis_az = atan2(r["axis"][1], r["axis"][0])
                    J_az = atan2(p["Jy"], p["Jx"]) if (abs(p["Jx"]) + abs(p["Jy"])) > mpf(10) ** (-mp.dps + 5) else mpf(0)
                    row = dict(N=N, delta=delta, phi=phi,
                               K_az=float(r["K_az"]), K_op=float(r["K_op"]),
                               K_az_closed=float(kaz_cf), K_op_closed=float(kop_cf),
                               tilt_rad=float(r["tilt_longitudinal"]),
                               tilt_predicted_rad=float(p["tilt_longitudinal"]),
                               axis_perp_azimuth_rad=float(axis_az), J_azimuth_rad=float(J_az))
                    rows.append(row)
                    print(f"  N={N} delta={delta:4s} phi={float(mpf(phi)):.4f}: K_az {row['K_az']:.9f} (closed {row['K_az_closed']:.9f})  "
                          f"K_op {row['K_op']:.9f} (closed {row['K_op_closed']:.9f})  tilt {row['tilt_rad']:.4e} "
                          f"(pred {row['tilt_predicted_rad']:.4e})  azimuth of Omega_perp {row['axis_perp_azimuth_rad']:+.4f}",
                          flush=True)

                def ptp(k):
                    v = [x[k] for x in rows]
                    return max(v) - min(v)
                summ = dict(N=N, delta=delta, ptp_K_az=ptp("K_az"), ptp_K_op=ptp("K_op"),
                            ptp_K_az_closed=ptp("K_az_closed"), ptp_K_op_closed=ptp("K_op_closed"),
                            ptp_tilt_rad=ptp("tilt_rad"), max_tilt_rad=max(x["tilt_rad"] for x in rows),
                            ptp_axis_azimuth_rad=ptp("axis_perp_azimuth_rad"), rows=rows)
                out["cases"].append(summ)
                print(f"   -> CEP variation: K_az {summ['ptp_K_az']:.2e} (closed {summ['ptp_K_az_closed']:.2e}), "
                      f"K_op {summ['ptp_K_op']:.2e} (closed {summ['ptp_K_op_closed']:.2e}), tilt {summ['ptp_tilt_rad']:.2e} rad "
                      f"(max {summ['max_tilt_rad']:.2e}), azimuth of Omega_perp {summ['ptp_axis_azimuth_rad']:.3f} rad", flush=True)
        path = paths.save_result("holonomy_cep_dependence", out)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
