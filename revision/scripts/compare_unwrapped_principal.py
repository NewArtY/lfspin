#!/usr/bin/env python3
"""Unwrapped rotation angle versus principal angular separation (task item 13).

Sigma_unwrap(eta) = 2 arctan(a_x/2) + a_e a_x is the continuous accumulated rotation about y
(electron initially at rest, spin along z).  The principal angular separation between the
instantaneous and the initial polarization is theta_sep = arccos[zeta(eta) . zeta_i] in [0, pi].
Both coincide while |Sigma_unwrap| <= pi.  Since Sigma_unwrap is monotonic in |a_x|, the
peak of theta_sep over the pulse is min(Sigma_unwrap^max, pi) and its CEP spread is
min(Sigma(a0 b+), pi) - min(Sigma(a0 b-), pi).

    python scripts/compare_unwrapped_principal.py

Output: data/results/unwrapped_vs_principal.json, logs/compare_unwrapped_principal.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from awr1129a import paths, cep  # noqa: E402
from physics import A_E  # noqa: E402


def main():
    cfg = paths.load_config("unwrapped_vs_principal")
    out = dict(config=cfg)
    with paths.Tee("compare_unwrapped_principal"):
        a_half = brentq(lambda a: cep.sigma(a) - np.pi, 1.0, 1e4, xtol=1e-14)
        out["a_max_at_half_turn"] = a_half
        print(f"Sigma_unwrap reaches pi (half-turn) at |a_x| = {a_half:.6f}; below that the two definitions coincide")
        # direct check of theta_sep = arccos(zeta . zeta_i) from the rest-frame vector of the closed form
        a = np.linspace(0, 400, 40001)
        sig = cep.sigma(a)
        zeta = np.vstack([-np.sin(sig), np.zeros_like(sig), np.cos(sig)])
        theta = np.arccos(np.clip(zeta[2], -1, 1))
        out["max_abs_diff_below_half_turn"] = float(np.max(np.abs(theta[a < a_half] - sig[a < a_half])))
        print(f"  check: max |arccos(zeta.zeta_i) - Sigma_unwrap| for |a| < {a_half:.3f}: {out['max_abs_diff_below_half_turn']:.1e} rad")
        out["rows"] = []
        for N in cfg["N_list"]:
            e = cep.b_extremes(N)
            bp, bm = e["b_plus"], e["b_minus"]
            print(f"N = {N}: b+ = {bp:.6f}, b- = {bm:.6f}; half-turn first reached at a0 = {a_half / bp:.3f}")
            print("    a0      Sigma_max(b+) [deg]  D_unwrap [deg]   D_sep [deg]")
            for a0 in cfg["a0_list"]:
                sp, sm = cep.sigma(a0 * bp), cep.sigma(a0 * bm)
                D_unwrap = sp - sm
                D_sep = min(sp, np.pi) - min(sm, np.pi)
                row = dict(N=N, a0=a0, Sigma_max_bplus_deg=float(np.degrees(sp)), Sigma_max_bminus_deg=float(np.degrees(sm)),
                           D_unwrap_deg=float(np.degrees(D_unwrap)), D_sep_deg=float(np.degrees(D_sep)),
                           definitions_coincide=bool(sp <= np.pi))
                out["rows"].append(row)
                print(f"  {a0:7.2f}   {row['Sigma_max_bplus_deg']:10.4f}        {row['D_unwrap_deg']:10.5f}     {row['D_sep_deg']:10.5f}"
                      + ("" if row["definitions_coincide"] else "   <- beyond a half-turn"))
        path = paths.save_result("unwrapped_vs_principal", out)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
