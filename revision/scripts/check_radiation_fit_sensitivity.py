#!/usr/bin/env python3
"""Sensitivity of the radiation-reaction net-rotation extrapolation to the fit.

Post-processes data/results/radiation_reaction.json (written by estimate_radiation_reaction.py);
no new integration. For each (N, CEP) the three stored net rotations Sigma_net(sigma) are refitted
  (a) with the deposited model  c1 sigma + c2 sigma^2  on all three sigmas, and
  (b) with the same model on every pair of sigmas (exactly determined), and
  (c) with the linear model c1 sigma on every single sigma (reported only; it contains c2 sigma),
and the spread of c1 across subsets is compared with the resolution of c1 set by the integration
error. A coefficient is called "resolved" only if |c1| exceeds the resolution and the fits (a), (b)
gives the same sign and agrees to within the resolution or 10 %, whichever is larger.

    python scripts/check_radiation_fit_sensitivity.py          # < 1 s

Outputs: data/results/radiation_fit_sensitivity.json, logs/check_radiation_fit_sensitivity.log
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402


def main():
    with open(os.path.join(paths.RESULTS, "radiation_reaction.json"), encoding="utf-8") as f:
        rr = json.load(f)
    sigma_phys = rr["sigma_physical"]
    res = rr["c1_resolution"]
    out = dict(source="data/results/radiation_reaction.json", sigma_physical=sigma_phys, c1_resolution=res,
               cases={})
    with paths.Tee("check_radiation_fit_sensitivity"):
        print(f"physical sigma = {sigma_phys:.4e}; resolution of c1 = {res:.1e}")
        for key, v in rr["net_rotation_with_radiation_reaction"].items():
            s = np.array(v["sigma"])
            y = np.array(v["Sigma_net_rad"])
            quad = np.linalg.lstsq(np.vstack([s, s ** 2]).T, y, rcond=None)[0]
            subsets = {}
            for k in (1, 2):
                for idx in itertools.combinations(range(len(s)), k):
                    ss, yy = s[list(idx)], y[list(idx)]
                    if k == 1:
                        c1 = float(yy[0] / ss[0])
                    else:
                        c1 = float(np.linalg.lstsq(np.vstack([ss, ss ** 2]).T, yy, rcond=None)[0][0])
                    subsets[",".join(f"{x:g}" for x in ss) + (" (linear)" if k == 1 else " (quadratic)")] = c1
            # resolution criterion: the quadratic model on all three sigmas and on every pair
            # (single-sigma linear estimates are reported but contain the c2 sigma term)
            vals = np.array([c for name, c in subsets.items() if "quadratic" in name] + [quad[0]])
            spread = float(vals.max() - vals.min())
            same_sign = bool(np.all(vals > 0) or np.all(vals < 0))
            resolved = bool(abs(quad[0]) > res and same_sign and spread <= max(res, 0.1 * abs(quad[0])))
            rec = dict(c1_quadratic_all=float(quad[0]), c2_quadratic_all=float(quad[1]), c1_subsets=subsets,
                       c1_min=float(vals.min()), c1_max=float(vals.max()), c1_spread=spread,
                       same_sign=same_sign, resolved=resolved,
                       net_rotation_physical_rad=float(quad[0] * sigma_phys) if resolved else None)
            out["cases"][key] = rec
            print(f"{key:18s} c1 = {quad[0]:+.5e}  subsets [{vals.min():+.3e}, {vals.max():+.3e}]  "
                  f"spread {spread:.1e}  same sign {same_sign}  -> {'RESOLVED' if resolved else 'NOT RESOLVED'}"
                  + (f", net rotation {quad[0] * sigma_phys:+.3e} rad" if resolved else ""))
        unresolved_N = sorted({k.split(",")[0] for k, r in out["cases"].items() if not r["resolved"]})
        out["unresolved"] = unresolved_N
        print("cases not resolved:", ", ".join(k for k, r in out["cases"].items() if not r["resolved"]))
        print("No physical value or bound is assigned to an unresolved case.")
        paths.save_result("radiation_fit_sensitivity", out)


if __name__ == "__main__":
    main()
