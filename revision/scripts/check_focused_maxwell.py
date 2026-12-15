#!/usr/bin/env python3
"""Consistency of the focused-pulse model with Maxwell's equations (Report A, comment 2).

The focused field of ``awr1129a.focused_fields`` is derived from Lorenz-gauge potentials
built from paraxial Gaussian beams.  By construction div B = 0 and Faraday's law hold
identically; Gauss's law and Ampere's law hold up to the term neglected in the paraxial
equation, of relative order (k z_R)^-2 = 4 eps^4 with eps = 1/(k w0).  "Of relative order"
is an estimate, not a bound: the script reports the measured coefficient.

This script measures the residuals of the four equations by fourth-order central
differences of the fields at random points inside the beam and the pulse:

    fields  : | E, B (analytic)  -  E, B from finite differences of the potentials |
    div_b   : | div B |
    faraday : | curl E + dB/dt |
    gauss   : | div E |
    ampere  : | curl B - dE/dt |

all divided by the field amplitude a0 (dimensionless variables: omega = c = 1), for the two
variants of the model and several waists, and the scaling of the Gauss and Ampere residuals
with the waist.

    python scripts/check_focused_maxwell.py

Output: data/results/focused_maxwell.json, logs/check_focused_maxwell.log
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402
from awr1129a import focused_fields as ff  # noqa: E402

TWO_PI = 2 * np.pi


def fd(fun, pt, i, h):
    """Fourth-order central difference of fun(t, x, y, z) along coordinate i."""
    def at(s):
        q = list(pt)
        q[i] += s
        return fun(*q)
    return (-at(2 * h) + 8 * at(h) - 8 * at(-h) + at(-2 * h)) / (12 * h)


def residuals(p, pt, h):
    def pot(*q):
        A, Phi = p.potentials_complex(*q)
        return np.sum(A).real, np.sum(Phi).real
    A = lambda *q: pot(*q)[0]            # noqa: E731
    Phi = lambda *q: pot(*q)[1]          # noqa: E731
    E_fd = np.array([-fd(A, pt, 0, h) - fd(Phi, pt, 1, h), -fd(Phi, pt, 2, h), -fd(Phi, pt, 3, h)])
    B_fd = np.array([0.0, fd(A, pt, 3, h), -fd(A, pt, 2, h)])
    E, B = (np.array(v) for v in p.fields(*pt))
    c = lambda i, j: (lambda *q: p.fields(*q)[i][j])     # noqa: E731
    div_e = fd(c(0, 0), pt, 1, h) + fd(c(0, 1), pt, 2, h) + fd(c(0, 2), pt, 3, h)
    div_b = fd(c(1, 0), pt, 1, h) + fd(c(1, 1), pt, 2, h) + fd(c(1, 2), pt, 3, h)
    curl_b = np.array([fd(c(1, 2), pt, 2, h) - fd(c(1, 1), pt, 3, h), fd(c(1, 0), pt, 3, h) - fd(c(1, 2), pt, 1, h),
                       fd(c(1, 1), pt, 1, h) - fd(c(1, 0), pt, 2, h)])
    curl_e = np.array([fd(c(0, 2), pt, 2, h) - fd(c(0, 1), pt, 3, h), fd(c(0, 0), pt, 3, h) - fd(c(0, 2), pt, 1, h),
                       fd(c(0, 1), pt, 1, h) - fd(c(0, 0), pt, 2, h)])
    dt_e = np.array([fd(c(0, j), pt, 0, h) for j in range(3)])
    dt_b = np.array([fd(c(1, j), pt, 0, h) for j in range(3)])
    return dict(fields=float(max(np.abs(E - E_fd).max(), np.abs(B - B_fd).max())), gauss=float(abs(div_e)),
                div_b=float(abs(div_b)), ampere=float(np.abs(curl_b - dt_e).max()),
                faraday=float(np.abs(curl_e + dt_b).max()))


def main():
    cfg = paths.load_config("focused_maxwell")
    out = dict(config=cfg, cases=[])
    with paths.Tee("check_focused_maxwell"):
        a0, N, phi = cfg["a0"], cfg["N"], cfg["phi"]
        print(f"residuals of Maxwell's equations, divided by a0 = {a0}; {cfg['n_points']} random points per case "
              f"(seed {cfg['seed']}), finite-difference step {cfg['fd_step']}")
        print(f"{'model':16s}{'w0/lambda':>10s}{'4 eps^4':>11s}{'fields':>10s}{'div B':>10s}{'Faraday':>10s}"
              f"{'Gauss':>10s}{'Ampere':>10s}{'Gauss/4eps^4':>14s}{'Ampere/4eps^4':>15s}")
        for mode in cfg["modes"]:
            for w0 in cfg["waists_in_wavelengths"]:
                p = ff.FocusedPulse(a0, N, phi, TWO_PI * w0, mode=mode)
                rng = np.random.default_rng(cfg["seed"])
                worst = dict(fields=0.0, gauss=0.0, div_b=0.0, ampere=0.0, faraday=0.0)
                for _ in range(cfg["n_points"]):
                    eta = rng.uniform(1.0, p.T - 1.0)
                    z = rng.uniform(-0.5, 0.5) * p.w0 ** 2 / 2          # within half a Rayleigh range of the focus
                    x, y = rng.uniform(-0.7, 0.7, 2) * p.w0
                    r = residuals(p, (z + eta, x, y, z), cfg["fd_step"])
                    worst = {k: max(worst[k], r[k]) for k in worst}
                rem = 4.0 * p.eps ** 4
                case = dict(mode=mode, w0_over_lambda=w0, eps=float(p.eps), paraxial_remainder_4eps4=float(rem),
                            **{k: v / a0 for k, v in worst.items()},
                            gauss_over_remainder=worst["gauss"] / a0 / rem, ampere_over_remainder=worst["ampere"] / a0 / rem)
                out["cases"].append(case)
                print(f"{mode:16s}{w0:10.1f}{rem:11.2e}{case['fields']:10.1e}{case['div_b']:10.1e}{case['faraday']:10.1e}"
                      f"{case['gauss']:10.1e}{case['ampere']:10.1e}{case['gauss_over_remainder']:14.3f}"
                      f"{case['ampere_over_remainder']:15.3f}")
        # summary and scaling
        cs = out["cases"]
        out["max_identity_residual"] = max(max(c["div_b"], c["faraday"]) for c in cs)
        out["max_fields_vs_potentials"] = max(c["fields"] for c in cs)
        out["max_gauss_over_remainder"] = max(c["gauss_over_remainder"] for c in cs)
        out["max_ampere_over_remainder"] = max(c["ampere_over_remainder"] for c in cs)
        out["min_ampere_over_remainder"] = min(c["ampere_over_remainder"] for c in cs)
        scal = {}
        for mode in cfg["modes"]:
            sel = sorted([c for c in cs if c["mode"] == mode], key=lambda c: c["w0_over_lambda"])
            x = np.log([c["eps"] for c in sel])
            scal[mode] = dict(exponent_ampere=float(np.polyfit(x, np.log([c["ampere"] for c in sel]), 1)[0]),
                              exponent_gauss=float(np.polyfit(x, np.log([c["gauss"] for c in sel]), 1)[0]))
        out["scaling_with_eps"] = scal
        print(f"\nidentities (div B, Faraday): largest residual {out['max_identity_residual']:.1e}; "
              f"fields against finite differences of the potentials: {out['max_fields_vs_potentials']:.1e}")
        print(f"Gauss:  at most {out['max_gauss_over_remainder']:.3f} x 4 eps^4;   "
              f"Ampere: between {out['min_ampere_over_remainder']:.3f} and {out['max_ampere_over_remainder']:.3f} x 4 eps^4")
        for mode, s in scal.items():
            print(f"scaling with eps ({mode}): Ampere ~ eps^{s['exponent_ampere']:.2f}, Gauss ~ eps^{s['exponent_gauss']:.2f}")
        # "holds to the paraxial order" means: the two identities are satisfied to the finite-difference floor, and
        # the residuals of the two other equations are O(eps^4) -- they fall at least as eps^4 with the waist and
        # their size is of the order of the neglected term 4 eps^4 (coefficient below cfg["order_one_bound"]).
        ok = (out["max_identity_residual"] < cfg["identity_tolerance"]
              and out["max_ampere_over_remainder"] < cfg["order_one_bound"]
              and out["max_gauss_over_remainder"] < cfg["order_one_bound"]
              and all(s["exponent_ampere"] > 3.9 and s["exponent_gauss"] > 3.9 for s in scal.values()))
        out["consistent_to_paraxial_order"] = bool(ok)
        print("Maxwell's equations hold through order eps^3 (residuals O(eps^4)):", "CONFIRMED" if ok else "NOT CONFIRMED")
        path = paths.save_result("focused_maxwell", out)
        print("wrote", os.path.relpath(path, paths.ROOT))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
