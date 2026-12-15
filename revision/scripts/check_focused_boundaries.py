#!/usr/bin/env python3
"""Pulse boundaries of the focused-field model: switching artifacts and robustness of the results.

The focused-pulse model of ``awr1129a.focused_fields`` (three-colour paraxial Gaussian beams,
fields derived from Lorenz-gauge potentials) is one period, eta in [0, T], of a field that is
periodic in eta; the FIELDS are set to zero outside that period ("truncated" model).  On the
axis the potentials and the transverse field vanish at both switching surfaces, but off the axis
(and, for the equal-waist variant, away from the focal plane) the three colours cancel only
approximately there.  Interior Maxwell-residual tests (check_focused_maxwell.py) say nothing
about these surfaces.  This script

  1. evaluates A_x, Phi, E and B at eta = 0+ and eta = T- on and off the axis, and the
     one-sided derivative dE/d eta there (continuity and differentiability);
  2. tests Maxwell consistency AT the switching surfaces.  A field that is switched off across
     the null surface t - z = const is a solution of the vacuum equations only if its value on
     the surface satisfies the jump conditions of a front moving at c along +z:
         E_z = 0,   B_z = 0,   B_y - E_x = 0,   B_x + E_y = 0.
     Any violation is a surface source that the truncated model does not contain;
     it also measures the impulse that the missing potential jump would carry;
  3. builds an alternative, smooth boundary treatment CONSISTENTLY FROM THE POTENTIALS:
         A_w = W(eta) A,   Phi_w = W(eta) Phi,
         E_w = -d_t A_w - grad Phi_w = W E - W' A x + W' Phi z,
         B_w = curl A_w              = W B - W' A y,
     with W a C^3 switch of width delta inside each edge.  Faraday's law and div B = 0 then
     hold identically; the residuals of Gauss's and Ampere's laws are measured by finite
     differences in the switching regions and in the interior;
  4. repeats the focused-pulse comparisons quoted in the article with the windowed model
     (same window applied to the plane-wave reference, which keeps the plane-wave net rotation
     exactly zero) and reports the change of
         delta_kappa (drift of kappa), delta_zeta (largest polarization deviation),
         net (residual) rotation after the pulse.

    python scripts/check_focused_boundaries.py            # about 1 min on 4 CPU cores
    python scripts/check_focused_boundaries.py --smoke    # code path only

Output: data/results/focused_boundaries.json (+ .csv), logs/check_focused_boundaries.log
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

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------------------------
# smooth switch and windowed models
# --------------------------------------------------------------------------------------------
def smoothstep(s):
    """C^3 switch: 0 for s <= 0, 1 for s >= 1 (35 s^4 - 84 s^5 + 70 s^6 - 20 s^7), and its derivative."""
    s = np.clip(s, 0.0, 1.0)
    w = s ** 4 * (35.0 - 84.0 * s + 70.0 * s ** 2 - 20.0 * s ** 3)
    dw = 140.0 * s ** 3 * (1.0 - s) ** 3
    return w, dw


def window(eta, T, delta):
    w1, d1 = smoothstep(eta / delta)
    w2, d2 = smoothstep((T - eta) / delta)
    return w1 * w2, (d1 * w2 / delta - w1 * d2 / delta)


def untruncated_fields(p, t, x, y, z):
    """Fields of the full (Maxwell-consistent) three-colour model without the truncation."""
    eta = t - z
    nu = p.nu
    psi, dx, dy, dxx, dxy, dz_env, dzx = p._logs(x, y, z)
    A = p.a_pot * p.c * psi * np.exp(1j * (nu * eta + p.phi))
    E = (np.sum((-1j * nu - (1j / nu) * dxx) * A).real, np.sum(-(1j / nu) * dxy * A).real,
         np.sum(-(1j / nu) * dzx * A).real)
    B = (0.0, np.sum((dz_env - 1j * nu) * A).real, np.sum(-dy * A).real)
    Ax = np.sum(A).real
    Phi = np.sum((1j / nu) * dx * A).real
    return np.array(E), np.array(B), Ax, Phi


class WindowedFocusedPulse(ff.FocusedPulse):
    """Potentials multiplied by a smooth switch W(eta); all fields derived from them."""

    def __init__(self, *args, delta=1.0, **kw):
        super().__init__(*args, **kw)
        self.delta = float(delta)

    def potentials_complex(self, t, x, y, z):
        A, Phi = super().potentials_complex(t, x, y, z)
        W, _ = window(t - z, self.T, self.delta)
        if not (0.0 <= t - z <= self.T):
            W = 0.0
        return W * A, W * Phi

    def fields(self, t, x, y, z):
        eta = t - z
        if eta <= 0.0 or eta >= self.T:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        E, B, Ax, Phi = untruncated_fields(self, t, x, y, z)
        W, dW = window(eta, self.T, self.delta)
        Ew = (W * E[0] - dW * Ax, W * E[1], W * E[2] + dW * Phi)
        Bw = (W * B[0], W * B[1] - dW * Ax, W * B[2])
        return Ew, Bw


_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def _int_W_exp(nu, a, b, T, delta):
    """int_a^b W(s) exp(i nu s) ds by Gauss-Legendre on [a, b] (W smooth there)."""
    if b <= a:
        return 0.0j
    s = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    W, _ = window(s, T, delta)
    return 0.5 * (b - a) * np.sum(_GL_W * W * np.exp(1j * nu * s))


class LorenzWindowedFocusedPulse(ff.FocusedPulse):
    """A_w = W(eta) A; Phi_w from the Lorenz condition d_t Phi_w = -div A_w at each point:
    Phi_w = -a_pot e^{i phi0} sum_j c_j (d_x psi_j) I_j(eta),  I_j(eta) = int_0^eta W(s) e^{i nu_j s} ds.
    Faraday and div B hold identically, the Lorenz condition holds exactly, and the residuals of
    Gauss's and Ampere's laws are those of the wave equation for A_w, O(eps^2 W') in the switching
    regions.  The price is a static potential Phi_w(T) left after the pulse (reported)."""

    def __init__(self, *args, delta=1.0, **kw):
        super().__init__(*args, **kw)
        self.delta = float(delta)
        d, T = self.delta, self.T
        self._I_head = [_int_W_exp(nu, 0.0, d, T, d) for nu in self.nu]

    def I(self, eta):
        d, T = self.delta, self.T
        out = []
        for j, nu in enumerate(self.nu):
            if eta <= d:
                out.append(_int_W_exp(nu, 0.0, eta, T, d))
            elif eta <= T - d:
                out.append(self._I_head[j] + (np.exp(1j * nu * eta) - np.exp(1j * nu * d)) / (1j * nu))
            else:
                out.append(self._I_head[j] + (np.exp(1j * nu * (T - d)) - np.exp(1j * nu * d)) / (1j * nu)
                           + _int_W_exp(nu, T - d, eta, T, d))
        return np.array(out)

    def _psi_derivs(self, x, y, z):
        f = 1.0 - 1j * (z - self.z_focus) / self.zR
        g = 1.0 / (self.w2 * f)
        r2 = x * x + y * y
        psi = np.exp(-r2 * g) / f
        px = -2.0 * x * g * psi
        pxx = (-2.0 * g + 4.0 * x * x * g * g) * psi
        pxy = 4.0 * x * y * g * g * psi
        dz_env = (1j / self.zR) / f - 1j * r2 * g / (self.zR * f)
        pxz = (-2j * x * g / (self.zR * f)) * psi + dz_env * px
        return psi, px, pxx, pxy, pxz

    def potentials_complex(self, t, x, y, z):
        eta = t - z
        if not (0.0 <= eta <= self.T):
            return np.zeros(3, complex), np.zeros(3, complex)
        W, _ = window(eta, self.T, self.delta)
        A, _ = ff.FocusedPulse.potentials_complex(self, t, x, y, z)
        psi, px, *_ = self._psi_derivs(x, y, z)
        Phi = -self.a_pot * self.c * np.exp(1j * self.phi) * px * self.I(eta)
        return W * A, Phi

    def static_remnant(self, x, y, z):
        """Phi_w left at eta = T (zero for the unwindowed model)."""
        psi, px, *_ = self._psi_derivs(x, y, z)
        return float(np.sum(-self.a_pot * self.c * np.exp(1j * self.phi) * px * self.I(self.T)).real)

    def fields(self, t, x, y, z):
        eta = t - z
        if eta <= 0.0 or eta >= self.T:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        E, B, Ax, _ = untruncated_fields(self, t, x, y, z)
        W, dW = window(eta, self.T, self.delta)
        psi, px, pxx, pxy, pxz = self._psi_derivs(x, y, z)
        Ij = self.I(eta)
        pre = -self.a_pot * self.c * np.exp(1j * self.phi)
        carrier = np.exp(1j * self.nu * eta)
        A = self.a_pot * self.c * psi * np.exp(1j * (self.nu * eta + self.phi))
        dtA = np.sum(1j * self.nu * A).real
        # grad Phi_w = pre * [grad(d_x psi) I(eta) + d_x psi * W e^{i nu eta} * grad(eta)],  grad(eta) = -z
        gx = np.sum(pre * pxx * Ij).real
        gy = np.sum(pre * pxy * Ij).real
        gz = np.sum(pre * (pxz * Ij - px * W * carrier)).real
        Ew = (-(dW * Ax + W * dtA) - gx, -gy, -gz)
        Bw = (W * B[0], W * B[1] - dW * Ax, W * B[2])
        return Ew, Bw


class WindowedPlaneWave:
    """Plane wave with potential W(eta) [a_loc(eta) - a_loc(0) + A_edge] (interface of physics.LaserPulse).

    ``LocalPlaneWave`` matches the on-site FIELD of the focused model; its potential a_loc differs
    from the focused A_x at O(eps^2) and need not take the focused value A_edge = A_x(r0, eta = 0)
    at the edges (a_loc is periodic with period T, so a_loc(T) = a_loc(0)).  The reference is
    therefore switched off from the value A_edge that the windowed focused potential W A_x starts
    from at r0, so that both receive the same switching kick at the initial position."""

    def __init__(self, base, delta, a_edge=0.0):
        self.b, self.delta = base, float(delta)
        self.T, self.omega, self.N = base.T, 1.0, base.N
        a0x, a0y = (float(v) for v in base.a(0.0))
        self.a_start = (a0x - a_edge, a0y)

    def a(self, eta):
        ax, ay = self.b.a(eta)
        W, _ = window(np.asarray(eta, float), self.T, self.delta)
        return W * (ax - self.a_start[0]), W * (ay - self.a_start[1])

    def dadEta(self, eta):
        ax, ay = self.b.a(eta)
        ax, ay = ax - self.a_start[0], ay - self.a_start[1]
        dx, dy = self.b.dadEta(eta)
        W, dW = window(np.asarray(eta, float), self.T, self.delta)
        return W * dx + dW * ax, W * dy + dW * ay


# --------------------------------------------------------------------------------------------
# 1-2. values and jump-condition defects at the switching surfaces
# --------------------------------------------------------------------------------------------
def boundary_values(p, r, eta_b, side):
    """Fields at eta_b approached from inside the pulse; one-sided derivative by 2nd-order differences."""
    x, y, z = r
    h = 1e-4 * side                      # side = +1 at eta = 0 (inside is eta > 0), -1 at eta = T
    E, B, Ax, Phi = untruncated_fields(p, z + eta_b, x, y, z)
    E1, *_ = untruncated_fields(p, z + eta_b + h, x, y, z)
    E2, *_ = untruncated_fields(p, z + eta_b + 2 * h, x, y, z)
    dE = (-3 * E + 4 * E1 - E2) / (2 * h)
    defects = dict(E_z=abs(E[2]), B_z=abs(B[2]), By_minus_Ex=abs(B[1] - E[0]), Bx_plus_Ey=abs(B[0] + E[1]))
    return dict(A_x=float(Ax), Phi=float(Phi), E=E.tolist(), B=B.tolist(), dE_deta_inside=dE.tolist(),
                max_abs_field=float(max(np.abs(E).max(), np.abs(B).max())),
                max_jump_defect=float(max(defects.values())), defects={k: float(v) for k, v in defects.items()})


# --------------------------------------------------------------------------------------------
# 2b. finite-difference Maxwell residuals near the switching surfaces
# --------------------------------------------------------------------------------------------
def fd(fun, pt, i, h):
    def at(s):
        q = list(pt)
        q[i] += s
        return np.asarray(fun(*q), float)
    return (-at(2 * h) + 8 * at(h) - 8 * at(-h) + at(-2 * h)) / (12 * h)


def maxwell_residuals(p, pt, h):
    F = lambda *q: np.concatenate([np.asarray(v, float) for v in p.fields(*q)])   # noqa: E731
    d = [fd(F, pt, i, h) for i in range(4)]          # derivatives along t, x, y, z of (E, B)
    dt, dx, dy, dz = d
    gauss = dx[0] + dy[1] + dz[2]
    div_b = dx[3] + dy[4] + dz[5]
    curl_e = np.array([dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]])
    curl_b = np.array([dy[5] - dz[4], dz[3] - dx[5], dx[4] - dy[3]])
    return dict(gauss=float(abs(gauss)), div_b=float(abs(div_b)),
                faraday=float(np.abs(curl_e + dt[3:]).max()), ampere=float(np.abs(curl_b - dt[:3]).max()))


# --------------------------------------------------------------------------------------------
# 4. focused trajectory against its plane-wave reference, for a given boundary treatment
# --------------------------------------------------------------------------------------------
def angle(a, b):
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def compare(cfg, N, w0_lam, mode, r0_spec, u_sp, phi, delta=None, lorenz=False):
    w0 = TWO_PI * w0_lam
    zR0 = w0 ** 2 / 2.0
    r0 = (r0_spec[0] * w0, r0_spec[1] * w0, r0_spec[2] * zR0)
    if delta is None:
        p = ff.FocusedPulse(cfg["a0"], N, phi, w0, mode=mode)
        pw = ff.LocalPlaneWave(p, r0)
    else:
        cls = LorenzWindowedFocusedPulse if lorenz else WindowedFocusedPulse
        p = cls(cfg["a0"], N, phi, w0, mode=mode, delta=delta)
        A_edge = float(np.sum(ff.FocusedPulse.potentials_complex(p, r0[2], *r0)[0]).real)
        pw = WindowedPlaneWave(ff.LocalPlaneWave(p, r0), delta, a_edge=A_edge)
    u_i = to.four_velocity(u_sp)
    zeta_i = np.array([0.0, 0.0, 1.0])
    S_i = to.spin_four_vector(u_i, zeta_i)
    r = ff.integrate_focused(p, r0, u_i, S_i, rtol=cfg["rtol"], atol=cfg["atol"], n_out=cfg["n_out"])
    zeta_f = to.rest_frame_polarization(r["u"], r["S"])
    dz = 0.0
    for k in range(len(r["tau"])):
        uf, (dax, _) = to.volkov(pw, r["eta"][k], u_i)
        Sf = to.transfer_operator_linear(dax, u_i) @ S_i
        dz = max(dz, float(np.linalg.norm(zeta_f[:, k] - to.rest_frame_polarization(uf, Sf))))
    zf = zeta_f[:, -1]
    return dict(delta_kappa=float(np.max(np.abs(r["kappa"] / r["kappa"][0] - 1.0))),
                delta_zeta=dz, net_rotation_rad=angle(zf, zeta_i),
                net_Sigma_signed_rad=float(np.arctan2(-zf[0], zf[2])),
                final_zeta=zf.tolist(), left_pulse=bool(r["left_pulse"]))


def model_specs(deltas):
    """(label, delta, lorenz) for the boundary treatments compared."""
    specs = [("truncated", None, False)]
    specs += [(f"window A,Phi delta={d}", d, False) for d in deltas]
    specs += [(f"Lorenz window delta={d}", d, True) for d in deltas]
    return specs


def build(spec, a0, N, phi, w0, mode):
    label, d, lor = spec
    if d is None:
        return ff.FocusedPulse(a0, N, phi, w0, mode=mode)
    cls = LorenzWindowedFocusedPulse if lor else WindowedFocusedPulse
    return cls(a0, N, phi, w0, mode=mode, delta=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = paths.load_config("focused_boundaries")
    name = "focused_boundaries" + ("_smoke" if args.smoke else "")
    out = dict(config=cfg, smoke=args.smoke)
    rows = []
    with paths.Tee("check_focused_boundaries" + ("_smoke" if args.smoke else "")):
        a0 = cfg["a0"]
        # ---- 1-2 boundary values -----------------------------------------------------------
        print("1-2. fields at the switching surfaces (approached from inside the pulse), divided by a0")
        print("     jump defect = max(|E_z|, |B_z|, |B_y - E_x|, |B_x + E_y|): zero for a Maxwell-consistent switch-off")
        bv = []
        waists = cfg["boundary_waists"][:1] if args.smoke else cfg["boundary_waists"]
        for mode in cfg["modes"]:
            for N in cfg["N_list"]:
                for w in waists:
                    p = ff.FocusedPulse(a0, N, cfg["phi"], TWO_PI * w, mode=mode)
                    for label, spec in cfg["positions"].items():
                        r = (spec[0] * p.w0, spec[1] * p.w0, spec[2] * p.w0 ** 2 / 2)
                        for edge, eb, side in (("start", 0.0, 1), ("end", p.T, -1)):
                            v = boundary_values(p, r, eb, side)
                            v.update(mode=mode, N=N, w0_over_lambda=w, position=label, edge=edge,
                                     eps=1.0 / p.w0)
                            bv.append(v)
                    sel = [v for v in bv if v["mode"] == mode and v["N"] == N and v["w0_over_lambda"] == w]
                    for v in sel:
                        print(f"   {mode:14s} N={N} w0={w:4.1f} lam {v['position']:22s} {v['edge']:5s} "
                              f"|A_x|={abs(v['A_x']) / a0:.2e} |Phi|={abs(v['Phi']) / a0:.2e} "
                              f"max|F|={v['max_abs_field'] / a0:.2e} defect={v['max_jump_defect'] / a0:.2e} "
                              f"|dE/deta|={np.max(np.abs(v['dE_deta_inside'])) / a0:.2e}", flush=True)
        out["boundary_values"] = bv
        on_axis = [v for v in bv if v["position"] == "on axis, focus"]
        off_axis = [v for v in bv if v["position"] != "on axis, focus"]
        out["boundary_summary"] = dict(
            on_axis_max_abs_field_over_a0=max(v["max_abs_field"] for v in on_axis) / a0,
            on_axis_max_abs_potential_over_a0=max(max(abs(v["A_x"]), abs(v["Phi"])) for v in on_axis) / a0,
            on_axis_max_jump_defect_over_a0=max(v["max_jump_defect"] for v in on_axis) / a0,
            on_axis_max_abs_dE_deta_over_a0=max(np.max(np.abs(v["dE_deta_inside"])) for v in on_axis) / a0,
            off_axis_max_abs_field_over_a0=max(v["max_abs_field"] for v in off_axis) / a0,
            off_axis_max_abs_potential_over_a0=max(max(abs(v["A_x"]), abs(v["Phi"])) for v in off_axis) / a0,
            off_axis_max_jump_defect_over_a0=max(v["max_jump_defect"] for v in off_axis) / a0)
        # scaling of the off-axis defect with the waist
        scal = {}
        for mode in cfg["modes"]:
            for label in cfg["positions"]:
                if label == "on axis, focus":
                    continue
                pts = sorted([(v["w0_over_lambda"], v["eps"], v["max_jump_defect"]) for v in bv
                              if v["mode"] == mode and v["position"] == label and v["N"] == 2 and v["edge"] == "start"])
                if len(pts) >= 2 and all(q[2] > 0 for q in pts):
                    e = float(np.polyfit(np.log([q[1] for q in pts]), np.log([q[2] for q in pts]), 1)[0])
                    scal[f"{mode}, {label}"] = dict(exponent_in_eps=e,
                                                    defect_over_a0_eps=[q[2] / a0 / q[1] for q in pts])
        out["defect_scaling_N2_start"] = scal
        for k, v in scal.items():
            print(f"   defect ~ eps^{v['exponent_in_eps']:.2f}   ({k}, N = 2, start)")
        print("   summary:", {k: f"{v:.2e}" for k, v in out["boundary_summary"].items()})

        # ---- 2b Maxwell residuals near the switching surfaces --------------------------------
        print("\n2b. Maxwell residuals by finite differences (divided by a0) near the switching surfaces")
        rng = np.random.default_rng(cfg["seed"])
        mx = []
        for spec in model_specs(cfg["window_deltas"]):
            model = spec[0]
            for mode in cfg["modes"]:
                w = cfg["maxwell_waist"]
                p = build(spec, a0, 2, cfg["phi"], TWO_PI * w, mode)
                for region, (lo, hi) in cfg["maxwell_regions"].items():
                    worst = dict(gauss=0.0, div_b=0.0, faraday=0.0, ampere=0.0)
                    npts = 4 if args.smoke else cfg["maxwell_points"]
                    for _ in range(npts):
                        eta = rng.uniform(lo, hi)
                        if region.startswith("end"):
                            eta = p.T - eta
                        z = rng.uniform(-0.5, 0.5) * p.w0 ** 2 / 2
                        x, y = rng.uniform(-0.7, 0.7, 2) * p.w0
                        res = maxwell_residuals(p, (z + eta, x, y, z), cfg["fd_step"])
                        worst = {k: max(worst[k], res[k]) for k in worst}
                    rec = dict(model=model, mode=mode, w0_over_lambda=w, region=region,
                               paraxial_remainder_4eps4=4.0 / p.w0 ** 4, **{k: v / a0 for k, v in worst.items()})
                    if spec[2]:
                        rec["static_remnant_Phi_over_a0_at_x0=w0/2"] = abs(p.static_remnant(0.5 * p.w0, 0.0, 0.0)) / a0
                    mx.append(rec)
                    print(f"   {model:24s} {mode:14s} {region:28s} Gauss {rec['gauss']:.1e}  Ampere {rec['ampere']:.1e}  "
                          f"Faraday {rec['faraday']:.1e}  divB {rec['div_b']:.1e}   (4 eps^4 = {rec['paraxial_remainder_4eps4']:.1e})",
                          flush=True)
        out["maxwell_near_boundaries"] = mx

        # ---- 4 robustness of the reported numbers -------------------------------------------
        print("\n4. focused-pulse diagnostics: truncated fields versus potentials switched off smoothly")
        cases = cfg["comparison_cases"][:2] if args.smoke else cfg["comparison_cases"]
        deltas = cfg["window_deltas"][:1] if args.smoke else cfg["window_deltas"]
        for c in cases:
            base = compare(cfg, c["N"], c["w0_over_lambda"], c["mode"], c["r0_spec"], c["u"], c.get("phi", cfg["phi"]))
            line = dict(case=c["label"], model="truncated", **base)
            rows.append(line)
            print(f"   {c['label']}")
            print(f"      {'truncated':24s}: delta_kappa {base['delta_kappa']:.4e}  delta_zeta {base['delta_zeta']:.4e}  "
                  f"net {base['net_rotation_rad']:.4e} rad", flush=True)
            for spec in model_specs(deltas)[1:]:
                d = spec[1]
                r = compare(cfg, c["N"], c["w0_over_lambda"], c["mode"], c["r0_spec"], c["u"], c.get("phi", cfg["phi"]),
                            delta=d, lorenz=spec[2])
                rec = dict(case=c["label"], model=spec[0], **r,
                           change_delta_kappa=r["delta_kappa"] - base["delta_kappa"],
                           change_delta_zeta=r["delta_zeta"] - base["delta_zeta"],
                           change_net_rotation=r["net_rotation_rad"] - base["net_rotation_rad"],
                           rel_change_net_rotation=(r["net_rotation_rad"] - base["net_rotation_rad"])
                           / max(base["net_rotation_rad"], 1e-300),
                           rel_change_delta_zeta=(r["delta_zeta"] - base["delta_zeta"]) / max(base["delta_zeta"], 1e-300),
                           rel_change_delta_kappa=(r["delta_kappa"] - base["delta_kappa"]) / max(base["delta_kappa"], 1e-300))
                rows.append(rec)
                print(f"      {spec[0]:24s}: delta_kappa {r['delta_kappa']:.4e} ({rec['rel_change_delta_kappa']:+.1%})  "
                      f"delta_zeta {r['delta_zeta']:.4e} ({rec['rel_change_delta_zeta']:+.1%})  "
                      f"net {r['net_rotation_rad']:.4e} rad ({rec['rel_change_net_rotation']:+.1%})", flush=True)
        out["comparisons"] = rows

        # CEP dependence of the on-axis net rotation with both treatments (w0 = 10 lambda, N = 2)
        if not args.smoke:
            print("\n4b. CEP dependence of the on-axis net rotation at w0 = 10 lambda, N = 2")
            phis = np.arange(cfg["cep_n_phi"]) * TWO_PI / cfg["cep_n_phi"]
            cepd = {}
            for model, d, lor in model_specs(cfg["window_deltas"]):
                vals = [compare(cfg, 2, 10, "isodiffracting", (0, 0, 0), [0, 0, 0], ph, delta=d, lorenz=lor)["net_Sigma_signed_rad"]
                        for ph in phis]
                vals = np.array(vals)
                fit = np.linalg.lstsq(np.c_[np.sin(phis), np.cos(phis), np.ones_like(phis)], vals, rcond=None)[0]
                cepd[model] = dict(net_Sigma_rad=vals.tolist(), max_abs_rad=float(np.max(np.abs(vals))),
                                   fit_sin_cos_const=fit.tolist(), coefficient_sin_times_kw0sq=float(fit[0] * (TWO_PI * 10) ** 2))
                print(f"   {model:16s}: max |net| = {cepd[model]['max_abs_rad']:.4e} rad;  fit {fit[0]:+.3e} sin + {fit[1]:+.3e} cos "
                      f"+ {fit[2]:+.1e};  sin coefficient x (k w0)^2 = {cepd[model]['coefficient_sin_times_kw0sq']:.4f}", flush=True)
            out["cep_dependence"] = cepd

        # worst relative changes
        ch = [r for r in rows if r["model"] != "truncated"]
        out["summary"] = dict(
            max_abs_rel_change_net_rotation=max(abs(r["rel_change_net_rotation"]) for r in ch),
            max_abs_rel_change_delta_zeta=max(abs(r["rel_change_delta_zeta"]) for r in ch),
            max_abs_rel_change_delta_kappa=max(abs(r["rel_change_delta_kappa"]) for r in ch),
            max_abs_change_net_rotation_rad=max(abs(r["change_net_rotation"]) for r in ch))
        print("\nSUMMARY", {k: f"{v:.3e}" for k, v in out["summary"].items()})
        path = paths.save_result(name, out)
        if not args.smoke:
            cols = ["case", "model", "delta_kappa", "delta_zeta", "net_rotation_rad", "net_Sigma_signed_rad",
                    "rel_change_delta_kappa", "rel_change_delta_zeta", "rel_change_net_rotation"]
            with open(os.path.join(paths.RESULTS, "focused_boundaries.csv"), "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                wr.writeheader()
                wr.writerows(rows)
        print("wrote", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
