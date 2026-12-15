"""Focused-pulse model for assessing the plane-wave approximation (Report A, comment 2).

Units: lengths in c/omega_L, times in 1/omega_L (k = 1), fields as in the article
(E_bar = |e|E/(m c omega_L), plane-wave limit E_x = -d a_x/d eta), charge q = -1.

Construction.  Inside its support the cos^2 pulse of the article is EXACTLY a
three-colour field,

    a0 sin^2(eta/2N) cos(eta + phi0) = a0 sum_j c_j cos(nu_j eta + phi0),
    (c_j, nu_j) = (1/2, 1), (-1/4, 1 + 1/N), (-1/4, 1 - 1/N).

Each colour is focused as a fundamental paraxial Gaussian beam of the vector
potential, linearly polarized along x,

    A_x^(j) = a_pot c_j Re{ psi_j(r, z) exp[i (nu_j (t - z) + phi0)] },
    psi_j = f_j^-1 exp[-r^2/(w_j^2 f_j)],   f_j = 1 - i z/z_Rj,   z_Rj = nu_j w_j^2 / 2,

which solves the paraxial wave equation for that colour exactly, so that no
slowly-varying-envelope approximation in time is made.  Two choices of the waists:

    "isodiffracting"  common Rayleigh range z_R = w0^2/2 (w_j^2 = w0^2/nu_j): the on-axis
                      waveform is the plane-wave pulse at every z, times 1/f(z);
    "equal_waist"     common waist w_j = w0.

The scalar potential follows from the Lorenz gauge, Phi_j = (i/nu_j) d_x A_x^(j), and
ALL fields are derived from the potentials without further truncation:

    E = -d_t A - grad Phi,     B = curl A.

Consequently div B = 0 and Faraday's law hold identically, while Gauss's and
Ampere's laws hold up to the paraxial remainder d_z^2 psi, of relative order
(k z_R)^-2 = 4 eps^4, eps = 1/(k w0).  ``tests/test_focused_fields.py`` checks both
statements by finite differences.  The longitudinal components E_z, B_z and the
second-order corrections to the transverse fields are thus included.

Amplitude convention.  a0 is the on-axis focal FIELD amplitude of the central colour;
the vector-potential amplitude a_pot = a0/(1 - 2 eps^2) is slightly larger because of
the scalar-potential term in E_x.

Comparison period.  The three-colour field is periodic in eta with period 2 pi N.  The
comparison with the plane-wave model is made over one period, from the node eta = 0 to
the node eta = 2 pi N, and the model field is set to zero outside it.  On the axis the
nodes are the double zeros of the cos^2 pulse; off the axis (isodiffracting) or at
O(eps^2) (equal waist) the three colours cancel only approximately there.

Decomposition (``terms``).  Writing C = -i nu (1 + d_xx/nu^2) A for the complex transverse
field common to E_x and B_y, the full field is the plane wave with the on-site waveform at
a reference point r_ref,  E_x = B_y = C(r_ref),  plus four corrections that vanish in the
plane-wave limit:

    "transverse_variation"    C(x, y, z_ref) - C(r_ref)     amplitude/phase across the beam
    "longitudinal_variation"  C(x_ref, y_ref, z) - C(r_ref) amplitude, Gouy phase along z
    "mismatch"                B_y - E_x = [d_z ln psi + (i/nu) d_xx] A   (zero on the axis)
    "longitudinal"            E_z, B_z (and E_y)             longitudinal field components

``terms=None`` gives the full Maxwell-consistent model (all corrections, with the two
variations combined exactly).  A subset gives the reference plane wave plus only those
corrections: such fields are NOT Maxwell consistent and serve only to attribute the
deviation from the plane-wave result to its sources; ``terms=()`` is the plane wave.
"""
import numpy as np
from scipy.integrate import solve_ivp

from . import paths  # noqa: F401
from physics import A_E, lorentz_rhs, bmt_rhs

ALL_TERMS = ("transverse_variation", "longitudinal_variation", "mismatch", "longitudinal")


class FocusedPulse:
    def __init__(self, a0, N, phi, w0, mode="isodiffracting", z_focus=0.0, terms=None,
                 r_ref=(0.0, 0.0, 0.0)):
        self.a0, self.N, self.phi, self.w0, self.mode, self.z_focus = a0, N, phi, w0, mode, z_focus
        self.T = 2.0 * np.pi * N
        self.eps = 1.0 / w0                               # k = 1
        self.c = np.array([0.5, -0.25, -0.25])
        self.nu = np.array([1.0, 1.0 + 1.0 / N, 1.0 - 1.0 / N])
        if mode == "isodiffracting":
            self.zR = np.full(3, w0 ** 2 / 2.0)
            self.w2 = 2.0 * self.zR / self.nu
        elif mode == "equal_waist":
            self.w2 = np.full(3, float(w0) ** 2)
            self.zR = self.nu * self.w2 / 2.0
        else:
            raise ValueError("mode must be 'isodiffracting' or 'equal_waist'")
        self.a_pot = a0 / (1.0 - 2.0 / self.w2[0])
        if terms is not None:
            unknown = set(terms) - set(ALL_TERMS)
            if unknown:
                raise ValueError(f"unknown terms {unknown}")
            terms = frozenset(terms)
        self.terms = terms
        self.r_ref = tuple(r_ref)
        self.omega = 1.0

    # -- building blocks ------------------------------------------------------
    def _logs(self, x, y, z):
        """f, g = 1/(w^2 f), psi and the logarithmic derivatives of A_x^(j) (arrays over colours)."""
        f = 1.0 - 1j * (z - self.z_focus) / self.zR
        g = 1.0 / (self.w2 * f)
        r2 = x * x + y * y
        psi = np.exp(-r2 * g) / f
        dx = -2.0 * x * g
        dy = -2.0 * y * g
        dxx = -2.0 * g + 4.0 * x * x * g * g
        dxy = 4.0 * x * y * g * g
        dz_env = (1j / self.zR) / f - 1j * r2 * g / (self.zR * f)          # d_z ln psi
        dzx = -2j * x * g / (self.zR * f) + (dz_env - 1j * self.nu) * dx     # (d_z d_x A)/A
        return psi, dx, dy, dxx, dxy, dz_env, dzx

    def potentials_complex(self, t, x, y, z):
        """Complex A_x^(j) and Phi_j of the full model (arrays over colours)."""
        psi, dx, *_ = self._logs(x, y, z)
        A = self.a_pot * self.c * psi * np.exp(1j * (self.nu * (t - z) + self.phi))
        return A, (1j / self.nu) * dx * A

    def local_field_amplitudes(self, x0, y0, z0):
        """Complex b_j with on-site E_x(eta) = -d/d eta Re sum_j b_j exp[i (nu_j eta + phi0)],
        i.e. b_j = (1 + d_xx/nu_j^2) a_pot c_j psi_j: the plane wave with the same E_x waveform."""
        psi, _, _, dxx, *_ = self._logs(x0, y0, z0)
        return self.a_pot * self.c * psi * (1.0 + dxx / self.nu ** 2)

    def fields(self, t, x, y, z):
        """(E, B) at one space-time point, each a tuple of three reals."""
        eta = t - z
        if eta < 0.0 or eta > self.T:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        nu = self.nu
        carrier = np.exp(1j * (nu * eta + self.phi))
        psi, dx, dy, dxx, dxy, dz_env, dzx = self._logs(x, y, z)
        A = self.a_pot * self.c * psi * carrier
        if self.terms is None:                                   # full, Maxwell-consistent model
            Ex = np.sum((-1j * nu - (1j / nu) * dxx) * A).real
            By = np.sum((dz_env - 1j * nu) * A).real
            Ey = np.sum(-(1j / nu) * dxy * A).real
            Ez = np.sum(-(1j / nu) * dzx * A).real
            Bz = np.sum(-dy * A).real
            return (Ex, Ey, Ez), (0.0, By, Bz)

        # reference plane wave plus selected corrections (attribution only)
        x0, y0, z0 = self.r_ref

        def common(xx, yy, zz):
            p, _, _, d2, *_ = self._logs(xx, yy, zz)
            return -1j * nu * (1.0 + d2 / nu ** 2) * self.a_pot * self.c * p * carrier

        C = common(x0, y0, z0)
        tv, lv = "transverse_variation" in self.terms, "longitudinal_variation" in self.terms
        if tv and lv:
            C = common(x, y, z)
        elif tv:
            C = common(x, y, z0)
        elif lv:
            C = common(x0, y0, z)
        Ex = np.sum(C).real
        By = Ex
        if "mismatch" in self.terms:
            By += np.sum((dz_env + (1j / nu) * dxx) * A).real
        Ey = Ez = Bz = 0.0
        if "longitudinal" in self.terms:
            Ey = np.sum(-(1j / nu) * dxy * A).real
            Ez = np.sum(-(1j / nu) * dzx * A).real
            Bz = np.sum(-dy * A).real
        return (Ex, Ey, Ez), (0.0, By, Bz)


class LocalPlaneWave:
    """Plane wave with the on-site E_x waveform of a focused field at the point r0.

    It has the interface of ``physics.LaserPulse`` (a, dadEta, T, omega, N), so that the
    exact plane-wave formulas (Volkov orbit, transfer operator) apply to it.  The FIELD,
    not the vector potential, is matched: the two differ at relative order eps^2 through
    the scalar potential."""

    def __init__(self, focused, r0):
        self.f, self.r0 = focused, tuple(r0)
        self.T, self.omega, self.N = focused.T, 1.0, focused.N
        self.amp = focused.local_field_amplitudes(*r0)

    def a(self, eta):
        eta = np.asarray(eta, dtype=float)
        val = sum((self.amp[j] * np.exp(1j * (self.f.nu[j] * eta + self.f.phi))).real for j in range(3))
        return val, np.zeros_like(eta)

    def dadEta(self, eta):
        eta = np.asarray(eta, dtype=float)
        val = sum((1j * self.f.nu[j] * self.amp[j] * np.exp(1j * (self.f.nu[j] * eta + self.f.phi))).real
                  for j in range(3))
        return val, np.zeros_like(eta)


def integrate_focused(pulse, r0, u_i, S_i, a_e=A_E, eta_i=0.0, rtol=1e-12, atol=1e-14, n_out=2000,
                      tau_factor=4.0):
    """Lorentz + BMT equations in the focused field, in proper time (12 equations).

    The electron is at r0 with four-velocity u_i when its local phase t - z equals eta_i.
    Integration stops when the local phase reaches the end of the comparison period (event)."""
    kappa_i = u_i[0] - u_i[3]

    def rhs(tau, y):
        E, B = pulse.fields(y[0], y[1], y[2], y[3])
        u4, S4 = y[4:8], y[8:12]
        return np.concatenate([u4, lorentz_rhs(E, B, u4), bmt_rhs(E, B, u4, S4, a_e)])

    def end_of_pulse(tau, y):
        return (y[0] - y[3]) - pulse.T
    end_of_pulse.terminal = True
    end_of_pulse.direction = 1.0

    y0 = np.array([r0[2] + eta_i, r0[0], r0[1], r0[2], *u_i, *S_i], dtype=float)
    tau_max = tau_factor * (pulse.T - eta_i) / kappa_i + 10.0
    # the carrier phase advances at the rate kappa in proper time: resolve it in any case
    sol = solve_ivp(rhs, (0.0, tau_max), y0, method="DOP853", rtol=rtol, atol=atol, events=end_of_pulse,
                    dense_output=True, max_step=0.25 / kappa_i)
    if not sol.success:
        raise RuntimeError(sol.message)
    left = len(sol.t_events[0]) > 0
    tau_end = sol.t_events[0][0] if left else sol.t[-1]
    tau = np.linspace(0.0, tau_end, n_out)
    y = sol.sol(tau)
    return dict(tau=tau, t=y[0], x=y[1], y=y[2], z=y[3], eta=y[0] - y[3], u=y[4:8], S=y[8:12],
                kappa=y[4] - y[7], left_pulse=left, nfev=sol.nfev)
