"""Regime of validity of the classical model: quantum parameter and radiation reaction.

Quantum nonlinearity parameter in a plane wave (c = m = |e| = 1, time in 1/omega_L):

    chi_e(eta) = kappa * epsilon_L * |a_perp'(eta)|,   epsilon_L = hbar omega_L / (m_e c^2).

Radiation reaction (Landau-Lifshitz equation, Landau & Lifshitz, The Classical Theory
of Fields, Sec. 76) in the same variables, sigma = (2/3) alpha epsilon_L = (2/3) r_e omega_L/c
and s = sign(q) = -1:

    du^mu/dtau = s f^mu + sigma [ s (dF/dtau)^{mu nu} u_nu + F^{mu lam} f_lam + (f.f) u^mu ],
    f^mu = F^{mu nu} u_nu .

For a plane wave n_mu F^{mu nu} = 0, so only the last term changes kappa = n.u:

    d kappa/d eta = - sigma kappa^2 |a_perp'|^2
    =>  kappa(eta) = kappa_0 / (1 + sigma kappa_0 int_0^eta |a_perp'|^2 d eta'),

the plane-wave solution of the Landau-Lifshitz equation.  :func:`integrate_landau_lifshitz`
integrates the full equation numerically and makes no use of that closed form, so the two
can be compared.

The spin is transported along the radiating orbit by the BMT equation with the
Fermi-Walker term of the additional (non-Lorentz) acceleration, which keeps S.u = 0.
Radiative polarization (spin-dependent emission) is NOT included.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from . import paths  # noqa: F401
from physics import A_E, lorentz_rhs, bmt_rhs


def field_derivative_norm(pulse, eta):
    dax, day = pulse.dadEta(eta)
    return np.hypot(dax, day)


def max_field_derivative(pulse, n_grid=None):
    """max_eta |a_perp'(eta)| with its location, polished by a bounded search.

    Returns also the value on the grid alone and on a grid twice as fine, so that the
    convergence of the maximization can be read off."""
    N = pulse.N
    n_grid = n_grid or 2000 * N + 1
    out = {}
    for tag, n in (("grid", n_grid), ("grid_x2", 2 * n_grid - 1)):
        eta = np.linspace(0.0, pulse.T, n)
        out[tag] = float(np.max(field_derivative_norm(pulse, eta)))
    eta = np.linspace(0.0, pulse.T, n_grid)
    y = field_derivative_norm(pulse, eta)
    i = int(np.argmax(y))
    lo, hi = eta[max(i - 1, 0)], eta[min(i + 1, n_grid - 1)]
    res = minimize_scalar(lambda x: -float(field_derivative_norm(pulse, x)), bounds=(lo, hi), method="bounded",
                          options=dict(xatol=1e-13))
    out["refined"] = float(max(-res.fun, y[i]))
    out["eta_at_max"] = float(res.x)
    return out


def rr_integral(pulse, n=None):
    """int_0^T |a_perp'|^2 d eta.

    The integrand is one period of a smooth periodic function for integer N, so the
    trapezoid rule converges spectrally; two resolutions are returned as a check."""
    N = pulse.N
    n = n or 4000 * N
    vals = []
    for m in (n, 2 * n):
        eta = np.linspace(0.0, pulse.T, m + 1)
        vals.append(float(np.trapezoid(field_derivative_norm(pulse, eta) ** 2, eta)))
    return vals[1], abs(vals[1] - vals[0])


def kappa_landau_lifshitz(kappa0, sigma, integral):
    """Closed form of the light-front momentum under the Landau-Lifshitz force."""
    return kappa0 / (1.0 + sigma * kappa0 * integral)


def _plane_wave_fields(pulse, eta):
    dax, day = pulse.dadEta(eta)
    Ex, Ey = -pulse.omega * dax, -pulse.omega * day
    return (Ex, Ey, 0.0), (-Ey, Ex, 0.0)


def _second_derivative(pulse, eta, h=1e-5):
    """a_perp''(eta) by a centred difference of the analytic first derivative
    (relative error ~ h^2 ~ 1e-10; it multiplies sigma and enters only the Schott-like term)."""
    d1p, d2p = pulse.dadEta(eta + h)
    d1m, d2m = pulse.dadEta(eta - h)
    return (d1p - d1m) / (2 * h), (d2p - d2m) / (2 * h)


def integrate_landau_lifshitz(pulse, u_i, S_i, sigma, a_e=A_E, eta_span=None, rtol=1e-12, atol=1e-14,
                              n_out=400):
    """Lorentz + Landau-Lifshitz force and BMT spin transport, integrated in proper time.

    State: t, x, y, z, u^mu, S^mu.  Returns dict with eta, u (4, n), S (4, n), kappa and the
    accumulated int |a'|^2 d eta along the computed trajectory."""
    s = -1.0
    eta_i, eta_f = eta_span if eta_span else (0.0, pulse.T)

    def rhs(tau, y):
        t, z = y[0], y[3]
        u4, S4 = y[4:8], y[8:12]
        eta = pulse.omega * (t - z)
        E, B = _plane_wave_fields(pulse, eta)
        f = lorentz_rhs(E, B, u4) / s                       # f^mu = F^{mu nu} u_nu
        kappa = u4[0] - u4[3]
        d2x, d2y = _second_derivative(pulse, eta)
        Ed = (-pulse.omega * d2x, -pulse.omega * d2y, 0.0)
        Bd = (pulse.omega * d2y, -pulse.omega * d2x, 0.0)
        term1 = s * pulse.omega * kappa * (lorentz_rhs(Ed, Bd, u4) / s)     # s (dF/dtau) u, dF/dtau = omega kappa F'
        term2 = lorentz_rhs(E, B, f) / s                                    # F^{mu lam} f_lam
        ff = f[0] ** 2 - f[1] ** 2 - f[2] ** 2 - f[3] ** 2
        a_rr = sigma * (term1 + term2 + ff * u4)
        du = s * f + a_rr
        S_dot_arr = S4[0] * a_rr[0] - S4[1] * a_rr[1] - S4[2] * a_rr[2] - S4[3] * a_rr[3]
        dS = bmt_rhs(E, B, u4, S4, a_e) - u4 * S_dot_arr                    # Fermi-Walker term of a_rr
        dI = pulse.omega * kappa * (float(np.hypot(*pulse.dadEta(eta)))) ** 2  # d/dtau of int |a'|^2 d eta
        return np.concatenate([u4, du, dS, [dI]])

    kappa0 = u_i[0] - u_i[3]
    # with radiation losses kappa decreases, so the phase advances more slowly than kappa0 tau;
    # integrate until the particle has left the pulse (event: eta = eta_f)
    def left_pulse(tau, y):
        return pulse.omega * (y[0] - y[3]) - eta_f
    left_pulse.terminal = True
    left_pulse.direction = 1.0

    tau_max = 2.0 * (eta_f - eta_i) / (pulse.omega * kappa0) + 1.0
    y0 = np.array([eta_i / pulse.omega, 0.0, 0.0, 0.0, *u_i, *S_i, 0.0])
    sol = solve_ivp(rhs, (0.0, tau_max), y0, method="DOP853", rtol=rtol, atol=atol, events=left_pulse,
                    dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    tau_end = sol.t_events[0][0] if len(sol.t_events[0]) else sol.t[-1]
    tau = np.linspace(0.0, tau_end, n_out)
    y = sol.sol(tau)
    u, S = y[4:8], y[8:12]
    return dict(tau=tau, eta=pulse.omega * (y[0] - y[3]), u=u, S=S, kappa=u[0] - u[3], integral=y[12],
                left_pulse=bool(len(sol.t_events[0])),
                mass_shell_defect=float(np.max(np.abs(u[0] ** 2 - u[1] ** 2 - u[2] ** 2 - u[3] ** 2 - 1.0))),
                S_dot_u_defect=float(np.max(np.abs(S[0] * u[0] - S[1] * u[1] - S[2] * u[2] - S[3] * u[3]))))
