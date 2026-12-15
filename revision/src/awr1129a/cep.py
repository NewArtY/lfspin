"""CEP dependence of the peak vector potential and of the peak polarization angle.

For linear polarization and an electron initially at rest (Eq. (15) of the article)

    Sigma(a) = 2 arctan(a/2) + a_e a           (odd and strictly increasing in a),

so max_eta |Sigma| = Sigma(a_max) with a_max = a0 b(phi0),

    b(phi0) = max_eta | f(eta) cos(eta + phi0) |          (unit-amplitude waveform).

With b_plus = max_phi0 b and b_minus = min_phi0 b the CEP-induced spread of the
peak angle splits exactly into a g = 2 part and an anomalous part,

    D(a0)  = D0(a0) + Da(a0),
    D0(a0) = 2 [arctan(a0 b_plus/2) - arctan(a0 b_minus/2)],
    Da(a0) = a_e a0 (b_plus - b_minus),

because both terms of Sigma are increasing functions of b.  D0 is NOT monotonic:

    dD0/da0 = 0  at  a0* = 2/sqrt(b_plus b_minus),
    D0(a0*) = 4 arctan sqrt(b_plus/b_minus) - pi,
    D0 -> (4/a0)(1/b_minus - 1/b_plus)   for a0 >> 1,

whereas Da grows linearly without bound.

The envelope is f = sin^2(eta/2N) on [0, 2 pi N] (the cos^2 envelope of the
article) unless another callable is supplied.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from . import paths  # noqa: F401
from physics import A_E


def envelope_sin2(eta, N):
    return np.sin(eta / (2.0 * N)) ** 2


def peak_factor(N, phi, envelope=envelope_sin2, n_grid=None, return_location=False):
    """b(phi) = max_eta |f(eta) cos(eta + phi)| to machine precision.

    A uniform grid locates every local maximum of the oscillating waveform (there
    are 2N of them); the three highest are then polished with a bounded Brent
    search, so the result does not depend on the grid."""
    T = 2.0 * np.pi * N
    n_grid = n_grid or 400 * N + 1
    eta = np.linspace(0.0, T, n_grid)

    def g(x):
        return np.abs(envelope(x, N) * np.cos(x + phi))

    y = g(eta)
    idx = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    best, where = 0.0, None
    for i in sorted(idx, key=lambda j: -y[j])[:3]:
        res = minimize_scalar(lambda x: -g(x), bounds=(eta[i - 1], eta[i + 1]), method="bounded",
                              options=dict(xatol=1e-13))
        if -res.fun > best:
            best, where = float(-res.fun), float(res.x)
    return (best, where) if return_location else best


def b_extremes(N, envelope=envelope_sin2, n_phi=721):
    """b_plus, b_minus and the CEP values at which they are attained.

    b has period pi and is even about phi = 0 and phi = pi/2 for a symmetric
    envelope with an integer number of cycles, so the extremes are searched on
    [0, pi/2] by a scan followed by local refinement; no symmetry is assumed in
    the search itself (the returned locations can be compared with 0 and pi/2)."""
    phis = np.linspace(0.0, np.pi, n_phi)
    b = np.array([peak_factor(N, p, envelope) for p in phis])
    i_max, i_min = int(np.argmax(b)), int(np.argmin(b))

    def refine(i, sign):
        lo, hi = phis[max(i - 1, 0)], phis[min(i + 1, n_phi - 1)]
        res = minimize_scalar(lambda p: sign * peak_factor(N, p, envelope), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-12))
        return float(res.x), float(sign * res.fun)

    phi_max, b_plus = refine(i_max, -1.0)
    phi_min, b_minus = refine(i_min, +1.0)
    # the scan values at the grid points themselves are also candidates (kinks)
    b_plus = max(b_plus, float(b[i_max]))
    if b[i_min] < b_minus:
        b_minus, phi_min = float(b[i_min]), float(phis[i_min])
    return dict(b_plus=b_plus, b_minus=b_minus, phi_at_b_plus=phi_max, phi_at_b_minus=phi_min,
                scan_phi=phis, scan_b=b)


def sigma(a, a_e=A_E):
    return 2.0 * np.arctan(np.asarray(a) / 2.0) + a_e * np.asarray(a)


def spread_terms(a0, b_plus, b_minus, a_e=A_E):
    """(D0, Da, D) in radians."""
    a0 = np.asarray(a0, dtype=float)
    d0 = 2.0 * (np.arctan(a0 * b_plus / 2.0) - np.arctan(a0 * b_minus / 2.0))
    da = a_e * a0 * (b_plus - b_minus)
    return d0, da, d0 + da


def landmarks(b_plus, b_minus, a_e=A_E):
    """Characteristic amplitudes of D(a0), all in closed form or by a scalar root."""
    from scipy.optimize import brentq
    a_star = 2.0 / np.sqrt(b_plus * b_minus)
    d0_max = 4.0 * np.arctan(np.sqrt(b_plus / b_minus)) - np.pi

    def diff(a0):
        d0, da, _ = spread_terms(a0, b_plus, b_minus, a_e)
        return d0 - da

    a_cross = brentq(diff, a_star, 1e6)                      # D0 = Da
    # total spread: dD/da0 changes sign twice (maximum near a_star, minimum at large a0);
    # the sign changes are located on a logarithmic scan and refined, not assumed
    def dD(a0):
        return (b_plus / (1 + (a0 * b_plus / 2) ** 2) - b_minus / (1 + (a0 * b_minus / 2) ** 2)
                + a_e * (b_plus - b_minus))

    grid = np.logspace(-3, 6, 9001)
    vals = dD(grid)
    roots = [brentq(dD, grid[i], grid[i + 1]) for i in np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]]
    if len(roots) != 2:
        raise RuntimeError(f"expected a maximum and a minimum of the total spread, found {len(roots)} stationary points")
    a_max_total, a_min_total = roots
    return dict(a0_star_D0_maximum=float(a_star), D0_maximum_rad=float(d0_max),
                a0_total_maximum=float(a_max_total), D_total_maximum_rad=float(spread_terms(a_max_total, b_plus, b_minus, a_e)[2]),
                a0_total_minimum=float(a_min_total), D_total_minimum_rad=float(spread_terms(a_min_total, b_plus, b_minus, a_e)[2]),
                a0_crossover_D0_equals_Da=float(a_cross),
                a0_crossover_asymptotic=float(2.0 / np.sqrt(a_e * b_plus * b_minus)),
                small_a0_anomalous_fraction=float(a_e / (1.0 + a_e)))


def large_N_expansion(N):
    """1 - b_minus for the cos^2 envelope: leading term and next order in 1/N^2.

        1 - b_minus = pi^2/(16 N^2) - (pi^2/32 + pi^4/768)/N^4 + O(N^-6)

    (envelope droop over a quarter carrier period; derived in the Supplemental Material)."""
    lead = np.pi ** 2 / (16.0 * N ** 2)
    nxt = (np.pi ** 2 / 32.0 + np.pi ** 4 / 768.0) / N ** 4
    return lead, lead - nxt
