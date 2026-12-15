"""Higher-order correction to the spin holonomy (Report A, comment 4).

Setting.  Electron in a plane-wave pulse a_perp(eta) with a_perp = 0 before and
after the pulse.  Factoring the BMT propagator as Lambda_0 V (g = 2 null rotation
times the anomalous part), V is a rotation in the rest frame of the initial
four-velocity,

    dw/d eta = a_e (a_perp' x n_hat) x w = a_e (a_y', -a_x', 0) x w            (1)

(n_hat = z_hat for an electron initially at rest; the light-front constant kappa
drops out, see the Supplemental Material).  After the pulse Lambda_0 = 1, so the
net rest-frame rotation is V(T).

Analytical result (interaction picture, derived in the Supplemental Material).
With  l = a_x a_y' - a_y a_x',  A = int l d eta  (twice the signed area),

    Omega_z    = -(a_e^2/2) A + (a_e^4/8) int l |a|^2 d eta + O(a_e^6)
    Omega_perp = -(a_e^3/3) int l a_perp d eta          + O(a_e^5)

so that, relative to the leading-order holonomy (1/2) a_e^2 |A|,

    azimuthal rotation of a transverse spin :  rho_az = -(a_e^2/4) I4/A
    angle of the full rotation operator     :  rho_op = rho_az + (2 a_e^2/9) |J|^2/A^2
    I4 = int l |a|^2 d eta,   J = int l a_perp d eta.

This module (i) evaluates those integrals by quadrature and (ii) integrates
Eq. (1) directly, with no expansion in a_e, by an arbitrary-precision Taylor
method, so that (i) can be tested against (ii).

Pulses are piecewise trigonometric polynomials (sin^2 = the cos^2 envelope of the
article, sin^4, and a flat top with sin^2 ramps), for which the Taylor
coefficients of the generator are available in closed form at any expansion
point; the integrator therefore has no step-size error beyond the truncation of
an entire series, which is controlled explicitly.
"""
from mpmath import mp, mpf, cos, sin, pi, sqrt, atan2, quad, binomial, factorial

A_E_PHYS = "0.00115965218"


# ---------------------------------------------------------------------------
# Envelopes as piecewise cosine series  f(eta) = sum_k c_k cos(w_k (eta - eta_s) + p_k)
# ---------------------------------------------------------------------------
def _sin_power_series(m):
    """sin^{2m}(x) = sum_{k=0}^{m} c_k cos(2 k x)  (exact)."""
    c = [binomial(2 * m, m) / mpf(2) ** (2 * m)]
    for k in range(1, m + 1):
        c.append(2 * (-1) ** k * binomial(2 * m, m - k) / mpf(2) ** (2 * m))
    return c


class Pulse:
    """Elliptically polarized pulse

        a_x = alpha f(eta) cos(eta + phi),  a_y = beta f(eta) sin(eta + phi),
        alpha = a0/sqrt(1 + delta^2),  beta = delta * alpha        (alpha^2 + beta^2 = a0^2),

    the convention of ``physics.LaserPulse`` in the deposit.  ``envelope``:

        "sin2"        f = sin^2(eta/2N)   on [0, 2 pi N]   (the cos^2 envelope of the article)
        "sin4"        f = sin^4(eta/2N)   on [0, 2 pi N]
        ("flat", Nr)  sin^2 ramps of Nr cycles each, plateau of N - 2 Nr cycles
    """

    def __init__(self, a0, delta, N, phi, envelope="sin2"):
        self.a0, self.delta, self.N, self.phi = mpf(a0), mpf(delta), N, mpf(phi)
        self.alpha = self.a0 / sqrt(1 + self.delta ** 2)
        self.beta = self.delta * self.alpha
        self.envelope = envelope
        self.T = 2 * pi * N
        # segments: (eta_start, eta_end, [(c, w, p), ...]) with f = sum c cos(w (eta - eta_start) + p)
        if envelope in ("sin2", "sin4"):
            m = 1 if envelope == "sin2" else 2
            cs = _sin_power_series(m)
            terms = [(cs[k], mpf(k) / N, mpf(0)) for k in range(m + 1)]
            self.segments = [(mpf(0), self.T, terms)]
        elif isinstance(envelope, tuple) and envelope[0] == "flat":
            Nr = envelope[1]
            if not 0 < 2 * Nr < N:
                raise ValueError("flat-top envelope needs 0 < 2 Nr < N")
            Tr = 2 * pi * Nr
            up = [(mpf(1) / 2, mpf(0), mpf(0)), (-mpf(1) / 2, mpf(1) / (2 * Nr), mpf(0))]     # sin^2(x/4Nr)
            down = [(mpf(1) / 2, mpf(0), mpf(0)), (mpf(1) / 2, mpf(1) / (2 * Nr), mpf(0))]   # cos^2(x/4Nr)
            self.segments = [(mpf(0), Tr, up), (Tr, self.T - Tr, [(mpf(1), mpf(0), mpf(0))]),
                             (self.T - Tr, self.T, down)]
        else:
            raise ValueError(f"unknown envelope {envelope!r}")

    # -- pointwise evaluation (used for the quadratures) --------------------
    def _seg(self, eta):
        for s in self.segments:
            if s[0] <= eta <= s[1]:
                return s
        return None

    def f(self, eta):
        s = self._seg(eta)
        return mpf(0) if s is None else sum(c * cos(w * (eta - s[0]) + p) for c, w, p in s[2])

    def df(self, eta):
        s = self._seg(eta)
        return mpf(0) if s is None else sum(-c * w * sin(w * (eta - s[0]) + p) for c, w, p in s[2])

    def a(self, eta):
        f = self.f(eta)
        return self.alpha * f * cos(eta + self.phi), self.beta * f * sin(eta + self.phi)

    def da(self, eta):
        f, df = self.f(eta), self.df(eta)
        c, s = cos(eta + self.phi), sin(eta + self.phi)
        return self.alpha * (df * c - f * s), self.beta * (df * s + f * c)

    # -- generator as a sum of sinusoids on each segment --------------------
    def sinusoids(self, seg):
        """a_x' and a_y' on a segment as lists of (amplitude, frequency, phase) with
        value = amplitude * cos(frequency * eta + phase)  (absolute eta)."""
        e0, _, terms = seg
        ax, ay = [], []
        for c, w, p in terms:
            # f-term: c cos(w eta + q), q = p - w e0;  carrier cos(eta + phi) / sin(eta + phi)
            q = p - w * e0
            for sgn in (+1, -1):
                nu = 1 + sgn * w
                ph = self.phi + sgn * q
                # a_x = alpha c/2 cos(nu eta + ph)            -> a_x' = -alpha c nu/2 sin(.) = alpha c nu/2 cos(. + pi/2)
                ax.append((self.alpha * c * nu / 2, nu, ph + pi / 2))
                # a_y = beta c/2 sin(nu eta + ph)             -> a_y' =  beta c nu/2 cos(.)
                ay.append((self.beta * c * nu / 2, nu, ph))
        return ax, ay


# ---------------------------------------------------------------------------
# Leading analytical coefficients by quadrature
# ---------------------------------------------------------------------------
def moments(pulse):
    """A, I4, J = (Jx, Jy) by Gauss-Legendre quadrature on sub-intervals of length <= pi/2."""
    def piecewise(fun):
        tot = mpf(0)
        for e0, e1, _ in pulse.segments:
            n = max(1, int((e1 - e0) / (pi / 2)) + 1)
            grid = [e0 + (e1 - e0) * mpf(i) / n for i in range(n + 1)]
            tot += quad(fun, grid)
        return tot

    def ell(eta):
        ax, ay = pulse.a(eta)
        dax, day = pulse.da(eta)
        return ax * day - ay * dax, ax, ay

    A = piecewise(lambda e: ell(e)[0])
    I4 = piecewise(lambda e: (lambda l, ax, ay: l * (ax * ax + ay * ay))(*ell(e)))
    Jx = piecewise(lambda e: (lambda l, ax, ay: l * ax)(*ell(e)))
    Jy = piecewise(lambda e: (lambda l, ax, ay: l * ay)(*ell(e)))
    return dict(A=A, I4=I4, Jx=Jx, Jy=Jy)


def predicted(pulse, a_e):
    """Leading-order analytical predictions (see module docstring)."""
    a_e = mpf(a_e)
    m = moments(pulse)
    A, I4, J2 = m["A"], m["I4"], m["Jx"] ** 2 + m["Jy"] ** 2
    rho_az = -(a_e ** 2 / 4) * I4 / A
    rho_op = rho_az + (2 * a_e ** 2 / 9) * J2 / A ** 2
    a0sq = pulse.a0 ** 2
    return dict(area=A, I4=I4, Jx=m["Jx"], Jy=m["Jy"],
                leading_holonomy=a_e ** 2 * abs(A) / 2,
                rho_az=rho_az, rho_op=rho_op,
                K_az=I4 / (4 * A * a0sq), K_op=I4 / (4 * A * a0sq) - (mpf(2) / 9) * J2 / (A ** 2 * a0sq),
                tilt_longitudinal=(a_e ** 3 / 3) * sqrt(J2))


# ---------------------------------------------------------------------------
# Direct integration of Eq. (1): quaternion Taylor method
# ---------------------------------------------------------------------------
def _taylor_step(q, e0, h, wx_terms, wy_terms, tol):
    """Advance q' = (1/2)(0, w) (x) q from e0 to e0 + h; w = (wx, wy, 0) given as sinusoid sums.

    The Taylor coefficients of wx, wy about e0 are exact; the series for q is
    summed until two consecutive terms fall below tol (entire functions)."""
    def coeff(terms, n):
        # n-th Taylor coefficient of sum A cos(nu eta + ph) about e0
        return sum(A * nu ** n * cos(nu * e0 + ph + n * pi / 2) for A, nu, ph in terms) / factorial(n)

    WX, WY = [coeff(wx_terms, 0)], [coeff(wy_terms, 0)]
    nu_max = max(abs(nu) for _, nu, _ in wx_terms + wy_terms)
    n_min = 16 + int(4 * nu_max * abs(h))
    Q = [list(q)]
    hn = mpf(1)
    out = list(q)
    small = 0
    n = 0
    while True:
        # (n+1) Q_{n+1} = (1/2) sum_j W_j (x) Q_{n-j}
        d = [mpf(0)] * 4
        for j in range(n + 1):
            wx, wy = WX[j], WY[j]
            q0, q1, q2, q3 = Q[n - j]
            d[0] += -(wx * q1 + wy * q2)
            d[1] += wx * q0 + wy * q3
            d[2] += wy * q0 - wx * q3
            d[3] += wx * q2 - wy * q1
        nxt = [x / (2 * (n + 1)) for x in d]
        Q.append(nxt)
        n += 1
        hn *= h
        term = [x * hn for x in nxt]
        out = [o + t for o, t in zip(out, term)]
        small = small + 1 if max(abs(t) for t in term) < tol else 0
        # Convergence test.  At a pulse edge the generator starts as eta^m (m = 1 for
        # sin^2, 3 for sin^4), so the first m + 1 terms of the series vanish and a bare
        # "three small terms" rule would stop before the series has begun.  The test is
        # therefore applied only beyond n_min, which exceeds any such run of leading
        # zeros, and only once the factorial decay has set in (n > 4 |nu|_max h).
        if n >= n_min and small >= 4:
            return out
        if n > 600:
            raise RuntimeError("Taylor series did not converge; reduce the step")
        WX.append(coeff(wx_terms, n))
        WY.append(coeff(wy_terms, n))


def integrate_rotation(pulse, a_e, dps=30, step=None):
    """Quaternion of the net anomalous rotation V(T), by direct integration of Eq. (1).

    No expansion in a_e is made.  The series tolerance is 10^-(dps-3); the caller
    must have set ``mp.dps >= dps + 5`` BEFORE building ``pulse`` (use
    :func:`run_case`, which does both in the right order).  Returns (q, n_steps)."""
    if mp.dps < dps + 5:
        raise ValueError("set mp.dps >= dps + 5 before constructing the pulse (see run_case)")
    a_e = mpf(a_e)
    tol = mpf(10) ** (-(dps - 3))
    q = [mpf(1), mpf(0), mpf(0), mpf(0)]
    n_steps = 0
    for seg in pulse.segments:
        e0, e1, _ = seg
        ax_t, ay_t = pulse.sinusoids(seg)
        # w = a_e (a_y', -a_x', 0)
        wx_terms = [(a_e * A, nu, ph) for A, nu, ph in ay_t]
        wy_terms = [(-a_e * A, nu, ph) for A, nu, ph in ax_t]
        h0 = mpf(step) if step else mpf("0.5")
        n = max(1, int((e1 - e0) / h0) + 1)
        h = (e1 - e0) / n
        for i in range(n):
            q = _taylor_step(q, e0 + i * h, h, wx_terms, wy_terms, tol)
            n_steps += 1
    return q, n_steps


def rotate(q, v):
    """Rotate the 3-vector v by the unit quaternion q."""
    q0, q1, q2, q3 = q
    x, y, z = v
    return [(1 - 2 * (q2 * q2 + q3 * q3)) * x + 2 * (q1 * q2 - q0 * q3) * y + 2 * (q1 * q3 + q0 * q2) * z,
            2 * (q1 * q2 + q0 * q3) * x + (1 - 2 * (q1 * q1 + q3 * q3)) * y + 2 * (q2 * q3 - q0 * q1) * z,
            2 * (q1 * q3 - q0 * q2) * x + 2 * (q2 * q3 + q0 * q1) * y + (1 - 2 * (q1 * q1 + q2 * q2)) * z]


def diagnostics(pulse, a_e, dps=30, step=None):
    """Direct-integration diagnostics and their residuals to the leading holonomy.

    azimuth      : signed azimuthal angle of an initially transverse spin (x_hat), the
                   quantity of run_holonomy_highprec.py in the deposit
    operator     : rotation angle of the full operator V(T)
    tilt         : polar angle acquired by an initially longitudinal spin (z_hat)
    """
    q, n_steps = integrate_rotation(pulse, a_e, dps, step)
    a_e = mpf(a_e)
    norm_defect = abs(sum(x * x for x in q) - 1)
    sx = rotate(q, [mpf(1), mpf(0), mpf(0)])
    sz = rotate(q, [mpf(0), mpf(0), mpf(1)])
    azimuth = atan2(sx[1], sx[0])
    op_angle = 2 * atan2(sqrt(q[1] ** 2 + q[2] ** 2 + q[3] ** 2), abs(q[0]))
    tilt = atan2(sqrt(sz[0] ** 2 + sz[1] ** 2), sz[2])
    pred = predicted(pulse, a_e)
    lead = pred["leading_holonomy"]
    a0sq, ae2 = pulse.a0 ** 2, a_e ** 2
    rho_az = abs(azimuth) / lead - 1
    rho_op = op_angle / lead - 1
    return dict(q=q, n_steps=n_steps, norm_defect=norm_defect,
                azimuth=azimuth, operator_angle=op_angle, tilt_longitudinal=tilt,
                axis=[q[1], q[2], q[3]],
                rho_az=rho_az, rho_op=rho_op,
                K_az=-rho_az / (ae2 * a0sq), K_op=-rho_op / (ae2 * a0sq),
                predicted=pred)


def run_case(a0, delta, N, phi, a_e=A_E_PHYS, envelope="sin2", dps=30, step=None):
    """Set the working precision, build the pulse from exact decimal strings and return
    :func:`diagnostics`.  ``a0``, ``delta``, ``phi`` and ``a_e`` should be strings (or
    exact rationals) so that no double-precision rounding enters."""
    mp.dps = dps + 5
    pulse = Pulse(a0, delta, N, phi, envelope)
    out = diagnostics(pulse, a_e, dps, step)
    out["pulse"] = pulse
    return out


def closed_form_K_cos2(delta, N, phi):
    """Closed-form leading coefficients for the cos^2 (sin^2(eta/2N)) envelope, integer N.

        K_az = 35/384 + c4(N) (1 - delta^2)/(1 + delta^2) cos(2 phi),
               c4(1) = 7/192, c4(2) = 1/768, c4(N >= 3) = 0
        K_op = K_az - (32/81) c3(N)^2 (cos^2 phi + delta^2 sin^2 phi)/(1 + delta^2),
               c3(1) = -15/32, c3(2) = 3/16, c3(3) = -1/32, c3(N >= 4) = 0

    (c4 and c3 are the Fourier coefficients of sin^8 and sin^6 that are resonant with
    the second harmonic and with the carrier, respectively.)"""
    delta, phi = mpf(delta), mpf(phi)
    c4 = {1: mpf(7) / 192, 2: mpf(1) / 768}.get(N, mpf(0))
    c3 = {1: -mpf(15) / 32, 2: mpf(3) / 16, 3: -mpf(1) / 32}.get(N, mpf(0))
    k_az = mpf(35) / 384 + c4 * (1 - delta ** 2) / (1 + delta ** 2) * cos(2 * phi)
    k_op = k_az - mpf(32) / 81 * c3 ** 2 * (cos(phi) ** 2 + delta ** 2 * sin(phi) ** 2) / (1 + delta ** 2)
    return k_az, k_op


def integrate_rotation_odefun(pulse, a_e, dps=25):
    """Independent cross-check of :func:`integrate_rotation`: the same quaternion
    equation integrated by mpmath's general-purpose ``odefun`` (Taylor method with its
    own step and order control), using only pointwise evaluations of a_perp'.

    Requires ``mp.dps >= dps + 5`` to be set before the pulse is built.  Slower by one
    to two orders of magnitude; used for a few cases only."""
    from mpmath import odefun
    if mp.dps < dps + 5:
        raise ValueError("set mp.dps >= dps + 5 before constructing the pulse")
    a_e = mpf(a_e)

    def rhs(eta, q):
        dax, day = pulse.da(eta)
        wx, wy = a_e * day, -a_e * dax
        q0, q1, q2, q3 = q
        return [-(wx * q1 + wy * q2) / 2, (wx * q0 + wy * q3) / 2,
                (wy * q0 - wx * q3) / 2, (wx * q2 - wy * q1) / 2]

    q = [mpf(1), mpf(0), mpf(0), mpf(0)]
    tol = mpf(10) ** (-(dps - 3))
    for e0, e1, _ in pulse.segments:
        sol = odefun(lambda x, y, e0=e0: rhs(x + e0, y), mpf(0), q, tol=tol)
        q = list(sol(e1 - e0))
    return q
