"""Focused-field model: consistency with Maxwell's equations and the plane-wave limit."""
import unittest

import numpy as np

import _bootstrap  # noqa: F401
from awr1129a import focused_fields as ff
from awr1129a import transfer_operator as to

TWO_PI = 2 * np.pi


def fd(fun, pt, i, h=2e-2):
    """Fourth-order central difference of fun(t, x, y, z) along coordinate i."""
    def at(s):
        q = list(pt)
        q[i] += s
        return fun(*q)
    return (-at(2 * h) + 8 * at(h) - 8 * at(-h) + at(-2 * h)) / (12 * h)


def residuals(p, pt):
    def pot(*q):
        A, Phi = p.potentials_complex(*q)
        return np.sum(A).real, np.sum(Phi).real
    A = lambda *q: pot(*q)[0]            # noqa: E731
    Phi = lambda *q: pot(*q)[1]          # noqa: E731
    E_fd = np.array([-fd(A, pt, 0) - fd(Phi, pt, 1), -fd(Phi, pt, 2), -fd(Phi, pt, 3)])
    B_fd = np.array([0.0, fd(A, pt, 3), -fd(A, pt, 2)])
    E, B = (np.array(v) for v in p.fields(*pt))
    c = lambda i, j: (lambda *q: p.fields(*q)[i][j])     # noqa: E731
    div_e = fd(c(0, 0), pt, 1) + fd(c(0, 1), pt, 2) + fd(c(0, 2), pt, 3)
    div_b = fd(c(1, 0), pt, 1) + fd(c(1, 1), pt, 2) + fd(c(1, 2), pt, 3)
    curl_b = np.array([fd(c(1, 2), pt, 2) - fd(c(1, 1), pt, 3), fd(c(1, 0), pt, 3) - fd(c(1, 2), pt, 1),
                       fd(c(1, 1), pt, 1) - fd(c(1, 0), pt, 2)])
    curl_e = np.array([fd(c(0, 2), pt, 2) - fd(c(0, 1), pt, 3), fd(c(0, 0), pt, 3) - fd(c(0, 2), pt, 1),
                       fd(c(0, 1), pt, 1) - fd(c(0, 0), pt, 2)])
    dt_e = np.array([fd(c(0, j), pt, 0) for j in range(3)])
    dt_b = np.array([fd(c(1, j), pt, 0) for j in range(3)])
    return dict(fields=max(np.abs(E - E_fd).max(), np.abs(B - B_fd).max()), gauss=abs(div_e), div_b=abs(div_b),
                ampere=np.abs(curl_b - dt_e).max(), faraday=np.abs(curl_e + dt_b).max())


class TestFocusedFields(unittest.TestCase):
    def sample(self, w0_lam, mode):
        p = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * w0_lam, mode=mode)
        rng = np.random.default_rng(3)
        worst = dict(fields=0.0, gauss=0.0, div_b=0.0, ampere=0.0, faraday=0.0)
        for _ in range(8):
            eta = rng.uniform(1.0, p.T - 1.0)
            z = rng.uniform(-0.5, 0.5) * p.w0 ** 2 / 2
            x, y = rng.uniform(-0.7, 0.7, 2) * p.w0
            r = residuals(p, (z + eta, x, y, z))
            worst = {k: max(worst[k], r[k]) for k in worst}
        return p, worst

    def test_fields_follow_from_potentials(self):
        for mode in ("isodiffracting", "equal_waist"):
            _, w = self.sample(5, mode)
            self.assertLess(w["fields"], 1e-7)

    def test_homogeneous_maxwell_equations_hold_identically(self):
        _, w = self.sample(5, "isodiffracting")
        self.assertLess(w["div_b"], 1e-8)
        self.assertLess(w["faraday"], 1e-8)

    def test_inhomogeneous_equations_hold_to_paraxial_order(self):
        """Gauss and Ampere residuals, relative to the field amplitude a0, are of the order of the paraxial
        remainder 4 eps^4 (coefficient below 2) and scale as eps^4."""
        res = {}
        for w0 in (5, 10):
            p, w = self.sample(w0, "isodiffracting")
            self.assertLess(w["ampere"] / 0.42, 2 * 4.0 * p.eps ** 4)
            self.assertLess(w["gauss"] / 0.42, 4.0 * p.eps ** 4)
            res[w0] = w["ampere"]
        self.assertTrue(14.0 < res[5] / res[10] < 18.0)        # eps^4: factor 16

    def test_on_axis_transverse_fields_are_equal(self):
        p = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * 5)
        for eta, z in ((3.0, 0.0), (7.0, 40.0)):
            E, B = p.fields(z + eta, 0.0, 0.0, z)
            self.assertAlmostEqual(E[0], B[1], places=13)
            self.assertEqual(E[2], 0.0)
            self.assertEqual(B[2], 0.0)

    def test_focal_field_amplitude_is_a0(self):
        """Amplitude convention: the on-site focal waveform is the cos^2 pulse of amplitude a0 up to O(eps^2/N)."""
        p = ff.FocusedPulse(0.42, 2, 0.0, TWO_PI * 20)
        lp = ff.LocalPlaneWave(p, (0.0, 0.0, 0.0))
        eta = np.linspace(0, p.T, 4001)
        self.assertLess(abs(np.max(np.abs(lp.a(eta)[0])) - 0.42), 2 * 0.42 * p.eps ** 2)

    def test_plane_wave_limit_and_decomposition(self):
        u_i = to.four_velocity([0.3, -0.4, 1.2])
        S_i = to.spin_four_vector(u_i, np.array([0.36, 0.48, 0.8]))
        r0 = (20.0, -10.0, 30.0)
        p = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * 5, terms=(), r_ref=r0)
        r = ff.integrate_focused(p, r0, u_i, S_i, n_out=100)
        lp = ff.LocalPlaneWave(p, r0)
        err = max(np.max(np.abs(to.transfer_operator_linear(to.volkov(lp, e, u_i)[1][0], u_i) @ S_i - r["S"][:, k]))
                  for k, e in enumerate(r["eta"]))
        self.assertLess(err, 1e-10)
        self.assertLess(np.max(np.abs(r["kappa"] / r["kappa"][0] - 1)), 1e-12)
        full = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * 5)
        allt = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * 5, terms=ff.ALL_TERMS, r_ref=r0)
        for pt in ((r0[2] + 4.0, 21.0, -9.0, r0[2] + 0.3), (r0[2] + 9.0, 18.0, -12.0, r0[2] - 0.2)):
            for a, b in zip(full.fields(*pt), allt.fields(*pt)):
                np.testing.assert_allclose(a, b, atol=1e-14)

    def test_deviation_scales_as_inverse_waist_squared(self):
        u_i = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_i, [0.0, 0.0, 1.0])
        dev = {}
        for w0 in (10, 20):
            p = ff.FocusedPulse(0.42, 2, 0.7, TWO_PI * w0)
            r = ff.integrate_focused(p, (0, 0, 0), u_i, S_i, n_out=300)
            lp = ff.LocalPlaneWave(p, (0, 0, 0))
            zf = to.rest_frame_polarization(r["u"], r["S"])
            d = 0.0
            for k, e in enumerate(r["eta"]):
                uf, (dax, _) = to.volkov(lp, e, u_i)
                d = max(d, np.linalg.norm(zf[:, k] - to.rest_frame_polarization(uf, to.transfer_operator_linear(dax, u_i) @ S_i)))
            dev[w0] = d
        self.assertTrue(3.6 < dev[10] / dev[20] < 4.4)


if __name__ == "__main__":
    unittest.main()
