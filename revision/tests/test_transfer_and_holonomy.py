"""Transfer operator for general initial conditions and the holonomy correction."""
import unittest

import numpy as np
from mpmath import mp, mpf

import _bootstrap  # noqa: F401
from awr1129a import paths
from awr1129a import transfer_operator as to
from awr1129a import holonomy as holo
from physics import A_E, LaserPulse, closed_form_spin_linear, sigma_closed_form


class TestTransferOperator(unittest.TestCase):
    def setUp(self):
        self.u = to.four_velocity([0.3, -0.4, 1.2])
        self.pulse = LaserPulse(0.42, 2, 0.7)

    def test_generators_are_unit_rotations(self):
        for K in to.anomalous_generators(self.u):
            self.assertLess(np.max(np.abs(K @ K @ K + K)), 1e-13)

    def test_null_rotation_nilpotent_and_volkov(self):
        N1, N2 = to.null_rotation_generators()
        self.assertEqual(np.max(np.abs(N1 @ N1 @ N1)), 0.0)
        self.assertEqual(np.max(np.abs(N1 @ N2 - N2 @ N1)), 0.0)
        kappa = self.u[0] - self.u[3]
        u_new = to.lambda0(0.37, -0.11, kappa) @ self.u
        self.assertAlmostEqual(to.minkowski(u_new, u_new), 1.0, places=13)
        self.assertAlmostEqual(u_new[0] - u_new[3], kappa, places=13)       # kappa conserved
        np.testing.assert_allclose(u_new[1:3], self.u[1:3] + [0.37, -0.11], atol=1e-14)

    def test_initial_condition_and_constraints(self):
        self.assertEqual(np.max(np.abs(to.transfer_operator_linear(0.0, self.u) - np.eye(4))), 0.0)
        S_i = to.spin_four_vector(self.u, np.array([0.36, 0.48, 0.8]))
        self.assertAlmostEqual(to.minkowski(S_i, self.u), 0.0, places=14)
        self.assertAlmostEqual(to.minkowski(S_i, S_i), -1.0, places=13)
        for dax in (-0.4, 0.1, 0.42):
            U = to.transfer_operator_linear(dax, self.u, a_e=0.3)
            S, u = U @ S_i, to.lambda0(dax, 0.0, self.u[0] - self.u[3]) @ self.u
            np.testing.assert_allclose(U @ self.u, u, atol=1e-13)             # U also transports u
            self.assertAlmostEqual(to.minkowski(S, u), 0.0, places=12)
            self.assertAlmostEqual(to.minkowski(S, S), -1.0, places=12)

    def test_special_case_is_the_article_formula(self):
        u_rest = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_rest, [0.0, 0.0, 1.0])
        a = np.linspace(-0.42, 0.42, 41)
        for a_e in (A_E, 0.3):
            S = np.array([to.transfer_operator_linear(x, u_rest, a_e) @ S_i for x in a]).T
            np.testing.assert_allclose(S, closed_form_spin_linear(a, a_e), atol=1e-14)
            np.testing.assert_allclose(to.sigma_in_plane(a, u_rest, a_e), sigma_closed_form(a, a_e), atol=1e-15)

    def test_against_direct_integration(self):
        zeta = np.array([0.36, 0.48, 0.8])
        S_i = to.spin_four_vector(self.u, zeta)
        eta, u, S = to.integrate_proper_time(self.pulse, self.u, S_i, 0.0, self.pulse.T, n_out=120,
                                             rtol=1e-11, atol=1e-13)
        err = 0.0
        for k, e in enumerate(eta):
            uf, (dax, _) = to.volkov(self.pulse, e, self.u)
            err = max(err, np.max(np.abs(to.transfer_operator_linear(dax, self.u) @ S_i - S[:, k])),
                      np.max(np.abs(uf - u[:, k])))
        self.assertLess(err, 1e-9)

    def test_single_angle_form_in_plane(self):
        u = to.four_velocity([-0.7, 0.0, 1.5])
        zeta = np.array([0.36, 0.48, 0.8])
        S_i = to.spin_four_vector(u, zeta)
        for dax in (-0.3, 0.42):
            uf = to.lambda0(dax, 0.0, u[0] - u[3]) @ u
            z = to.rest_frame_polarization(uf, to.transfer_operator_linear(dax, u, 0.05) @ S_i)
            np.testing.assert_allclose(z, to.rotation_y(-to.sigma_in_plane(dax, u, 0.05)) @ zeta, atol=1e-13)

    def test_rest_frame_triad_is_orthonormal(self):
        for usp in ([0, 0, 9.95], [0.3, -0.4, 1.2], [0, 0.5, 0]):
            d = to.triad_defect(to.four_velocity(usp))
            self.assertAlmostEqual(abs(d["b1_cross_b2_dot_n"]), 1.0, places=10)
            for k in ("norm_b1_minus_1", "norm_b2_minus_1", "b1_dot_b2", "b1_dot_n", "b2_dot_n"):
                self.assertLess(abs(d[k]), 1e-10)


class TestHolonomy(unittest.TestCase):
    def test_closed_form_coefficients(self):
        mp.dps = 30
        for N in (4, 8, 16):
            ka, ko = holo.closed_form_K_cos2("0.5", N, "0.7")
            self.assertEqual(ka, mpf(35) / 384)
            self.assertEqual(ko, mpf(35) / 384)
        ka, ko = holo.closed_form_K_cos2(1, 2, "0.7")
        self.assertAlmostEqual(float(ka), 35 / 384, places=15)
        self.assertAlmostEqual(float(ko), 97 / 1152, places=15)

    def test_quadrature_matches_closed_form(self):
        d = holo.run_case("0.42", "0.5", 2, "0.7", dps=20)
        ka, ko = holo.closed_form_K_cos2("0.5", 2, "0.7")
        self.assertLess(abs(d["predicted"]["K_az"] - ka), mpf(10) ** -18)
        self.assertLess(abs(d["predicted"]["K_op"] - ko), mpf(10) ** -18)

    def test_reproduces_deposited_high_precision_value(self):
        dep = paths.load_deposit("holonomy_highprec.json")
        ref = next(x for x in dep["precision_convergence"] if x["dps"] == 20)
        d = holo.run_case("0.42", 1, 2, "0.7", dps=20)
        self.assertLess(abs(float(d["rho_az"]) - ref["relative_residual"]), 1e-18)
        self.assertLess(abs(abs(d["azimuth"]) / mpf(ref["net_rotation_rad"]) - 1), mpf(10) ** -15)

    def test_direct_integration_matches_prediction(self):
        d = holo.run_case("0.42", "0.5", 2, "0.7", dps=20)
        x = float(mpf(holo.A_E_PHYS) ** 2 * mpf("0.42") ** 2)
        self.assertLess(abs(float(d["K_az"] - d["predicted"]["K_az"])), 0.1 * x)     # next order ~ 0.02 x
        self.assertLess(abs(float(d["K_op"] - d["predicted"]["K_op"])), 0.1 * x)
        self.assertLess(abs(float(d["tilt_longitudinal"] / d["predicted"]["tilt_longitudinal"]) - 1), 1e-5)

    def test_sin4_edge_does_not_stop_the_series_early(self):
        """Regression test: at a sin^4 edge the first three Taylor coefficients of the generator vanish."""
        d = holo.run_case("0.42", 1, 4, "0.7", envelope="sin4", dps=20)
        self.assertLess(abs(float(d["K_az"] - d["predicted"]["K_az"])), 1e-7)
        self.assertLess(abs(float(d["K_op"] - d["predicted"]["K_op"])), 1e-7)
        self.assertAlmostEqual(float(d["predicted"]["K_az"]), 1287 / 14336, places=12)

    def test_precision_guard(self):
        mp.dps = 15
        p = holo.Pulse("0.42", 1, 2, "0.7")
        with self.assertRaises(ValueError):
            holo.integrate_rotation(p, holo.A_E_PHYS, dps=30)


if __name__ == "__main__":
    unittest.main()
