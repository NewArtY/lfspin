"""Unit restoration, CEP analysis and radiation-reaction formulas."""
import unittest

import numpy as np
from scipy import constants as C

import _bootstrap  # noqa: F401
from awr1129a import units, cep
from awr1129a import radiation as rad
from awr1129a import transfer_operator as to
from physics import LaserPulse, A_E


class TestUnits(unittest.TestCase):
    def test_photon_energy_independent_formula(self):
        sc = units.laser_scales(800e-9, 0.42)
        self.assertAlmostEqual(sc["photon_energy_eV"], C.h * C.c / 800e-9 / C.e, places=12)
        self.assertTrue(1.549 < sc["photon_energy_eV"] < 1.551)

    def test_unit_frequency_is_not_electron_rest_energy(self):
        """omega = 1 is a choice of time unit: hbar omega_L / m_e c^2 is ~3e-6, not 1."""
        eps = units.laser_scales(800e-9)["epsilon_L"]
        self.assertTrue(2.9e-6 < eps < 3.2e-6)

    def test_schwinger_ratio_identity(self):
        sc = units.laser_scales(800e-9, 0.42)
        self.assertAlmostEqual(sc["E_ref_over_E_schwinger"] / (0.42 * sc["epsilon_L"]), 1.0, places=12)

    def test_radiation_reaction_prefactor_two_ways(self):
        sc = units.laser_scales(800e-9)
        self.assertAlmostEqual(sc["radiation_reaction_prefactor"] / sc["radiation_reaction_prefactor_from_r_e"], 1.0,
                               places=9)

    def test_reference_intensity_scaling(self):
        """I lambda^2 = 1.37e18 a0^2 W cm^-2 um^2 for linear polarization (textbook relation)."""
        sc = units.laser_scales(1e-6, 1.0)
        self.assertTrue(1.36e18 < sc["I_ref_W_per_cm2"] < 1.38e18)

    def test_envelope_fwhm(self):
        self.assertAlmostEqual(units.envelope_fwhm_cycles(8, 1), 4.0, places=12)
        self.assertAlmostEqual(units.envelope_fwhm_cycles(2, 2), 0.72811, places=4)


class TestCep(unittest.TestCase):
    def test_b_minus_against_brute_force(self):
        e = cep.b_extremes(2, n_phi=181)
        eta = np.linspace(0.0, 4 * np.pi, 2_000_001)
        brute = np.max(np.abs(np.sin(eta / 4) ** 2 * np.cos(eta + np.pi / 2)))
        self.assertAlmostEqual(e["b_minus"], brute, places=9)
        self.assertAlmostEqual(e["b_plus"], 1.0, places=12)
        self.assertAlmostEqual(e["phi_at_b_minus"], np.pi / 2, places=8)

    def test_one_cycle_value(self):
        self.assertAlmostEqual(cep.b_extremes(1, n_phi=181)["b_minus"], 3 * np.sqrt(3) / 8, places=10)

    def test_decomposition_and_maximum(self):
        bp, bm = 1.0, 0.86961899497857
        a = np.array([0.42, 2.0, 30.0])
        d0, da, d = cep.spread_terms(a, bp, bm)
        np.testing.assert_allclose(d, d0 + da, rtol=0, atol=1e-16)
        np.testing.assert_allclose(d, cep.sigma(a * bp) - cep.sigma(a * bm), rtol=1e-13)
        L = cep.landmarks(bp, bm)
        h = 1e-5
        slope = (cep.spread_terms(L["a0_star_D0_maximum"] + h, bp, bm)[0]
                 - cep.spread_terms(L["a0_star_D0_maximum"] - h, bp, bm)[0]) / (2 * h)
        self.assertLess(abs(slope), 1e-9)
        self.assertAlmostEqual(L["a0_star_D0_maximum"], 2 / np.sqrt(bp * bm), places=12)
        self.assertLess(L["a0_total_maximum"], L["a0_total_minimum"])

    def test_large_N_expansion(self):
        e = cep.b_extremes(16, n_phi=181)
        lead, nxt = cep.large_N_expansion(16)
        self.assertLess(abs(lead / (1 - e["b_minus"]) - 1), 5e-3)
        self.assertLess(abs(nxt / (1 - e["b_minus"]) - 1), 2e-5)


class TestRadiation(unittest.TestCase):
    def test_integral_closed_form(self):
        for N in (2, 8):
            I, _ = rad.rr_integral(LaserPulse(0.42, N, 0.7))
            self.assertAlmostEqual(I, 0.42 ** 2 * 2 * np.pi * N * (3 * N ** 2 + 1) / (16 * N ** 2), places=12)

    def test_field_bound(self):
        for phi in np.linspace(0, np.pi, 9):
            self.assertLessEqual(rad.max_field_derivative(LaserPulse(0.42, 2, phi))["refined"], 0.42 * (1 + 1e-12))
        self.assertAlmostEqual(rad.max_field_derivative(LaserPulse(0.42, 2, np.pi / 2))["refined"], 0.42, places=12)

    def test_landau_lifshitz_closed_form(self):
        p = LaserPulse(0.42, 2, 0.7)
        u_i = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_i, [0.0, 0.0, 1.0])
        r = rad.integrate_landau_lifshitz(p, u_i, S_i, 1e-3, rtol=1e-11, atol=1e-13, n_out=60)
        kc = rad.kappa_landau_lifshitz(1.0, 1e-3, r["integral"])
        self.assertLess(np.max(np.abs(r["kappa"] / kc - 1.0)), 1e-10)
        self.assertLess(r["mass_shell_defect"], 1e-10)
        self.assertLess(r["S_dot_u_defect"], 1e-10)
        self.assertLess(r["kappa"][-1], 1.0)               # radiation pressure lowers kappa

    def test_no_radiation_reaction_limit(self):
        p = LaserPulse(0.42, 2, 0.7)
        u_i = to.four_velocity([0.0, 0.0, 0.0])
        S_i = to.spin_four_vector(u_i, [0.0, 0.0, 1.0])
        r = rad.integrate_landau_lifshitz(p, u_i, S_i, 0.0, n_out=20)
        self.assertLess(np.max(np.abs(r["kappa"] - 1.0)), 1e-12)
        self.assertLess(np.max(np.abs(r["S"][:, -1] - S_i)), 1e-10)
        self.assertNotEqual(A_E, 0.0)


if __name__ == "__main__":
    unittest.main()
