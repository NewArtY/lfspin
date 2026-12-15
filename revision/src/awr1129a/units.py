"""Dimensionless variables of the article and restoration of physical (SI) units.

Dimensionless variables (bars are dropped in the article after their definition):

    t_bar = omega_L t,   r_bar = omega_L r / c,   tau_bar = omega_L tau,
    eta   = omega_L (t - z/c) = t_bar - z_bar,
    a     = |e| A / (m_e c),
    E_bar = |e| E / (m_e c omega_L),     B_bar = |e| B / (m_e omega_L).

"Carrier frequency omega = 1" therefore means only that time is counted in units
of 1/omega_L; it does NOT mean hbar omega_L = m_e c^2.  The photon energy enters
through the separate small parameter

    epsilon_L = hbar omega_L / (m_e c^2),

which appears nowhere in the classical equations of motion and only in the
estimates of quantum effects (chi_e = kappa epsilon_L |a'|, radiation reaction
(2/3) alpha epsilon_L, ...).

All constants are CODATA values from scipy.constants; nothing is hard coded.
"""
import numpy as np
from scipy import constants as C

ALPHA = C.fine_structure
MC2_EV = C.m_e * C.c ** 2 / C.e                          # electron rest energy, eV
E_SCHWINGER = C.m_e ** 2 * C.c ** 3 / (C.e * C.hbar)     # V/m
R_E = C.physical_constants["classical electron radius"][0]


def laser_scales(wavelength_m, a0=1.0):
    """Reference scales of a laser of the given vacuum wavelength at normalized amplitude a0.

    I_ref = eps0 c E_ref^2 / 2 is the cycle-averaged intensity of a LINEARLY polarized
    plane wave of field amplitude E_ref; it is a reference scale, not the instantaneous
    peak intensity of a particular few-cycle pulse."""
    omega = 2.0 * np.pi * C.c / wavelength_m
    e_unit = C.m_e * C.c * omega / C.e                   # field for a = 1, V/m
    e_ref = a0 * e_unit
    eps_l = C.hbar * omega / (C.m_e * C.c ** 2)
    return dict(
        wavelength_m=wavelength_m, a0=a0, omega_rad_per_s=omega, period_s=2.0 * np.pi / omega,
        photon_energy_eV=C.hbar * omega / C.e, epsilon_L=eps_l,
        E_unit_V_per_m=e_unit, B_unit_T=C.m_e * omega / C.e,
        E_ref_V_per_m=e_ref, B_ref_T=e_ref / C.c,
        I_ref_W_per_m2=0.5 * C.epsilon_0 * C.c * e_ref ** 2,
        I_ref_W_per_cm2=0.5 * C.epsilon_0 * C.c * e_ref ** 2 * 1e-4,
        E_schwinger_V_per_m=E_SCHWINGER, E_ref_over_E_schwinger=e_ref / E_SCHWINGER,
        E_ref_over_E_schwinger_equals_a0_epsilon_L=a0 * eps_l,
        length_unit_m=C.c / omega, time_unit_s=1.0 / omega,
        radiation_reaction_prefactor=2.0 / 3.0 * ALPHA * eps_l,          # (2/3) alpha eps_L = (2/3) r_e omega/c
        radiation_reaction_prefactor_from_r_e=2.0 / 3.0 * R_E * omega / C.c,
    )


def kinetic_energy_eV(gamma_minus_1):
    return gamma_minus_1 * MC2_EV


def phase_to_seconds(phase, wavelength_m):
    """A dimensionless time or phase interval (in units of 1/omega_L) in seconds."""
    return phase * wavelength_m / (2.0 * np.pi * C.c)


def phase_to_metres(phase, wavelength_m):
    return phase * wavelength_m / (2.0 * np.pi)


def envelope_fwhm_cycles(N, power=2):
    """FWHM, in optical cycles, of f^power for f = sin^2(eta/2N).

    power = 1: field (vector-potential) envelope, N/2 cycles;
    power = 2: intensity envelope of the vector potential, 0.3641 N cycles."""
    x = np.arcsin((0.5) ** (1.0 / (2.0 * power)))       # sin^(2 power)(x) = 1/2
    return (np.pi - 2.0 * x) * 2.0 * N / (2.0 * np.pi)


def constants_record():
    """CODATA values used, for the reproducibility record."""
    return dict(c=C.c, e=C.e, m_e=C.m_e, hbar=C.hbar, epsilon_0=C.epsilon_0, alpha=ALPHA,
                m_e_c2_eV=MC2_EV, classical_electron_radius_m=R_E, E_schwinger_V_per_m=E_SCHWINGER,
                codata_source="scipy.constants " + __import__("scipy").__version__)
