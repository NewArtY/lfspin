"""Spin transfer operator for general initial momentum and spin (Report A, comment 1).

Conventions (those of the article and of ``physics.py`` in the deposit): units
c = m = |e| = 1, metric (+,-,-,-), electron charge q = -1, plane wave along +z,
eta = omega (t - z), n^mu = k^mu/omega = (1,0,0,1), normalized potential
a_perp(eta) with u_perp(eta) = u_perp,i + a_perp(eta) - a_perp(eta_i).

Result (derived step by step in the revised Supplemental Material).  With the
light-front constant kappa = n.u_i and Delta a = a_perp(eta) - a_perp(eta_i),

    u(eta) = Lambda_0 u_i ,          S(eta) = U S_i ,        U = Lambda_0 V ,

    Lambda_0 = 1 + (Delta a_j N_j)/kappa + (|Delta a|^2 / 2 kappa^2) n n^T eta   (g = 2 part)
    V' = a_e (a_1' K_1 + a_2' K_2) V ,   K_j = P N_j P / kappa ,   P = 1 - u_i u_i^T eta

where N_j = e_j n^T eta - n e_j^T eta are the null rotations of the little group
of k and P projects on the rest space of the INITIAL four-velocity.  K_1, K_2
and [K_1, K_2] generate the rotations of that rest space; in particular
K_j^3 = -K_j, so that for LINEAR polarization along x

    V = exp(a_e Delta a_x K_1) = 1 + sin(a_e Delta a_x) K_1 + (1 - cos(a_e Delta a_x)) K_1^2

and U is an explicit algebraic function of Delta a_x: the transfer operator.

Single-angle form.  If the initial momentum has no component along y (the normal
to the polarization-propagation plane), both factors rotate the rest-frame
polarization about y and

    zeta(eta) = R_y(-Sigma) zeta_i,
    Sigma = 2 arctan[(u_x,i + Delta a_x)/(1 + kappa)] - 2 arctan[u_x,i/(1 + kappa)] + a_e Delta a_x,

for ANY initial spin orientation; Eq. (15) of the article is the case u_i at
rest, a_x(eta_i) = 0.  For u_y,i != 0 the two rotation axes differ and the full
operator is required.
"""
import numpy as np
from scipy.integrate import solve_ivp

from . import paths  # noqa: F401
from physics import A_E, fields, bmt_rhs, lorentz_rhs

METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
N_VEC = np.array([1.0, 0.0, 0.0, 1.0])
E_VECS = (np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]))


def minkowski(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def null_rotation_generators():
    """(N_j)^mu_nu = e_j^mu n_nu - n^mu e_{j nu}, j = 1, 2."""
    n_low = METRIC @ N_VEC
    return [np.outer(e, n_low) - np.outer(N_VEC, METRIC @ e) for e in E_VECS]


def four_velocity(u_spatial):
    u = np.asarray(u_spatial, dtype=float)
    return np.array([np.sqrt(1.0 + u @ u), *u])


def pure_boost(u4):
    """L(u): rest frame -> laboratory, L (1,0,0,0) = u, symmetric (rotation-free)."""
    g, uv = u4[0], np.asarray(u4[1:])
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = uv
    L[1:, 0] = uv
    L[1:, 1:] += np.outer(uv, uv) / (g + 1.0)
    return L


def spin_four_vector(u4, zeta):
    """S^mu = L(u)^mu_nu (0, zeta)^nu  for a unit rest-frame polarization zeta."""
    return pure_boost(u4) @ np.array([0.0, *zeta])


def rest_frame_polarization(u4, S4):
    """zeta = S_vec - S^0 u_vec/(gamma + 1): inverse of :func:`spin_four_vector`.
    Works on arrays with the component index first."""
    u4, S4 = np.asarray(u4), np.asarray(S4)
    return S4[1:] - S4[0] * u4[1:] / (u4[0] + 1.0)


def lambda0(dax, day, kappa):
    """Exact g = 2 propagator (null rotation) for the potential increment (dax, day)."""
    N1, N2 = null_rotation_generators()
    n_low = METRIC @ N_VEC
    return (np.eye(4) + (dax * N1 + day * N2) / kappa
            + (dax ** 2 + day ** 2) / (2.0 * kappa ** 2) * np.outer(N_VEC, n_low))


def anomalous_generators(u_i):
    """K_j = P N_j P / kappa: generators of the anomalous rotation in the rest space of u_i."""
    kappa = u_i[0] - u_i[3]
    P = np.eye(4) - np.outer(u_i, METRIC @ u_i)
    return [P @ N @ P / kappa for N in null_rotation_generators()]


def transfer_operator_linear(dax, u_i, a_e=A_E):
    """U(eta, eta_i; u_i) for linear polarization along x; dax = a_x(eta) - a_x(eta_i)."""
    kappa = u_i[0] - u_i[3]
    K1 = anomalous_generators(u_i)[0]
    th = a_e * dax
    V = np.eye(4) + np.sin(th) * K1 + (1.0 - np.cos(th)) * (K1 @ K1)
    return lambda0(dax, 0.0, kappa) @ V


def sigma_in_plane(dax, u_i, a_e=A_E):
    """Single rotation angle for u_y,i = 0 (any u_x,i, u_z,i, any initial spin)."""
    kappa = u_i[0] - u_i[3]
    return (2.0 * np.arctan((u_i[1] + dax) / (1.0 + kappa)) - 2.0 * np.arctan(u_i[1] / (1.0 + kappa))
            + a_e * dax)


def rotation_y(angle):
    """Active rotation about +y by ``angle`` (z -> x for a positive angle)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def volkov(pulse, eta, u_i, eta_i=0.0):
    """Algebraic orbit for an initial condition given at phase eta_i (not necessarily 0)."""
    kappa = u_i[0] - u_i[3]
    ax_i, ay_i = pulse.a(eta_i)
    ax, ay = pulse.a(eta)
    ux, uy = u_i[1] + (ax - ax_i), u_i[2] + (ay - ay_i)
    gamma = 0.5 * (kappa + (1.0 + ux ** 2 + uy ** 2) / kappa)
    return np.array([gamma, ux, uy, gamma - kappa]), (ax - ax_i, ay - ay_i)


# ---------------------------------------------------------------------------
# Direct integrations used as the reference (no analytical input)
# ---------------------------------------------------------------------------
def integrate_proper_time(pulse, u_i, S_i, eta_i, eta_f, a_e=A_E, n_out=1500, rtol=1e-12, atol=1e-14):
    """Full covariant system (position, four-velocity, spin; 12 equations) in proper time.

    Nothing is assumed about the orbit: the Lorentz and BMT equations are integrated
    together, the field being evaluated at the phase omega (t - z) of the computed
    trajectory.  Returns eta, u (4, n), S (4, n) on the solver output grid."""
    kappa = u_i[0] - u_i[3]
    tau_f = (eta_f - eta_i) / (pulse.omega * kappa)

    def rhs(tau, y):
        t, z = y[0], y[3]
        u4, S4 = y[4:8], y[8:12]
        Ex, Ey, Bx, By = fields(pulse, pulse.omega * (t - z))
        E, B = (Ex, Ey, 0.0), (Bx, By, 0.0)
        return np.concatenate([u4, lorentz_rhs(E, B, u4), bmt_rhs(E, B, u4, S4, a_e)])

    y0 = np.array([eta_i / pulse.omega, 0.0, 0.0, 0.0, *u_i, *S_i])
    sol = solve_ivp(rhs, (0.0, tau_f), y0, method="DOP853", rtol=rtol, atol=atol,
                    t_eval=np.linspace(0.0, tau_f, n_out))
    if not sol.success:
        raise RuntimeError(sol.message)
    eta = pulse.omega * (sol.y[0] - sol.y[3])
    return eta, sol.y[4:8], sol.y[8:12]


def integrate_light_front(pulse, u_i, S_i, eta_i, eta_f, a_e=A_E, n_out=1500, rtol=1e-12, atol=1e-14):
    """Spin equation in the light-front phase along the algebraic orbit (4 equations)."""
    kappa = u_i[0] - u_i[3]

    def rhs(eta, S):
        u4, _ = volkov(pulse, eta, u_i, eta_i)
        Ex, Ey, Bx, By = fields(pulse, eta)
        return bmt_rhs((Ex, Ey, 0.0), (Bx, By, 0.0), u4, S, a_e) / (pulse.omega * kappa)

    eta = np.linspace(eta_i, eta_f, n_out)
    sol = solve_ivp(rhs, (eta_i, eta_f), np.asarray(S_i, float), method="DOP853", rtol=rtol, atol=atol,
                    t_eval=eta)
    if not sol.success:
        raise RuntimeError(sol.message)
    u = np.array([volkov(pulse, e, u_i, eta_i)[0] for e in eta]).T
    return eta, u, sol.y


def integrate_anomalous_rotation(pulse, u_i, eta_i, eta_f, a_e=A_E, rtol=1e-13, atol=1e-15):
    """V(eta_f) for an arbitrary (elliptical) pulse: V' = a_e (a_x' K_1 + a_y' K_2) V."""
    K1, K2 = anomalous_generators(u_i)

    def rhs(eta, v):
        dax, day = pulse.dadEta(eta)
        return (a_e * (float(dax) * K1 + float(day) * K2) @ v.reshape(4, 4)).ravel()

    sol = solve_ivp(rhs, (eta_i, eta_f), np.eye(4).ravel(), method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1].reshape(4, 4)


def rest_frame_axes(u_i):
    """Axes of the anomalous rotation in the rest frame of u_i.

    Returns (b1, b2, n_R): L(u_i)^-1 K_j L(u_i) acts on rest-frame 3-vectors as
    w -> b_j x w, and n_R is the unit propagation direction seen in that frame.
    For any u_i the three vectors are orthonormal with b1 x b2 = -n_R ... the sign
    and the orthonormality are returned by :func:`triad_defect` rather than assumed."""
    L = pure_boost(u_i)
    Linv = np.linalg.inv(L)
    axes = []
    for K in anomalous_generators(u_i):
        Kt = (Linv @ K @ L)[1:, 1:]
        axes.append(np.array([Kt[2, 1] - Kt[1, 2], Kt[0, 2] - Kt[2, 0], Kt[1, 0] - Kt[0, 1]]) / 2.0)
    n_rest = (Linv @ N_VEC)
    return axes[0], axes[1], n_rest[1:] / n_rest[0]


def triad_defect(u_i):
    """How far (b1, b2, n_R) is from an orthonormal triad: all entries should vanish.

    If they do, the reduced equation w' = a_e (a_x' b1 + a_y' b2) x w is the equation
    for an electron initially at rest written in a rotated basis, so the net rotation
    angle cannot depend on the initial momentum."""
    b1, b2, n = rest_frame_axes(u_i)
    L = pure_boost(u_i)
    Linv = np.linalg.inv(L)
    antisym = max(np.max(np.abs((Linv @ K @ L)[1:, 1:] + (Linv @ K @ L)[1:, 1:].T))
                  for K in anomalous_generators(u_i))
    return dict(norm_b1_minus_1=float(np.linalg.norm(b1) - 1.0), norm_b2_minus_1=float(np.linalg.norm(b2) - 1.0),
                norm_n_minus_1=float(np.linalg.norm(n) - 1.0), b1_dot_b2=float(b1 @ b2),
                b1_dot_n=float(b1 @ n), b2_dot_n=float(b2 @ n),
                b1_cross_b2_dot_n=float(np.cross(b1, b2) @ n), generator_antisymmetry_defect=float(antisym))


def integrate_rotation_rest_frame(pulse, u_i, eta_i, eta_f, a_e=A_E, rtol=1e-13, atol=1e-15):
    """Net anomalous rotation as a 3x3 matrix in the rest frame of u_i,
    R' = a_e [a_x' b1 + a_y' b2]_x R, and its rotation angle (well conditioned for small angles)."""
    b1, b2, _ = rest_frame_axes(u_i)

    def cross_matrix(w):
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

    def rhs(eta, r):
        dax, day = pulse.dadEta(eta)
        return (a_e * cross_matrix(float(dax) * b1 + float(day) * b2) @ r.reshape(3, 3)).ravel()

    sol = solve_ivp(rhs, (eta_i, eta_f), np.eye(3).ravel(), method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    R = sol.y[:, -1].reshape(3, 3)
    axis_sin = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    angle = float(np.arctan2(np.linalg.norm(axis_sin), (np.trace(R) - 1.0) / 2.0))
    return R, angle, axis_sin / max(np.linalg.norm(axis_sin), 1e-300)
