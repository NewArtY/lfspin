#!/usr/bin/env python3
"""Consistency of the numbers quoted in the final manuscript with the result files.

Three kinds of checks, none of which uses stored "expected" numbers: every reference
value is read from data/results/*.json (written by the analysis scripts) or from the
deposited release lfspin v1.1.1.

  1. cross-references between the article and the Supplemental Material, which are
     typed by hand in the LaTeX sources through the macros \\SMsec, \\SMtab, \\SMfig
     (article) and \\Meq, \\Msec, \\Mfig, \\Mtab (Supplemental Material), against the
     numbers in main_final.aux and supplement_final.aux;
  2. numbers quoted in the running text: each entry names a file, the literal LaTeX
     string that must occur in it, and the quantity it reports;
  3. the tables added in the revision, cell by cell.

A quoted number q with a given number of digits is accepted if the reference value
rounds to it (|q - s| <= half a unit of the last digit).  Statements of the form
"at most", "below", "less than" are checked as bounds; statements introduced by
"about" or "approximately" are checked to a stated relative tolerance.

Only the material added or changed in the revision is covered; numbers carried over
unchanged from the reviewed version were checked against release 1.1.1 by the
authors' own script and are not rechecked here.

    python scripts/check_manuscript_numbers.py [--manuscript-dir DIR]

DIR defaults to manuscript_snapshot/ in the package root (a copy of the final LaTeX
sources main_final.tex and supplement_final.tex with their .aux files).  Output: logs/check_manuscript_numbers.log and
data/results/manuscript_number_check.json; exit code 0 only if every check passes.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402

from awr1129a import paths  # noqa: E402

# names of the two top-level LaTeX files in the revision package
FILE_NAMES = {"main.tex": "main_final.tex", "supplement.tex": "supplement_final.tex"}
# the final article is a single file: the section files of the first revision draft map onto it
SECTION_FILE = "main_final.tex"

NUM = re.compile(r"(?P<m>[+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{(?P<e>[+-]?\d+)\}"
                 r"|(?<![\d.\w}])10\^\{(?P<e2>[+-]?\d+)\}"
                 r"|(?P<p>[+-]?\d+(?:\.\d+)?)")


def numbers(text):
    """All numbers in a LaTeX fragment as (value, unit of the last quoted digit)."""
    text = re.sub(r"\\mathrm\{(?:[^{}]|\{[^{}]*\})*\}", "", text)   # units such as \mathrm{V\,m^{-1}} carry no data
    text = re.sub(r"\\,", "", text)                       # thin spaces inside numbers (69\,384)
    out = []
    for m in NUM.finditer(text):
        if m.group("m") is not None:
            mant, exp = m.group("m"), int(m.group("e"))
        elif m.group("e2") is not None:
            mant, exp = "1", int(m.group("e2"))
        else:
            mant, exp = m.group("p"), 0
        dec = len(mant.split(".")[1]) if "." in mant else 0
        out.append((float(mant) * 10.0 ** exp, 10.0 ** (exp - dec)))
    return out


def agrees(q, ulp, s, mode):
    """Does the quoted number q (last digit worth ulp) agree with the reference s?"""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return False
    if mode == "round":
        return abs(q - s) <= 0.5 * ulp * (1 + 1e-9) + 1e-300
    if mode == "upper":                                    # "at most q", "below q"
        return s <= q * (1 + 1e-12) if q >= 0 else s <= q
    if mode == "lower":                                    # "at least q", "more than q"
        return s >= q * (1 - 1e-12)
    if isinstance(mode, tuple) and mode[0] == "approx":
        return abs(q - s) <= mode[1] * abs(s)
    if isinstance(mode, tuple) and mode[0] == "ulp":       # within n units of the last digit
        return abs(q - s) <= mode[1] * ulp * (1 + 1e-9)
    raise ValueError(mode)


def net_before_pulse(G):
    """largest net rotation after the pulse for the cases started before the pulse (eta_i = 0)"""
    gs = G["summary"]
    for k in ("max_net_rotation_after_pulse_started_before_pulse_rad", "max_net_rotation_after_pulse_rad"):
        if k in gs and k.endswith("before_pulse_rad"):
            return gs[k]
    return max(abs(r["net_rotation_direct_rad"]) for r in G["rows"] if r["eta_i"] == 0)


def n_distinct_general(G):
    """number of distinct physical cases among the comparisons of the general-initial-condition validation"""
    return len({(r["momentum"], r["spin"], r["N"], round(r["a_e"], 10), round(r["eta_i"], 6)) for r in G["rows"]})


def n_distinct_holonomy(H):
    """number of distinct physical cases among the arbitrary-precision integrations of the holonomy study"""
    return len({(json.dumps(r["envelope"]), str(r["delta"]), r["N"], str(r["phi"]), str(r["a0"]), str(r["a_e"]))
                for r in H["rows"]})


class Results:
    """Lazy access to the result files; a missing file is an error, never a silent skip."""

    def __init__(self):
        self._c = {}

    def __call__(self, name):
        if name not in self._c:
            path = os.path.join(paths.RESULTS, name)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing result file {os.path.relpath(path, paths.ROOT)}: "
                                        "run the analysis script that writes it (see reproduce_all.py).")
            with open(path, encoding="utf-8") as f:
                self._c[name] = json.load(f)
        return self._c[name]

    def deposit(self, name):
        key = "deposit:" + name
        if key not in self._c:
            self._c[key] = paths.load_deposit(name)
        return self._c[key]


# ---------------------------------------------------------------------------------------------
# reference values
# ---------------------------------------------------------------------------------------------
def build_text_checks(R):
    """(file, literal, reference value, mode[, explicit quoted value])."""
    U = R("units.json")["quantities"]
    LS = R("units.json")["laser_scales"]
    Q = R("quantum_parameters.json")
    RR = R("radiation_reaction.json")
    G = R("general_initial_conditions.json")
    CA = R("cep_amplitude.json")
    LN = {r["N"]: r for r in R("large_N_scaling.json")["rows"]}
    H = R("holonomy_correction.json")
    F = R("focused_pulse.json")
    K = R("rk4_convergence.json")
    DN = R("deposited_network_evaluation.json")
    a_e, a0 = 0.00115965218, 0.42
    deg = math.degrees
    L2, L8 = CA["landmarks"]["2"], CA["landmarks"]["8"]
    dv = {round(r["a0"], 4): r for r in CA["direct_validation"]}
    kap_co, kap_ct = Q["kappas"]["co-propagating, gamma0 = 10"], Q["kappas"]["counter-propagating, gamma0 = 10"]
    sig0 = lambda kap: deg(2 * math.atan(a0 / (1 + kap)))      # noqa: E731  g = 2 part of Eq. (sigma_general)
    hrow = lambda **kw: next(r for r in H["rows"] if all(str(r[k]) == str(v) for k, v in kw.items()))  # noqa: E731
    circ2 = hrow(stage="circular_N", N=2, phi="0.7")
    fo = lambda N, mode, w: next(r for r in F["rows"] if r["stage"] == "rest_on_axis_focus" and r["N"] == N   # noqa: E731
                                 and r["mode"] == mode and abs(r["w0_over_lambda"] - w) < 1e-9)
    fpos = lambda pos, w: next(r for r in F["rows"] if r["stage"] == "rest_other_positions"                  # noqa: E731
                               and abs(r["w0_over_lambda"] - w) < 1e-9
                               and (r["x0_over_w0"], r["y0_over_w0"], r["z0_over_zR"]) == pos)
    frel = lambda tag, w: next(r for r in F["rows"] if r["stage"] == tag and abs(r["w0_over_lambda"] - w) < 1e-9)  # noqa: E731
    kw10 = 2 * math.pi * 10
    D2, D8 = F["cep_spread_rad"]["2"], F["cep_spread_rad"]["8"]
    cepn = F["net_rotation_vs_cep"]
    amp = {round(r["a0"], 2): r for r in RR["amplitude_dependence_N2"]}
    rk = K["results"]
    off = K["labtime_offset_test"]
    T = []
    add = lambda *a: T.append(a)                                # noqa: E731

    # ---- abstract / Sec. II / Sec. IV A: physical scales --------------------------------------
    for f in ("main.tex", "sections/conclusions.tex"):
        add(f, r"$3.8\times10^{17}\,\mathrm{W\,cm^{-2}}$", U["I_ref"], "round")
    add("sections/cep.tex", r"=3.8\times10^{17}\,\mathrm{W\,cm^{-2}}$", U["I_ref"], "round")
    add("main.tex", "45~keV", U["kinetic_energy_peak_max_N2"], "round")
    add("sections/conclusions.tex", "45~keV", U["kinetic_energy_peak_max_N2"], "round")
    add("sections/orbital.tex", r"$3.03\times10^{-6}$", U["epsilon_L"], "round")
    add("sections/cep.tex", r"$\hbar\omega_{L}=1.55$~eV", U["photon_energy"], "round", 1.55, 0.01)
    add("sections/cep.tex", r"=1.69\times10^{12}\,\mathrm{V\,m^{-1}}$", U["E_ref"], "round")
    add("sections/cep.tex", r"$0.906\,E_{\mathrm{ref}}$", U["peak_field_over_E_ref_min_N2"], "round")
    add("sections/cep.tex", r"5.34~fs for $N=2$", U["pulse_support_N2"], "round")
    add("sections/cep.tex", r"21.3~fs for $N=8$", U["pulse_support_N8"], "round")
    add("sections/cep.tex", r"1.94~fs and 7.77~fs", U["fwhm_intensity_envelope_N2"], "round")
    add("sections/cep.tex", r"7.77~fs", U["fwhm_intensity_envelope_N8"], "round")
    add("sections/cep.tex", r"45.1~keV, oscillates", U["kinetic_energy_peak_max_N2"], "round")
    add("sections/cep.tex", r"71~nm", U["quiver_amplitude_N2"], "round")
    add("sections/cep.tex", r"26~nm", U["forward_drift_N2"], "round")
    add("sections/cep.tex", r"$34.1$--$45.1$", U["kinetic_energy_peak_min_N2"], "round")
    add("sections/cep.tex", r"$44.2$--$45.1$", U["kinetic_energy_peak_min_N8"], "round")
    add("sections/numerics.tex", r"1.10~ps", U["surfing_crossing_time"], "round")
    add("sections/numerics.tex", r"4.6~MeV", U["surfing_kinetic_energy"], "round")
    add("sections/numerics.tex", r"0.33~mm", U["surfing_interaction_length"] * 1e-3, "round")

    # ---- Sec. III E: general initial conditions -----------------------------------------------
    add("sections/spin.tex", r"$43.6^{\circ}$ for a co-propagating", sig0(kap_co), "round")
    add("sections/spin.tex", r"$23.7^{\circ}$ for an electron at rest", sig0(1.0), "round")
    add("sections/spin.tex", r"$2.3^{\circ}$ for a", sig0(kap_ct), "round")
    add("sections/spin.tex", r"($\kappa=0.050$)", kap_co, "round", 0.050, 0.001)
    add("sections/spin.tex", r"($\kappa=19.95$)", kap_ct, "round", 19.95, 0.01)
    add("sections/spin.tex", r"71 combinations of initial momentum", n_distinct_general(G), "round")
    add("sections/spin.tex", r"$7\times10^{-12}$~rad", G["summary"]["max_d_zeta_rad"], "upper")
    add("sections/spin.tex", r"$6\times10^{-2}$~rad",
        G["single_angle_error_when_uy_nonzero_rad"]["transverse out-of-plane, u_y=0.5"], "round")

    # ---- Sec. IV D: scaling -------------------------------------------------------------------
    add("sections/cep.tex", r"$b_{-}=0.8696$", CA["extremes"]["2"]["b_minus"], "round", 0.8696, 1e-4)
    add("sections/cep.tex", r"$0.9905$ for $N=8$", CA["extremes"]["8"]["b_minus"], "round")
    add("sections/cep.tex", r"$1.1\%$ at $N=8$", 100 * LN[8]["rel_err_asymptotic"], "round")
    add("sections/cep.tex", r"$4.3\%$ at $N=4$", 100 * LN[4]["rel_err_asymptotic"], "round")
    add("sections/cep.tex", r"$18\%$ at $N=2$", 100 * LN[2]["rel_err_asymptotic"], "round")
    add("sections/cep.tex", r"$3.56^{\circ}$ instead", LN[2]["spread_asymptotic_deg"], "round")
    add("sections/cep.tex", r"$4\times10^{-7}$ degrees", CA["max_abs_deviation_from_deposit_deg"], "upper")
    add("sections/cep.tex", r"$3\times10^{-8}$ degrees", CA["direct_validation_cep_scan_max_abs_diff_deg"], ("approx", 0.1))
    add("sections/cep.tex", r"$8.00^{\circ}$ at $a_{0}^{*}=2.14$", L2["D0_maximum_deg"], "round")
    add("sections/cep.tex", r"$a_{0}^{*}=2.14$", L2["a0_star_D0_maximum"], "round", 2.14, 0.01)
    add("sections/cep.tex", r"$0.75^{\circ}$ at $a_{0}=0.1$", dv[0.1]["spread_formula_deg"], "round")
    add("sections/cep.tex", r"$6.14^{\circ}$ at $a_{0}=1$", dv[1.0]["spread_formula_deg"], "round")
    add("sections/cep.tex", r"$8.00^{\circ}$ at $a_{0}=2$", L2["D_at_a0_2_deg"], "round")
    add("sections/cep.tex", r"$0.12\%$ to $0.22\%$", 100 * L2["anomalous_fraction_min_on_plotted_range"], "round")
    add("sections/cep.tex", r"$0.22\%$ for $N=2$", 100 * L2["anomalous_fraction_max_on_plotted_range"], "round")
    add("sections/cep.tex", r"($0.23\%$ for $N=8$)", 100 * L8["anomalous_fraction_max_on_plotted_range"], "round")
    add("sections/cep.tex", r"$5.84^{\circ}$ at $a_{0}=5$", L2["a0=5"]["D_deg"], "round")
    add("sections/cep.tex", r"$3.37^{\circ}$ at $a_{0}=10$", L2["a0=10"]["D_deg"], "round")
    add("sections/cep.tex", r"$a_{0}\approx63$ for $N=2$", L2["a0_crossover_D0_equals_Da"], "round", 63, 1)
    add("sections/cep.tex", r"($a_{0}\approx59$ for", L8["a0_crossover_D0_equals_Da"], "round", 59, 1)
    add("sections/cep.tex", r"minimum of $1.09^{\circ}$", L2["D_total_minimum_deg"], "round", 1.09, 0.01)
    add("sections/discussion.tex", r"$8.0^{\circ}$ near $a_{0}\approx2.1$", L2["D_total_maximum_deg"], "round")
    add("sections/cep.tex", r"$8.5\times10^{21}\,\mathrm{W\,cm^{-2}}$", amp[63.0]["intensity_W_per_cm2"], "round")
    add("sections/cep.tex", r"($1.9\times10^{-4}$) and the accumulated", amp[63.0]["chi_max"], "round")
    add("sections/cep.tex", r"($1.5\times10^{-4}$) of Sec.", amp[63.0]["R"], "round")
    add("sections/cep.tex", r"more than 700", amp[63.0]["forward_drift_wavelengths"], "lower", 700, 1)

    # ---- Sec. IV E: holonomy ------------------------------------------------------------------
    add("sections/cep.tex", r"\Kaz=0.09115", float(circ2["K_az"]), "round")
    add("sections/cep.tex", r"$35/384=0.0911458\ldots$", 35 / 384, ("ulp", 1), 0.0911458, 1e-7)
    add("sections/cep.tex", r"97/1152\approx0.0842", float(hrow(stage="circular_N", N=2, phi="0.7")["K_op_closed"]),
        "round", 0.0842, 1e-4)
    add("sections/cep.tex", r"$1287/14336\approx0.0898$", float(hrow(stage="envelope", envelope="sin4", N=4)["K_az_pred"]),
        "round", 0.0898, 1e-4)
    flat = [r for r in H["rows"] if r["stage"] == "envelope" and "flat" in str(r["envelope"]) and str(r["delta"]) == "1"]
    add("sections/cep.tex", r"$0.116$ and $0.120$", min(float(r["K_az"]) for r in flat), "round")
    add("sections/cep.tex", r"and $0.120$ for the two flat-top", max(float(r["K_az"]) for r in flat), "round", 0.120, 1e-3)
    add("sections/cep.tex", r"55 combinations of ellipticity", n_distinct_holonomy(H), "round")
    add("sections/cep.tex", r"$-0.0198\,a_{e}^{2}a_{0}^{2}$", float(np.mean(H["summary"]["next_order_coeff_az_circular_N2"])), "round")
    add("sections/cep.tex", r"$4\times10^{-8}$ at the physical anomaly",
        H["summary"]["max_abs_K_az_minus_prediction_physical_anomaly"], "upper")
    add("sections/cep.tex", r"$8.3\times10^{-17}$~rad", H["cep_dependence"]["azimuth_peak_to_peak_rad"], "round")
    add("sections/cep.tex", r"$3.7\times10^{-10}$ of the\nrotation", H["cep_dependence"]["azimuth_peak_to_peak_relative"], "round")

    # ---- Sec. V: convergence ------------------------------------------------------------------
    lab_tr = rk["lab-time, surfing: max over trajectory (DOP853 ref.)"]
    lf_tr = rk["light-front, surfing: max over trajectory"]["pairwise_orders"]
    add("sections/numerics.tex", r"$3.97$ for the", lab_tr["fitted_order"], "round")
    add("sections/numerics.tex", r"between $3.8$ and", min(lf_tr[2:5]), "round")
    add("sections/numerics.tex", r"$3.95$ beyond 128 steps", max(lf_tr[2:5]), "round")
    add("sections/numerics.tex", r"($4.00$ for an electron initially at rest)",
        float(np.mean(rk["light-front, at rest: max over trajectory"]["pairwise_orders"][1:6])), "round")
    add("sections/numerics.tex", r"order is $5.0$ for the light-front scheme",
        float(np.mean(rk["deposit: light-front RK4, end of pulse"]["pairwise_orders"][:4])), "round", 5.0, 0.1)
    dl = rk["deposit: lab-time RK4, end of pulse"]["pairwise_orders"]
    add("sections/numerics.tex", r"falls from $4.95$", dl[0], "round")
    add("sections/numerics.tex", r"to $4.5$ for the laboratory-time", dl[3], "round")
    add("sections/numerics.tex", r"$4\times10^{-11}$ for a shift of $10^{6}$",
        float(np.median(list(off["1000000.0"]["errors"].values()))), "round")
    add("sections/numerics.tex", r"where the observed order is $2.0$",
        float(np.mean(rk["deposit: Boris-BMT, end of pulse"]["pairwise_orders"][5:])), "round")

    # ---- Sec. VI: network ---------------------------------------------------------------------
    tt = DN["deposit_training_times_s"]
    add("sections/pinn.tex", r"87\nminutes in all", tt["main"]["total_min"], "round", 87, 1)
    add("sections/pinn.tex", r"between 74\nand 87 minutes each", min(tt[k]["total_min"] for k in ("main", "ablation", "elliptical")),
        "round", 74, 1)
    PM, PI, PE = R.deposit("pinn_main.json"), R.deposit("pinn_invariants.json"), R.deposit("pinn_elliptical.json")
    add("sections/pinn.tex", r"falls from $1.6$ at", PM["history"][0][4], "round")
    add("sections/pinn.tex", r"initialization to $1.6\times10^{-8}$", PM["final"]["grid1200_inv_mse"], "round")
    add("sections/pinn.tex", r"$\max|u\cdot u-1|=9.5\times10^{-4}$", DN["evaluation"]["max_abs_uu_minus_1"], "round", 9.5e-4, 1e-5)
    add("sections/pinn.tex", r"$\max|S\cdot S+1|=3.4\times10^{-5}$", DN["evaluation"]["max_abs_SS_plus_1"], "round", 3.4e-5, 1e-6)
    add("sections/pinn.tex", r"holds it to $2.2\times10^{-5}$", DN["evaluation"]["max_abs_S_dot_u"], "round")
    add("sections/pinn.tex", r"spin error and 25 times", PI["ablation"]["max_abs_S_dot_u"] / PI["main"]["max_abs_S_dot_u"], "round")
    add("sections/pinn.tex", r"holds it to $4\times10^{-13}$", PI["main"]["reference_max_abs_S_dot_u"], "round")
    add("sections/pinn.tex", r"are $1.9\times10^{-4}$,", PE["final"]["max_abs_uu_minus_1"], "round")
    add("sections/pinn.tex", r"$1.7\times10^{-5}$ and $1.3\times10^{-5}$. Training", PE["final"]["max_abs_SS_plus_1"], "round")
    add("sections/pinn.tex", r"and $1.3\times10^{-5}$. Training", PI["elliptical"]["max_abs_S_dot_u"], "round", 1.3e-5, 1e-6)
    add("sections/pinn.tex", r"$4.2\times10^{-5}$, and the angle", DN["evaluation"]["max_err_zeta"], "round")
    add("sections/pinn.tex", r"$2.1\times10^{-3}$ degrees", DN["evaluation"]["max_err_Sigma_deg"], "round")
    add("sections/pinn.tex", r"leaves $5\times10^{-4}$ degrees", abs(deg(DN["evaluation"]["end_of_pulse"]["Sigma_rad"])), "round")

    # ---- Sec. VII C: regime of validity -------------------------------------------------------
    d = "sections/discussion.tex"
    add(d, r"=1.32\times10^{18}\,\mathrm{V\,m^{-1}}$", U["E_schwinger"], "round")
    add(d, r"$1.27\times10^{-6}$ for the electron", Q["summary"]["chi_max_rest_linear"], "round")
    add(d, r"$6.4\times10^{-8}$ for the co-propagating", Q["summary"]["chi_max_surfing_linear"], "round")
    add(d, r"$2.5\times10^{-5}$ for a counter-propagating", Q["summary"]["chi_max_counter_linear"], "round")
    add(d, r"$\sigma=1.48\times10^{-8}$", RR["sigma_physical"], "round", 1.48e-8, 1e-10)
    add(d, r"$6.6\times10^{-9}$ for", RR["physical"]["N=2, electron initially at rest"]["R"], "round")
    add(d, r"$2.5\times10^{-8}$ for $N=8$", RR["physical"]["N=8, electron initially at rest"]["R"], "round")
    add(d, r"below $5\times10^{-7}$", RR["physical"]["N=8, counter-propagating, gamma0 = 10"]["R"], "upper")
    add(d, r"2.2\times10^{-3}$ and $8.1\times10^{-3}$", RR["physical"]["N=2, photons"]["mean_number_of_scattered_photons"], "round")
    add(d, r"and $8.1\times10^{-3}$", RR["physical"]["N=8, photons"]["mean_number_of_scattered_photons"], "round", 8.1e-3, 1e-4)
    add(d, r"$4.6\times10^{-10}$~rad", RR["net_rotation_physical_abs_rad_by_N"]["2"], "round")
    add(d, r"($2.6\times10^{-8}$ degrees", deg(RR["net_rotation_physical_abs_rad_by_N"]["2"]), "round")
    # final check: the N = 8 coefficient is not resolved (no bound quoted); see radiation_fit_sensitivity.json
    RS = R("radiation_fit_sensitivity.json")["cases"]
    add(d, r"For $N=8$ the linear coefficient\nwas not resolved", float(not any(RS[k]["resolved"] for k in RS if k.startswith("N=8"))),
        "round", 1, 1)
    add(d, r"E_{S}=a_{0}\epsL=1.27\times10^{-6}$", LS["E_ref_over_E_schwinger"], "round", 1.27e-6, 1e-8)
    z2 = [x / 1.0 for x in F["rest_on_axis_scan"]["N=2, isodiffracting"]["delta_zeta_times_kw0_squared"]]
    z8 = F["rest_on_axis_scan"]["N=8, isodiffracting"]["delta_zeta_times_kw0_squared"]
    # coefficients of the (k w0)^-2 law: the values at the largest waist of the scan (the limit of the sequence)
    add(d, r"\delta_{\zeta}\approx0.19\,(kw_{0})^{-2}$~rad for $N=2$", float(z2[-1]), "round", 0.19, 0.01)
    add(d, r"$0.49\,(kw_{0})^{-2}$~rad for $N=8$", float(z8[-1]), "round", 0.49, 0.01)
    fk2, fk8 = fo(2, "isodiffracting", 100), fo(8, "isodiffracting", 100)
    add(d, r"is $0.32\,(kw_{0})^{-2}$ and", fk2["delta_kappa"] / fk2["eps"] ** 2, "round", 0.32, 0.01)
    add(d, r"and $0.27\,(kw_{0})^{-2}$,", fk8["delta_kappa"] / fk8["eps"] ** 2, "round", 0.27, 0.01)
    add(d, r"$4.9\times10^{-5}$~rad, $0.09\%$", fo(2, "isodiffracting", 10)["delta_zeta"], "round")
    add(d, r"$0.09\%$ of the CEP-induced spread", 100 * fo(2, "isodiffracting", 10)["delta_zeta"] / D2, "round")
    add(d, r"$1.2\times10^{-4}$~rad, $3.2\%$", fo(8, "isodiffracting", 10)["delta_zeta"], "round")
    add(d, r"$3.2\%$ of the much smaller", 100 * fo(8, "isodiffracting", 10)["delta_zeta"] / D8, "round")
    add(d, r"$w_{0}\gtrsim3\lambda$", F["rest_on_axis_scan"]["N=2, isodiffracting"]["min_waist"]["0.01"]["value"], "round", 3, 1)
    add(d, r"$w_{0}\gtrsim18\lambda$", F["rest_on_axis_scan"]["N=8, isodiffracting"]["min_waist"]["0.01"]["value"], "round", 18, 1)
    add(d, r"$w_{0}\gtrsim80\lambda$", 0.5 * (F["other_positions"]["(0.5, 0.0, 0.0)"]["min_waist"]["0.01"]["value"]
                                              + F["other_positions"]["(0.0, 0.5, 0.0)"]["min_waist"]["0.01"]["value"]), "round", 80, 10)
    add(d, r"$w_{0}\approx180\lambda$", F["relativistic"]["co-propagating, gamma0 = 10"]["min_waist"]["0.01"]["value"], "round", 180, 10)
    add(d, r"\delta_{\zeta}\approx0.28\,(kw_{0})^{-1}$~rad", fpos((0.5, 0.0, 0.0), 10)["delta_zeta"] * kw10, "round", 0.28, 0.01)
    add(d, r"($0.25\,(kw_{0})^{-1}$~rad perpendicular", fpos((0.0, 0.5, 0.0), 10)["delta_zeta"] * kw10, "round", 0.25, 0.01)
    add(d, r"is $8\%$ of the two-cycle CEP spread", 100 * fpos((0.5, 0.0, 0.0), 10)["delta_zeta"] / D2, "round", 8, 1)
    co100 = frel("co-propagating, gamma0 = 10", 100)
    add(d, r"\delta_{\zeta}\approx0.13\,L/z_{R}$~rad", co100["delta_zeta_nominal"] / co100["path_over_zR"], "round", 0.13, 0.01)
    add(d, r"L\approx400\lambda$", F["relativistic"]["co-propagating, gamma0 = 10"]["path_over_lambda"], ("approx", 0.02), 400)
    add(d, r"below $2\times10^{-5}$~rad already", frel("counter-propagating, gamma0 = 10", 10)["delta_zeta_nominal"], "upper")
    # final check: range over the boundary treatments of focused_boundaries.json (truncated model = focused_pulse.json)
    FB = R("focused_boundaries.json")
    cb = FB["cep_dependence"]
    add(d, r"$(0.18$--$0.20)\,(kw_{0})^{-2}\sin\CEP$~rad", min(v["coefficient_sin_times_kw0sq"] for v in cb.values()), "round", 0.18, 0.01)
    add(d, r"--$0.20)\,(kw_{0})^{-2}\sin\CEP$~rad", max(v["coefficient_sin_times_kw0sq"] for v in cb.values()), "round", 0.20, 0.01)
    add(d, r"--$0.20)\,(kw_{0})^{-2}\sin\CEP$~rad", cepn["10"]["max_abs_times_kw0_squared"], "round", 0.20, 0.01)
    add(d, r"$(4.6$--$5.1)\times10^{-5}$~rad", min(v["max_abs_rad"] for v in cb.values()), "round", 4.6e-5, 1e-6)
    add(d, r"--$5.1)\times10^{-5}$~rad ($0.003", max(v["max_abs_rad"] for v in cb.values()), "round", 5.1e-5, 1e-6)
    add(d, r"--$5.1)\times10^{-5}$~rad ($0.003", cepn["10"]["max_abs_rad"], "round", 5.1e-5, 1e-6)
    add(d, r"($0.003^{\circ}$) at", deg(cepn["10"]["max_abs_rad"]), "round", 0.003, 0.001)
    add(d, r"by up to\n$6\times10^{-4}a_{0}$ at $w_{0}=5\lambda$", FB["boundary_summary"]["off_axis_max_jump_defect_over_a0"], "round")
    # "for switch widths up to one radian": smooth boundaries with delta <= 1 (Table S16)
    small = [c for c in FB["comparisons"] if c["model"] != "truncated" and float(c["model"].split("=")[-1]) <= 1.0]
    quoted = [c for c in small if "z0=z_R/2" not in c["case"] and "counter" not in c["case"]]   # the deviations quoted in Sec. VII C
    moved = [c for c in small if "x0=" in c["case"] or "y0=" in c["case"] or "co-propagating" in c["case"]]
    add(d, r"change by at most $3\%$", 100 * max(abs(c["rel_change_delta_zeta"]) for c in quoted), "upper", 3, 1)
    add(d, r"co-propagating electrons by at most $2\%$", 100 * max(abs(c["rel_change_net_rotation"]) for c in moved), "upper", 2, 1)
    add(d, r"the drift of $\kappa$ by at most\n$9\%$", 100 * max(abs(c["rel_change_delta_kappa"]) for c in small if "y0=" not in c["case"]),
        "upper", 9, 1)
    add(d, r"($15\%$ for the perpendicular", 100 * max(abs(c["rel_change_delta_kappa"]) for c in small), "upper", 15, 1)
    add("sections/conclusions.tex", r"less than one part in $10^{6}$",
        max(v["R"] for k, v in RR["physical"].items() if "photons" not in k), "upper", 1e-6, 1e-6)
    # ---- final check (2026-12-14): numbers added in the final scientific revision ---------------
    sc = [r for r in H["rows"] if r["stage"] in ("scaling_a0", "scaling_ae")]
    keff = lambda a0_, ae_: [-r["rho_az"] / (float(r["a_e"]) ** 2 * float(r["a0"]) ** 2) for r in sc   # noqa: E731
                             if abs(float(r["a0"]) - a0_) < 1e-12 and abs(float(r["a_e"]) - ae_) < 1e-12][0]
    m = "main.tex"
    add(m, r"$K_{\mathrm{eff}}=0.09114583$ at $a_{0}=0.1$", keff(0.1, a_e), "round")
    add(m, r"decreasing to $0.09114580$ at", keff(1.2, a_e), "round")
    add(m, r"and $0.0911371$ at the inflated", keff(0.42, 0.05), "round")
    G2 = R("general_initial_conditions.json")
    add(m, r"pulse is below $6\times10^{-12}$~rad. For the nine", net_before_pulse(G2), "upper")
    inside = [abs(r["net_rotation_direct_rad"]) for r in G2["rows"] if r["eta_i"] != 0]
    add(m, r"For the nine combinations initialized", float(len(inside)), "round", 9, 1)
    add(m, r"rotated by $0.049$--$0.086$~rad, and", min(inside), "round", 0.049, 1e-3)
    add(m, r"--$0.086$~rad, and", max(inside), "round", 0.086, 1e-3)
    UP = R("unwrapped_vs_principal.json")
    up = lambda N_, a0_: [r for r in UP["rows"] if r["N"] == N_ and abs(r["a0"] - a0_) < 1e-9][0]   # noqa: E731
    add(m, r"($a_{0}b_{+}>58.7$)", UP["a_max_at_half_turn"], "round", 58.7, 0.1)
    add(m, r"happens at $a_{0}>58.7$", UP["a_max_at_half_turn"], "round", 58.7, 0.1)
    add(m, r"it is $0.54^{\circ}$ at $a_{0}=63$", up(2, 63.0)["D_sep_deg"], "round")
    add(m, r"extremes pass a half-turn ($a_{0}>67.5$", float(up(2, 100.0)["D_sep_deg"] == 0 and up(2, 63.0)["D_sep_deg"] > 0),
        "round", 1, 1)
    return T


def build_supplement_text_checks(R):
    """Numbers quoted in the running text of the Supplemental Material."""
    U = R("units.json")["quantities"]
    LS = R("units.json")["laser_scales"]
    Q = R("quantum_parameters.json")
    RR = R("radiation_reaction.json")
    G = R("general_initial_conditions.json")
    CA = R("cep_amplitude.json")
    LNj = R("large_N_scaling.json")
    LN = {r["N"]: r for r in LNj["rows"]}
    ES = R("energy_spin_relation.json")
    H = R("holonomy_correction.json")
    F = R("focused_pulse.json")
    K = R("rk4_convergence.json")
    deg = math.degrees
    f = "supplement.tex"
    T = []
    add = lambda lit, ref, mode="round", *extra: T.append((f, lit, ref, mode) + extra)   # noqa: E731
    gs = G["summary"]
    # --- Sec. II E -------------------------------------------------------------------------------
    add(r"81 comparisons in total", gs["n_cases"], "round")
    add(r"covering 71\ndistinct combinations", n_distinct_general(G), "round")
    add(r"$\Delta_{S}\le8.5\times10^{-12}$", gs["max_rel_S"], "upper")
    add(r"$\Delta_{\zeta}\le6.8\times10^{-12}$~rad", gs["max_d_zeta_rad"], "upper")
    add(r"$|S\cdot u|\le2.1\times10^{-12}$", gs["max_formula_abs_S_dot_u"], "round")
    add(r"$|S\cdot S+1|\le3.0\times10^{-12}$", gs["max_formula_abs_SS_plus_1"], "round", 3.0e-12, 1e-13)
    add(r"after the pulse is below $6\times10^{-12}$~rad. For", net_before_pulse(G), "upper")
    add(r"rotated by $0.049$--$0.086$~rad from", min(abs(r["net_rotation_direct_rad"]) for r in G["rows"] if r["eta_i"] != 0), "round", 0.049, 1e-3)
    add(r"--$0.086$~rad from its initial", max(abs(r["net_rotation_direct_rad"]) for r in G["rows"] if r["eta_i"] != 0), "round", 0.086, 1e-3)
    add(r"to $1.1\times10^{-16}$", G["special_case"]["physical"]["max_abs_S_operator_minus_closed_form"], "round")
    add(r"to $8\times10^{-16}$~rad", G["elliptical"]["rotation_angle_spread_over_momenta_rad"], "round")
    add(r"($4.156\times10^{-4}$~rad", G["elliptical"]["leading_holonomy_rad"], ("approx", 1e-4))
    add(r"relative spread $2\times10^{-12}$", G["elliptical"]["rotation_angle_relative_spread"], "round")
    add(r"to $10^{-12}$ for the seven initial momenta", G["elliptical"]["max_triad_defect"], "upper")
    # --- Sec. IV ---------------------------------------------------------------------------------
    L2, L8 = CA["landmarks"]["2"], CA["landmarks"]["8"]
    add(r"$6\times10^{-9}$", CA["max_abs_deviation_of_b_from_deposit"], ("approx", 0.05))
    add(r"$N^{-3.99}$", LNj["order_of_error_leading_droop"], "round", 3.99, 0.01)
    add(r"$N^{-6.00}$", LNj["order_of_error_next_droop"], "round", 6.00, 0.01)
    add(r"by $17.7\%$ at $N=2$", 100 * LN[2]["rel_err_asymptotic"], "round")
    add(r"by $1.07\%$\nat $N=8$", 100 * LN[8]["rel_err_asymptotic"], "round")
    add(r"errs by $-0.5\%$ at\n$N=2$", 100 * LN[2]["rel_err_linearization"], "round")
    add(r"$-0.04\%$ at $N=8$", 100 * LN[8]["rel_err_linearization"], "round")
    add(r"$a_{e}/(1+a_{e})=0.116\%$", 100 * L2["small_a0_anomalous_fraction"], "round", 0.116, 1e-3)
    add(r"$3.5\times10^{-7}$ degrees", CA["max_abs_deviation_from_deposit_deg"], "round")
    add(r"agrees to $3\times10^{-8}$ degrees", CA["direct_validation_cep_scan_max_abs_diff_deg"], "round")
    add(r"BMT equation over 49 CEP values", CA["direct_validation_cep_scan_n_phi"], "round")
    add(r"$a_{0}^{*}=2.1447$", L2["a0_star_D0_maximum"], "round", 2.1447, 1e-4)
    add(r"($7.9977^{\circ}$)", L2["D0_maximum_deg"], "round")
    add(r"$a_{0}=2.1497$", L2["a0_total_maximum"], "round", 2.1497, 1e-4)
    add(r"($8.0163^{\circ}$)", L2["D_total_maximum_deg"], "round")
    add(r"$a_{0}=62.94$", L2["a0_crossover_D0_equals_Da"], "round", 62.94, 0.01)
    add(r"$1.0905^{\circ}$, at $a_{0}=62.87$", L2["D_total_minimum_deg"], "round")
    add(r"at $a_{0}=62.87$", L2["a0_total_minimum"], "round", 62.87, 0.01)
    add(r"$2.0096$ ($0.5488^{\circ}$)", L8["a0_star_D0_maximum"], "round")
    add(r"($0.5488^{\circ}$)", L8["D0_maximum_deg"], "round")
    add(r"$2.0143$ ($0.5501^{\circ}$)", L8["a0_total_maximum"], "round")
    add(r"($0.5501^{\circ}$)", L8["D_total_maximum_deg"], "round")
    add(r"$58.98$ and $58.91$", L8["a0_crossover_D0_equals_Da"], "round")
    add(r"and $58.91$\n($0.0747^{\circ}$)", L8["a0_total_minimum"], "round", 58.91, 0.01)
    add(r"($0.0747^{\circ}$)", L8["D_total_minimum_deg"], "round")
    add(r"between $0.116\%$ and\n$0.217\%$", 100 * L2["anomalous_fraction_min_on_plotted_range"], "round")
    add(r"$0.217\%$ for $N=2$", 100 * L2["anomalous_fraction_max_on_plotted_range"], "round")
    add(r"reaches $0.230\%$ for $N=8$", 100 * L8["anomalous_fraction_max_on_plotted_range"], "round")
    add(r"$|\gamma-1-a_{x}^{2}/2|\le1.4\times10^{-11}$", ES["max_abs_energy_identity"], "round", 1.4e-11, 1e-12)
    add(r"$1.4\times10^{-6}$~rad, the latter", ES["max_abs_energy_spin_relation_rad"], "round")
    # --- Sec. V ----------------------------------------------------------------------------------
    hs = H["summary"]
    add(r"conserved to\n$2\times10^{-25}$", hs["max_quaternion_norm_defect"], "upper")
    add(r"to $2\times10^{-20}$; reducing", H["max_abs_diff_rho_vs_deposit"], "upper")
    add(r"$2\times10^{-25}$ in the two cases tried", max(c["relative_difference"] for c in H["independent_integrator"]), "upper")
    add(r"In all 71 integrations", hs["n_cases"], "round")
    add(r"which cover 55 distinct", n_distinct_holonomy(H), "round")
    add(r"$4\times10^{-8}$ at the physical anomaly", hs["max_abs_K_az_minus_prediction_physical_anomaly"], "upper")
    add(r"\Kaz=35/384-0.0198\,a_{e}^{2}a_{0}^{2}$", float(np.mean(hs["next_order_coeff_az_circular_N2"])), "round", -0.0198, 1e-4)
    nxt = hs["next_order_coeff_az_circular_N2"]                      # the six amplitudes at the physical anomaly
    add(r"is $-0.01978075$ at the physical anomaly", max(nxt), "round")
    add(r"$-0.01978075$ at the physical anomaly for all six", min(nxt), "round")
    add(r"for all six amplitudes", len(nxt), "round", 6, 1)
    nx_ae = {str(r["a_e"]): r["next_order_coeff_az"] for r in H["rows"] if r["stage"] == "scaling_ae"}
    add(r"$5\times10^{-5}$ of its value when the anomaly is raised to $0.05$",
        abs(nx_ae["0.05"] / nx_ae["0.00115965218"] - 1.0), "round")
    a63 = next(r for r in RR["amplitude_dependence_N2"] if abs(r["a0"] - 63.0) < 1e-9)
    add(r"$8.5\times10^{21}\,\mathrm{W\,cm^{-2}}$, the peak Lorentz", a63["intensity_W_per_cm2"], "round")
    add(r"is about $2\times10^{3}$", a63["peak_gamma"], "round")
    add(r"carried forward by 744 wavelengths", a63["forward_drift_wavelengths"], "round")
    add(r"the quantum parameter ($1.9\times10^{-4}$)", a63["chi_max"], "round")
    add(r"radiation\nreaction ($1.5\times10^{-4}$", a63["R"], "round")
    nrr = RR["net_rotation_with_radiation_reaction"]
    n2 = [v for k, v in nrr.items() if k.startswith("N=2")]
    add(r"are below $10^{-9}$~rad, against", max(v["fit_residual_rad"] for v in n2), "upper")
    add(r"rotations of up to $3\times10^{-4}$~rad", max(abs(x) for v in n2 for x in v["Sigma_net_rad"]), "round")
    res2 = [nrr[k] for k in nrr if k.startswith("N=2") and (k.endswith("0.0000") or k.endswith("0.7000"))]
    add(r"contributes less than $10^{-7}$ of the\nresult at", max(abs(v["c2"] * RR["sigma_physical"] / v["c1"]) for v in res2), "upper")
    add(r"hold it to $2\times10^{-12}$", max(e["S_dot_u_defect"] for lst in RR["ll_verification"].values() for e in lst), "upper")
    c2 = next(r for r in H["rows"] if r["stage"] == "circular_N" and r["N"] == 2 and str(r["phi"]) == "0.7")
    add(r"it is $1.604\times10^{-11}$~rad", float(c2["tilt_longitudinal_rad"]), "round")
    add(r"to a relative $2\times10^{-7}$ for the circular",
        abs(float(c2["tilt_longitudinal_rad"]) / float(c2["tilt_longitudinal_pred_rad"]) - 1.0), "upper")
    cd = H["cep_dependence"]
    add(r"=8.287\times10^{-17}$~rad peak to peak", cd["azimuth_peak_to_peak_predicted_rad"], "round")
    add(r"gives\n$8.287\times10^{-17}$~rad", cd["azimuth_peak_to_peak_rad"], "round")
    add(r"a fraction $3.7\times10^{-10}$ of the", cd["azimuth_peak_to_peak_relative"], "round")
    add(r"$3.6\times10^{-16}$~rad or", cd["operator_angle_peak_to_peak_rad"], "round")
    add(r"$1.6\times10^{-9}$ of the rotation", cd["operator_angle_peak_to_peak_relative"], "round")
    # --- Sec. VI ---------------------------------------------------------------------------------
    add(r"$0.9060\,a_{0}$ for $N=2$", Q["chi"]["linear, N=2"]["min_over_cep_over_a0"], "round")
    add(r"$0.9907\,a_{0}$ for $N=8$", Q["chi"]["linear, N=8"]["min_over_cep_over_a0"], "round")
    add(r"$0.894427\,a_{0}$ at $\delta=0.5$", Q["chi"]["elliptical delta=0.5, N=2"]["max_abs_da_over_a0"], "round")
    add(r"$0.707107\,a_{0}$ at\n$\delta=1$", Q["chi"]["circular, N=2"]["max_abs_da_over_a0"], "round")
    add(r"$\sigma=1.4755\times10^{-8}$ at", RR["sigma_physical"], "round", 1.4755e-8, 1e-12)
    add(r"agree to $2\times10^{-11}$ with the CODATA",
        abs(LS["radiation_reaction_prefactor"] / LS["radiation_reaction_prefactor_from_r_e"] - 1.0), "upper")
    add(r"agree to $3\times10^{-13}$", RR["max_rel_dev_kappa_closed_form"], "upper")
    add(r"=0.450269\ (N=2)", RR["integral_da2"]["2"]["closed_form"], "round")
    add(r"1.671190\ (N=8)", RR["integral_da2"]["8"]["closed_form"], "round")
    add(r"reproduces to $4\times10^{-16}$", max(RR["integral_da2"][n]["max_abs_deviation_from_closed_form"] for n in ("2", "8")),
        ("approx", 0.2))
    nr = RR["net_rotation_with_radiation_reaction"]
    add(r"$c_{1}=-3.09\times10^{-2}$ at $\CEP=0$", nr["N=2, phi=0.0000"]["c1"], "round", -3.09e-2, 1e-4)
    add(r"$-2.36\times10^{-2}$ at $\CEP=0.7$", nr["N=2, phi=0.7000"]["c1"], "round")
    add(r"$-4.56\times10^{-10}$~rad ($-2.6\times10^{-8}$ degrees)", nr["N=2, phi=0.0000"]["Sigma_net_physical_rad"], "round")
    add(r"($-2.6\times10^{-8}$ degrees)", nr["N=2, phi=0.0000"]["Sigma_net_physical_deg"], "round")
    add(r"$-3.49\times10^{-10}$~rad and about", nr["N=2, phi=0.7000"]["Sigma_net_physical_rad"], "round")
    RS = R("radiation_fit_sensitivity.json")["cases"]
    rel = [RS[k]["c1_spread"] / abs(RS[k]["c1_quadratic_all"]) for k in ("N=2, phi=0.0000", "N=2, phi=0.7000")]
    add(r"better than $5\times10^{-5}$ of $c_{1}$", max(rel), "upper")
    add(r"between $2\times10^{-7}$ and", RS["N=2, phi=1.5708"]["c1_min"], "round")
    add(r"and\n$9\times10^{-7}$, so only", RS["N=2, phi=1.5708"]["c1_max"], "round", 9e-7, 1e-7)
    add(r"($2.4\times10^{-10}$, $1.8", RS["N=8, phi=0.0000"]["c1_quadratic_all"], "round")
    add(r"$1.8\times10^{-10}$ and $6\times10^{-12}$ at", RS["N=8, phi=0.7000"]["c1_quadratic_all"], "round")
    add(r"and $6\times10^{-12}$ at the three", RS["N=8, phi=1.5708"]["c1_quadratic_all"], "round")
    add(r"the resolution $4\times10^{-10}$ set by", RR["c1_resolution"], "round")
    HC = {(c["N"], c["delta"]): c for c in R("holonomy_cep_dependence.json")["cases"]}
    add(r"varies over the CEP by\n$2.31\times10^{-4}$", HC[(3, "0.5")]["ptp_K_op"], "round")
    add(r"$2.31\times10^{-4}$, equal to the closed", HC[(3, "0.5")]["ptp_K_op_closed"], "round", 2.31e-4, 1e-6)
    add(r"varies by\n$8\times10^{-9}$, at the level", HC[(3, "0.5")]["ptp_K_az"], "round")
    add(r"($1.56\times10^{-3}$ and", HC[(2, "0.5")]["ptp_K_az"], "round")
    add(r"and $6.77\times10^{-3}$, as predicted", HC[(2, "0.5")]["ptp_K_op"], "round")
    add(r"the tilt is at most $1.0\times10^{-12}$~rad", max(HC[(4, d_)]["max_tilt_rad"] for d_ in ("0.5", "1")), "round")
    add(r"decreases from\n$0.09114583$ at $a_{0}=0.1$", -[r for r in H["rows"] if r["stage"] == "scaling_a0" and float(r["a0"]) == 0.1][0]["rho_az"]
        / (0.00115965218 ** 2 * 0.01), "round")
    add(r"to $0.09114580$ at $a_{0}=1.2$;", -[r for r in H["rows"] if r["stage"] == "scaling_a0" and float(r["a0"]) == 1.2][0]["rho_az"]
        / (0.00115965218 ** 2 * 1.44), "round")
    UP = R("unwrapped_vs_principal.json")
    add(r"$|a_{x}|\le58.7195$ at the physical", UP["a_max_at_half_turn"], "round")
    add(r"agree to $10^{-12}$ degrees", UP["max_abs_diff_below_half_turn"], "upper")
    up = lambda a0_: [r for r in UP["rows"] if r["N"] == 2 and abs(r["a0"] - a0_) < 1e-9][0]   # noqa: E731
    add(r"it is $0.92^{\circ}$ at $a_{0}=60$", up(60.0)["D_sep_deg"], "round")
    add(r"$0.54^{\circ}$ at\n$a_{0}=63$ and zero", up(63.0)["D_sep_deg"], "round")
    add(r"below $3\times10^{-17}$ for the fields used",
        max(v["max_abs_E2_minus_B2"] for v in Q["field_invariants_plane_wave"].values()), "upper")
    add(r"$1.27\times10^{-6}$ of the critical one", LS["E_ref_over_E_schwinger"], "round")
    # --- Sec. VII --------------------------------------------------------------------------------
    D2, D8 = F["cep_spread_rad"]["2"], F["cep_spread_rad"]["8"]
    add(r"$0.052789$~rad for $N=2$", D2, "round")
    add(r"$0.003841$~rad for $N=8$", D8, "round")
    MX = R("focused_maxwell.json")
    add(r"at 40 random\npoints", MX["config"]["n_points"], "round")
    add(r"waists from $5\lambda$ to", min(MX["config"]["waists_in_wavelengths"]), "round")
    add(r"to $20\lambda$\n(\code{scripts/check_focused_maxwell.py})", max(MX["config"]["waists_in_wavelengths"]), "round")
    add(r"floor (below $4\times10^{-10}$)", MX["max_identity_residual"], "upper")
    add(r"is between\n$1.3$ and", MX["min_ampere_over_remainder"], "round")
    add(r"and $1.4$ times $4\varepsilon^{4}$", MX["max_ampere_over_remainder"], "round", 1.4, 0.1)
    for mode_, s_ in MX["scaling_with_eps"].items():
        add(r"scales as $\varepsilon^{4.00}$", s_["exponent_ampere"], "round", 4.00, 0.01)
        add(r"falls as\n$\varepsilon^{5}$", s_["exponent_gauss"], "round", 5, 1)
    add(r"at most $0.19\times4\varepsilon^{4}$", MX["max_gauss_over_remainder"], "round")
    add(r"$\delta_{\kappa}=10^{-15}$", F["plane_wave_limit_check"]["delta_kappa"], ("approx", 0.2))
    add(r"$\delta_{\zeta}=3\times10^{-12}$~rad", F["plane_wave_limit_check"]["delta_zeta"], "round")
    sc = F["rest_on_axis_scan"]
    exps = [sc[k]["exponent_delta_zeta"] for k in sc] + [sc[k]["exponent_delta_kappa"] for k in sc]
    add(r"(fitted exponents $-1.97$ to $-2.00$)", min(exps), "round", 1.97, 0.01)
    add(r"to $-2.00$)", max(exps), "round", 2.00, 0.01)
    z2, z8 = sc["N=2, isodiffracting"]["delta_zeta_times_kw0_squared"], sc["N=8, isodiffracting"]["delta_zeta_times_kw0_squared"]
    add(r"\delta_{\zeta}=(0.18$--$0.19)\varepsilon^{2}$", min(z2), "round", 0.18, 0.01)
    add(r"$--$0.19)\varepsilon^{2}$", max(z2), "round", 0.19, 0.01)
    add(r"$(0.47$--$0.49)\varepsilon^{2}$", min(z8), "round", 0.47, 0.01)
    add(r"$--$0.49)\varepsilon^{2}$ for $N=8$", max(z8), "round", 0.49, 0.01)
    fo = lambda N, mode, w: next(r for r in F["rows"] if r["stage"] == "rest_on_axis_focus" and r["N"] == N   # noqa: E731
                                 and r["mode"] == mode and abs(r["w0_over_lambda"] - w) < 1e-9)
    add(r"$\delta_{\kappa}\approx0.32\,\varepsilon^{2}$", fo(2, "isodiffracting", 10)["delta_kappa"] / fo(2, "isodiffracting", 10)["eps"] ** 2,
        "round", 0.32, 0.01)
    add(r"$0.27\,\varepsilon^{2}$. The common-waist", fo(8, "isodiffracting", 10)["delta_kappa"] / fo(8, "isodiffracting", 10)["eps"] ** 2,
        "round", 0.27, 0.01)
    waists = sorted(set(r["w0_over_lambda"] for r in F["rows"] if r["stage"] == "rest_on_axis_focus"))
    dev = lambda N: max(abs(fo(N, "equal_waist", w)["delta_zeta"] / fo(N, "isodiffracting", w)["delta_zeta"] - 1) for w in waists)  # noqa: E731
    add(r"within $15\%$ for $N=2$", 100 * dev(2), "upper")
    add(r"within $3\%$ for $N=8$", 100 * dev(8), "upper")
    on_axis = [r for r in F["rows"] if r["stage"] == "rest_on_axis_focus"]
    add(r"less than $0.04\,w_{0}$ transversely", max(r["max_abs_x_over_w0"] for r in on_axis), "upper")
    add(r"$0.01\,z_{R}$\nlongitudinally", max(r["dz_over_zR"] for r in on_axis), ("approx", 0.05))
    co = lambda w: next(r for r in F["rows"] if r["stage"] == "co-propagating, gamma0 = 10" and abs(r["w0_over_lambda"] - w) < 1e-9)   # noqa: E731
    ct = lambda w: next(r for r in F["rows"] if r["stage"] == "counter-propagating, gamma0 = 10" and abs(r["w0_over_lambda"] - w) < 1e-9)  # noqa: E731
    add(r"path of $397\lambda$", F["relativistic"]["co-propagating, gamma0 = 10"]["path_over_lambda"], "round")
    add(r"$\delta_{\zeta}=0.138$", co(10)["delta_zeta_nominal"], "round")
    add(r"$0.0405$, $0.0185$", co(20)["delta_zeta_nominal"], "round")
    add(r"$0.0185$, $6.77\times10^{-3}$", co(30)["delta_zeta_nominal"], "round")
    add(r"$6.77\times10^{-3}$,\n$1.70\times10^{-3}$", co(50)["delta_zeta_nominal"], "round")
    add(r"$1.70\times10^{-3}$, $4.26\times10^{-4}$", co(100)["delta_zeta_nominal"], "round")
    add(r"$4.26\times10^{-4}$ and $1.07\times10^{-4}$~rad", co(200)["delta_zeta_nominal"], "round")
    add(r"and $1.07\times10^{-4}$~rad for", co(400)["delta_zeta_nominal"], "round", 1.07e-4, 1e-6)
    add(r"$\delta_{\zeta}\approx0.13\,L/z_{R}$ once", co(100)["delta_zeta_nominal"] / co(100)["path_over_zR"], "round", 0.13, 0.01)
    add(r"$\delta_{\kappa}=2.2\times10^{-2}$ at $10\lambda$", co(10)["delta_kappa"], "round")
    add(r"$3.3\times10^{-4}$ at\n$100\lambda$", co(100)["delta_kappa"], "round")
    add(r"$\delta_{\zeta}=1.4\times10^{-5}$~rad already", ct(10)["delta_zeta_nominal"], "round")
    mw = lambda d, lev: d["min_waist"][lev]["value"]                                                       # noqa: E731
    op = F["other_positions"]
    add(r"$3.0\lambda$ (below $2\lambda$", mw(sc["N=2, isodiffracting"], "0.01"), "round")
    add(r"$17.9\lambda$ ($5.7\lambda$)", mw(sc["N=8, isodiffracting"], "0.01"), "round")
    add(r"($5.7\lambda$); at rest", mw(sc["N=8, isodiffracting"], "0.1"), "round")
    add(r"$84\lambda$ ($8.5\lambda$)", mw(op["(0.5, 0.0, 0.0)"], "0.01"), "round")
    add(r"($8.5\lambda$); displaced", mw(op["(0.5, 0.0, 0.0)"], "0.1"), "round")
    add(r"$76\lambda$ ($7.6\lambda$)", mw(op["(0.0, 0.5, 0.0)"], "0.01"), "round")
    add(r"($7.6\lambda$); co-propagating", mw(op["(0.0, 0.5, 0.0)"], "0.1"), "round")
    add(r"$180\lambda$ ($57\lambda$)", mw(F["relativistic"]["co-propagating, gamma0 = 10"], "0.01"), "round")
    add(r"($57\lambda$); counter-propagating", mw(F["relativistic"]["co-propagating, gamma0 = 10"], "0.1"), "round")
    A = F["attribution"]
    add(r"within\n$0.7\%$", 100 * max(v["relative_additivity_defect_zeta"] for k, v in A.items() if k.endswith("additivity")), "upper")
    add(r"adds $17\%$ for the displacement", 100 * A["y0 = 0.5 w0, w0=10, E_x - B_y mismatch only"]["delta_kappa"]
        / A["y0 = 0.5 w0, w0=10, full model (all terms)"]["delta_kappa"], "round")
    cn = F["net_rotation_vs_cep"]
    add(r"(to $2\times10^{-13}$~rad)", max(abs(v["mean_rad"]) for v in cn.values()), "upper")
    add(r"is $0.202$, $0.203$ and $0.204\,(kw_{0})^{-2}$~rad", cn["5"]["max_abs_times_kw0_squared"], "round")
    add(r"$0.203$ and $0.204\,(kw_{0})^{-2}$~rad", cn["10"]["max_abs_times_kw0_squared"], "round")
    add(r"and $0.204\,(kw_{0})^{-2}$~rad at", cn["20"]["max_abs_times_kw0_squared"], "round", 0.204, 1e-3)
    add(r"$2.05\times10^{-4}$~rad ($0.0117^{\circ}$)", cn["5"]["max_abs_rad"], "round")
    add(r"($0.0117^{\circ}$)", deg(cn["5"]["max_abs_rad"]), "round")
    add(r"$5.15\times10^{-5}$~rad\n($0.00295^{\circ}$)", cn["10"]["max_abs_rad"], "round")
    add(r"($0.00295^{\circ}$) and", deg(cn["10"]["max_abs_rad"]), "round")
    add(r"and $1.29\times10^{-5}$~rad. The dependence", cn["20"]["max_abs_rad"], "round")
    fits = {}
    for k, v in cn.items():
        ph = np.array(v["phi"])
        y = np.array(v["net_Sigma_rad"]) * (2 * np.pi * float(k)) ** 2
        M = np.vstack([np.sin(ph), np.cos(ph)]).T
        (Af, Bf), *_ = np.linalg.lstsq(M, y, rcond=None)
        fits[k] = (float(Af), float(abs(Bf) / Af), float(np.max(np.abs(M @ [Af, Bf] - y)) / Af))
    add(r"$A=0.202$, $0.203$ and $0.204$ with", fits["5"][0], "round")
    add(r"$|B|/A=4\times10^{-3}$", fits["5"][1], "round")
    add(r"$1\times10^{-3}$ and $3\times10^{-4}$ at the three waists", fits["10"][1], "round")
    add(r"and $3\times10^{-4}$ at the three waists", fits["20"][1], "round", 3e-4, 1e-4)
    add(r"below $2\times10^{-5}A$", max(x[2] for x in fits.values()), "upper")
    # --- Sec. VIII -------------------------------------------------------------------------------
    add(r"accurate to\n$4\times10^{-14}$ at the end of the pulse", K["labtime_dop853_reference_end_error"], "round")
    me = K["mechanism"]
    add(r"is $-6.38\times10^{-6}$, the observed one", me["non-integer N, g = 2"]["predicted_h4_term_S1_at_first_step_count"], "round")
    add(r"the observed one $-6.51\times10^{-6}$", me["non-integer N, g = 2"]["error_S1"][0], "round")
    add(r"it is $3.7\times10^{-9}$ at 32 steps", abs(me["integer N, physical anomaly"]["error_S1"][0]), "round")
    add(r"it is $1.3\times10^{-6}$ and takes over", abs(me["integer N, a_e = 0.3"]["error_S1"][0]), "round")
    iso = K["labtime_roundoff_isolation"]["per_step_count"]
    e_std = [iso[n]["phase_as_t_minus_z"] for n in ("2048", "4096", "8192")]
    e_int = [iso[n]["phase_integrated"] for n in ("2048", "4096", "8192")]
    add(r"are $0.9$, $1.0$ and $1.7\times10^{-13}$", e_std[0] * 1e13, "round")
    add(r"$1.0$ and $1.7\times10^{-13}$. The", e_std[1] * 1e13, "round")
    add(r"and $1.7\times10^{-13}$. The", e_std[2], "round", 1.7e-13, 1e-14)
    add(r"then $0.7$, $0.1$ and $1.6\times10^{-13}$", e_int[0] * 1e13, "round")
    add(r"$0.1$ and $1.6\times10^{-13}$, not", e_int[1] * 1e13, "round")
    add(r"and $1.6\times10^{-13}$, not consistently", e_int[2], "round", 1.6e-13, 1e-14)
    off = K["labtime_offset_test"]
    e4, e5, e6 = (list(off[c]["errors"].values()) for c in ("10000.0", "100000.0", "1000000.0"))
    add(r"$(3.5$--$10)\times10^{-13}$ for $C=10^{4}$", min(e4) * 1e13, "round", 3.5, 0.1)
    add(r"$--$10)\times10^{-13}$ for $C=10^{4}$", max(e4) * 1e13, "round", 10, 1)
    add(r"$(0.2$--$9)\times10^{-12}$ for $C=10^{5}$", min(e5) * 1e12, "round", 0.2, 0.1)
    add(r"$--$9)\times10^{-12}$ for $C=10^{5}$", max(e5) * 1e12, "round", 9, 1)
    add(r"$(3.7$--$4.6)\times10^{-11}$ for\n$C=10^{6}$", min(e6) * 1e11, "round", 3.7, 0.1)
    add(r"$--$4.6)\times10^{-11}$ for\n$C=10^{6}$", max(e6) * 1e11, "round", 4.6, 0.1)
    ratios = [off[c]["ratio_error_to_eps_scale"] for c in off]
    add(r"between $0.07$ and $0.28$ of", min(ratios), "round")
    add(r"and $0.28$ of", max(ratios), "round", 0.28, 0.01)
    return [t for t in T if t is not None]


def table_rows(tex, label):
    """Data rows of the table with the given label: list of lists of cell strings."""
    i = tex.find("\\label{" + label + "}")
    if i < 0:
        raise KeyError(f"table label {label} not found")
    j = tex.find("\\end{table", i)
    body = tex[i:j]
    rows = []
    for tab in re.findall(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", body, flags=re.S):
        lines = [x.strip() for x in tab.split("\\\\")]
        first = True
        for ln in lines:
            ln = ln.replace("\\hline", "").strip()
            if not ln:
                continue
            if first:                         # header row of each tabular
                first = False
                continue
            if ln.startswith("\\multicolumn"):
                continue
            rows.append([c.strip() for c in ln.split("&")])
    return rows


def build_table_checks(R):
    """label -> (file, list of expected rows); an expected cell is None (not checked), a number,
    or a list of numbers (all numbers in the cell, in order)."""
    U = R("units.json")["quantities"]
    Q = R("quantum_parameters.json")
    RR = R("radiation_reaction.json")
    G = R("general_initial_conditions.json")
    CA = R("cep_amplitude.json")
    LN = {r["N"]: r for r in R("large_N_scaling.json")["rows"]}
    H = R("holonomy_correction.json")
    F = R("focused_pulse.json")
    K = R("rk4_convergence.json")
    DN = R("deposited_network_evaluation.json")
    deg = math.degrees
    tabs = {}

    # ---- Table S1: units (value column only) ----
    v = lambda *keys: [U[k] for k in keys]                         # noqa: E731
    tabs["tab:units"] = ("supplement.tex", [
        [None, None, [U["omega_L"]]],
        [None, None, [U["optical_period"]]],
        [None, None, [U["time_unit_1_over_omega"], U["length_unit_c_over_omega"]]],
        [None, None, [U["photon_energy"]]],
        [None, None, [U["epsilon_L"]]],
        [None, None, [U["E_unit(a=1)"], U["B_unit(a=1)"]]],
        [None, None, [U["E_ref"]]],
        [None, None, [U["B_ref"]]],
        [None, None, [U["I_ref"]]],
        [None, None, [U["E_schwinger"]]],
        [None, None, [U["E_ref_over_E_S"]]],
        [None, None, [U["rr_prefactor_(2/3)alpha_epsilon_L"]]],
        [None, None, v("pulse_support_N2", "pulse_support_N8")],
        [None, None, v("pulse_length_N2", "pulse_length_N8")],
        [None, None, v("fwhm_field_envelope_N2", "fwhm_field_envelope_N8")],
        [None, None, v("fwhm_intensity_envelope_N2", "fwhm_intensity_envelope_N8")],
        [None, None, v("peak_field_over_E_ref_min_N2", "peak_field_over_E_ref_max_N2",
                       "peak_field_over_E_ref_min_N8", "peak_field_over_E_ref_max_N8")],
        [None, None, v("kinetic_energy_peak_min_N2", "kinetic_energy_peak_max_N2",
                       "kinetic_energy_peak_min_N8", "kinetic_energy_peak_max_N8")],
        [None, None, v("quiver_amplitude_N2", "quiver_amplitude_N8")],
        [None, None, v("forward_drift_N2", "forward_drift_N8")],
        [None, None, v("lab_crossing_time_rest_N2", "lab_crossing_time_rest_N8")],
        [None, None, [U["surfing_kappa"]]],
        [None, None, [U["surfing_kinetic_energy"]]],
        [None, None, [U["surfing_crossing_time"]]],
        [None, None, [U["surfing_interaction_length"], U["surfing_interaction_length_in_wavelengths"]]],
    ])

    # ---- Table S3: general initial conditions ----
    grid = [r for r in G["rows"] if r["stage"] == "grid"] if any(r.get("stage") == "grid" for r in G["rows"]) else \
        [r for r in G["rows"] if r.get("integrator") == "proper_time" and r.get("eta_i", 0.0) == 0.0
         and abs(r["a_e"] - 0.00115965218) < 1e-12]
    order = ["at rest", "co-propagating, gamma=10", "counter-propagating, gamma=10", "transverse in-plane, u_x=0.5",
             "oblique in-plane", "transverse out-of-plane, u_y=0.5", "generic"]
    exp = []
    for mname in order:
        rs = [r for r in grid if r["momentum"] == mname]
        if len(rs) != 8:
            raise RuntimeError(f"expected 8 grid cases for momentum {mname!r}, found {len(rs)}")
        ds = [r["d_Sigma"] for r in rs if "d_Sigma" in r and r["d_Sigma"] is not None]
        last = max(ds) if ds else G["single_angle_error_when_uy_nonzero_rad"][mname]
        exp.append([None, [rs[0]["kappa"]], [max(r["rel_S"] for r in rs)], [max(r["d_zeta"] for r in rs)], [last]])
    tabs["tab:general"] = ("supplement.tex", exp)

    # ---- Table S5: relative residual and K_eff (final check) ----
    sc = {(float(r["a0"]), float(r["a_e"])): r for r in H["rows"] if r["stage"] in ("scaling_a0", "scaling_ae")}
    exp = []
    for a0_, ae_ in ((0.1, 0.00115965218), (0.2, 0.00115965218), (0.42, 0.00115965218), (0.8, 0.00115965218),
                     (1.2, 0.00115965218), (0.42, 0.01), (0.42, 0.05)):
        r = sc[(a0_, ae_)]
        exp.append([[a0_], [ae_], [r["deposit_relative_residual"]], [-r["rho_az"] / (ae_ ** 2 * a0_ ** 2)]])
    tabs["tab:residual"] = ("supplement.tex", exp)

    # ---- Table S16: pulse boundaries of the focused-field model (final check) ----
    FB = R("focused_boundaries.json")
    trunc = {c["case"]: c for c in FB["comparisons"] if c["model"] == "truncated"}

    def worst(case, key, deltas=("0.5", "1.0", "2.0")):
        return [100 * max(abs(c[key]) for c in FB["comparisons"]
                          if c["case"] == case and c["model"] != "truncated" and c["model"].endswith("=" + dw))
                for dw in deltas]
    cases = ["rest, on axis at focus, N=2, isodiffracting, w0=10 lambda",
             "rest, on axis at focus, N=8, isodiffracting, w0=10 lambda",
             "rest, x0=w0/2, N=2, equal waist, w0=10 lambda",
             "rest, x0=w0/2, N=2, equal waist, w0=80 lambda",
             "rest, y0=w0/2, N=2, equal waist, w0=10 lambda",
             "rest, on axis at z0=z_R/2, N=2, equal waist, w0=10 lambda",
             "co-propagating gamma0=10, on axis, N=2, isodiffracting, w0=100 lambda",
             "co-propagating gamma0=10, on axis, N=2, isodiffracting, w0=180 lambda",
             "counter-propagating gamma0=10, on axis, N=2, isodiffracting, w0=10 lambda"]
    K_, Z_, N_ = "rel_change_delta_kappa", "rel_change_delta_zeta", "rel_change_net_rotation"
    form = {   # how each cell is quoted: "all" = the three switch widths, "max" = largest change, "upper" = a bound
        cases[0]: ("all", "all", "all"), cases[1]: ("upper", "upper", "all"), cases[2]: ("max", "upper", "upper"),
        cases[3]: ("max", "upper", "upper"), cases[4]: ("all", "upper", "upper"), cases[5]: ("all", "all", "all"),
        cases[6]: ("all", "upper", "all"), cases[7]: ("all", "upper", "all"), cases[8]: ("all", "all", "factor")}
    exp = []
    for cs in cases:
        row = [("last", trunc[cs]["net_rotation_rad"])]
        for key, fm in zip((K_, Z_, N_), form[cs]):
            w = worst(cs, key)
            row.append(w if fm == "all" else [max(w)] if fm == "max" else ("upper", max(w)) if fm == "upper"
                       else [max(w) / 100])
        exp.append(row)
    tabs["tab:focus_boundaries"] = ("supplement.tex", exp)

    # ---- Table S7: b_minus and the large-N formula ----
    exp = []
    for N in (1, 2, 3, 4, 6, 8, 12, 16, 32):
        b = CA["extremes"][str(N)]["b_minus"]
        row = [[N], [b], [1 - b], [math.pi ** 2 / (16 * N ** 2)]]
        if N in LN:
            row += [[LN[N]["spread_exact_deg"]], [LN[N]["spread_asymptotic_deg"]], [100 * LN[N]["rel_err_asymptotic"]]]
        else:
            row += [None, None, None]
        exp.append(row)
    tabs["tab:bminus"] = ("supplement.tex", exp)

    # ---- Table S8: spread and its two parts (N = 2) ----
    dv = {round(r["a0"], 4): r for r in CA["direct_validation"]}
    exp = []
    for a in (0.1, 0.42, 1.0, 2.0, 2.1447, 5.0, 10.0, 30.0, 63.0, 100.0):
        r = dv[round(a, 4)]
        exp.append([[r["a0"]], [r["D0_formula_deg"]], [r["Da_formula_deg"]], [r["spread_formula_deg"]],
                    [100 * r["Da_formula_deg"] / r["spread_formula_deg"]], [3.0 / 32.0 * 2 * a ** 2]])
    tabs["tab:spread"] = ("supplement.tex", exp)

    # ---- Table S9: holonomy coefficients ----
    def hrow(stage, env, delta, N, phi):
        for r in H["rows"]:
            if (r["stage"] == stage and str(r["envelope"]) == env and str(r["delta"]) == delta and r["N"] == N
                    and abs(float(r["phi"]) - phi) < 1e-9):
                return r
        raise KeyError((stage, env, delta, N, phi))
    hp = math.pi / 2
    spec = [("circular_N", "sin2", "1", 1, 0.7), ("circular_N", "sin2", "1", 2, 0.7), ("circular_N", "sin2", "1", 3, 0.7),
            ("circular_N", "sin2", "1", 4, 0.7), ("circular_N", "sin2", "1", 8, 0.7), ("circular_N", "sin2", "1", 16, 0.7),
            ("ellipticity", "sin2", "0.25", 2, 0.0), ("ellipticity", "sin2", "0.25", 2, hp),
            ("ellipticity", "sin2", "0.5", 2, 0.0), ("ellipticity", "sin2", "0.5", 2, 0.7), ("ellipticity", "sin2", "0.5", 2, hp),
            ("ellipticity", "sin2", "0.75", 2, 0.0), ("ellipticity", "sin2", "0.5", 4, 0.7),
            ("envelope", "sin4", "1", 4, 0.7), ("envelope", "sin4", "0.5", 8, 0.7),
            ("envelope", "['flat', 2]", "1", 8, 0.7), ("envelope", "['flat', 1]", "1", 6, 0.3)]
    exp = []
    for s in spec:
        r = hrow(*s)
        exp.append([None, None, None, None, [float(r["K_az"])], [float(r["K_az_pred"])], [float(r["K_op"])],
                    [float(r["K_op_pred"])]])
    tabs["tab:Ktests"] = ("supplement.tex", exp)

    # ---- Table S10: chi ----
    exp = []
    for key in ("electron initially at rest", "co-propagating, gamma0 = 10", "counter-propagating, gamma0 = 10"):
        exp.append([None, [Q["kappas"][key]], [Q["chi"]["linear, N=2"]["chi_max"][key]],
                    [Q["chi"]["elliptical delta=0.5, N=2"]["chi_max"][key]], [Q["chi"]["circular, N=2"]["chi_max"][key]]])
    tabs["tab:chi"] = ("supplement.tex", exp)

    # ---- Table S11: radiation reaction ----
    P = RR["physical"]
    tabs["tab:rr"] = ("supplement.tex", [
        [None, [P["N=2, electron initially at rest"]["R"]], [P["N=8, electron initially at rest"]["R"]]],
        [None, [P["N=2, co-propagating, gamma0 = 10"]["R"]], [P["N=8, co-propagating, gamma0 = 10"]["R"]]],
        [None, [P["N=2, counter-propagating, gamma0 = 10"]["R"]], [P["N=8, counter-propagating, gamma0 = 10"]["R"]]],
        [None, [P["N=2, photons"]["mean_number_of_scattered_photons"]], [P["N=8, photons"]["mean_number_of_scattered_photons"]]],
        [None, [P["N=2, photons"]["radiated_energy_eV_rest"]], [P["N=8, photons"]["radiated_energy_eV_rest"]]],
    ])

    # ---- Table S12: larger amplitudes ----
    exp = []
    for r in RR["amplitude_dependence_N2"]:
        exp.append([[r["a0"]], [r["intensity_W_per_cm2"]], [r["chi_max"]], [r["R"]], [r["peak_gamma"]],
                    [r["forward_drift_wavelengths"]]])
    tabs["tab:largea0"] = ("supplement.tex", exp)

    # ---- Table S13: focused pulse, on axis ----
    exp = []
    for N in (2, 8):
        for w in (3, 5, 10, 20, 50, 100):
            r = next(x for x in F["rows"] if x["stage"] == "rest_on_axis_focus" and x["N"] == N
                     and x["mode"] == "isodiffracting" and abs(x["w0_over_lambda"] - w) < 1e-9)
            exp.append([[N], [w], [r["eps"] ** 2], [r["delta_kappa"]], [r["delta_zeta"]],
                        [r["delta_zeta"] / F["cep_spread_rad"][str(N)]], [r["net_rotation_rad"]]])
    tabs["tab:focus"] = ("supplement.tex", exp)

    # ---- Table S14: other positions (w0 = 10 lambda, equal waist) ----
    exp = []
    r0 = next(x for x in F["rows"] if x["stage"] == "rest_on_axis_focus" and x["N"] == 2 and x["mode"] == "equal_waist"
              and abs(x["w0_over_lambda"] - 10) < 1e-9)
    exp.append([None, [1.0], [r0["delta_kappa"]], [r0["delta_zeta"]], [r0["delta_zeta"] / F["cep_spread_rad"]["2"]],
                [r0["net_rotation_rad"]], [F["rest_on_axis_scan"]["N=2, equal_waist"]["exponent_delta_zeta"]]])
    for pos in ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.5, 0.0, 0.5)):
        r = next(x for x in F["rows"] if x["stage"] == "rest_other_positions" and abs(x["w0_over_lambda"] - 10) < 1e-9
                 and (x["x0_over_w0"], x["y0_over_w0"], x["z0_over_zR"]) == pos)
        o = F["other_positions"][str(pos)]
        exp.append([None, [o["local_amplitude_factor"]], [r["delta_kappa"]], [r["delta_zeta"]],
                    [r["delta_zeta"] / F["cep_spread_rad"]["2"]], [r["net_rotation_rad"]], [o["exponent_delta_zeta"]]])
    tabs["tab:focus_other"] = ("supplement.tex", exp)

    # ---- Table S15: attribution (w0 = 10 lambda) ----
    A = F["attribution"]
    exp = []
    for pos in ("on axis at focus", "x0 = 0.5 w0", "y0 = 0.5 w0"):
        for term in ("full model (all terms)", "longitudinal field components (E_z, B_z) only",
                     "transverse variation of the field only", "longitudinal variation of the field only",
                     "E_x - B_y mismatch only"):
            r = A[f"{pos}, w0=10, {term}"]
            dk = r["delta_kappa"]
            exp.append([None, None, ("upper", dk) if dk < 1e-14 else [dk], [r["delta_zeta"]], [r["net_rotation_rad"]]])
    tabs["tab:attribution"] = ("supplement.tex", exp)

    # ---- Table S16: observed orders ----
    rk = K["results"]
    keys = ["deposit: light-front RK4, end of pulse", "light-front, surfing: end of pulse",
            "light-front, surfing: max over trajectory", "deposit: lab-time RK4, end of pulse",
            "lab-time, surfing: end of pulse (exact end state)", "lab-time, surfing: max over trajectory (DOP853 ref.)",
            "deposit: Boris-BMT, end of pulse", "deposit: Higuera-Cary-BMT, end of pulse",
            "light-front, at rest: end of pulse", "light-front, at rest: max over trajectory",
            "anomaly a_e = 0.3, at rest: end of pulse",
            "stop at eta = 0.5 T (inside the pulse): end point", "stop at eta = 0.7 T (inside the pulse): end point",
            "CEP = 0.0000: end of pulse", "CEP = 1.5708: end of pulse", "N = 3: end of pulse",
            "anomaly a_e = 0.0: end of pulse"]
    tabs["tab:rk4"] = ("supplement.tex", [[None] + [[x] for x in rk[k]["pairwise_orders"][:6]] for k in keys])

    # ---- Table S19: training times ----
    tt = DN["deposit_training_times_s"]
    tabs["tab:times"] = ("supplement.tex", [
        [None, [tt[n]["n_params"]], [tt[n]["threads"]], [tt[n]["adam"]],
         ([tt[n]["lbfgs"]] if tt[n]["lbfgs"] >= 1.0 else None), [tt[n]["total_min"]]]
        for n in ("main", "ablation", "baseline", "elliptical")])
    return tabs


def check_crossrefs(ms):
    """Hand-typed cross-reference numbers against the .aux files."""
    def labels(aux):
        path = os.path.join(ms, aux)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: compile the manuscript (pdflatex) before running this check.")
        txt = open(path, encoding="utf-8", errors="replace").read()
        return {m.group(1): m.group(2).replace("\\,", " ").strip()
                for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^{}]*)\}", txt)}
    main_lab, supp_lab = labels("main_final.aux"), labels("supplement_final.aux")
    res = []
    main_files = [os.path.join(ms, "main_final.tex")]
    for f in main_files:
        txt = open(f, encoding="utf-8").read()
        for macro, pre in (("SMsec", ""), ("SMtab", "S"), ("SMfig", "S")):
            for m in re.finditer(r"\\" + macro + r"\{([^}]+)\}\{([^}]+)\}", txt):
                lab, typed = m.group(1), m.group(2).strip()
                if "#" in lab or "#" in typed or lab == "label":   # the macro definition or its description
                    continue
                actual = supp_lab.get(lab)
                res.append((os.path.relpath(f, ms), f"\\{macro}{{{lab}}}", pre + typed, actual, actual == pre + typed))
    txt = open(os.path.join(ms, "supplement_final.tex"), encoding="utf-8").read()
    for macro in ("Meq", "Meqs", "Msec", "Mfig", "Mtab"):
        for m in re.finditer(r"\\" + macro + r"\{([^}]+)\}\{([^}]+)\}", txt):
            lab, typed = m.group(1), m.group(2).strip()
            if "#" in lab or "#" in typed or lab == "label":
                continue
            actual = main_lab.get(lab)
            res.append(("supplement_final.tex", f"\\{macro}{{{lab}}}", typed, actual, actual == typed))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manuscript-dir", default=os.environ.get("AWR_MANUSCRIPT_DIR",
                                                                 os.path.join(paths.ROOT, "manuscript_snapshot")))
    ap.add_argument("--allow-missing-ablation", action="store_true",
                    help="run the other checks while the training runs of the ablation are incomplete; the result "
                         "is then reported as PARTIAL and the exit code is 3, never 0")
    args = ap.parse_args()
    ms = os.path.abspath(args.manuscript_dir)
    if not os.path.exists(os.path.join(ms, "main_final.tex")):
        sys.exit(f"Manuscript sources not found in {ms} (expected main_final.tex, supplement_final.tex "
                 "and their .aux files). Give their location with --manuscript-dir.")
    R = Results()
    n_fail = 0
    partial = None
    try:
        abl_text, abl_tabs = build_ablation_text_checks(R), build_ablation_table_checks(R)
    except (FileNotFoundError, RuntimeError) as e:
        if not args.allow_missing_ablation:
            sys.exit(f"{e}\nThe ablation numbers of the manuscript cannot be checked.")
        partial, abl_text, abl_tabs = str(e), [], {}
    record = dict(manuscript_dir=os.path.relpath(ms, paths.ROOT), crossrefs=[], text=[], tables={})
    tex_cache = {}

    def tex(rel):
        rel = SECTION_FILE if rel.startswith("sections/") else FILE_NAMES.get(rel, rel)
        if rel not in tex_cache:
            tex_cache[rel] = open(os.path.join(ms, rel.replace("/", os.sep)), encoding="utf-8").read()
        return tex_cache[rel]

    with paths.Tee("check_manuscript_numbers"):
        print(f"manuscript: {record['manuscript_dir']}")
        print("\n1. cross-references typed by hand against main.aux / supplement.aux")
        xr = check_crossrefs(ms)
        for f, what, typed, actual, ok in xr:
            record["crossrefs"].append(dict(file=f, reference=what, typed=typed, actual=actual, ok=ok))
            if not ok:
                n_fail += 1
                print(f"   FAIL {f}: {what} typed {typed!r}, the compiled document has {actual!r}")
        print(f"   {sum(1 for x in xr if x[4])} of {len(xr)} cross-references agree")

        print("\n2. numbers quoted in the text")
        checks = build_text_checks(R) + build_supplement_text_checks(R) + abl_text
        n_ok = 0
        for c in checks:
            f, lit, ref, mode = c[:4]
            src = tex(f)
            lit_n = lit.replace("\\n", "\n")
            if lit_n not in src:
                n_fail += 1
                record["text"].append(dict(file=f, literal=lit, ok=False, reason="literal not found in the source"))
                print(f"   FAIL {f}: text not found: {lit}")
                continue
            if len(c) >= 6:
                q, ulp = c[4], c[5]
            else:
                q, ulp = numbers(lit_n)[0]
            ok = agrees(q, ulp, ref, mode)
            n_ok += ok
            n_fail += (not ok)
            record["text"].append(dict(file=f, literal=lit, quoted=q, reference=ref, mode=str(mode), ok=bool(ok)))
            if not ok:
                print(f"   FAIL {f}: {lit}  quoted {q:g}, result files give {ref:.6g} (mode {mode})")
        print(f"   {n_ok} of {len(checks)} quoted numbers agree with the result files")

        if partial is None:
            print("\n2b. qualitative statements about the invariant-penalty ablation")
            S_abl = R("invariant_ablation_summary.json")
            record["claims"] = []
            n_true = 0
            for text, fn in ABLATION_CLAIMS:
                ok = bool(fn(S_abl))
                n_true += ok
                n_fail += (not ok)
                record["claims"].append(dict(statement=text, holds=ok))
                if not ok:
                    print(f"   FAIL: {text}")
            print(f"   {n_true} of {len(ABLATION_CLAIMS)} statements hold")

        print("\n3. tables added in the revision")
        tabs = build_table_checks(R)
        tabs.update(abl_tabs)
        for label, (f, expected) in tabs.items():
            rows = table_rows(tex(f), label)
            cells = bad = 0
            if len(rows) != len(expected):
                n_fail += 1
                print(f"   FAIL {label}: {len(rows)} data rows in the source, {len(expected)} expected")
                record["tables"][label] = dict(ok=False, reason="row count")
                continue
            for i, (row, exp_row) in enumerate(zip(rows, expected)):
                for j, e in enumerate(exp_row):
                    if e is None:
                        continue
                    if j >= len(row):
                        bad += 1
                        print(f"   FAIL {label} row {i + 1}: column {j + 1} missing")
                        continue
                    got = numbers(row[j].replace("--", " "))    # 'a--b' is a range, not a - b
                    if isinstance(e, tuple) and e[0] == "last":       # label cells that end with the unit of the row
                        cells += 1
                        if not (got and agrees(got[-1][0], got[-1][1], e[1], "round")):
                            bad += 1
                            print(f"   FAIL {label} row {i + 1} col {j + 1}: {row[j]} vs unit {e[1]:.3g}")
                        continue
                    if isinstance(e, tuple) and e[0] == "upper":      # "<10^{-14}" style entries
                        cells += 1
                        if not (got and e[1] <= got[0][0]):
                            bad += 1
                            print(f"   FAIL {label} row {i + 1} col {j + 1}: {row[j]} vs {e[1]:.3g}")
                        continue
                    if len(got) != len(e):
                        bad += 1
                        print(f"   FAIL {label} row {i + 1} col {j + 1}: {len(got)} numbers in '{row[j]}', {len(e)} expected")
                        continue
                    for (q, ulp), ref in zip(got, e):
                        cells += 1
                        if not agrees(q, ulp, ref, "round"):
                            bad += 1
                            print(f"   FAIL {label} row {i + 1} col {j + 1}: quoted {q:g}, result files give {ref:.8g}")
            n_fail += bad
            record["tables"][label] = dict(file=f, cells_checked=cells, cells_failed=bad, ok=bad == 0)
            print(f"   {label:22s} {cells - bad:4d} of {cells:4d} numbers agree")

        record["n_failures"] = n_fail
        record["passed"] = n_fail == 0 and partial is None
        record["partial"] = partial
        path = paths.save_result("manuscript_number_check", record)
        if partial:
            print(f"\nPARTIAL CHECK: the invariant-penalty ablation was NOT checked ({partial})")
        print("\n" + ("ALL CHECKS PASSED" if record["passed"] else
                      (f"{n_fail} CHECK(S) FAILED" if n_fail else "NO FAILURES IN THE CHECKS THAT WERE RUN (PARTIAL)")))
        print("wrote", os.path.relpath(path, paths.ROOT))
    sys.exit(1 if n_fail else (3 if partial else 0))


# ---------------------------------------------------------------------------------------------
# invariant-penalty ablation (text and tables); filled from the summary of the training runs
# ---------------------------------------------------------------------------------------------
ABL_METRICS = ("max_err_gamma", "max_err_u", "max_err_S", "max_err_zeta", "max_err_Sigma_deg", "max_abs_uu_minus_1",
               "max_abs_SS_plus_1", "max_abs_S_dot_u")
# unit in which each metric is printed in the tables (the same as in scripts/summarize_invariant_ablation.py)
ABL_UNIT = {"max_err_gamma": 1e-4, "max_err_u": 1e-4, "max_err_S": 1e-5, "max_err_zeta": 1e-5, "max_err_Sigma_deg": 1e-3,
            "max_abs_uu_minus_1": 1e-4, "max_abs_SS_plus_1": 1e-5, "max_abs_S_dot_u": 1e-5}


def build_ablation_table_checks(R):
    S = R("invariant_ablation_summary.json")
    if not S.get("complete"):
        raise RuntimeError("the invariant-penalty ablation is incomplete: its numbers cannot be checked")
    sm, cmp = S["summary"], S["comparison_with_A"]
    tabs = {}
    # article: one row per metric; label cell ends with the unit; cells: median (min--max) for A, B, C, D
    exp = []
    for k in ABL_METRICS:
        u = ABL_UNIT[k]
        exp.append([("last", u)] + [[sm[v]["final:" + k]["median"] / u, sm[v]["final:" + k]["min"] / u,
                                     sm[v]["final:" + k]["max"] / u] for v in "ABCD"])
    exp.append([None] + [[sm[v]["training_time_s"]["median"] / 60, sm[v]["training_time_s"]["min"] / 60,
                          sm[v]["training_time_s"]["max"] / 60] for v in "ABCD"])
    tabs["tab:inv_ablation"] = ("sections/pinn.tex", exp)
    # Supplemental Material: every run
    runs = {}
    for f in sorted(glob.glob(os.path.join(paths.RESULTS, S["config"]["tag"], S["config"]["tag"] + "_?_seed*.json"))):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        runs[(r["variant"], r["seed"])] = r
    exp = []
    for v in "ABCD":
        for s in S["config"]["seeds"]:
            r = runs[(v, s)]
            exp.append([None, [s]] + [[r["final"][k] / ABL_UNIT[k]] for k in ABL_METRICS]
                       + [[(r["adam_time_s"] + r["lbfgs_time_s"]) / 60.0]])
    tabs["tab:inv_runs"] = ("supplement.tex", exp)
    # Supplemental Material: ratios to variant A at equal seed: geometric mean (min--max); k/n
    exp = []
    for k in ABL_METRICS:
        row = [None]
        for v in "BCD":
            c = cmp[v][k]
            row.append([c["paired_geometric_mean"], c["paired_min"], c["paired_max"],
                        c["n_seeds_variant_better_than_A"], len(c["paired_seeds"])])
        exp.append(row)
    tabs["tab:inv_paired"] = ("supplement.tex", exp)
    return tabs


def build_ablation_text_checks(R):
    S = R("invariant_ablation_summary.json")
    if not S.get("complete"):
        raise RuntimeError("the invariant-penalty ablation is incomplete: its numbers cannot be checked")
    T = []
    for entry in ABLATION_TEXT:                                   # filled below, once the study is complete
        f, lit, expr, mode = entry[:4]
        ref = expr(S)
        T.append((f, lit, float(ref), mode) + tuple(entry[4:]))
    return T


def _med(S, v, k):
    return S["summary"][v]["final:" + k]["median"]


def _rng(S, v, k):
    return S["summary"][v]["final:" + k]["min"], S["summary"][v]["final:" + k]["max"]


# (file, literal, function of the ablation summary, mode[, quoted value, unit of its last digit])
def _rm(S, v, k):                      # ratio of medians, variant / A
    return S["comparison_with_A"][v][k]["ratio_of_medians"]


def _pair(S, v, k):
    return S["comparison_with_A"][v][k]


def _gsd(S, k, v="A"):
    return S["summary"][v]["final:" + k]["geometric_sd_factor"]


def _spread(S, k, v="A"):              # largest / smallest value over the initializations
    return S["summary"][v]["final:" + k]["max"] / S["summary"][v]["final:" + k]["min"]


def _adam(S, v, k):
    return S["summary"][v]["after_adam:" + k]["median"]


def _all(S, k):                        # every final value of a quantity, all variants and seeds
    return [x for v in "ABCD" for x in S["all_values_final"][k][v]]


G_, U_, S_, Z_, SG_ = "max_err_gamma", "max_err_u", "max_err_S", "max_err_zeta", "max_err_Sigma_deg"
UU_, SS_, SU_ = "max_abs_uu_minus_1", "max_abs_SS_plus_1", "max_abs_S_dot_u"
_P, _C, _X = "sections/pinn.tex", "sections/conclusions.tex", "supplement.tex"
ABLATION_TEXT = [
    # ---- article, Sec. VI E (scatter of nominally identical runs) and VI F ----
    (_P, r"scatter by a factor $1.3$ in $\gamma$", lambda S: _spread(S, G_), "round"),
    (_P, r"and $2.2$ in the spin\ncomponents", lambda S: _spread(S, S_), "round"),
    (_P, r"the same five for every variant: 20 training", lambda S: S["n_runs_found"], "round", 20, 1),
    (_P, r"between $4.5$ and $4.7$", lambda S: min(_rm(S, v, k) for v in "BD" for k in (G_, UU_)), "round"),
    (_P, r"and $4.7$, and the error of the spatial", lambda S: max(_rm(S, v, k) for v in "BD" for k in (G_, UU_)), "round"),
    (_P, r"factor $1.5$; this holds", lambda S: _rm(S, "B", U_), "round"),
    (_P, r"factor $1.5$; this holds for", lambda S: _rm(S, "D", U_), "round"),
    (_P, r"$1.9\times10^{-4}$, occurs\nin variant C", lambda S: max(_all(S, SS_)), "round"),
    (_P, r"among the 20 runs, $1.9\times10^{-4}$", lambda S: max(S["all_values_final"][SS_]["C"]), "round", 1.9e-4, 1e-5),
    (_P, r"by a factor $2.3$ in variant B", lambda S: 1.0 / _rm(S, "B", S_), "round"),
    (_P, r"and $5.0$ in variant D", lambda S: 1.0 / _rm(S, "D", S_), "round"),
    (_P, r"than in variant A in nine of these ten runs", lambda S: _pair(S, "B", SS_)["n_seeds_variant_better_than_A"]
     + _pair(S, "D", SS_)["n_seeds_variant_better_than_A"], "round", 9, 1),
    (_P, r"smaller by a factor $1.9$ in variant D", lambda S: 1.0 / _rm(S, "D", Z_), "round"),
    (_P, r"medians between $5.0\times10^{-5}$ and", lambda S: min(_med(S, v, SU_) for v in "ABCD"), "round"),
    (_P, r"and $8.0\times10^{-5}$ and\noverlapping", lambda S: max(_med(S, v, SU_) for v in "ABCD"), "round"),
    (_P, r"is a factor $1.1$\nin $\gamma$", lambda S: _gsd(S, G_), "round"),
    (_P, r"between $1.4$ and $1.6$ in the other errors", lambda S: min(_gsd(S, k) for k in (U_, S_, Z_, SG_)), "round"),
    (_P, r"and $1.6$ in the other errors", lambda S: max(_gsd(S, k) for k in (U_, S_, Z_, SG_)), "round"),
    (_C, r"over 20 training runs", lambda S: S["n_runs_found"], "round"),
    (_C, r"factor of nearly five", lambda S: min(_rm(S, v, G_) for v in "BD"), ("approx", 0.1), 5.0, 1.0),
    # ---- Supplemental Material ----
    (_X, r"consists of 20\ntraining runs", lambda S: S["n_runs_found"], "round"),
    (_X, r"limit on function evaluations (3750) in all 20", lambda S: S["lbfgs_closure_evaluations"]["min"], "round"),
    (_X, r"evaluations (3750) in all 20\nruns", lambda S: S["lbfgs_closure_evaluations"]["max"], ("ulp", 1), 3750, 1),
    (_X, r"the medians are 80\nminutes", lambda S: min(S["summary"][v]["training_time_s"]["median"] for v in "ABCD") / 60, "round"),
    (_X, r"medians are 80\nminutes for every", lambda S: max(S["summary"][v]["training_time_s"]["median"] for v in "ABCD") / 60, "round"),
    (_X, r"between $4.2$ and $5.6$", lambda S: min(_pair(S, v, k)["paired_min"] for v in "BD" for k in (G_, UU_)), "round"),
    (_X, r"and $5.6$ in\nevery one of the ten pairs", lambda S: max(_pair(S, v, k)["paired_max"] for v in "BD" for k in (G_, UU_)), "round"),
    (_X, r"by a factor between $1.6$\nand $7.3$ in variant B", lambda S: 1.0 / _pair(S, "B", S_)["paired_max"], "round"),
    (_X, r"and $7.3$ in variant B", lambda S: 1.0 / _pair(S, "B", S_)["paired_min"], "round"),
    (_X, r"between $2.3$ and $9.0$ in variant D", lambda S: 1.0 / _pair(S, "D", S_)["paired_max"], "round"),
    (_X, r"and $9.0$ in variant D", lambda S: 1.0 / _pair(S, "D", S_)["paired_min"], "round"),
    (_X, r"is smaller in nine pairs of ten", lambda S: _pair(S, "B", SS_)["n_seeds_variant_better_than_A"]
     + _pair(S, "D", SS_)["n_seeds_variant_better_than_A"], "round", 9, 1),
    (_X, r"in four of the five\npairs, by $22\%$", lambda S: 100 * (1 - _pair(S, "C", G_)["paired_geometric_mean"]), "round", 22, 1),
    (_X, r"pairs, by $22\%$ in the geometric mean", lambda S: 100 * (1 - _pair(S, "C", UU_)["paired_geometric_mean"]), "round"),
    (_X, r"are smaller in variant C in four of the five", lambda S: _pair(S, "C", G_)["n_seeds_variant_better_than_A"], "round", 4, 1),
    (_X, r"smaller in variant C in four of the five\npairs", lambda S: _pair(S, "C", UU_)["n_seeds_variant_better_than_A"], "round", 4, 1),
    (_X, r"$1.9\times10^{-4}$ and $5.9\times10^{-5}$, occur in variant C", lambda S: sorted(_all(S, SS_))[-1], "round"),
    (_X, r"and $5.9\times10^{-5}$, occur in variant C", lambda S: sorted(_all(S, SS_))[-2], "round"),
    (_X, r"$5.9\times10^{-5}$, occur in variant C. The seed", lambda S: sorted(S["all_values_final"][SS_]["C"])[-2], "round"),
    (_X, r"factors of $1.4$, $1.1$ and $1.7$", lambda S: _pair(S, "B", SU_)["paired_geometric_mean"], "round"),
    (_X, r"$1.1$ and $1.7$ in the geometric mean", lambda S: _pair(S, "C", SU_)["paired_geometric_mean"], "round"),
    (_X, r"and $1.7$ in the geometric mean", lambda S: _pair(S, "D", SU_)["paired_geometric_mean"], "round"),
    (_X, r"is $6.7\times10^{-5}$,", lambda S: _adam(S, "A", S_), "round"),
    (_X, r"$2.4\times10^{-5}$, $7.2\times10^{-5}$ and", lambda S: _adam(S, "B", S_), "round"),
    (_X, r"$7.2\times10^{-5}$ and $2.6\times10^{-5}$", lambda S: _adam(S, "C", S_), "round"),
    (_X, r"and $2.6\times10^{-5}$ for the variants", lambda S: _adam(S, "D", S_), "round"),
    (_X, r"is $5.1\times10^{-4}$, $2.4\times10^{-3}$,", lambda S: _adam(S, "A", G_), "round"),
    (_X, r"$2.4\times10^{-3}$,\n$4.2\times10^{-4}$", lambda S: _adam(S, "B", G_), "round"),
    (_X, r"$4.2\times10^{-4}$ and $2.4\times10^{-3}$. The scatter", lambda S: _adam(S, "C", G_), "round"),
    (_X, r"and $2.4\times10^{-3}$. The scatter", lambda S: _adam(S, "D", G_), "round"),
    (_X, r"$1.11$ for $\gamma$ and for $u\cdot u$", lambda S: _gsd(S, G_), "round"),
    (_X, r"$1.11$ for $\gamma$ and for $u\cdot u$,", lambda S: _gsd(S, UU_), "round"),
    (_X, r"$1.15$ for $S\cdot S$", lambda S: _gsd(S, SS_), "round"),
    (_X, r"$1.39$ for the\nspin components", lambda S: _gsd(S, S_), "round"),
    (_X, r"$1.39$ for the\nspin components and for $S\cdot u$", lambda S: _gsd(S, SU_), "round"),
    (_X, r"$1.45$ for $\bm{\zeta}$", lambda S: _gsd(S, Z_), "round"),
    (_X, r"$1.62$ for the\nspatial four-velocity", lambda S: _gsd(S, U_), "round"),
    (_X, r"$\max|\Delta\gamma|=4.31\times10^{-4}$\nagainst", lambda S: S["variant_A_seed0_vs_deposit"][G_][0], "round"),
    (_X, r"against $4.73\times10^{-4}$ for the deposited network", lambda S: S["variant_A_seed0_vs_deposit"][G_][1], "round"),
    (_X, r"$\max_{\mu}|\Delta S^{\mu}|=3.99\times10^{-5}$ against", lambda S: S["variant_A_seed0_vs_deposit"][S_][0], "round"),
    (_X, r"against $3.90\times10^{-5}$,", lambda S: S["variant_A_seed0_vs_deposit"][S_][1], "round"),
    (_X, r"$\max|u\cdot u-1|=8.6\times10^{-4}$ against", lambda S: S["variant_A_seed0_vs_deposit"][UU_][0], "round", 8.6e-4, 1e-5),
    (_X, r"against $9.5\times10^{-4}$,\n$\max|S\cdot S+1|", lambda S: S["variant_A_seed0_vs_deposit"][UU_][1], "round"),
    (_X, r"$\max|S\cdot S+1|=4.1\times10^{-5}$ against", lambda S: S["variant_A_seed0_vs_deposit"][SS_][0], "round", 4.1e-5, 1e-6),
    (_X, r"against $3.4\times10^{-5}$ and", lambda S: S["variant_A_seed0_vs_deposit"][SS_][1], "round"),
    (_X, r"$\max|S\cdot u|=3.2\times10^{-5}$ against", lambda S: S["variant_A_seed0_vs_deposit"][SU_][0], "round"),
    (_X, r"against $2.2\times10^{-5}$. The deposited", lambda S: S["variant_A_seed0_vs_deposit"][SU_][1], "round"),
]


def _seed_of_max(S, v, k):
    vals = S["all_values_final"][k][v]
    return S["summary"][v]["seeds"][vals.index(max(vals))]


def _in_range_A(S, k):
    lo, hi = _rng(S, "A", k)
    return lo <= S["variant_A_seed0_vs_deposit"][k][1] <= hi


# Qualitative statements of the article and of the Supplemental Material about the ablation that contain no
# number ("in every initialization", "the ranges do not overlap", ...).  Each must be true of the summary.
ABLATION_CLAIMS = [
    ("B, D: errors of gamma, u_i and deviation of u.u larger than in A for each of the five initializations",
     lambda S: all(_pair(S, v, k)["n_seeds_variant_better_than_A"] == 0 and len(_pair(S, v, k)["paired_seeds"]) == 5
                   for v in "BD" for k in (G_, U_, UU_))),
    ("B, D: the ranges of gamma, u_i and u.u do not overlap with those of A",
     lambda S: all(not _pair(S, v, k)["ranges_overlap"] for v in "BD" for k in (G_, U_, UU_))),
    ("C: the ranges overlap with those of A in every one of the eight quantities",
     lambda S: all(_pair(S, "C", k)["ranges_overlap"] for k in ABL_METRICS)),
    ("B, D: spin components more accurate than in A for every initialization",
     lambda S: all(_pair(S, v, S_)["n_seeds_variant_better_than_A"] == 5 for v in "BD")),
    ("the largest deviation of S.S among the 20 runs occurs in variant C; so does the second largest",
     lambda S: sorted(_all(S, SS_))[-2:] == sorted(S["all_values_final"][SS_]["C"])[-2:]),
    ("S.u: the ranges of B, C and D overlap with that of A",
     lambda S: all(_pair(S, v, SU_)["ranges_overlap"] for v in "BCD")),
    ("S.u larger than in A in four of the five pairs for each of B, C and D",
     lambda S: all(_pair(S, v, SU_)["n_seeds_variant_better_than_A"] == 1 for v in "BCD")),
    ("the network without any penalty (D) has the smallest median error of the spin components and of zeta",
     lambda S: all(_med(S, "D", k) == min(_med(S, v, k) for v in "ABCD") for k in (S_, Z_))),
    ("seed 3 gives the largest spin error and the largest deviation of S.S in both C and D",
     lambda S: all(_seed_of_max(S, v, k) == 3 for v in "CD" for k in (S_, SS_))),
    ("the same ordering before the polish: after Adam, B and D have the larger gamma error and the smaller spin error",
     lambda S: all(_adam(S, v, G_) > 2 * _adam(S, w, G_) and _adam(S, v, S_) < 0.5 * _adam(S, w, S_)
                   for v in "BD" for w in "AC")),
    ("the deposited network lies within the range of variant A in gamma, S, u.u and S.S, and below it in S.u",
     lambda S: all(_in_range_A(S, k) for k in (G_, S_, UU_, SS_))
     and S["variant_A_seed0_vs_deposit"][SU_][1] < _rng(S, "A", SU_)[0]),
    ("every run used one thread and the full polish budget (3750 or 3751 function evaluations)",
     lambda S: S["torch_threads"] == [1] and S["lbfgs_closure_evaluations"]["min"] >= 3750
     and S["lbfgs_closure_evaluations"]["max"] <= 3751),
    ("the training time does not depend on the variant (medians within 2 %)",
     lambda S: max(S["summary"][v]["training_time_s"]["median"] for v in "ABCD")
     < 1.02 * min(S["summary"][v]["training_time_s"]["median"] for v in "ABCD")),
]


if __name__ == "__main__":
    main()
