#!/usr/bin/env python3
"""Figures of the revision (all from machine-readable results; nothing is drawn by hand).

    fig_param.pdf       revised Fig. 2 of the article: (a) unchanged; (b) the CEP-induced spread
                        of the peak angle split into its g = 2 and anomalous parts, on an
                        amplitude range that shows the maximum and the crossover
    figS_focused.pdf    focused pulse: deviation from the plane-wave result versus waist, and
                        the CEP dependence of the net rotation that focusing restores
    figS_rk4.pdf        Runge-Kutta errors at the end of the pulse and over the trajectory
    figS_ablation.pdf   invariant-penalty ablation: every run of every variant

Each figure needs the JSON written by the corresponding analysis script and fails with a
clear message if it is missing.

    python scripts/make_revision_figures.py              # all figures
    python scripts/make_revision_figures.py param rk4    # a subset

Outputs: figures/*.pdf and figures/*.png
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from awr1129a import paths, cep  # noqa: E402

rcParams.update({
    "font.size": 8.5, "font.family": "serif", "axes.labelsize": 8.5, "axes.linewidth": 0.7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8, "lines.linewidth": 1.2,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]      # Okabe-Ito


def need(name):
    path = os.path.join(paths.RESULTS, name)
    if not os.path.exists(path):
        sys.exit(f"Missing {os.path.relpath(path, paths.ROOT)}: run the analysis script that writes it first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(paths.FIGURES, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote figures/" + name + ".pdf")


def fig_param():
    d = paths.load_deposit("param_scan.json")
    res = need("cep_amplitude.json")
    N = np.array(d["N_grid"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.9))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.97, bottom=0.09, hspace=0.40)

    ax1.semilogy(N, d["peak_energy_spread_percent"], "s--", color=C[1], ms=3.6, label=r"$\gamma_{\max}-1$")
    ax1.semilogy(N, d["a_max_spread_percent"], "o-", color=C[0], ms=3.6, label=r"$a_{\max}$")
    ax1.set_xlabel(r"number of cycles $N$")
    ax1.set_ylabel("relative CEP spread (%)")
    ax1.set_xticks(N)
    ax1.set_xlim(0.7, 10.3)
    ax1.legend(frameon=False, loc="upper right", handlelength=1.8)
    ax1.text(0.03, 0.06, "(a)  independent of $a_0$", transform=ax1.transAxes)

    a0 = np.logspace(-1, np.log10(300.0), 600)
    ax2.axvspan(0.1, 2.0, color="0.92", lw=0)
    for n, c in ((2, C[0]), (8, C[3])):
        e = res["extremes"][str(n)]
        d0, da, dd = (np.degrees(x) for x in cep.spread_terms(a0, e["b_plus"], e["b_minus"]))
        ax2.loglog(a0, dd, color=c, lw=1.5)
        ax2.loglog(a0, d0, color=c, lw=0.9, ls="--")
        ax2.loglog(a0, da, color=c, lw=0.9, ls=":")
    ax2.axvline(0.42, color="0.5", lw=0.7, ls=":")
    ax2.set_xlabel(r"$a_0$")
    ax2.set_ylabel(r"CEP spread of $\Sigma^{\max}$ (deg)")
    ax2.set_xlim(0.1, 300)
    ax2.set_ylim(4e-6, 30)
    h = [Line2D([0], [0], color=C[0], lw=1.5), Line2D([0], [0], color=C[3], lw=1.5),
         Line2D([0], [0], color="0.25", lw=1.5), Line2D([0], [0], color="0.25", lw=0.9, ls="--"),
         Line2D([0], [0], color="0.25", lw=0.9, ls=":")]
    ax2.legend(h, [r"$N=2$", r"$N=8$", r"total $D$", r"$g=2$ part $D_0$", r"anomalous $D_a$"],
               frameon=False, loc="lower right", handlelength=2.0, ncol=2, columnspacing=0.9, labelspacing=0.25)
    ax2.text(0.03, 0.92, "(b)", transform=ax2.transAxes, va="top")
    save(fig, "fig_param")


def fig_focused():
    d = need("focused_pulse.json")
    rows = d["rows"]
    spread = {int(k): v for k, v in d["cep_spread_rad"].items()}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 5.4))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.92, bottom=0.085, hspace=0.34)

    def series(stage, N, mode, key="delta_zeta", **sel):
        r = [x for x in rows if x["stage"] == stage and x["N"] == N and x["mode"] == mode
             and all(abs(x[k] - v) < 1e-12 for k, v in sel.items())]
        r.sort(key=lambda x: x["w0_over_lambda"])
        return np.array([x["w0_over_lambda"] for x in r]), np.array([x[key] for x in r]) / spread[N]

    w, y = series("rest_on_axis_focus", 2, "isodiffracting")
    ax1.loglog(w, y, "o-", color=C[0], ms=3, label=r"at rest, on axis, $N=2$")
    w, y = series("rest_on_axis_focus", 8, "isodiffracting")
    ax1.loglog(w, y, "s-", color=C[3], ms=3, label=r"at rest, on axis, $N=8$")
    w, y = series("rest_other_positions", 2, "equal_waist", x0_over_w0=0.5, y0_over_w0=0.0, z0_over_zR=0.0)
    ax1.loglog(w, y, "^--", color=C[2], ms=3, label=r"at rest, $x_0=w_0/2$, $N=2$")
    w, y = series("co-propagating, gamma0 = 10", 2, "isodiffracting", key="delta_zeta_nominal")
    ax1.loglog(w, y, "v-.", color=C[4], ms=3, label=r"co-propagating, $\gamma_0=10$, $N=2$")
    for lev in (0.01, 0.1):
        ax1.axhline(lev, color="0.6", lw=0.6, ls=":")
    ax1.text(430, 0.0125, "1%", fontsize=6.5, color="0.35", ha="right")
    ax1.text(430, 0.125, "10%", fontsize=6.5, color="0.35", ha="right")
    ax1.set_xlabel(r"waist $w_0/\lambda$")
    ax1.set_ylabel(r"$\delta_\zeta\,/\,$CEP spread of $\Sigma^{\max}$")
    ax1.set_xlim(1.8, 450)
    ax1.set_ylim(5e-6, 5)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.46, 1.0), ncol=2, handlelength=1.8,
               labelspacing=0.25, columnspacing=0.6, fontsize=5.9, handletextpad=0.4)
    ax1.text(0.03, 0.07, "(a)", transform=ax1.transAxes, va="bottom", ha="left")

    for (w0, v), c, m in zip(sorted(d["net_rotation_vs_cep"].items(), key=lambda kv: float(kv[0])), (C[0], C[1], C[2]),
                             ("o", "s", "^")):
        kw0 = 2 * np.pi * float(w0)
        phi = np.array(v["phi"] + [2 * np.pi])
        y = np.array(v["net_Sigma_rad"] + v["net_Sigma_rad"][:1]) * kw0 ** 2
        ax2.plot(phi / np.pi, y, m + "-", color=c, ms=2.8, lw=0.9, label=rf"$w_0={float(w0):g}\lambda$")
    ax2.axhline(0, color="0.8", lw=0.5)
    ax2.set_xlabel(r"$\varphi_0/\pi$")
    ax2.set_ylabel(r"net rotation $\times\,(kw_0)^2$ (rad)")
    ax2.set_xlim(0, 2)
    ax2.legend(frameon=False, loc="upper right", handlelength=1.8, labelspacing=0.25)
    ax2.text(0.03, 0.93, "(b)", transform=ax2.transAxes, va="top")
    save(fig, "figS_focused")


def fig_rk4():
    d = need("rk4_convergence.json")["results"]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.96, bottom=0.15)
    items = (("light-front, surfing: end of pulse", C[2], "s-", "light-front, end of pulse"),
             ("light-front, surfing: max over trajectory", C[2], "s--", "light-front, whole trajectory"),
             ("lab-time, surfing: end of pulse (exact end state)", C[0], "o-", "lab time, end of pulse"),
             ("lab-time, surfing: max over trajectory (DOP853 ref.)", C[0], "o--", "lab time, whole trajectory"))
    for key, c, st, lab in items:
        ax.loglog(d[key]["steps"], d[key]["errors"], st, color=c, ms=3, lw=1.0, mfc="white" if "--" in st else c,
                  label=lab)
    n = np.array([32.0, 1024.0])
    ax.loglog(n, 4e-5 * (n / 32) ** -4, color="0.5", lw=0.7)
    ax.loglog(n, 1.5e-6 * (n / 32) ** -5, color="0.5", lw=0.7)
    ax.text(600, 6e-10, r"$N_{\rm steps}^{-4}$", fontsize=6.5, color="0.35")
    ax.text(140, 2e-10, r"$N_{\rm steps}^{-5}$", fontsize=6.5, color="0.35")
    ax.set_xlabel(r"number of steps $N_{\rm steps}$")
    ax.set_ylabel("relative error")
    ax.set_ylim(1e-16, 1e-3)
    ax.legend(frameon=False, loc="lower left", handlelength=2.4, labelspacing=0.25, fontsize=6.3)
    save(fig, "figS_rk4")


def fig_ablation():
    cfg = paths.load_config("invariant_ablation")
    files = sorted(glob.glob(os.path.join(paths.RESULTS, cfg["tag"], cfg["tag"] + "_?_seed*.json")))
    if not files:
        sys.exit("Missing ablation runs: run scripts/run_invariant_ablation.py first.")
    runs = [json.load(open(f, encoding="utf-8")) for f in files]
    wanted = len(cfg["variants"]) * len(cfg["seeds"])
    if len(runs) != wanted:
        sys.exit(f"The ablation is incomplete ({len(runs)} of {wanted} training runs): the figure is not drawn "
                 "from a partial study. Finish scripts/run_invariant_ablation.py first.")
    metrics = [("max_err_gamma", r"$\max|\Delta\gamma|$"), ("max_err_S", r"$\max_\mu|\Delta S^\mu|$"),
               ("max_err_zeta", r"$\max\|\Delta\zeta\|$"), ("max_abs_uu_minus_1", r"$\max|u\cdot u-1|$"),
               ("max_abs_SS_plus_1", r"$\max|S\cdot S+1|$"), ("max_abs_S_dot_u", r"$\max|S\cdot u|$")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.11, hspace=0.30, wspace=0.34)
    variants = cfg["variants"]
    for ax, (key, lab) in zip(axes.ravel(), metrics):
        for i, v in enumerate(variants):
            vals = np.array([r["final"][key] for r in runs if r["variant"] == v])
            if len(vals) == 0:
                continue
            ax.semilogy(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, "o", color=C[i], ms=3.2,
                        mfc="white", mew=0.9)
            ax.plot([i - 0.28, i + 0.28], [np.median(vals)] * 2, color=C[i], lw=1.6)
        ax.set_title(lab, fontsize=8)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants)
        ax.set_xlim(-0.6, len(variants) - 0.4)
    fig.text(0.5, 0.012, r"A: both penalties   B: no $u\cdot u$ penalty   C: no $S\cdot S$ penalty   D: no penalties",
             ha="center", fontsize=7.5)
    save(fig, "figS_ablation")


FIGS = dict(param=fig_param, focused=fig_focused, rk4=fig_rk4, ablation=fig_ablation)

if __name__ == "__main__":
    which = sys.argv[1:] or list(FIGS)
    for name in which:
        if name not in FIGS:
            sys.exit(f"unknown figure {name!r}; choose from {list(FIGS)}")
        FIGS[name]()
