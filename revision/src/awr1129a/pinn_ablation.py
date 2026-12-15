"""Invariant-penalty ablation of the physics-informed network (Report A, comment 5).

The deposited loss (``lfspin_v1.1.1/pinn.py``) is

    L = w_orb(step) L_orb + w_spin(step) L_spin + 20 * mean([u.u - 1, S.S + 1]^2),

where the last mean runs over the collocation batch AND over the two invariant
residuals, i.e. each invariant mean square enters with weight 10.  The four
variants below switch the two residuals on and off by a 0/1 mask and change
nothing else: architecture, collocation sampling, weight ramp, Adam schedule,
gradient clipping, best-loss checkpointing, L-BFGS polish and the evaluation
grid are those of the deposited ``main`` configuration.

    A : both penalties            (mask 1, 1)  -- the deposited loss
    B : u.u - 1 penalty disabled  (mask 0, 1)
    C : S.S + 1 penalty disabled  (mask 1, 0)
    D : both penalties disabled   (mask 0, 0)

With mask (1, 1) the code path is the deposited one operation for operation, so
variant A reproduces ``pinn.train_adam`` bit for bit at equal seed and thread
count (checked in ``tests/test_pinn_ablation.py``).

Nothing here returns stored numbers: every metric is computed from the network
that the call has just trained (or from a checkpoint file that exists on disk).
"""
import copy
import json
import os
import time

import numpy as np
import torch

from . import paths  # noqa: F401
from physics import A_E, LaserPulse, integrate_lightfront, closed_form_spin_linear, sigma_closed_form
from pinn import PINN, pinn_residuals, n_params

VARIANTS = {"A": (1.0, 1.0), "B": (0.0, 1.0), "C": (1.0, 0.0), "D": (0.0, 0.0)}
VARIANT_LABEL = {"A": "both penalties", "B": "no u.u penalty", "C": "no S.S penalty",
                 "D": "no invariant penalties"}
INV_WEIGHT = 20.0          # deposited value; multiplies the mean over BOTH invariant columns


def masked_loss_terms(model, eta, a0, N, phi, omega, delta, mask):
    """(L_orb, L_spin, L_inv_used, L_uu_monitor, L_SS_monitor).

    ``L_inv_used`` is what enters the loss; the two monitors are the plain mean
    squares of each invariant residual and are recorded for every variant,
    including those in which the corresponding penalty is switched off."""
    ode_res, inv_res = pinn_residuals(model, eta, a0, N, phi, omega, delta)
    l_orb = torch.mean(ode_res[:, 0:4] ** 2)
    l_spin = torch.mean(ode_res[:, 4:8] ** 2)
    m_uu, m_ss = mask
    if m_uu == 1.0 and m_ss == 1.0:
        l_inv = torch.mean(inv_res ** 2)                     # deposited operation
    elif m_uu == 0.0 and m_ss == 0.0:
        l_inv = torch.zeros((), dtype=inv_res.dtype)
    else:
        w = torch.tensor([[m_uu, m_ss]], dtype=inv_res.dtype)
        l_inv = torch.mean((inv_res * w) ** 2)
    with torch.no_grad():
        l_uu = torch.mean(inv_res[:, 0] ** 2)
        l_ss = torch.mean(inv_res[:, 1] ** 2)
    return l_orb, l_spin, l_inv, l_uu, l_ss


def train_adam_masked(a0, N, phi, mask, omega=1.0, n_steps=32000, n_colloc=150, lr=1e-3, seed=0,
                      print_every=2000, k_max=8, n_hidden=128, n_layers=5, ramp_steps=15000,
                      grad_clip=1.0, checkpoint=None, delta=None, log=print):
    """Copy of ``pinn.train_adam`` with the invariant mask as the only change.

    Returns (model at the best-loss checkpoint, history, best loss, total Adam wall
    time including any part run before a resume)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    T = 2 * np.pi * N
    model = PINN(n_hidden=n_hidden, n_layers=n_layers, k_max=k_max, omega=omega, T=T)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-6)
    best_loss, best_state, history = float("inf"), None, []
    start, elapsed0 = 0, 0.0
    if checkpoint and os.path.exists(checkpoint):
        ck = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best_loss, best_state, history = ck["best_loss"], ck["best_state"], ck["history"]
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        start, elapsed0 = ck["step"], ck["elapsed"]
        log(f"resumed from {os.path.basename(checkpoint)} at step {start}")
    t0 = time.time() - elapsed0
    for step in range(start, n_steps):
        if checkpoint and step > start and step % print_every == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            best_loss=best_loss, best_state=best_state, history=history,
                            torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                            step=step, elapsed=time.time() - t0), checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)
        opt.zero_grad()
        eta_all = torch.cat([
            torch.rand((n_colloc, 1), dtype=torch.float64) * T,
            torch.rand((n_colloc, 1), dtype=torch.float64) * T * 0.7 + T * 0.15,
            torch.rand((n_colloc // 6, 1), dtype=torch.float64) * (0.05 * T),
            T - torch.rand((n_colloc // 6, 1), dtype=torch.float64) * (0.05 * T),
        ], dim=0)
        l_orb, l_spin, l_inv, l_uu, l_ss = masked_loss_terms(model, eta_all, a0, N, phi, omega, delta, mask)
        frac = min(step / ramp_steps, 1.0)
        loss = (3.0 + 5.0 * frac) * l_orb + (1.0 + 2.0 * frac) * l_spin + INV_WEIGHT * l_inv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()
        lval = loss.item()
        if lval < best_loss:
            best_loss, best_state = lval, copy.deepcopy(model.state_dict())
        if step % print_every == 0 or step == n_steps - 1:
            history.append((step, lval, l_orb.item(), l_spin.item(), l_inv.item(), l_uu.item(), l_ss.item()))
            log(f"step {step:6d} loss {lval:.4e} orb {l_orb.item():.3e} spin {l_spin.item():.3e} "
                f"inv_used {l_inv.item():.3e} uu {l_uu.item():.3e} SS {l_ss.item():.3e} "
                f"best {best_loss:.4e} t={time.time() - t0:.0f}s")
    model.load_state_dict(best_state)
    return model, history, best_loss, time.time() - t0


def polish_lbfgs_masked(model, a0, N, phi, mask, omega=1.0, n_colloc=1200, max_iter=3000, delta=None):
    """Copy of ``pinn.polish_lbfgs`` with the invariant mask as the only change."""
    T = 2 * np.pi * N
    eta_fixed = torch.linspace(0, T, n_colloc, dtype=torch.float64).reshape(-1, 1)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=max_iter,
                            max_eval=int(max_iter * 1.25), history_size=100,
                            tolerance_grad=1e-16, tolerance_change=1e-18,
                            line_search_fn="strong_wolfe")
    n_closure = [0]

    def closure():
        opt.zero_grad()
        l_orb, l_spin, l_inv, _, _ = masked_loss_terms(model, eta_fixed, a0, N, phi, omega, delta, mask)
        loss = 8.0 * l_orb + 3.0 * l_spin + INV_WEIGHT * l_inv
        loss.backward()
        n_closure[0] += 1
        return loss

    opt.step(closure)
    return model, n_closure[0]


def evaluate(model, a0, N, phi, omega=1.0, n_grid=2000, n_fixed=1200):
    """Accuracy and invariants of a trained network (linear polarization, electron at rest).

    Same procedure as ``train_pinn.evaluate`` of the deposit (2000-point grid, DOP853
    reference at rtol 1e-11 / atol 1e-13) with three additions: the orthogonality
    S.u, the rest-frame polarization vector and its angle Sigma."""
    pulse = LaserPulse(a0, N, phi, omega)
    u0, S0 = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    sol, orb, eta = integrate_lightfront(pulse, u0, S0, (0, pulse.T), n_dense=n_grid)
    with torch.no_grad():
        out = model(torch.tensor(eta.reshape(-1, 1)))
    g, ux, uy, uz, *S = [o.numpy().ravel() for o in out]
    S = np.vstack(S)
    u = np.vstack([ux, uy, uz])
    u_ref = np.vstack([orb["ux"], orb["uy"], orb["uz"]])
    uu = g ** 2 - ux ** 2 - uy ** 2 - uz ** 2 - 1.0
    SS = S[0] ** 2 - S[1] ** 2 - S[2] ** 2 - S[3] ** 2 + 1.0
    Su = S[0] * g - S[1] * ux - S[2] * uy - S[3] * uz

    ax, _ = pulse.a(eta)
    S_exact = closed_form_spin_linear(ax)
    sig_exact = sigma_closed_form(ax)
    zeta_exact = np.vstack([-np.sin(sig_exact), np.zeros_like(sig_exact), np.cos(sig_exact)])
    # rest-frame polarization of the NETWORK state, with the network's own gamma and u
    zeta = S[1:] - (S[0] / (g + 1.0)) * u
    sig = np.arctan2(-zeta[0], zeta[2])
    zeta_norm = np.sqrt(np.sum(zeta ** 2, axis=0))

    eta_fixed = torch.linspace(0, pulse.T, n_fixed, dtype=torch.float64).reshape(-1, 1)
    l_orb, l_spin, _, l_uu, l_ss = [x.item() for x in masked_loss_terms(
        model, eta_fixed, a0, N, phi, omega, None, (1.0, 1.0))]

    def mx(x):
        return float(np.max(np.abs(x)))

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    return dict(
        n_grid=n_grid,
        max_err_gamma=mx(g - orb["gamma"]), rms_err_gamma=rms(g - orb["gamma"]),
        max_err_u=mx(u - u_ref), max_err_u_per_component=np.max(np.abs(u - u_ref), axis=1).tolist(),
        max_err_orbital=max(mx(g - orb["gamma"]), mx(u - u_ref)),
        max_err_S=mx(S - sol.y), rms_err_S=rms(S - sol.y),
        max_err_S_per_component=np.max(np.abs(S - sol.y), axis=1).tolist(),
        max_err_S_vs_closed_form=mx(S - S_exact), ref_vs_closed_form=mx(sol.y - S_exact),
        max_err_zeta=float(np.max(np.sqrt(np.sum((zeta - zeta_exact) ** 2, axis=0)))),
        max_err_Sigma_rad=mx(sig - sig_exact), max_err_Sigma_deg=float(np.degrees(mx(sig - sig_exact))),
        max_abs_zeta_norm_minus_1=mx(zeta_norm - 1.0),
        max_abs_uu_minus_1=mx(uu), rms_uu_minus_1=rms(uu),
        max_abs_SS_plus_1=mx(SS), rms_SS_plus_1=rms(SS),
        max_abs_S_dot_u=mx(Su), rms_S_dot_u=rms(Su),
        grid1200_orb_mse=l_orb, grid1200_spin_mse=l_spin, grid1200_uu_mse=l_uu, grid1200_SS_mse=l_ss,
        end_of_pulse=dict(gamma_minus_1=float(g[-1] - 1.0), max_abs_u=mx(u[:, -1]),
                          Sigma_rad=float(sig[-1]), max_err_S=mx(S[:, -1] - sol.y[:, -1])),
    )


def run_single(variant, seed, cfg, out_dir, ckpt_dir, threads=1, log=print):
    """Train one variant/seed with the full protocol of ``cfg`` and write its JSON + state dict."""
    torch.set_num_threads(threads)
    mask = VARIANTS[variant]
    tag = f"{cfg['tag']}_{variant}_seed{seed}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    resume = os.path.join(ckpt_dir, tag + "_adam.ckpt")
    a0, N, phi, omega = cfg["a0"], cfg["N"], cfg["phi"], cfg["omega"]

    log(f"=== variant {variant} ({VARIANT_LABEL[variant]}), seed {seed}, threads {threads}, "
        f"Adam {cfg['adam_steps']}, L-BFGS {cfg['lbfgs_iters']} ===")
    model, history, best, t_adam = train_adam_masked(
        a0, N, phi, mask, omega, n_steps=cfg["adam_steps"], n_colloc=cfg["n_colloc"], lr=cfg["lr"],
        seed=seed, print_every=cfg["print_every"], k_max=cfg["k_max"], n_hidden=cfg["n_hidden"],
        n_layers=cfg["n_layers"], ramp_steps=cfg["ramp_steps"], grad_clip=cfg["grad_clip"],
        checkpoint=resume, log=log)
    ev_adam = evaluate(model, a0, N, phi, omega)
    log("after Adam: " + json.dumps({k: ev_adam[k] for k in SUMMARY_KEYS}))

    t1 = time.time()
    n_closure = 0
    if cfg["lbfgs_iters"]:
        model, n_closure = polish_lbfgs_masked(model, a0, N, phi, mask, omega,
                                               n_colloc=cfg["lbfgs_colloc"], max_iter=cfg["lbfgs_iters"])
    t_lbfgs = time.time() - t1
    ev = evaluate(model, a0, N, phi, omega)
    log("final: " + json.dumps({k: ev[k] for k in SUMMARY_KEYS}))
    log(f"Adam {t_adam:.0f} s, L-BFGS {t_lbfgs:.0f} s ({n_closure} closure evaluations)")

    torch.save(model.state_dict(), os.path.join(ckpt_dir, tag + "_model.pt"))
    out = dict(tag=tag, variant=variant, variant_label=VARIANT_LABEL[variant], mask_uu=mask[0],
               mask_SS=mask[1], seed=seed, config=cfg, n_params=n_params(model),
               effective_weight_per_invariant=INV_WEIGHT / 2.0,
               history_columns=["step", "loss", "L_orb", "L_spin", "L_inv_used", "L_uu", "L_SS"],
               history=history, best_adam_loss=best, adam_time_s=t_adam, lbfgs_time_s=t_lbfgs,
               lbfgs_closure_evaluations=n_closure, torch_threads=torch.get_num_threads(),
               after_adam=ev_adam, final=ev, environment=paths.environment())
    path = os.path.join(out_dir, tag + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    if os.path.exists(resume):
        os.remove(resume)          # the resumable optimizer state is no longer needed
    return path


SUMMARY_KEYS = ("max_err_gamma", "max_err_u", "max_err_S", "max_err_zeta", "max_err_Sigma_deg",
                "max_abs_uu_minus_1", "max_abs_SS_plus_1", "max_abs_S_dot_u")


def load_model(state_path, cfg):
    """Rebuild the network of ``cfg`` and load an existing state dict (must exist)."""
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"Checkpoint not found: {state_path}")
    model = PINN(n_hidden=cfg["n_hidden"], n_layers=cfg["n_layers"], k_max=cfg["k_max"],
                 omega=cfg["omega"], T=2 * np.pi * cfg["N"])
    model.load_state_dict(torch.load(state_path, weights_only=True))
    model.eval()
    return model


__all__ = ["VARIANTS", "VARIANT_LABEL", "masked_loss_terms", "train_adam_masked",
           "polish_lbfgs_masked", "evaluate", "run_single", "load_model", "SUMMARY_KEYS", "A_E"]
