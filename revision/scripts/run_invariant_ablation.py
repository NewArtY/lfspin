#!/usr/bin/env python3
"""Invariant-penalty ablation of the physics-informed network (Report A, comment 5).

Trains the four variants

    A both penalties | B no u.u penalty | C no S.S penalty | D no penalties

for several random initializations with the full deposited budget (Adam 32 000
steps + L-BFGS polish) and identical architecture, sampling, schedule and
evaluation.  Runs are independent single-thread processes executed by a small
worker pool; a finished run is never repeated, and an interrupted run resumes
from its own optimizer checkpoint.

    python scripts/run_invariant_ablation.py                 # full study (hours)
    python scripts/run_invariant_ablation.py --smoke         # seconds; code-path test only
    python scripts/run_invariant_ablation.py --variants A D --seeds 0 1 --workers 2

Outputs
    data/results/ablation_inv/<tag>_<variant>_seed<k>.json   one file per run
    checkpoints/<tag>_<variant>_seed<k>_model.pt             trained state dict
    logs/<tag>_<variant>_seed<k>.log                         training transcript
Summary table: scripts/summarize_invariant_ablation.py
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from awr1129a import paths  # noqa: E402


def out_dir(cfg):
    return os.path.join(paths.RESULTS, cfg["tag"])


def worker(args):
    """One variant/seed in this process (called by the pool)."""
    import torch
    from awr1129a.pinn_ablation import run_single
    cfg = paths.load_config(args.config)
    torch.set_num_threads(cfg["threads_per_run"])
    variant, seed = args.single[0], int(args.single[1])
    log_path = os.path.join(paths.LOGS, f"{cfg['tag']}_{variant}_seed{seed}.log")
    with open(log_path, "a", encoding="utf-8", newline="\n") as lf:
        def log(msg):
            lf.write(msg + "\n")
            lf.flush()
        log(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} start (pid {os.getpid()})")
        path = run_single(variant, seed, cfg, out_dir(cfg), paths.CHECKPOINTS,
                          threads=cfg["threads_per_run"], log=log)
        log(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} wrote {os.path.relpath(path, paths.ROOT)}")


def master(args):
    cfg = paths.load_config(args.config)
    variants = args.variants or cfg["variants"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    workers = args.workers or cfg["workers"]
    os.makedirs(out_dir(cfg), exist_ok=True)
    todo = [(v, s) for s in seeds for v in variants
            if not os.path.exists(os.path.join(out_dir(cfg), f"{cfg['tag']}_{v}_seed{s}.json"))]
    print(f"{cfg['tag']}: {len(variants) * len(seeds)} runs requested, {len(todo)} to do, "
          f"{workers} workers x {cfg['threads_per_run']} thread(s)", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(cfg["threads_per_run"]),
               MKL_NUM_THREADS=str(cfg["threads_per_run"]))
    running, failed, t0 = {}, [], time.time()
    while todo or running:
        while todo and len(running) < workers:
            v, s = todo.pop(0)
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", args.config,
                                  "--single", v, str(s)], env=env)
            running[p] = (v, s)
            print(f"[{time.time() - t0:7.0f}s] started {v} seed {s} (pid {p.pid})", flush=True)
        time.sleep(5)
        for p in list(running):
            rc = p.poll()
            if rc is not None:
                v, s = running.pop(p)
                print(f"[{time.time() - t0:7.0f}s] finished {v} seed {s} rc={rc}", flush=True)
                if rc != 0:
                    failed.append((v, s, rc))
    if failed:
        sys.exit(f"FAILED runs (variant, seed, return code): {failed}")
    print(f"all runs complete in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="invariant_ablation")
    ap.add_argument("--smoke", action="store_true", help="use configs/invariant_ablation_smoke.json")
    ap.add_argument("--variants", nargs="+", choices=list("ABCD"))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--single", nargs=2, metavar=("VARIANT", "SEED"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.smoke:
        args.config = "invariant_ablation_smoke"
    if args.single:
        worker(args)
    else:
        master(args)


if __name__ == "__main__":
    main()
