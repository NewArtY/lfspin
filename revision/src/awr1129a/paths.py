"""Locations used by the revision scripts (all relative to the package root)."""
import json
import os
import platform
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
LFSPIN = os.path.join(ROOT, "lfspin_v1.1.1")
DEPOSIT_RESULTS = os.path.join(LFSPIN, "results")
CONFIGS = os.path.join(ROOT, "configs")
RESULTS = os.path.join(ROOT, "data", "results")
LOGS = os.path.join(ROOT, "logs")
FIGURES = os.path.join(ROOT, "figures")
CHECKPOINTS = os.path.join(ROOT, "checkpoints")

if not os.path.isdir(LFSPIN):
    raise FileNotFoundError(
        f"Deposited release not found at {LFSPIN}. The revision scripts reuse its "
        "physics.py / pinn.py; restore the directory lfspin_v1.1.1/ (GitHub tag v1.1.1 "
        "of https://github.com/NewArtY/lfspin).")
if LFSPIN not in sys.path:
    sys.path.insert(0, LFSPIN)

for _d in (RESULTS, LOGS, FIGURES, CHECKPOINTS):
    os.makedirs(_d, exist_ok=True)


def load_config(name):
    """Read configs/<name>.json; fail clearly if it is missing."""
    path = os.path.join(CONFIGS, name if name.endswith(".json") else name + ".json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing configuration file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_deposit(name):
    """Read a JSON result of the deposited release; fail clearly if it is missing."""
    path = os.path.join(DEPOSIT_RESULTS, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing deposited input {path}; it is part of lfspin v1.1.1 and is "
            "required by this script.")
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def environment():
    """Software versions and hardware/thread settings recorded with every result."""
    info = dict(python=platform.python_version(), platform=platform.platform(),
                processor=platform.processor(), cpu_count=os.cpu_count(),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    for mod in ("numpy", "scipy", "mpmath", "matplotlib", "torch"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - optional dependency absent
            info[mod] = None
    try:
        import numpy as np
        info["float_eps"] = float(np.finfo(float).eps)
    except Exception:  # pragma: no cover
        pass
    return info


def save_result(name, payload):
    """Write data/results/<name>.json (LF line endings, sorted environment block)."""
    path = os.path.join(RESULTS, name if name.endswith(".json") else name + ".json")
    payload = dict(payload)
    payload.setdefault("environment", environment())
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=1)
    return path


class Tee:
    """Duplicate stdout into logs/<name>.log so every run leaves a transcript."""

    def __init__(self, name):
        self.path = os.path.join(LOGS, name if name.endswith(".log") else name + ".log")
        self._f = open(self.path, "w", encoding="utf-8", newline="\n")
        self._out = sys.stdout

    def write(self, s):
        self._out.write(s)
        self._f.write(s)

    def flush(self):
        self._out.flush()
        self._f.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self._out
        self._f.close()
        return False
