"""Revision-specific calculations for manuscript AWR1129A.

The package layers new analysis on top of the unmodified deposited release
``lfspin_v1.1.1`` (the code and data of the Regular Article as submitted to
Physical Review A).  Importing :mod:`awr1129a.paths` puts that release on
``sys.path`` so that its ``physics``, ``convergence`` and ``pinn`` modules are
reused rather than copied.
"""
from . import paths  # noqa: F401  (side effect: makes lfspin_v1.1.1 importable)

__all__ = ["paths"]
__version__ = "0.1.0"
