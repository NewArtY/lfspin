"""Smoke tests: every analysis script runs end to end on a reduced problem and exits 0.

These exercise the code paths only; their numbers are not results.  They take a few
minutes in total and are skipped when the environment variable AWR_SKIP_SLOW is set.
"""
import os
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SLOW = not os.environ.get("AWR_SKIP_SLOW")


def run(script, *args, timeout=900):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout + p.stderr


@unittest.skipUnless(SLOW, "AWR_SKIP_SLOW is set")
class TestScriptsSmoke(unittest.TestCase):
    def check(self, script, *args):
        rc, out = run(script, *args)
        self.assertEqual(rc, 0, msg=f"{script} {' '.join(args)} failed:\n{out[-3000:]}")
        return out

    def test_check_units(self):
        self.assertIn("CONSISTENT", self.check("check_units.py"))

    def test_quantum_parameters(self):
        self.check("calculate_quantum_parameters.py")

    def test_energy_spin_relation(self):
        self.assertIn("VERIFIED", self.check("check_energy_spin_relation.py"))

    def test_general_initial_conditions(self):
        self.assertIn("PASSED", self.check("validate_general_initial_conditions.py", "--smoke"))

    def test_holonomy(self):
        self.assertIn("PASSED", self.check("analyze_holonomy_correction.py", "--smoke"))

    def test_cep_amplitude(self):
        self.assertIn("PASSED", self.check("analyze_cep_amplitude_dependence.py", "--smoke"))

    def test_radiation_reaction(self):
        self.assertIn("PASSED", self.check("estimate_radiation_reaction.py", "--smoke"))

    def test_rk4(self):
        self.check("analyze_rk4_convergence.py", "--smoke")

    def test_large_N_scaling(self):
        self.assertIn("asymptotic expansion", self.check("check_large_N_scaling.py"))

    def test_focused_maxwell(self):
        self.assertIn("CONFIRMED", self.check("check_focused_maxwell.py"))

    def test_focused_pulse(self):
        self.assertIn("PASSED", self.check("validate_focused_pulse.py", "--smoke"))

    def test_ablation_pipeline(self):
        out = self.check("run_invariant_ablation.py", "--smoke", "--variants", "A", "D", "--workers", "2")
        self.assertIn("all runs complete", out)
        # the summary must work on the smoke runs as well (their networks are untrained: the manuscript-layout
        # tables are then skipped, the JSON summary is written)
        out = self.check("summarize_invariant_ablation.py", "--config", "invariant_ablation_smoke")
        self.assertIn("smoke_inv_summary.json", out)
        # remove the smoke outputs: they are not results
        import glob
        import shutil
        shutil.rmtree(os.path.join(ROOT, "data", "results", "smoke_inv"), ignore_errors=True)
        for f in glob.glob(os.path.join(ROOT, "data", "results", "smoke_inv_*")):
            os.remove(f)
        for f in glob.glob(os.path.join(ROOT, "checkpoints", "smoke_inv_*")) + glob.glob(os.path.join(ROOT, "logs", "smoke_inv_*")):
            os.remove(f)


class TestMissingInputsFailClearly(unittest.TestCase):
    def test_summary_without_runs(self):
        """A summary must never be produced from nothing."""
        import json
        import tempfile
        cfg_dir = os.path.join(ROOT, "configs")
        with open(os.path.join(cfg_dir, "invariant_ablation.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["tag"] = "no_such_study"
        name = "tmp_missing_" + next(tempfile._get_candidate_names())
        path = os.path.join(cfg_dir, name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        try:
            rc, out = run("summarize_invariant_ablation.py", "--config", name)
        finally:
            os.remove(path)
        self.assertNotEqual(rc, 0)
        self.assertIn("No ablation runs found", out)


if __name__ == "__main__":
    unittest.main()
