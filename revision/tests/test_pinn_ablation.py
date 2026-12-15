"""Invariant-penalty ablation: the masked loss and the evaluation procedure."""
import contextlib
import io
import os
import unittest

import numpy as np
import torch

import _bootstrap  # noqa: F401
from awr1129a import paths
from awr1129a import pinn_ablation as pa
from pinn import train_adam, PINN


class TestMaskedLoss(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_variant_A_is_the_deposited_training_bit_for_bit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            m0, h0, b0 = train_adam(0.42, 2, 0.7, 1.0, n_steps=4, print_every=1, seed=0)
        m1, h1, b1, _ = pa.train_adam_masked(0.42, 2, 0.7, pa.VARIANTS["A"], 1.0, n_steps=4, print_every=1, seed=0,
                                             log=lambda s: None)
        self.assertEqual(b0, b1)
        # deposited history: (step, loss, L_orb, L_spin); ours appends the invariant terms
        np.testing.assert_array_equal(np.array(h0)[:, :4], np.array(h1)[:, :4])
        for a, b in zip(m0.state_dict().values(), m1.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_step_zero_reproduces_the_deposited_run(self):
        """The loss before the first update depends only on the seeded initialization and collocation
        sample, so it must agree with the deposited training record (results/pinn_main.json and the
        first line of results/train_main.log: loss 3.2723e+01 orb 6.620e-02 spin 2.060e-02 inv 1.625e+00)."""
        _, h, _, _ = pa.train_adam_masked(0.42, 2, 0.7, pa.VARIANTS["A"], 1.0, n_steps=1, print_every=1, seed=0,
                                          log=lambda s: None)
        dep = paths.load_deposit("pinn_main.json")["history"][0]
        np.testing.assert_allclose(h[0][1:4], dep[1:4], rtol=1e-8)
        self.assertEqual(f"{h[0][4]:.3e}", "1.625e+00")

    def test_masks(self):
        torch.manual_seed(0)
        T = 4 * np.pi
        model = PINN(T=T)
        eta = torch.rand((64, 1), dtype=torch.float64) * T
        terms = {v: pa.masked_loss_terms(model, eta, 0.42, 2, 0.7, 1.0, None, m) for v, m in pa.VARIANTS.items()}
        uu, ss = terms["A"][3].item(), terms["A"][4].item()
        self.assertAlmostEqual(terms["A"][2].item(), 0.5 * (uu + ss), places=14)   # mean over both residuals
        self.assertAlmostEqual(terms["B"][2].item(), 0.5 * ss, places=14)
        self.assertAlmostEqual(terms["C"][2].item(), 0.5 * uu, places=14)
        self.assertEqual(terms["D"][2].item(), 0.0)
        for v in "BCD":                                                      # the ODE residuals are untouched
            self.assertEqual(terms[v][0].item(), terms["A"][0].item())
            self.assertEqual(terms[v][1].item(), terms["A"][1].item())

    def test_disabled_penalty_has_no_gradient(self):
        torch.manual_seed(0)
        T = 4 * np.pi
        model = PINN(T=T)
        eta = torch.rand((32, 1), dtype=torch.float64) * T
        l_inv = pa.masked_loss_terms(model, eta, 0.42, 2, 0.7, 1.0, None, pa.VARIANTS["D"])[2]
        self.assertFalse(l_inv.requires_grad)


class TestEvaluation(unittest.TestCase):
    def test_evaluate_reproduces_the_deposited_numbers(self):
        """The evaluation used for the ablation, applied to the deposited main network, must return
        the accuracy figures stored with the deposit (pinn_main.json, pinn_invariants.json)."""
        cfg = paths.load_config("invariant_ablation")
        model = pa.load_model(os.path.join(paths.DEPOSIT_RESULTS, "pinn_main_model.pt"), cfg)
        ev = pa.evaluate(model, cfg["a0"], cfg["N"], cfg["phi"], cfg["omega"])
        dep = paths.load_deposit("pinn_main.json")["final"]
        inv = paths.load_deposit("pinn_invariants.json")["main"]
        self.assertAlmostEqual(ev["max_err_gamma"], dep["max_err_gamma_vs_ref"], places=10)
        self.assertAlmostEqual(ev["max_err_S"], dep["max_err_S_vs_ref"], places=10)
        self.assertAlmostEqual(ev["max_abs_uu_minus_1"], dep["max_abs_uu_minus_1"], places=10)
        self.assertAlmostEqual(ev["max_abs_SS_plus_1"], dep["max_abs_SS_plus_1"], places=10)
        self.assertAlmostEqual(ev["max_abs_S_dot_u"], inv["max_abs_S_dot_u"], places=10)
        self.assertLess(ev["ref_vs_closed_form"], 1e-11)
        # the polarization error cannot exceed what the component errors allow
        self.assertLess(ev["max_err_zeta"], 5 * (ev["max_err_S"] + ev["max_err_u"]))

    def test_missing_checkpoint_fails_clearly(self):
        with self.assertRaises(FileNotFoundError):
            pa.load_model(os.path.join(paths.CHECKPOINTS, "does_not_exist.pt"), paths.load_config("invariant_ablation"))


if __name__ == "__main__":
    unittest.main()
