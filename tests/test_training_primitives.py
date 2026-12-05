"""Small, data-free checks for paper SFT loss and UTC split isolation."""
import unittest

import torch
import torch.nn.functional as F

from train.data_split import split_by_init_hour
from train.sft_loss import split_sft_loss
from train.grpo_loss import clipped_grpo_loss


class SplitLossTest(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([[[0.2, 0.5, -0.1], [0.3, -0.2, 1.0],
                                     [1.2, 0.0, 0.2], [0.1, 1.1, -0.4]]],
                                   requires_grad=True)
        self.labels = torch.tensor([[-100, 2, 1, 0]])

    def test_paper_loss_and_gradient(self):
        loss, nr, nw = split_sft_loss(self.logits, self.labels, 2)
        expected = (F.cross_entropy(self.logits[0, 1:2], self.labels[0, 1:2], label_smoothing=0.5)
                    + F.cross_entropy(self.logits[0, 2:4], self.labels[0, 2:4]))
        self.assertEqual((nr, nw), (1, 2))
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertTrue(torch.isfinite(self.logits.grad).all())
        self.assertGreater(self.logits.grad.abs().sum().item(), 0)
        self.assertEqual(self.logits.grad[0, 0].abs().sum().item(), 0)

    def test_legacy_mode_and_missing_delimiter(self):
        loss, _, _ = split_sft_loss(self.logits, self.labels, 2, mode="legacy", legacy_think_weight=0.3)
        expected = (0.3 * F.cross_entropy(self.logits[0, 1:2], self.labels[0, 1:2], reduction="sum")
                    + F.cross_entropy(self.logits[0, 2:4], self.labels[0, 2:4], reduction="sum")) / 2.3
        self.assertTrue(torch.allclose(loss, expected))
        with self.assertRaises(ValueError):
            split_sft_loss(self.logits, self.labels, 9)


class GRPOLossTest(unittest.TestCase):
    def test_clipping_for_both_advantage_signs_and_reference_kl(self):
        old = torch.zeros(2)
        mask = torch.tensor([1.0, 0.0])
        positive = torch.tensor([1.5, 4.0]).log().requires_grad_()
        loss, policy, kl = clipped_grpo_loss(positive, old, positive.detach(), 1.0, mask, 0.2, 0.28, 0.1)
        self.assertAlmostEqual(policy.item(), -1.28, places=5)
        self.assertAlmostEqual(kl.item(), 0.0, places=5)
        negative = torch.tensor([0.5, 3.0]).log().requires_grad_()
        _, policy, _ = clipped_grpo_loss(negative, old, negative.detach(), -1.0, mask, 0.2, 0.28, 0.0)
        self.assertAlmostEqual(policy.item(), 0.8, places=5)
        lp = torch.tensor([0.2], requires_grad=True)
        loss, _, kl = clipped_grpo_loss(lp, torch.zeros(1), torch.zeros(1), 0.0, torch.ones(1), 0.2, 0.28, 1.0)
        self.assertGreater(kl.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(lp.grad).all())

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            clipped_grpo_loss(torch.ones(2), torch.ones(1), torch.ones(2), 1, torch.ones(2), .2, .28, 0)


class TimeSplitTest(unittest.TestCase):
    def test_hour_isolation_and_invalid_splits(self):
        rows = [{"meta": {"init_time": "2025010106"}}, {"meta": {"init_time": "2025010112"}},
                {"meta": {"init_time": "2025010103"}}, {"meta": {}}]
        train, val, excluded = split_by_init_hour(rows, [6, 18], [0, 12])
        self.assertEqual((len(train), len(val), len(excluded)), (1, 1, 2))
        with self.assertRaises(ValueError):
            split_by_init_hour([rows[1]], [6, 18], [0, 12])
        with self.assertRaises(ValueError):
            split_by_init_hour(rows, [6], [6, 12])


if __name__ == "__main__":
    unittest.main()
