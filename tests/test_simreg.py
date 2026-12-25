"""Regression tests for the published training path. Run from the repo root."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

import pretrain_llama as train
from megatron.model.llama_model import LLaMAModel


def reference_simreg(features, labels, tau):
    """Equation (3) followed by softplus, evaluated per anchor in float64."""
    features = F.normalize(features.double(), dim=-1, eps=1e-6)
    length = features.shape[1]
    chunks = []
    for lo, hi in ((0, length // 2), (length // 2, length)):
        terms = []
        for z, y in zip(features[:, lo:hi], labels[:, lo:hi]):
            for anchor, target in zip(z, y):
                scores = (z @ anchor) / tau
                pos = torch.logsumexp(scores[y == target], 0)
                neg = torch.logsumexp(scores[y != target], 0)
                terms.append(F.softplus(neg - pos))
        chunks.append(torch.stack(terms).mean())
    return torch.stack(chunks).mean().float()


class SimRegTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        # Exercise the actual model methods using a fixed decoder output.
        self.net = LLaMAModel.__new__(LLaMAModel)
        torch.nn.Module.__init__(self.net)
        self.net.post_process = self.net.causal_lm = True
        self.net.sequence_parallel = False
        self.net.padded_vocab_size = 8
        self.net.sim_temperature = 0.3
        self.net.lm_head = torch.nn.Linear(5, 8, bias=False)
        self.hidden = torch.randn(8, 2, 5, requires_grad=True)
        self.net.language_model = Mock(return_value=self.hidden)
        self.text = torch.tensor([[1, 2, 2, 3, 4, 0, 4, 6, 7],
                                  [7, 3, 1, 1, 2, 2, 3, 3, 5]])
        self.labels = self.text[:, 1:]

    def test_input_and_targets(self):
        flags = SimpleNamespace(reset_position_ids=False, reset_attention_mask=False,
                                eod_mask_loss=False)
        with patch.object(train, "get_args", return_value=flags), \
             patch.object(train, "get_tokenizer", return_value=SimpleNamespace(eod=2)), \
             patch.object(train.tensor_parallel, "broadcast_data", side_effect=lambda k, d, t: d):
            x, y, _, _, _ = train.get_batch(iter([{"text": self.text}]))
        torch.testing.assert_close(x, self.text[:, :-1])
        torch.testing.assert_close(y, self.labels)

    def test_loss_and_gradients(self):
        ce, reg = self.net(None, None, None, labels=self.labels)
        z = self.hidden.transpose(0, 1)[:, :-1]
        y = self.labels[:, :-1]
        expected_ce = F.cross_entropy(self.net.lm_head(z).reshape(-1, 8),
                                      y.reshape(-1), reduction="none", ignore_index=0)
        ref = reference_simreg(z, y, self.net.sim_temperature)
        torch.testing.assert_close(ce, expected_ce)
        torch.testing.assert_close(reg, ref, rtol=1e-5, atol=1e-6)
        self.assertEqual(ce.numel(), 2 * 7)
        self.assertEqual(ce[4].item(), 0)
        grad = torch.autograd.grad(reg, self.hidden)[0]
        ref_grad = torch.autograd.grad(ref, self.hidden)[0]
        torch.testing.assert_close(grad, ref_grad, rtol=1e-4, atol=2e-6)
        self.assertEqual(grad[-1].abs().sum().item(), 0)
        self.assertGreater(grad[4, 0].abs().sum().item(), 0)  # ID 0 participates in SimReg.

    def test_no_negatives_and_no_cross_chunk_pairs(self):
        labels = torch.tensor([[1, 1, 1, 2, 2, 2, 2, 5]]).expand(2, -1)
        _, reg = self.net(None, None, None, labels=labels)
        self.assertEqual(reg.item(), 0.0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(reg, self.hidden)[0]).all())

    def test_historical_reduction_and_logging(self):
        batch = (self.text[:, :-1], self.labels, torch.ones_like(self.labels), None, None)
        ce = torch.tensor([0., 1., 2., 0.], requires_grad=True)
        reg = torch.tensor(0.25, requires_grad=True)
        for coef in (0., 10., 20.):
            with patch.object(train, "get_timers", return_value=Mock()), \
                 patch.object(train, "get_batch", return_value=batch), \
                 patch.object(train, "average_losses_across_data_parallel_group",
                              side_effect=torch.stack):
                total, reduce = train.forward_step(None, Mock(return_value=(ce, reg)), reg_coef=coef)
                loss, logs = reduce(total)
            self.assertEqual(loss.item(), 1.5 + coef * 0.25)
            self.assertEqual(logs["lm loss"].item(), 1.5)
            self.assertEqual(logs["reg loss"].item(), 0.25)
            self.assertTrue(all(not value.requires_grad for value in logs.values()))
            self.assertEqual(torch.autograd.grad(loss, reg)[0].item(), coef)


if __name__ == "__main__":
    unittest.main()
