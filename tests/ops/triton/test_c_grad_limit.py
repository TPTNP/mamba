# Copyright (c) 2026, TPTNP.
"""CGradLimit: the gradient of C capped per token and group at so many times the median token's.

The forward pass must not move at all, a cap nothing reaches must leave the backward to the bit, and
a token whose read-out state . C cancels must no longer decide the layer's gradient.
"""
import copy
import unittest

import torch

from mamba_ssm.ops.triton.ssd_combined import CGradLimit


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    return None


class TheCap(unittest.TestCase):
    def _dC(self, batch=3, seqlen=50, ngroups=2, dstate=8):
        torch.manual_seed(0)
        return torch.randn(batch, seqlen, ngroups, dstate)

    def test_a_token_over_the_cap_is_scaled_whole_and_the_rest_left(self):
        dC = self._dC()
        dC[1, 7, 0] *= 1e6
        given = dC.clone()
        limit = CGradLimit(100.0)
        limit(dC)
        size = lambda x: torch.linalg.vector_norm(x, dim=-1)
        median = size(given)[..., 0].flatten().median()
        torch.testing.assert_close(size(dC)[1, 7, 0], 100.0 * median)
        torch.testing.assert_close(torch.nn.functional.cosine_similarity(dC[1, 7, 0], given[1, 7, 0], 0), torch.tensor(1.0))
        rest = torch.ones(dC.shape[:3], dtype=torch.bool)
        rest[1, 7, 0] = False
        self.assertTrue(torch.equal(dC[rest], given[rest]))
        read = limit.read()
        self.assertEqual(read["limited"], [1.0, 0.0])
        self.assertEqual(read["tokens"], [150.0, 150.0])
        self.assertGreater(read["before"][0], 1e3 * read["after"][0])
        self.assertEqual(read["before"][1], read["after"][1])
        self.assertEqual(read["calls"], 1)
        self.assertIsNone(limit.read(), "read once")

    def test_the_median_is_nanmedians_without_the_padding(self):
        for real in (1, 2, 49, 50):
            with self.subTest(real=real):
                dC = self._dC(batch=1, ngroups=1)
                dC[:, real:] = 0
                size = torch.linalg.vector_norm(dC, dim=-1)
                median = torch.where(size > 0, size, torch.nan).nanmedian()
                limit = CGradLimit(1.0)
                limit(dC)
                torch.testing.assert_close(torch.linalg.vector_norm(dC, dim=-1).max(), median)
                self.assertEqual(limit.read()["tokens"], [real])

    def test_a_mask_says_which_tokens_count(self):
        dC = self._dC(batch=1, ngroups=1)
        dC[:, 10:] *= 1e-6
        limit = CGradLimit(10.0)
        limit.mask = torch.arange(50)[None] < 10
        given = dC.clone()
        limit(dC)
        self.assertTrue(torch.equal(dC, given))
        limit.mask = None
        limit(dC)
        self.assertFalse(torch.equal(dC, given))

    def test_without_a_median_nothing_is_limited(self):
        dC = torch.zeros(2, 5, 1, 4)
        limit = CGradLimit()
        limit(dC)
        self.assertEqual(float(dC.abs().sum()), 0.0)
        self.assertEqual(limit.read()["unlimited"], [1.0])

    def test_an_idle_group_is_not_held_to_its_own_tiny_median(self):
        dC = self._dC()
        dC[:, :, 1] *= 1e-12
        dC[0, 0, 1] *= 1e6
        given = dC.clone()
        CGradLimit(100.0)(dC)
        self.assertTrue(torch.equal(dC, given))


@unittest.skipUnless(_accelerator() is not None, "Mamba2's Triton kernels run on a GPU")
class TheLayer(unittest.TestCase):
    def _run(self, times, fused=True, cancel=False):
        from mamba_ssm.modules.mamba2 import Mamba2
        device = _accelerator()
        torch.manual_seed(1)
        layer = Mamba2(128, d_state=16, headdim=32, ngroups=2, device=device, use_mem_eff_path=fused)
        layer.c_grad_limit = None if times is None else CGradLimit(times)
        x = torch.randn(2, 96, 128, device=device, requires_grad=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            y = layer(x)
        weight = torch.ones_like(y)
        if cancel:
            # One token's loss weighed as the norm's small denominator would weigh it
            weight[0, 40] = 1e6
        (y.float().square() * weight).sum().backward()
        return y.detach(), x.grad, {name: p.grad for name, p in layer.named_parameters()}, layer.c_grad_limit

    def test_a_cap_nothing_reaches_leaves_every_gradient(self):
        for fused in (True, False):
            with self.subTest(fused=fused):
                y, dx, grads, _ = self._run(None, fused)
                y1, dx1, grads1, limit = self._run(1e12, fused)
                self.assertTrue(torch.equal(y, y1))
                torch.testing.assert_close(dx1, dx)
                for name in grads:
                    torch.testing.assert_close(grads1[name], grads[name], msg=lambda m, n=name: f"{n}: {m}")
                self.assertEqual(limit.read()["limited"], [0.0, 0.0])

    def test_one_loud_token_is_limited_and_the_output_is_not_touched(self):
        for fused in (True, False):
            with self.subTest(fused=fused):
                y, _, _, _ = self._run(None, fused, cancel=True)
                y1, _, _, limit = self._run(20.0, fused, cancel=True)
                self.assertTrue(torch.equal(y, y1))
                read = limit.read()
                self.assertGreater(min(read["limited"]), 0)
                self.assertLess(read["after"][0], read["before"][0])

    def test_off_by_default_and_copied_with_the_layer(self):
        from mamba_ssm.modules.mamba2 import Mamba2
        layer = Mamba2(64, d_state=16, headdim=32, ngroups=2)
        self.assertIsNone(layer.c_grad_limit)
        layer.c_grad_limit = CGradLimit(5.0)
        self.assertEqual(copy.deepcopy(layer).c_grad_limit.times, 5.0)
        self.assertNotIn("c_grad_limit", layer.state_dict())


if __name__ == "__main__":
    unittest.main()
