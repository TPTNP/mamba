"""An extremely fast head must still forget after a large log-decay prefix."""
import math
import unittest

import torch

from mamba_ssm.ops.triton import ssd_combined as ssd


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"


@unittest.skipUnless(_device(), "requires Triton on CUDA or XPU")
class TestLogDecay(unittest.TestCase):
    def test_large_prefix_does_not_revive_previous_state(self):
        # At -352 * 2**25 the spacing in float32 is 1024. An unbounded
        # prefix loses the following -420 and -0.5, turning both decays into 1.
        for length in (32, 75):
            with self.subTest(length=length):
                device = _device()
                x = torch.zeros(1, length, 2, 32, device=device)
                x[:, :2, :, 0] = 1
                dt = torch.zeros(1, length, 2, device=device)
                dt[:, 0] = 352.
                dt[:, 1] = 420. / 2**25
                dt[:, 2] = 0.5 / 2**25
                A = torch.full((2,), -float(2**25), device=device)
                B = torch.zeros(1, length, 1, 32, device=device)
                B[..., 0] = 1
                C = B.clone()
                args = (x, dt, A, B, C)
                out, _, _, prefix, *_ = ssd._mamba_chunk_scan_combined_fwd(*args, 64, dt_softplus=False)
                self.assertEqual((prefix[0, 0, 0, 2] - prefix[0, 0, 0, 1]).item(), -0.5)
                expected = torch.tensor([352., 420. / 2**25, math.exp(-0.5) * 420. / 2**25], device=device)
                # Allow TF32 rounding in the scan matmul. The prefix check above is exact.
                torch.testing.assert_close(out[0, :3, 0, 0], expected, atol=1e-10, rtol=1e-3)

                dout = torch.zeros_like(out)
                dout[0, 1, 0, 0] = 1
                dx, ddt, dA, *_ = ssd._mamba_chunk_scan_combined_bwd(
                    dout, *args, out, 64, dt_softplus=False
                )
                # Only dt[1] * x[1] remains. Its direct derivative must survive.
                expected_dt = torch.zeros_like(dt)
                expected_dt[0, 1, 0] = 1
                torch.testing.assert_close(ddt, expected_dt)
                torch.testing.assert_close(dA, torch.zeros_like(dA))
                torch.testing.assert_close(dx[0, :2, 0, 0], dt[0, :2, 0] * expected_dt[0, :2, 0],
                                           atol=1e-10, rtol=1e-5)

    def test_backward_keeps_unsaturated_decay_and_direct_gradient(self):
        dt = torch.ones(1, 35, 2, device=_device())
        A = torch.tensor([-1.e8, -0.5], device=dt.device)
        ddA = torch.ones(1, 2, 1, 64, device=dt.device)
        ddt, dA, _ = ssd._chunk_cumsum_bwd(ddA, 2. * ddA, dt, A)
        torch.testing.assert_close(ddt, torch.tensor([2., 1.5], device=dt.device).expand_as(dt))
        torch.testing.assert_close(dA, torch.tensor([0., 35.], device=dt.device))

    def test_softplus_tail_keeps_dt_and_retention(self):
        device = _device()
        dt = torch.tensor([-25., -16.6875, -14., -11., -6., -4., -1., 0., 3., 21.],
                          device=device).view(1, 1, -1)
        A = torch.full((dt.shape[-1],), -3.15e7, device=device)
        prefix, effective = ssd._chunk_cumsum_fwd(dt, A, 32, dt_softplus=True)
        ref = torch.nn.functional.softplus(dt.double()).float().flatten()
        torch.testing.assert_close(effective[0, :, 0, 0], ref, atol=0., rtol=1e-6)
        torch.testing.assert_close(prefix[0, :, 0, 0], (ref * A).clamp_min(-104.0),
                                   atol=0., rtol=1e-6)

    def test_long_scan_with_fast_heads_matches_float64(self):
        # Heads from A = 1 to A = 3e7 over three chunks, dt from far below softplus's float32
        # underflow to several: the output and every gradient against the plain recurrence.
        device = _device()
        torch.manual_seed(0)
        b, l, h, d, fastest = 2, 700, 4, 64, 17.3
        raw = torch.randn(b, l, h, device=device) * 3 - 2
        raw[:, ::3] -= torch.linspace(0, fastest, h, device=device)
        A = -torch.exp(torch.linspace(0, fastest, h, device=device))
        x = torch.randn(b, l, h, 32, device=device)
        B, C = (torch.randn(b, l, 1, d, device=device) / 8 for _ in range(2))
        weight = torch.randn(b, l, h, 32, device=device)
        names = ("x", "dt", "A", "B", "C")
        given = [t.clone().requires_grad_() for t in (x, raw, A, B, C)]
        out = ssd.mamba_chunk_scan_combined(*given, 256, dt_softplus=True).view(b, l, h, 32)
        (out * weight).sum().backward()

        exact = [t.double().requires_grad_() for t in (x, raw, A, B, C)]
        xe, dt, Ae, Be, Ce = exact[0], torch.nn.functional.softplus(exact[1]), *exact[2:]
        state, rows = 0.0, []
        for t in range(l):
            keep, step = torch.exp(dt[:, t] * Ae)[..., None, None], dt[:, t][..., None, None]
            state = keep * state + step * xe[:, t][..., None] * Be[:, t][:, :, None]
            rows.append((state * Ce[:, t][:, :, None]).sum(-1))
        ref = torch.stack(rows, 1)
        (ref * weight.double()).sum().backward()

        def error(a, r):
            return ((a.double() - r).norm() / r.norm()).item()
        self.assertLess(error(out.detach(), ref.detach()), 0.01)
        for name, a, r in zip(names, given, exact):
            with self.subTest(gradient=name):
                self.assertLess(error(a.grad, r.grad), 0.01)
