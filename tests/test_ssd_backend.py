"""Independent numerical checks for the portable Mamba2 / SSD implementation.

The oracle is the token-by-token recurrence in upstream Mamba v2.2.2
``modules/mamba2.py::step``. It does not call the implementation's scan or
convolution helpers. These tests establish mathematical correctness, not the
speed or bitwise equivalence of the unavailable fused CUDA extension.
"""

import copy
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.ssd_backend import (TorchMamba2, apply_mamba222_backward_guard,
                               configure_mamba_precision, ssd_chunk_scan)


def naive_ssd_scan(x, dt, A, B, C, D=None):
    """Direct O(L) recurrence, with a separate state for every batch/head."""
    batch, length, heads, headdim = x.shape
    groups, states = B.shape[-2:]
    if heads % groups:
        raise ValueError("groups must divide heads")
    B_heads = B.repeat_interleave(heads // groups, dim=2)
    C_heads = C.repeat_interleave(heads // groups, dim=2)
    state = x.new_zeros(batch, heads, headdim, states)
    output = []
    for t in range(length):
        decay = (dt[:, t] * A[None, :]).exp()
        injection = torch.einsum("bh,bhp,bhn->bhpn", dt[:, t], x[:, t], B_heads[:, t])
        state = state * decay[:, :, None, None] + injection
        y = torch.einsum("bhpn,bhn->bhp", state, C_heads[:, t])
        if D is not None:
            y = y + D[None, :, None] * x[:, t]
        output.append(y)
    return torch.stack(output, dim=1)


def naive_mamba2(module, u, seq_idx=None):
    """Independent full-block oracle, including segment-reset causal conv.

    Only the SSD4Rec configuration is supported: d_ssm == d_inner, grouped
    B/C, per-head D and gated RMSNorm with norm_before_gate=False.
    """
    projected = F.linear(u, module.in_proj.weight, module.in_proj.bias)
    inner = module.d_inner
    groups = module.ngroups
    heads = module.nheads
    states = module.d_state
    head_dim = module.headdim
    z, xbc, raw_dt = torch.split(
        projected, [inner, inner + 2 * groups * states, heads], dim=-1
    )
    A = -module.A_log.float().exp()
    outputs = []
    for b in range(u.shape[0]):
        state = u.new_zeros(heads, head_dim, states)
        conv_history = []
        out_b = []
        for t in range(u.shape[1]):
            if t == 0 or (seq_idx is not None and seq_idx[b, t] != seq_idx[b, t - 1]):
                state = u.new_zeros(heads, head_dim, states)
                conv_history = []
            conv_history.append(xbc[b, t])
            conv = torch.zeros_like(xbc[b, t])
            for lag in range(min(module.d_conv, len(conv_history))):
                conv = conv + conv_history[-1 - lag] * module.conv1d.weight[:, 0, -1 - lag]
            if module.conv1d.bias is not None:
                conv = conv + module.conv1d.bias
            conv = F.silu(conv)
            x_t, B_t, C_t = torch.split(conv, [inner, groups * states, groups * states])
            x_t = x_t.reshape(heads, head_dim)
            B_t = B_t.reshape(groups, states).repeat_interleave(heads // groups, dim=0)
            C_t = C_t.reshape(groups, states).repeat_interleave(heads // groups, dim=0)
            dt = F.softplus(raw_dt[b, t] + module.dt_bias)
            state = state * (dt * A).exp()[:, None, None] + torch.einsum("h,hp,hn->hpn", dt, x_t, B_t)
            y = torch.einsum("hpn,hn->hp", state, C_t) + module.D[:, None] * x_t
            gated = y.flatten() * F.silu(z[b, t])
            gated_groups = gated.reshape(groups, inner // groups)
            normalized = gated_groups * (gated_groups.square().mean(-1, keepdim=True) + module.norm.eps).rsqrt()
            normalized = normalized.flatten() * module.norm.weight
            out_b.append(F.linear(normalized, module.out_proj.weight, module.out_proj.bias))
        outputs.append(torch.stack(out_b))
    return torch.stack(outputs)


class SSDScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_chunk_scan_matches_recurrence_and_gradients_at_boundaries(self):
        for length, chunk, groups in [(1, 4, 1), (3, 4, 2), (4, 4, 1), (5, 4, 2), (9, 4, 2)]:
            with self.subTest(length=length, chunk=chunk, groups=groups):
                torch.manual_seed(170 + length)
                raw = [torch.randn(2, length, 4, 2) * .2,
                       torch.rand(2, length, 4) * .15 + .02,
                       -torch.rand(4) - .1,
                       torch.randn(2, length, groups, 3) * .2,
                       torch.randn(2, length, groups, 3) * .2,
                       torch.randn(4)]
                actual_inputs = [v.clone().requires_grad_() for v in raw]
                oracle_inputs = [v.clone().requires_grad_() for v in raw]
                actual = ssd_chunk_scan(*actual_inputs, chunk_size=chunk)
                expected = naive_ssd_scan(*oracle_inputs)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                weight = torch.randn_like(actual)
                actual_grads = torch.autograd.grad((actual * weight).sum(), actual_inputs)
                expected_grads = torch.autograd.grad((expected * weight).sum(), oracle_inputs)
                for name, got, want in zip(["x", "dt", "A", "B", "C", "D"], actual_grads, expected_grads):
                    with self.subTest(gradient=name):
                        torch.testing.assert_close(got, want, atol=3e-6, rtol=5e-5)

    def test_scan_without_skip_D(self):
        torch.manual_seed(300)
        x = torch.randn(1, 7, 2, 3) * .2
        dt = torch.rand(1, 7, 2) * .2
        A = -torch.rand(2)
        B, C = [torch.randn(1, 7, 1, 4) * .2 for _ in range(2)]
        torch.testing.assert_close(ssd_chunk_scan(x, dt, A, B, C, chunk_size=4),
                                   naive_ssd_scan(x, dt, A, B, C), atol=2e-6, rtol=2e-5)


class Mamba2BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_module(self, groups=1):
        torch.manual_seed(41)
        return TorchMamba2(d_model=8, d_state=3, d_conv=3, expand=2,
                          headdim=4, ngroups=groups, chunk_size=4)

    def test_full_block_matches_independent_oracle_and_parameter_gradients(self):
        for groups in [1, 2]:
            with self.subTest(groups=groups):
                module = self.make_module(groups)
                oracle_module = copy.deepcopy(module)
                torch.manual_seed(52)
                inp = (torch.randn(1, 9, 8) * .3).requires_grad_()
                oracle_inp = inp.detach().clone().requires_grad_()
                seq = torch.tensor([[0, 1, 1, 1, 2, 2, 2, 2, 2]], dtype=torch.int32)
                actual = module(inp, seq_idx=seq)
                expected = naive_mamba2(oracle_module, oracle_inp, seq)
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=5e-5)
                weight = torch.randn_like(actual)
                (actual * weight).sum().backward()
                (expected * weight).sum().backward()
                torch.testing.assert_close(inp.grad, oracle_inp.grad, atol=1e-5, rtol=2e-4)
                oracle_params = dict(oracle_module.named_parameters())
                for name, parameter in module.named_parameters():
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(parameter.grad)
                        torch.testing.assert_close(parameter.grad, oracle_params[name].grad,
                                                   atol=2e-5, rtol=3e-4)

    def test_packing_separate_runs_and_cross_segment_gradients(self):
        module = self.make_module()
        torch.manual_seed(78)
        inputs = torch.randn(1, 10, 8, requires_grad=True)
        seq = torch.tensor([[0, 1, 1, 1, 2, 2, 2, 2, 2, 2]], dtype=torch.int32)
        actual = module(inputs, seq_idx=seq)
        separate = torch.cat([module(inputs[:, :1]), module(inputs[:, 1:4]), module(inputs[:, 4:])], dim=1)
        torch.testing.assert_close(actual, separate, atol=3e-6, rtol=5e-5)
        changed = inputs.detach().clone()
        changed[:, :4] += 100
        torch.testing.assert_close(module(changed, seq_idx=seq)[:, 4:], actual[:, 4:], atol=0, rtol=0)
        grad = torch.autograd.grad(actual[:, 4:].square().sum(), inputs)[0]
        self.assertEqual(torch.count_nonzero(grad[:, :4]).item(), 0)
        self.assertGreater(torch.count_nonzero(grad[:, 4:]).item(), 0)

    def test_batch_rows_are_independent(self):
        module = self.make_module()
        inputs = torch.randn(2, 5, 8)
        actual = module(inputs)
        separate = torch.cat([module(row[None]) for row in inputs], dim=0)
        torch.testing.assert_close(actual, separate, atol=3e-6, rtol=5e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable; portable GPU test not executed")
    def test_cuda_forward_and_backward_match_cpu_oracle(self):
        cpu = self.make_module()
        gpu = copy.deepcopy(cpu).cuda()
        x = torch.randn(1, 9, 8, requires_grad=True)
        x_gpu = x.detach().cuda().requires_grad_()
        seq = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
        want = naive_mamba2(cpu, x, seq)
        got = gpu(x_gpu, seq_idx=seq.cuda())
        torch.testing.assert_close(got.cpu(), want, atol=2e-5, rtol=5e-4)
        want.square().sum().backward()
        got.square().sum().backward()
        self.assertTrue(torch.isfinite(x_gpu.grad).all())
        torch.testing.assert_close(x_gpu.grad.cpu(), x.grad, atol=3e-5, rtol=1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable; fused Mamba2 parity not executed")
    def test_optional_fused_mamba2_parity(self):
        configure_mamba_precision("tf32x3")
        try:
            from mamba_ssm import Mamba2
        except (ImportError, OSError) as exc:
            self.skipTest(f"Official mamba_ssm/causal_conv1d extension unavailable: {exc}")
        guard = apply_mamba222_backward_guard()
        self.assertEqual(len(guard["configs_after"]), 6)
        self.assertEqual(apply_mamba222_backward_guard(), guard)
        # Exercise the planned configuration and both sides of a fused chunk
        # boundary in one batch, including histories shorter than d_conv.
        config = dict(d_model=64, d_state=64, d_conv=4, expand=2, headdim=16,
                      ngroups=1, chunk_size=256)
        torch.manual_seed(1042)
        portable = TorchMamba2(**config).cuda()
        fused = Mamba2(**config).cuda()
        fused.load_state_dict(portable.state_dict(), strict=True)
        lengths = [1, 2, 255, 256, 257]
        x = torch.randn(1, sum(lengths), 64, device="cuda", requires_grad=True)
        x_fused = x.detach().clone().requires_grad_()
        seq = torch.cat([torch.full((length,), i, dtype=torch.int32, device="cuda")
                         for i, length in enumerate(lengths)])[None, :]
        got, want = portable(x, seq_idx=seq), fused(x_fused, seq_idx=seq)
        torch.testing.assert_close(got, want, atol=5e-4, rtol=3e-3)
        with torch.no_grad():
            separate = torch.cat([fused(part) for part in x_fused.split(lengths, dim=1)], dim=1)
        torch.testing.assert_close(want, separate, atol=5e-4, rtol=3e-3)
        probe = torch.randn_like(got)
        (got * probe).sum().backward()
        (want * probe).sum().backward()
        torch.testing.assert_close(x.grad, x_fused.grad, atol=2e-3, rtol=2e-2)
        fused_params = dict(fused.named_parameters())
        self.assertEqual(set(dict(portable.named_parameters())), set(fused_params))
        for name, parameter in portable.named_parameters():
            with self.subTest(official_parameter_gradient=name):
                self.assertIsNotNone(parameter.grad)
                self.assertIsNotNone(fused_params[name].grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertTrue(torch.isfinite(fused_params[name].grad).all())
                torch.testing.assert_close(parameter.grad, fused_params[name].grad,
                                           atol=2e-3, rtol=2e-2)
        # A separate graph makes the isolation assertion independent of any
        # fused-kernel saved buffers consumed by the parity backward above.
        isolation_input = x.detach().clone().requires_grad_()
        isolation_output = fused(isolation_input, seq_idx=seq)
        isolated_grad = torch.autograd.grad(isolation_output[:, -lengths[-1]:].square().sum(),
                                            isolation_input)[0]
        self.assertEqual(torch.count_nonzero(isolated_grad[:, :-lengths[-1]]).item(), 0)
        self.assertGreater(torch.count_nonzero(isolated_grad[:, -lengths[-1]:]).item(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
