"""Compare the optimized CUDA path with the trajectory-producing reference."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from cimsim import solve_ahc, solve_cac


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CudaSolverTest(unittest.TestCase):
    def test_followup_captures_reuse_the_prepared_stream(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        import threading
        from cimsim import _cuda

        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110
                or find_spec("cupy") is None):
            self.skipTest("RTX PRO 5000 with CuPy is required")
        matrix = load_instance("random_N1000_d010")[0]
        for solve, steps in ((solve_cac, 200), (solve_ahc, 10)):
            with self.subTest(solver=solve.__name__), patch.object(_cuda, "_local", threading.local()), \
                    patch.object(torch.cuda, "empty_cache", wraps=torch.cuda.empty_cache) as flush:
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    solve(matrix, device="cuda", batch_size=64, num_timesteps=steps, save_trajectories=False)
                    self.assertEqual(torch.cuda.current_stream(), stream)
                self.assertLessEqual(flush.call_count, 1)

    def test_short_cac_uses_torch_tensors_on_capture_stream(self):
        import builtins
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if (torch.__version__ != "2.8.0+cu128" or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110):
            self.skipTest("Requires the validated Torch CUDA compiler")
        original = builtins.__import__

        def torch_only(name, *args, **kwargs):
            if name == "cupy" or name.startswith("cupy.") or name == "torch.utils.cpp_extension":
                raise AssertionError(f"Unexpected compiler import: {name}")
            return original(name, *args, **kwargs)

        matrix = load_instance("random_N1000_d010")[0]
        stream = torch.cuda.Stream()
        with patch.object(_cuda, "_local", threading.local()), torch.cuda.stream(stream), \
                patch.object(builtins, "__import__", torch_only):
            for iteration in range(6):
                torch.manual_seed(2026)
                result = solve_cac(matrix, device="cuda", batch_size=64, num_timesteps=200,
                                   save_trajectories=False)
                current = (result.all_best_spins.tobytes(), result.all_best_energies.tobytes(),
                           torch.rand(8, device="cuda").cpu().numpy().tobytes())
                if iteration == 0:
                    expected = current
                self.assertEqual(current, expected)

    def test_cac_first_call_prepares_reuse(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110
                or find_spec("cupy") is None):
            self.skipTest("RTX PRO 5000 with CuPy is required")
        matrix = load_instance("random_N1000_d010")[0]
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        plan = _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, True, False, params, 200)
        plan.run_checked_cac(matrix, 200, stream)
        scores = plan.saturated_scores
        self.assertIsNotNone(scores)
        self.assertIsNotNone(scores.feature_matrix)
        with patch.object(plan, "_capture_saturated_cac", side_effect=AssertionError("late capture")), \
                patch.object(scores, "encode", side_effect=AssertionError("late feature setup")), \
                patch.object(plan.saturated_graph, "replay", wraps=plan.saturated_graph.replay) as replay:
            for _ in range(6):
                plan.run_checked_cac(matrix.copy(), 200, stream)
            self.assertTrue(replay.called)

    def test_compact_aligned_panels_handle_overflow(self):
        from importlib.util import find_spec
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110
                or find_spec("cupy") is None):
            self.skipTest("RTX PRO 5000 with CuPy is required")
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        plan = _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, False, False,
                           params, 200, True, align_sparse_columns=True)
        packets = plan.sparse._pack_args[1]
        self.assertLessEqual(packets.nbytes, 2 * 1024**2)
        from cimsim._sparse_cuda import _TextureProjection
        reference = torch.empty(4, 64, 1000, device=stream.device)
        full = _TextureProjection(plan.j, reference, plan.symmetric, plan.counts, plan.flips,
                                  plan.stable, plan.change)
        rng = np.random.default_rng(2301)
        for width in (256, 17, 96):
            matrix = torch.zeros(1000, 1000)
            matrix[:width, :5] = torch.from_numpy(rng.standard_normal((width, 5))).float()
            matrix[::2, 33] = -0.
            matrix[:100, 8] = 1.
            matrix[:61, 9:12] = 2. ** -149
            matrix[:, 999] = 2. ** -149
            plan.host_j.copy_(matrix)
            plan._prepare_matrix()
            plan.initial_x.uniform_(-.5, .5)
            plan.initial_x[4:8, :61] = -.125
            plan.initial_x[0, 33] = float("inf")
            plan.initialize()
            _cuda._coupling_partials[(4, 16, 4)](plan.state, plan.j, plan.field, 128, 1000, 32, 64, 16, 4)
            expected = plan.field.view(torch.int32).clone()
            plan.sparse.project_first(plan.initial_x, plan.state, plan.errors, plan.best_s, plan.best_e)
            torch.testing.assert_close(plan.field.view(torch.int32), expected, rtol=0, atol=0)
            plan.counts.zero_()
            plan.sparse.project()
            full.pack()
            full.x_columns.copy_(plan.sparse.x_columns)
            full.nonfinite.copy_(plan.sparse.nonfinite)
            full.project()
            torch.testing.assert_close(plan.field.view(torch.int32).view(8, 64, 1000)[:4],
                                       reference.view(torch.int32), rtol=0, atol=0)

    def test_sparse_ahc_initialization_reuses_device_buffers(self):
        from importlib.util import find_spec
        from cimsim import _cuda

        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        b = 64
        for n in (769, 1000):
            with self.subTest(spins=n):
                device = torch.device("cuda", torch.cuda.current_device())
                plan = _cuda._Loop(n, b, device, torch.cuda.current_stream().cuda_stream,
                                  False, False, (.05, .2, 1., .05, .07, .2, 0., 0.),
                                  200, True, align_sparse_columns=True)
                bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x7f800000,
                                     -8388608, 0x7fc01234, 0x3f800000], dtype=torch.int32, device=device)
                draws = bits.repeat(n * b // len(bits)).reshape(b, n).view(torch.float32)
                expected_spins = torch.where(draws > 0, 1., -1.)
                plan.initial_x.copy_(draws)
                plan.initialize(prepare_inputs=False)
                for value in (plan.state, plan.errors, plan.best_s, plan.best_e):
                    value.fill_(17.)

                def allocations():
                    return torch.cuda.memory_stats(device)["allocation.all.allocated"]

                before = allocations()
                plan.initialize(prepare_inputs=False)
                self.assertEqual(allocations(), before)
                torch.testing.assert_close(plan.x.view(torch.int32), draws.view(torch.int32), rtol=0, atol=0)
                torch.testing.assert_close(plan.sig, expected_spins, rtol=0, atol=0)
                torch.testing.assert_close(plan.errors, torch.ones_like(plan.errors))
                torch.testing.assert_close(plan.best_s, torch.zeros_like(plan.best_s))
                torch.testing.assert_close(plan.best_e, torch.full_like(plan.best_e, 1e20))

    def test_first_packed_projection_matches_both_dense_fields_bitwise(self):
        from importlib.util import find_spec
        from benchmark.instances import random_ising
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("RTX PRO 5000 with CuPy is required")
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        for n in (960, 961, 1000, 1024):
            plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False,
                               params, 200, True, align_sparse_columns=True)
            self.assertEqual(plan.sparse.packed_initial, n > 960)
            if n == 960:
                continue
            weights = torch.from_numpy(random_ising(n, .1, 572)).float()
            weights[:, ::13] = -0.
            weights[:, 1::13] = torch.tensor(1, dtype=torch.int32).view(torch.float32)
            weights[:, 2::13] = weights[:, 2::13].sign()
            weights[-2, 2] = float("nan")
            plan.host_j.copy_(weights)
            plan._prepare_matrix()
            torch.manual_seed(3719)
            plan.initial_x.uniform_(-5e-4, 5e-4)
            bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x7f800000,
                                 -8388608, 0x7fc01234, 0x3f800000], device="cuda", dtype=torch.int32)
            plan.initial_x[:8, -1] = bits.view(torch.float32)
            plan.initialize()
            grid = (4, (n + 63) // 64, 4)
            _cuda._coupling_partials[grid](plan.state, plan.j, plan.field, 128, n, 32, 64, 16, 4)
            buffers = (plan.state, plan.errors, plan.best_s, plan.best_e, plan.field)
            expected = [v.view(torch.int32).clone() for v in buffers]
            for v in buffers:
                v.fill_(17.)
            plan.sparse.project_first(plan.initial_x, plan.state, plan.errors, plan.best_s, plan.best_e)
            for value, reference in zip(buffers, expected):
                torch.testing.assert_close(value.view(torch.int32), reference, rtol=0, atol=0)
