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

    def test_seeded_results_and_no_scalar_readbacks(self):
        for solve in (solve_ahc, solve_cac):
            for b, n in [(1, 19), (10, 100), (64, 129)]:
                with self.subTest(solver=solve.__name__, batch=b):
                    rng = np.random.default_rng(33)
                    raw = rng.normal(0, 0.15, (n, n))
                    j = raw + raw.T
                    np.fill_diagonal(j, 0)
                    h = rng.normal(size=n)
                    kwargs = dict(device="cuda", batch_size=b, num_timesteps=3 if solve == solve_ahc else 59)
                    torch.manual_seed(10)
                    expected = solve(j, h, **kwargs)
                    torch.manual_seed(10)
                    with patch.object(torch.Tensor, "item", side_effect=AssertionError("per-trial sync")):
                        actual = solve(j, h, save_trajectories=False, **kwargs)
                    np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
                    np.testing.assert_allclose(actual.all_best_energies, expected.all_best_energies,
                                               rtol=2e-5, atol=2e-5)
                    self.assertIsNone(actual.spin_trajectories)
                    self.assertIsNone(actual.energy_evolution)

    def test_partial_products_keep_fp32_mantissa_and_cover_edges(self):
        from cimsim._cuda import _coupling_partials
        import triton

        b, n, parts = 33, 515, 8
        torch.manual_seed(55)
        state = torch.randn(2*b, n, device="cuda")
        # Neighboring products nearly cancel; TF32 truncation would erase the signal.
        matrix = torch.ones(n, n, device="cuda")
        matrix[1::2] += 2 ** -15
        state[:, 1:514:2] = -state[:, :514:2]
        state[:, -1] = 0
        partials = torch.empty(parts, 2*b, n, device="cuda")
        _coupling_partials[(triton.cdiv(2*b, 32), triton.cdiv(n, 64), parts)](
            state, matrix, partials, 2*b, n, 32, 64, 16, parts)
        expected = state.double() @ matrix.double()
        torch.testing.assert_close(partials.sum(0).double(), expected, rtol=0, atol=8e-6)

    def test_symmetric_couplings_preserve_both_fp32_rounding_orders(self):
        from cimsim._cuda import _symmetric_couplings

        rng = np.random.default_rng(105)
        special = np.array([0, 0x80000000, 1, 2, 3, 5, 0x80000001, 0x807fffff,
                            0x00800000, 0x7f7fffff, 0x7f800000, 0xff800000,
                            0x7f823456, 0x7fc23456], dtype=np.uint32)
        for n in (513, 1000, 1024):
            bits = rng.integers(0, 2**32, size=(n, n), dtype=np.uint32)
            # Exercise every ordered pair across two separate tiles.
            width = len(special)
            bits[:width, -width:] = special[:, None]
            bits[-width:, :width] = special[:, None]
            matrix = torch.as_tensor(bits.view(np.float32), device="cuda")
            expected = torch.add(matrix * .5, matrix.T, alpha=.5)
            actual = torch.full_like(matrix, 42)
            tiles = (n + 15) // 16
            _symmetric_couplings[(tiles * (tiles + 1) // 2,)](matrix, actual, n, 16)
            torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32),
                                       atol=0, rtol=0)

    def test_worker_projection_panels_refresh_raw_weights_and_keep_zero_padding(self):
        from cimsim import _cuda

        n = 999
        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("The packed worker path targets the 110-SM Blackwell device")
        params = (.05, .2, 1., .05, (.04, .07, .12, .20), .2, 0., 0.)
        plan = _cuda._ConcurrentAHC(n, 256, stream.device, stream.cuda_stream, False, params, 257)
        first = plan.workers[0][0]
        panel = first.projection_panel
        self.assertTrue(all(w.projection_panel is panel for w, _ in plan.workers))
        rng = np.random.default_rng(432)
        for _ in range(2):
            raw = rng.integers(0, 2**32, (n, n), dtype=np.uint32)
            raw[0, :4] = (0, 0x80000000, 1, 0xffc00123)
            first.host_j.copy_(torch.from_numpy(raw.view(np.float32)))
            first._prepare_matrix()
            bits = panel.view(torch.int32).reshape(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
            expected = torch.zeros_like(bits)
            expected[:n, :n].copy_(torch.from_numpy(raw.view(np.int32)))
            torch.testing.assert_close(bits, expected, rtol=0, atol=0)

    def test_smart_packed_weights_cover_full_projection_tiles(self):
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("The packed worker path targets the 110-SM Blackwell device")
        n = 1000
        params = (.05, .2, 1., .05, (.04, .07, .12, .20), .2, 0., 0.)
        plan = _cuda._ConcurrentAHC(n, 256, stream.device, stream.cuda_stream, False, params, 257)
        worker = plan.workers[0][0]
        self.assertEqual(worker.panel_shape, (32, 256))
        self.assertEqual(worker.projection_panel.numel(), 1024**2)
        plan.host_j.copy_(torch.randn(n, n))
        worker._prepare_matrix()
        panel = worker.projection_panel.view(32, 4, 32, 256).transpose(1, 2).reshape(1024, 1024)
        expected = torch.zeros_like(panel)
        expected[:n, :n].copy_(plan.host_j)
        torch.testing.assert_close(panel, expected, rtol=0, atol=0)

    def test_worker_panel_selection_preserves_aligned_matrix_performance(self):
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("The packed worker path targets the 110-SM Blackwell device")
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        for n, expected in ((896, False), (897, True), (928, False), (960, False),
                            (968, True), (1000, True), (1024, False), (1025, False)):
            with self.subTest(n=n):
                outputs = (torch.empty(64, n, pin_memory=True), torch.empty(64, pin_memory=True))
                worker = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False,
                                     params, 257, group_outputs=outputs)
                self.assertEqual(worker.projection_panel is not None, expected)

    def test_flip_energy_includes_edges_and_asymmetric_couplings(self):
        from cimsim._cuda import _project_delta
        import triton

        batch, n, parts = 33, 515, 8
        torch.manual_seed(244)
        matrix = torch.randn(n, n, device="cuda")
        state = torch.randn(batch, n, device="cuda")
        before = torch.where(state > 0, 1., -1.)
        after = before.clone()
        after[1, -1] *= -1
        after[2] *= -1
        after[3, ::2] *= -1
        after[4, :12] *= -1
        same = before == after
        same = torch.where(same.sum(1, keepdim=True) < n / 2, ~same, same)
        stable = torch.where(same, after, 0.)
        counts = (~same).sum(1).int()
        flips = torch.zeros((batch, n), device="cuda", dtype=torch.int32)
        for row in range(batch):
            indices = torch.where(~same[row])[0]
            flips[row, :len(indices)] = ((indices + 1) * after[row, indices]).int()
        blocks = triton.cdiv(n, 256)
        partials = torch.empty(parts, batch, n, device="cuda")
        change = torch.empty(batch, blocks, device="cuda")
        programs = triton.cdiv(batch, 32) * triton.cdiv(n, 64) * parts + batch * blocks
        _project_delta[(programs,)](state, matrix, 0.5 * matrix + 0.5 * matrix.T,
                                    stable, flips, counts, partials, change,
                                    n, batch, parts, 64, 32, 16, 256)
        reference = lambda spins: ((spins.double() @ matrix.double()) * spins).sum(1)
        torch.testing.assert_close(4 * change.double().sum(1), reference(after) - reference(before),
                                   rtol=2e-5, atol=0.001)
        torch.testing.assert_close(partials.double().sum(0), state.double() @ matrix.double(),
                                   rtol=1e-5, atol=5e-5)

    def test_worker_flip_list_preserves_signed_column_order_after_inversion(self):
        import triton
        from cimsim._cuda import _advance

        n = 1001
        changes = [0, 1, 2, 3, 7, 8, 9, 32, n // 2, n // 2 + 1, n - 2, n - 1, n]
        b = len(changes)
        torch.manual_seed(307)
        old = torch.randint(0, 2, (b, n), device="cuda").float() * 2 - 1
        new = old.clone()
        for row, count in enumerate(changes):
            # The last partial word contains the sole flip (or the sole survivor).
            indices = torch.cat((torch.tensor([n - 1], device="cuda"), torch.randperm(n - 1, device="cuda")))
            if count == n - 1:
                indices = indices.roll(-1)
            new[row, indices[:count]] *= -1
        state = torch.cat((old, old))
        field = torch.zeros(8, 2*b, n, device="cuda")
        field[0, :b] = new - old
        stable = torch.empty_like(old)
        counts = torch.empty(b, dtype=torch.int32, device="cuda")
        flips = torch.full((b, n), -9999, dtype=torch.int32, device="cuda")
        best = torch.full((b,), 1e20, device="cuda")
        quadratic = torch.zeros(2, b, device="cuda")
        _advance[(b,)](state, field, torch.ones_like(old), torch.empty_like(old), best,
                        None, None, None, stable, counts, quadratic, flips, n, b,
                        False, False, 8, False, True, 1., 1., 0., 0., 1., .2, 0., 0.,
                        triton.next_power_of_2(n), WORKER_FLIPS=True, num_warps=8, enable_fp_fusion=False)
        torch.testing.assert_close(state[b:], new, rtol=0, atol=0)
        for row, count in enumerate(changes):
            flip = (old[row] != new[row]) if count <= n // 2 else (old[row] == new[row])
            columns = torch.where(flip)[0]
            self.assertEqual(int(counts[row]), len(columns))
            expected = ((columns + 1) * new[row, columns]).int()
            torch.testing.assert_close(flips[row, :len(columns)], expected, rtol=0, atol=0)
            self.assertTrue(bool((flips[row, len(columns):] == -9999).all()))
            torch.testing.assert_close(stable[row], torch.where(flip, 0., new[row]), rtol=0, atol=0)

    def test_wide_worker_scores_preserve_each_256_column_partial(self):
        import triton
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell SM 120 is required")
        torch.manual_seed(105)
        counts = torch.tensor([0, 1, 2, 7, 8, 9, 23, 97], device="cuda", dtype=torch.int32)
        b = len(counts)
        for n, expected_width in ((769, 256), (896, 512), (999, 256), (1000, 512), (1024, 512)):
            stream = torch.cuda.current_stream()
            params = (.05, .2, 1., .05, .07, .2, 0., 0.)
            outputs = (torch.empty(64, n, pin_memory=True), torch.empty(64, pin_memory=True))
            worker = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False, params, 257,
                                 group_outputs=outputs)
            self.assertEqual(worker.score_width, expected_width)
            matrix = torch.randn(n, n, device="cuda")
            stable = torch.randint(-1, 2, (b, n), device="cuda").float()
            flips = torch.arange(1, n+1, device="cuda", dtype=torch.int32).repeat(b, 1)
            flips[:, 1::2].neg_()
            results = []
            for width in (256, worker.score_width):
                changes = torch.full((b, triton.cdiv(n, 256)), float("nan"), device="cuda")
                _cuda._project_delta[(b * triton.cdiv(n, width),)](
                    stable, matrix, matrix, stable, flips, counts, stable, changes,
                    n, b, 8, 64, 64, 16, width, SCORE_ONLY=True)
                results.append(changes.view(torch.int32))
            torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_worker_scores_small_flip_sets_without_materializing_stable_spins(self):
        import triton
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell SM 120 is required")
        n, b = 1000, 64
        stream = torch.cuda.current_stream()
        outputs = (torch.empty(b, n, pin_memory=True), torch.empty(b, pin_memory=True))
        worker = _cuda._Loop(n, b, stream.device, stream.cuda_stream, False, False,
                             (1., 1., 0., 0., 0., .2, 0., 0.), 257, group_outputs=outputs)
        torch.manual_seed(267)
        worker.j.normal_()
        worker.symmetric.copy_(torch.add(worker.j * .5, worker.j.T, alpha=.5))
        worker.errors.fill_(1.)
        worker.best_e.fill_(1e20)
        new = 2 * torch.randint(2, (b, n), device="cuda").float() - 1
        worker.x.copy_(new)
        sizes = torch.tensor([0, 1, 2, 3, n-3, n-2, n-1, n], device="cuda").repeat(b // 8)
        changed = torch.arange(n, device="cuda")[None, :] >= n - sizes[:, None]
        worker.sig.copy_(torch.where(changed, -new, new))
        worker.stable.fill_(42.)
        worker.step(0)
        flip = changed ^ (sizes > n // 2)[:, None]
        materialized = torch.where(flip, 0., new)
        small = torch.minimum(sizes, n - sizes) <= 2
        self.assertTrue(bool((worker.stable[small] == 42.).all()))
        torch.testing.assert_close(worker.stable[~small], materialized[~small], rtol=0, atol=0)
        reference = torch.empty_like(worker.change)
        _cuda._project_delta[(b * triton.cdiv(n, 256),)](
            worker.state, worker.j, worker.symmetric, materialized, worker.flips, worker.counts,
            worker.field, reference, n, b, 8, 64, 64, 16, 256, SCORE_ONLY=True)
        worker.step(1)
        torch.testing.assert_close(worker.change.view(torch.int32), reference.view(torch.int32),
                                   rtol=0, atol=0)
