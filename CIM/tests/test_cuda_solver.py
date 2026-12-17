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

    def test_two_flip_scores_preserve_fp32_cancellation_at_tile_edges(self):
        from cimsim import _cuda

        n, batch = 1000, 32
        gen = torch.Generator(device="cuda").manual_seed(361)
        signs = torch.randint(2, (batch, n), device="cuda", generator=gen).float() * 2 - 1
        materialized = signs.clone()
        flips = torch.zeros((batch, n), dtype=torch.int32, device="cuda")
        for row in range(batch):
            left = (0, 254, 255, 510)[row % 4]
            right = (256, 511, 512, 999)[row % 4]
            for col in (left, right):
                flips[row, int(col == right)] = (col + 1) * signs[row, col]
                materialized[row, col] = 0.
        bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x007fffff,
                             0x00800000, 0x3f800001, -1082130431], device="cuda")
        palette = bits.int().view(torch.float32)
        weights = palette[torch.randint(len(palette), (n, n), device="cuda", generator=gen)]
        state = torch.cat((torch.zeros_like(signs), signs))
        counts = torch.full((batch,), 2, device="cuda", dtype=torch.int32)
        results = []
        for direct in (0, 2):
            stable = torch.full_like(signs, float("nan")) if direct else materialized
            change = torch.empty((batch, 4), device="cuda")
            _cuda._project_delta[(2 * batch,)](
                state, weights, weights, stable, flips, counts, state, change,
                n, batch, 8, 64, 32, 16, 512, SCORE_ONLY=True, DIRECT_FLIPS=direct)
            results.append(change.view(torch.int32))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_short_cac_wide_scores_skip_rows_above_the_flip_limit(self):
        import triton
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell SM 120 is required")
        n, b = 1000, 64
        params = (.05, -19., 1., .25, .00011, 3., 3., 10.)
        plan = _cuda._Loop(n, b, stream.device, stream.cuda_stream, True, False, params, 200)
        self.assertEqual(plan.score_width, 512)
        torch.manual_seed(379)
        matrix = torch.randn(n, n, device="cuda")
        stable = torch.randint(-1, 2, (b, n), device="cuda").float()
        flips = torch.arange(1, n + 1, device="cuda", dtype=torch.int32).repeat(b, 1)
        flips[:, 1::2].neg_()
        counts = torch.tensor([0, 1, 8, 9, 31, 32, 33, 97], device="cuda", dtype=torch.int32).repeat(8)
        outputs = []
        for width in (256, plan.score_width):
            changes = torch.full((b, triton.cdiv(n, 256)), float("nan"), device="cuda")
            _cuda._project_delta[(b * triton.cdiv(n, width),)](
                stable, matrix, matrix, stable, flips, counts, stable, changes,
                n, b, 8, 64, 32, 16, width, DELTA_LIMIT=32, SCORE_ONLY=True)
            outputs.append(changes.view(torch.int32))
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        self.assertTrue(bool((outputs[1][counts > 32] == 0).all()))

    def test_cached_graph_reads_new_inputs_and_returns_independent_results(self):
        rng = np.random.default_rng(8)
        n = 67
        j = rng.normal(size=(n, n)).astype(np.float32)
        j += j.T.copy()
        previous = None
        for sign in (1, -1):
            j *= sign
            h = rng.normal(size=n)
            kwargs = dict(batch_size=2, device="cuda", num_timesteps=307)
            torch.manual_seed(19)
            expected = solve_cac(j, h, **kwargs)
            torch.manual_seed(19)
            result = solve_cac(j, h, save_trajectories=False, **kwargs)
            np.testing.assert_array_equal(result.all_best_spins, expected.all_best_spins)
            if previous is not None:
                np.testing.assert_array_equal(previous.all_best_spins, saved)
            previous, saved = result, result.all_best_spins.copy()

    def test_zero_amplitude_terminal_state_matches_the_last_scored_step(self):
        from cimsim import _cuda

        n, batch = 64, 4
        # With a zero pump multiplier and no feedback x rounds to zero rapidly.
        j = np.zeros((n, n), dtype=np.float32)
        h = -np.ones(n, dtype=np.float32)
        opts = dict(batch_size=batch, device="cuda", r=-19., beta=0., mu=0.)
        torch.manual_seed(301)
        reference = solve_cac(j, h, num_timesteps=200, **opts)
        self.assertTrue(np.all(reference.all_best_spins == -1))
        torch.manual_seed(301)
        with patch.object(_cuda._Loop, "zero_terminal", autospec=True,
                          side_effect=_cuda._Loop.zero_terminal) as check:
            optimized = solve_cac(j, h, num_timesteps=200, save_trajectories=False, **opts)
        self.assertEqual(check.call_count, 1)
        np.testing.assert_array_equal(optimized.all_best_spins, reference.all_best_spins)
        np.testing.assert_array_equal(optimized.all_best_energies, reference.all_best_energies)

    def test_checked_cac_packs_raw_weights_for_unaligned_projection_columns(self):
        from cimsim import _cuda

        stream = torch.cuda.Stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("Requires the 110-SM Blackwell projection")
        with torch.cuda.stream(stream):
            for n in (960, 971, 1000):
                plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, True, False,
                                  (.05, -19., 1., .25, .00011, 3., 3., 10.), 200)
                if n == 960:
                    self.assertIsNone(plan.projection_panel)
                    continue
                with self.subTest(spins=n):
                    self.assertIsNotNone(plan.projection_panel)
                    height, width = 32, 64
                    rows = ((n + 127) // 128) * 128
                    cols = ((n + width - 1) // width) * width
                    plan.initial_x.zero_()
                    for seed in (39, 78):
                        generator = torch.Generator(device=stream.device).manual_seed(seed)
                        plan.j.normal_(generator=generator)
                        bits = plan.j.view(torch.int32)
                        bits[0, -1] = -2147483648
                        bits[-1, 0] = 0x7fc01234
                        bits[-7, -3] = 1
                        plan._initialize_checked_cac()
                        packed = plan.projection_panel.view(torch.int32)
                        logical = packed.reshape(rows // height, cols // width, height, width)
                        logical = logical.permute(0, 2, 1, 3).reshape(rows, cols)
                        expected = torch.zeros_like(logical)
                        expected[:n, :n].copy_(bits)
                        torch.testing.assert_close(logical, expected, atol=0, rtol=0)

    def test_checked_cac_initializes_into_existing_device_buffers(self):
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The checked CAC path targets compute capability 12.0")
        stream = torch.cuda.current_stream()
        for n, has_h in ((1000, False), (971, True)):
            with self.subTest(spins=n, external_field=has_h):
                plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, True, has_h,
                                  (.05, -20., 1., .25, .00011, 3., 3., 10.), 200)
                self.assertTrue(plan.check_cac_matrix)
                plan.j.uniform_(-1., 1.)
                plan.host_h.copy_(torch.linspace(-.1, .1, n))
                plan.initialize()
                torch.manual_seed(457)
                draws = torch.empty_like(plan.x).uniform_(-5e-4, 5e-4)
                next_draw = torch.rand(8, device=stream.device)
                spins = torch.where(draws > 0., 1., -1.)
                energies = -.5 * ((spins @ plan.j) * spins).sum(1)
                if has_h:
                    energies -= spins @ plan.h
                for tensor in (plan.state, plan.errors, plan.best_s, plan.best_e, plan.control, plan.initial_x):
                    tensor.fill_(17.)
                torch.manual_seed(457)
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                plan.initialize()
                self.assertEqual(torch.cuda.memory_stats()["allocation.all.allocated"], before)
                for result, expected in ((plan.x, draws), (plan.initial_x, draws), (plan.sig, spins),
                                         (plan.best_s, spins), (plan.best_e, energies),
                                         (plan.errors, torch.ones_like(draws)),
                                         (plan.control[0], torch.zeros_like(energies)),
                                         (plan.control[1], torch.full_like(energies, 3.)),
                                         (torch.rand(8, device=stream.device), next_draw)):
                    torch.testing.assert_close(result.view(torch.int32), expected.view(torch.int32),
                                               rtol=0, atol=0)

    def test_short_cac_reuses_verified_matrix_and_recovers_from_interior_edit(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The checked matrix path targets compute capability 12.0")
        matrix, _ = load_instance("random_N1000_d010")
        changed = matrix.copy()
        changed[500, 501] += 35.
        changed_again = changed.copy()
        changed_again[500, 501] -= 17.
        distant_edit = changed_again.copy()
        distant_edit[721, 90] += 13.
        field = np.linspace(-.03, .03, len(matrix))

        def solve_once(j, seed):
            torch.manual_seed(seed)
            result = solve_cac(j, h=field, device="cuda", batch_size=64, num_timesteps=200,
                               save_trajectories=False)
            return result, torch.rand(8, device="cuda")

        with patch.object(_cuda, "_local", threading.local()):
            cases = ((matrix, 18), (changed, 19), (changed_again, 20), (distant_edit, 21))
            expected = [solve_once(j, seed) for j, seed in cases]
        with patch.object(_cuda, "_local", threading.local()):
            captures = []
            begin = torch.cuda.CUDAGraph.capture_begin

            def count_capture(graph, *args, **kwargs):
                captures.append(graph)
                return begin(graph, *args, **kwargs)

            with patch.object(torch.cuda.CUDAGraph, "capture_begin", count_capture):
                for i in range(6):
                    solve_once(matrix, 30 + i)
            self.assertEqual(len(captures), 2)
            uploads = []
            copy = torch.Tensor.copy_

            def record(dest, source, *args, **kwargs):
                if (dest.is_cuda and not source.is_cuda and tuple(dest.shape) == matrix.shape
                        and source.shape == dest.shape):
                    uploads.append(dest.data_ptr())
                return copy(dest, source, *args, **kwargs)

            with patch.object(torch.Tensor, "copy_", record):
                matched = solve_once(matrix.copy(), 18)
                self.assertEqual(uploads, [])
                eager_ticks = []
                step = _cuda._Loop.step

                def count_step(plan, tick=0, **kwargs):
                    eager_ticks.append(tick)
                    return step(plan, tick, **kwargs)

                with patch.object(_cuda._Loop, "step", count_step):
                    recovered = solve_once(changed, 19)
                self.assertEqual(len(uploads), 1)
                self.assertLessEqual(len(eager_ticks), 2)
                for i in range(15):
                    solve_once(changed, 50 + i)
                uploads.clear()
                eager_ticks.clear()
                with patch.object(_cuda._Loop, "step", count_step):
                    known_edit = solve_once(changed_again, 20)
                self.assertEqual(len(uploads), 1)
                self.assertEqual(eager_ticks, [])
                for i in range(15):
                    solve_once(changed_again, 70 + i)
                uploads.clear()
                missed_edit = solve_once(distant_edit, 21)
                self.assertEqual(len(uploads), 1)
        for (result, draw), (reference, reference_draw) in zip((matched, recovered, known_edit, missed_edit), expected):
            np.testing.assert_array_equal(result.all_best_spins, reference.all_best_spins)
            np.testing.assert_array_equal(result.all_best_energies, reference.all_best_energies)
            torch.testing.assert_close(draw, reference_draw, rtol=0, atol=0)

    def test_short_cac_defers_full_snapshot_until_reuse_is_possible(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The checked matrix path targets compute capability 12.0")
        matrix, _ = load_instance("random_N1000_d010")
        plans = []
        run = _cuda._Loop.run_checked_cac

        def observe(plan, *args):
            plans.append(plan)
            return run(plan, *args)

        with patch.object(_cuda, "_local", threading.local()), patch.object(
                _cuda._Loop, "run_checked_cac", observe), patch.object(
                _cuda, "_first_changed_block", wraps=_cuda._first_changed_block) as compare:
            for k in range(4):
                matrix[0, 1] = k + 1.
                for _ in range(2):
                    solve_cac(matrix, device="cuda", batch_size=64, num_timesteps=200,
                              save_trajectories=False)
                self.assertIsNone(plans[-1].snapshot)
            self.assertEqual(compare.call_count, 0)
            for _ in range(6):
                solve_cac(matrix, device="cuda", batch_size=64, num_timesteps=200,
                          save_trajectories=False)
            self.assertGreater(compare.call_count, 0)

    def test_short_cac_waits_for_exact_match_on_moving_interior_edits(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The checked matrix path targets compute capability 12.0")
        matrix, _ = load_instance("random_N1000_d010")
        kwargs = dict(device="cuda", batch_size=64, num_timesteps=200, save_trajectories=False)
        with patch.object(_cuda, "_local", threading.local()):
            solve_cac(matrix, **kwargs)
            with patch.object(_cuda._Loop, "step", autospec=True, side_effect=_cuda._Loop.step) as step:
                for row in range(100, 120):
                    matrix[row, 500] += 1.
                    solve_cac(matrix, **kwargs)
            step.assert_not_called()

    def test_terminal_cac_waits_again_only_when_it_queues_the_suffix(self):
        from cimsim import _cuda

        stream = torch.cuda.Stream()
        synchronize = torch.cuda.Stream.synchronize
        probe = _cuda._Loop.zero_terminal
        for n, batch in ((67, 3), (1000, 64)):
            for terminal, rate, beta in ((True, -19., 0.), (False, -15., 1.)):
                with self.subTest(n=n, terminal=terminal), torch.cuda.stream(stream):
                    matrix = 23. * np.eye(n, dtype=np.float32)
                    opts = dict(device="cuda", batch_size=batch, num_timesteps=200,
                                r=rate, beta=beta, mu=0., save_trajectories=False)
                    torch.manual_seed(761)
                    expected = solve_cac(matrix, **opts)
                    expected_draw = torch.rand(8, device=stream.device)
                    waits, probes = [], []

                    def wait(caller):
                        if caller.cuda_stream == stream.cuda_stream:
                            waits.append(True)
                        return synchronize(caller)

                    def observe(plan):
                        result = probe(plan)
                        probes.append(result)
                        return result

                    torch.manual_seed(761)
                    with patch.object(torch.cuda.Stream, "synchronize", wait), patch.object(
                            _cuda._Loop, "zero_terminal", observe):
                        actual = solve_cac(matrix, **opts)
                    self.assertEqual(probes, [terminal])
                    self.assertEqual(len(waits), 1 if terminal else 2)
                    np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
                    np.testing.assert_array_equal(actual.all_best_energies, expected.all_best_energies)
                    torch.testing.assert_close(torch.rand(8, device=stream.device), expected_draw,
                                               rtol=0, atol=0)

    def test_terminal_probe_uses_captured_prefix_and_continues_active_rows(self):
        from cimsim import _cuda

        n, batch = 67, 3
        matrix = np.eye(n, dtype=np.float32) * 23.
        opts = dict(batch_size=batch, device="cuda", num_timesteps=200, r=-15., beta=1.)
        torch.manual_seed(41)
        expected = solve_cac(matrix, **opts)
        torch.manual_seed(41)
        observed = []
        probe = _cuda._Loop.zero_terminal

        def record(plan):
            self.assertTrue(hasattr(plan, "prefix_graph"))
            observed.append(probe(plan))
            return observed[-1]

        with patch.object(_cuda._Loop, "zero_terminal", record):
            actual = solve_cac(matrix, save_trajectories=False, **opts)
        self.assertEqual(observed, [False])
        np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
        np.testing.assert_array_equal(actual.all_best_energies, expected.all_best_energies)


    def test_contracting_thousand_spin_case_scores_by_step_57(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        matrix, _ = load_instance("random_N1000_d010")
        ticks = torch.zeros((), dtype=torch.int32, device="cuda")
        initialize = _cuda._Loop.initialize
        step = _cuda._Loop.step

        def reset(plan):
            initialize(plan)
            ticks.zero_()

        def count(plan, tick=0):
            step(plan, tick)
            ticks.add_(1)

        torch.manual_seed(2026)
        with patch.object(_cuda, "_local", threading.local()), \
             patch.object(_cuda._Loop, "initialize", reset), patch.object(_cuda._Loop, "step", count):
            result = solve_cac(matrix, batch_size=64, num_timesteps=200, device="cuda",
                               save_trajectories=False)
        self.assertLessEqual(int(ticks), 57)
        spins = result.all_best_spins.astype(np.float64)
        np.testing.assert_allclose(result.all_best_energies, -.5 * ((spins @ matrix) * spins).sum(1),
                                   rtol=2e-5, atol=.005)

    def test_small_native_fp32_energy_increments_survive_a_large_quadratic_form(self):
        from cimsim._cuda import _advance

        n, batch, parts = 512, 1, 8
        state = torch.ones(2, n, device="cuda")
        fields = torch.zeros(parts, 2, n, device="cuda")
        errors = torch.zeros(1, n, device="cuda")
        best = state[:1].clone()
        energy = torch.full((1,), float("inf"), device="cuda")
        change = torch.tensor([[0.25, 0.]], device="cuda")
        quadratic = torch.tensor([[float(2**24)], [0.]], device="cuda")
        counts = torch.zeros(1, dtype=torch.int32, device="cuda")
        flips = torch.zeros(1, n, dtype=torch.int32, device="cuda")
        stable = torch.empty_like(errors)
        for _ in range(4):
            _advance[(1,)](state, fields, errors, best, energy, None, None, change,
                           stable, counts, quadratic, flips, n, batch, False, False, parts,
                           True, True, 0.05, 1., 0., 0., 0., 0., 0., 0., n,
                           num_warps=8, enable_fp_fusion=False)
        self.assertEqual(float(quadratic[0, 0]), 2**24 + 4)

    def test_same_seed_repeats_identical_large_batch_trajectories(self):
        from benchmark.instances import load_instance

        matrix, _ = load_instance("random_N1000_d010")
        for solve, steps in ((solve_ahc, 100), (solve_cac, 200)):
            with self.subTest(solver=solve.__name__):
                options = dict(device="cuda", batch_size=64, num_timesteps=steps,
                               save_trajectories=False)
                torch.manual_seed(2026)
                previous = solve(matrix, **options)
                for _ in range(8):
                    torch.manual_seed(2026)
                    actual = solve(matrix, **options)
                    np.testing.assert_array_equal(actual.all_best_spins, previous.all_best_spins)
                    np.testing.assert_array_equal(actual.all_best_energies, previous.all_best_energies)

    def test_smart_batches_ahc_settings_and_preserves_seeded_results(self):
        from cimsim import _cuda, solve
        from cimsim.solver import _AHC_EPS_GRID

        rng = np.random.default_rng(2026)
        n, batch = 515, 37
        matrix = rng.normal(size=(n, n))
        h = rng.uniform(-1., 1., n)
        opts = dict(device="cuda", batch_size=batch, num_timesteps=15)
        torch.manual_seed(391)
        expected = [solve_ahc(matrix, h, eps=eps, save_trajectories=False, **opts)
                    for eps in _AHC_EPS_GRID]
        next_draw = torch.rand(8, device="cuda")
        torch.manual_seed(391)
        with patch.object(_cuda, "constant_solve", wraps=_cuda.constant_solve) as launches:
            actual = solve(matrix, h, algorithm="ahc", **opts)
        self.assertEqual(launches.call_count, 1)
        torch.testing.assert_close(torch.rand(8, device="cuda"), next_draw, atol=0, rtol=0)
        np.testing.assert_array_equal(actual.all_best_spins,
                                      np.concatenate([r.all_best_spins for r in expected]))
        np.testing.assert_array_equal(actual.all_best_energies,
                                      np.concatenate([r.all_best_energies for r in expected]))

    def test_cac_projects_only_tiles_containing_many_flips(self):
        import triton
        from cimsim._cuda import _project_delta

        batch, n, parts, limit = 37, 515, 8, 32
        torch.manual_seed(92)
        state = torch.randn(2 * batch, n, device="cuda")
        after = state[batch:].sign()
        state[batch:] = after
        before = after.clone()
        before[0, :limit] *= -1
        before[-1, :limit + 1] *= -1
        matrix = torch.randn(n, n, device="cuda")
        flips = torch.zeros(batch, n, device="cuda", dtype=torch.int32)
        stable = torch.where(before == after, after, 0.)
        counts = (before != after).sum(1).int()
        for row in (0, batch - 1):
            loc = torch.where(before[row] != after[row])[0]
            flips[row, :len(loc)] = ((loc + 1) * after[row, loc]).int()
        field = torch.full((parts, 2 * batch, n), float("nan"), device="cuda")
        tiles = triton.cdiv(n, 256)
        change = torch.empty(batch, tiles, device="cuda")
        programs = 2 * triton.cdiv(batch, 32) * triton.cdiv(n, 64) * parts + batch * tiles
        _project_delta[(programs,)](state, matrix, (matrix + matrix.T) * .5,
                                    stable, flips, counts, field, change, n, batch, parts,
                                    64, 32, 16, 256, DELTA_LIMIT=limit)
        expected = state.double() @ matrix.double()
        sums = field.double().sum(0)
        torch.testing.assert_close(sums[:batch], expected[:batch], rtol=1e-5, atol=5e-5)
        self.assertTrue(torch.isnan(sums[batch:batch + 32]).all())
        torch.testing.assert_close(sums[batch + 32:], expected[batch + 32:], rtol=1e-5, atol=5e-5)
        q = lambda spins: ((spins.double() @ matrix.double()) * spins).sum(1)
        torch.testing.assert_close(4 * change[:-1].double().sum(1), (q(after) - q(before))[:-1],
                                   rtol=2e-5, atol=.001)
        self.assertEqual(float(change[-1].abs().sum()), 0.)

    def test_short_ahc_scores_the_last_state_without_projecting_its_amplitude(self):
        import threading
        import triton
        from cimsim import _cuda

        batch, n = 37, 515
        rng = np.random.default_rng(91)
        j = rng.normal(0, .4, size=(n, n))
        h = rng.normal(size=n)
        options = dict(device="cuda", batch_size=batch, dt=.25, num_timesteps=1)
        torch.manual_seed(418)
        expected = solve_ahc(j, h, **options)
        self.assertTrue(np.any(expected.energy_evolution[:, -1] <
                               expected.energy_evolution[:, :-1].min(axis=1)))
        launches = torch.zeros((), dtype=torch.int32, device="cuda")
        original = _cuda._project_delta

        class CountAmplitudeGrids:
            def __getitem__(self, grid):
                kernel = original[grid]

                def launch(*args, **kwargs):
                    kernel(*args, **kwargs)
                    if grid[0] > batch * triton.cdiv(n, 256):
                        launches.add_(1)

                return launch

        torch.manual_seed(418)
        with patch.object(_cuda, "_local", threading.local()), \
             patch.object(_cuda, "_project_delta", CountAmplitudeGrids()):
            actual = solve_ahc(j, h, save_trajectories=False, **options)
        # The first step has a combined dense projection. Only steps 2 and 3 need another.
        self.assertEqual(int(launches), 2)
        np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
        np.testing.assert_allclose(actual.all_best_energies, expected.all_best_energies,
                                   rtol=2e-5, atol=.005)

    def test_sparse_projection_group_selection_uses_the_existing_matrix_sample(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell and CuPy are required")
        from cimsim import _cuda

        device = torch.cuda.current_device()
        for n in (896, 1000):
            matrix = np.zeros((n, n), dtype=np.float32)
            sample = matrix[::n//32, ::n//32]
            for density, expected in ((.19, 4), (.25, 1), (.32, 0)):
                sample.fill(0)
                sample.flat[:round(density * sample.size)] = 1
                if expected == 4 and (n == 896 or torch.cuda.get_device_properties(device).multi_processor_count != 110):
                    expected = 1
                self.assertEqual(_cuda._sparse_column_group(matrix, 64, device, False, 200), expected)

    def test_first_aligned_field_tile_covers_every_partition_and_trajectory(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell and CuPy are required")
        import cupy as cp
        from cimsim._sparse_cuda import _TextureProjection

        if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110:
            self.skipTest("The 40-column layout requires a 110-SM device")
        for n in (1000, 999):
            with self.subTest(n=n):
                matrix = torch.zeros(n, n, device="cuda")
                matrix[1::256] = 1.
                field = torch.full((4, 64, n), -1., device="cuda")
                scratch = torch.zeros(64, n, device="cuda")
                counts = torch.zeros(64, dtype=torch.int32, device="cuda")
                plan = _TextureProjection(matrix, field, matrix, counts, scratch.int(), scratch, scratch,
                                          align_columns=True)
                amplitudes = torch.arange(1, 257, dtype=torch.float32, device="cuda").reshape(4, 64)
                plan.x_columns.zero_()
                plan.x_columns[1::256] = amplitudes
                plan.pack()
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    plan._projections[True, False]((8,), (plan._field_threads,), plan._project_args)
                columns = plan._field_threads // 8
                expected = torch.full_like(field, -1.)
                if n % columns == 0:
                    expected[:, :, :columns] = amplitudes[:, :, None]
                else:
                    # With a partial last tile, eight blocks cover columns of the first half-batch.
                    expected[0, :32, :8*columns] = amplitudes[0, :32, None]
                torch.testing.assert_close(field, expected, rtol=0, atol=0)

    def test_aligned_slots_preserve_signed_zero_and_refresh_repacked_weights(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell and CuPy are required")
        from cimsim._sparse_cuda import _TextureProjection

        n = 1000
        matrix = torch.zeros(n, n, device="cuda")
        scratch = torch.zeros(64, n, device="cuda")
        counts = torch.zeros(64, device="cuda", dtype=torch.int32)
        fields = [torch.empty(4, 64, n, device="cuda") for _ in range(2)]
        plans = [_TextureProjection(matrix, f, matrix, counts, scratch.int(), scratch, scratch,
                                    align_columns=flag) for f, flag in zip(fields, (False, True))]
        for weight, amplitude in ((-2. ** -149, .125), (-.125, 2. ** -149), (-1., 1.)):
            matrix.zero_()
            for c, indexes in enumerate(((1, 2, 3, 17, 18, 19), (1, 17, 18),
                                          (2, 4, 16), (3, 18, 21, 26))):
                matrix[list(indexes), c] = weight
            for p in plans:
                p.x_columns.fill_(amplitude)
                p.x_columns[0].fill_(-1.)
                p.pack()
                p.project()
            torch.testing.assert_close(fields[0].view(torch.int32), fields[1].view(torch.int32),
                                       rtol=0, atol=0)
            slots = torch.as_tensor(plans[1]._pack_args[1], device="cuda")[0, 0, :2, 1]
            self.assertTrue((slots[:, 1:] == -2147483648).any())
        self.assertTrue((fields[1][0, :, 1] == -3.).all())

    def test_sparse_prefix_holes_preserve_bit_patterns_at_texture_border(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110):
            self.skipTest("The branch-free prefix is used on the 110-SM Blackwell GPU")
        from cimsim._sparse_cuda import _TextureProjection

        n = 1000
        matrix = torch.zeros(n, n, device="cuda")
        matrix[1:50, 0] = -.125
        matrix[::17, 1] = -2. ** -149
        matrix[7:47:3, 2] = 1.
        matrix[5:46:5, 3] = -1.
        fields = [torch.empty(4, 64, n, device="cuda") for _ in range(2)]
        scratch = torch.zeros(64, n, device="cuda")
        counts = torch.zeros(64, dtype=torch.int32, device="cuda")
        plans = [_TextureProjection(matrix, f, matrix, counts, scratch.int(), scratch, scratch,
                                    align_columns=aligned) for f, aligned in zip(fields, (False, True))]
        for plan in plans:
            plan.pack()
        packets = torch.as_tensor(plans[1]._pack_args[1], device="cuda")[0, 0, :8, :4]
        shifts = torch.tensor([0, 10, 20], device="cuda")
        rows = (packets[..., :1] >> shifts) & 1023
        holes = packets[..., 1:] == -2147483648
        self.assertTrue(holes.any())
        self.assertTrue((rows[holes] == 1023).all())

        values = torch.tensor([0., -0., 2. ** -149, -2. ** -149, .125, -.125,
                               float("inf"), float("nan")], device="cuda").repeat(8)
        for plan in plans:
            plan.x_columns.copy_(values.expand(n, -1))
            plan.x_columns[-1].fill_(-13.5)
            plan.nonfinite.copy_((~values.isfinite()).int())
            plan.project()
        torch.testing.assert_close(fields[0].view(torch.int32), fields[1].view(torch.int32),
                                   rtol=0, atol=0)

    def test_sparse_projection_packs_three_edges_with_lossless_rows_and_weights(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        n, col = 1024, 35
        matrix = torch.zeros(n, n, device="cuda")
        state = torch.zeros(64, n, device="cuda")
        counts = torch.zeros(64, device="cuda", dtype=torch.int32)
        field = torch.empty(4, 128, n, device="cuda")
        change = torch.empty(64, 4, device="cuda")
        plan = _TextureProjection(matrix, field, matrix, counts, state.int(), state, change)
        for length in (256, 62, 5, 0):
            matrix.zero_()
            rows = torch.arange(n - length, n, device="cuda", dtype=torch.int32)
            weights = (rows - 900).float() + 0.25
            matrix[rows.long(), col] = weights
            plan.pack()
            packets = torch.as_tensor(plan._pack_args[1], device="cuda")
            self.assertEqual(packets.shape, (4, plan.tiles, 86, 32, 4))
            column = packets[3, col // 32, :, col % 32]
            shifts = torch.tensor([0, 10, 20], device="cuda")
            indices = ((column[:, :1] >> shifts) & 1023).flatten()
            bits = column[:, 1:].reshape(-1)
            torch.testing.assert_close(indices[:length], rows.long())
            torch.testing.assert_close(bits[:length], weights.view(torch.int32))
            used = max(60, (length + 2) // 3 * 3)
            self.assertTrue(torch.all(indices[length:used] == 0))
            self.assertTrue(torch.all(bits[length:used] == 0))

    def test_sparse_pack_covers_all_padded_columns_in_half_tile_blocks(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        n = 993
        matrix = torch.zeros(n, n, device="cuda")
        state = torch.zeros(64, n, device="cuda")
        plan = _TextureProjection(matrix, torch.empty(4, 128, n, device="cuda"), matrix,
                                  state[:, 0].int(), state.int(), state, state[:, :4])
        for col in (0, 15, 16, 31, 32, n - 1):
            matrix[col, col] = col + 1.
        lengths = torch.as_tensor(plan._pack_args[2], device="cuda")
        lengths.fill_(-1)
        with patch.object(plan, "_pack", wraps=plan._pack) as kernel:
            plan.pack()
        expected = torch.zeros_like(lengths).view(4, -1)
        for col in (0, 15, 16, 31, 32, n - 1):
            expected[col // 256, col] = 1
        torch.testing.assert_close(lengths.view(4, -1), expected)
        grid, _, _ = kernel.call_args.args
        self.assertLessEqual(grid[0], 2 * plan.tiles)

    def test_dense_fallback_preserves_each_partition_in_mixed_trajectory_groups(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        n, batch = 1001, 64
        j = torch.eye(n, device="cuda")
        x = torch.zeros(batch, n, device="cuda")
        field = torch.empty(4, 2 * batch, n, device="cuda")
        stable = torch.zeros_like(x)
        counts = torch.zeros(batch, dtype=torch.int32, device="cuda")
        flips = torch.empty_like(x, dtype=torch.int32)
        change = torch.empty(batch, 4, device="cuda")
        plan = _TextureProjection(j, field, j, counts, flips, stable, change)
        partials = field.flatten()[:4 * batch * n].view(4, batch, n)
        # The last element in each partition exercises both full and partial unrolls.
        cols = [255, 511, 767, n - 1]
        for part, col in enumerate(cols):
            x[:, col].view(torch.int32).fill_(1 + part)
        plan.pack()
        for bad_rows in ([0], [3, 4, 31, 32, 63], list(range(batch))):
            mixed = x.clone()
            plan.nonfinite.zero_()
            for row in bad_rows:
                mixed[row, cols[row % 4]] = float("inf") if row % 2 else -float("inf")
                plan.nonfinite[row] = 1
            plan.x_columns.copy_(mixed.T)
            plan.project()
            for part, col in enumerate(cols):
                expected = torch.zeros_like(x)
                expected[:, col] = mixed[:, col]
                # Every off-diagonal zero weight multiplies the row's infinity.
                for row in bad_rows:
                    if row % 4 == part:
                        expected[row].fill_(float("nan"))
                        expected[row, col] = mixed[row, col]
                torch.testing.assert_close(partials[part], expected, rtol=0, atol=0, equal_nan=True)

    def test_texture_projection_keeps_overfull_columns_and_partial_tiles(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        wide = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count == 110
        for n, width in ((773, 32), (896, 32), (897, 40 if wide else 32), (1001, 40 if wide else 32)):
            with self.subTest(n=n):
                batch = 64
                rng = np.random.default_rng(193)
                j = torch.empty(n, n, device="cuda")
                x = torch.tensor(rng.normal(size=(batch, n)), dtype=torch.float32, device="cuda")
                field = torch.empty(4, 2 * batch, n, device="cuda")
                stable = torch.empty_like(x)
                counts = torch.zeros(batch, device="cuda", dtype=torch.int32)
                flips = torch.empty_like(stable, dtype=torch.int32)
                change = torch.empty(batch, (n + 255) // 256, device="cuda")
                projection = _TextureProjection(j, field, j, counts, flips, stable, change)
                projection.x_columns[:n].copy_(x.T)
                for density in (0.2, 0.04):
                    weights = rng.normal(size=(n, n)).astype(np.float32)
                    weights[rng.random(weights.shape) >= density] = 0
                    weights[:256, -1] = rng.normal(size=256)
                    j.copy_(torch.from_numpy(weights))
                    projection.pack()
                    mode = (False, False)
                    launch = Mock(wraps=projection._projections[mode])
                    with patch.dict(projection._projections, {mode: launch}):
                        projection.project()
                    grid, block, arguments = launch.call_args.args
                    self.assertIs(arguments, projection._project_args)
                    self.assertEqual(grid, (8 * ((n + width - 1) // width) + batch,))
                    self.assertEqual(block, (8 * width,))
                    partials = field.flatten()[:4 * batch * n].view(4, batch, n)
                    torch.testing.assert_close(partials.sum(0).double(), x.double() @ j.double(),
                                               rtol=1e-5, atol=3e-5)
                    self.assertTrue(torch.all(change == 0))

                x[0, 2] = float("inf")
                x[1, 0] = float("nan")
                projection.x_columns.copy_(x.T)
                projection.nonfinite[:2].fill_(1)
                projection.project()
                torch.testing.assert_close(partials.sum(0).double(), x.double() @ j.double(),
                                           rtol=1e-5, atol=3e-5, equal_nan=True)

                # Preserve both subnormal inputs and subnormal FMA results.
                j.zero_()
                j[0, 0] = .5
                j[1, 1] = 2.0 ** -127
                x.zero_()
                x[:, 0] = 2.0 ** -126
                x[:, 1] = 1
                x[:, 2] = 2.0 ** -127
                j[2, 2] = 1
                projection.x_columns.copy_(x.T)
                projection.nonfinite.zero_()
                projection.pack()
                projection.project()
                expected_bits = np.float32(2.0 ** -127).view(np.int32).item()
                for col in (0, 1, 2):
                    self.assertTrue(torch.all(partials[0, :, col].view(torch.int32) == expected_bits))

    def test_texture_graph_rechecks_mutable_matrix_and_draws_one_initial_state(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim import _cuda
        from cimsim._sparse_cuda import _TextureProjection

        rng = np.random.default_rng(320)
        n = 801
        j = np.zeros((n, n))
        mask = rng.random(j.shape) < .08
        j[mask] = rng.uniform(-1, 1, mask.sum())
        h = rng.normal(size=n).astype(np.float32)
        kwargs = dict(device="cuda", batch_size=64, num_timesteps=2, save_trajectories=False)
        pack = _TextureProjection.pack
        uploads = []

        def observe(plan):
            uploads.append(torch.cuda.is_current_stream_capturing())
            pack(plan)

        reference_input = j.copy()
        with patch.object(_TextureProjection, "pack", observe):
            for step in range(6):
                if step == 4:
                    j[-1, -2] += 8
                    h[-2] += 2
                matrix = np.asfortranarray(j) if step == 2 else j
                with patch.object(_cuda, "_sparse_column_group", return_value=0):
                    torch.manual_seed(77 + step)
                    ref = solve_ahc(matrix, h, **kwargs)
                    following = torch.rand(16, device="cuda")
                before = len(uploads)
                torch.manual_seed(77 + step)
                result = solve_ahc(matrix, h, **kwargs)
                torch.testing.assert_close(torch.rand(16, device="cuda"), following, rtol=0, atol=0)
                np.testing.assert_array_equal(result.all_best_spins, ref.all_best_spins)
                spins = result.all_best_spins.astype(np.float64)
                np.testing.assert_allclose(result.all_best_energies,
                                           -.5 * ((spins @ matrix) * spins).sum(1) - spins @ h,
                                           rtol=2e-5, atol=.005)
                if step in (3, 4):
                    self.assertEqual(len(uploads), before)
        self.assertTrue(uploads)
        self.assertTrue(all(uploads))
        self.assertNotEqual(j[-1, -2], reference_input[-1, -2])

    def test_masked_sparse_score_handles_word_boundaries_and_many_flips(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        rng = np.random.default_rng(419)
        n, b = 801, 64
        j = torch.tensor(rng.normal(size=(n, n)), device="cuda", dtype=torch.float32)
        old = rng.choice([-1, 1], size=(b, n)).astype(np.float32)
        flip = np.zeros((b, n), dtype=bool)
        flip[1::3, [0, 31, 32, n-1]] = True
        flip[2::3] = rng.random((len(flip[2::3]), n)) < .8
        new = np.where(flip, -old, old)
        stable = torch.tensor(np.where(flip, 0, new), device="cuda")
        out = torch.empty(b, 4, device="cuda")
        project = _TextureProjection(j, torch.empty(4, 2*b, n, device="cuda"), (j+j.T)*.5,
                                     torch.zeros(b, device="cuda", dtype=torch.int32),
                                     torch.empty_like(stable, dtype=torch.int32), stable, out)
        for dst, flags in [(project.flip_words, flip), (project.positive_words, new > 0)]:
            padded = np.pad(flags, ((0,0), (0,(-n)%32)))
            words = np.packbits(padded, axis=1, bitorder="little").view(np.int32)
            dst.copy_(torch.from_numpy(words))
        # The masked score must use the new signs and flips even between dense publications.
        stable.fill_(float("nan"))
        project.project(use_masks=True, score_only=True)
        a, z = [torch.tensor(v, device="cuda").double() for v in (old, new)]
        delta = ((z @ j.double()) * z - (a @ j.double()) * a).sum(1)
        torch.testing.assert_close(out.sum(1).double()*4, delta, atol=.003, rtol=3e-5)

    def test_sparse_tail_overlaps_matrix_check_and_recovers_an_unseen_edit(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Blackwell and CuPy are required")
        from cimsim import _cuda

        n = 1000
        stream = torch.cuda.current_stream()
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False,
                           params, 128, True, align_sparse_columns=True)
        rng = np.random.default_rng(17)
        matrix = rng.standard_normal((n, n)).astype(np.float32)
        matrix[rng.random(matrix.shape) > .18] = 0.

        def solve(j):
            torch.manual_seed(117)
            plan.run_sparse(j)
            stream.synchronize()
            return (plan.host_spins.clone(), plan.host_energies.clone(),
                    torch.rand(8, device=stream.device).cpu())

        solve(matrix)
        expected = solve(matrix)
        self.assertIsNotNone(plan.snapshot)
        changed = matrix.copy()
        changed[137, 331] += 96.
        tail = plan.tail
        compare = _cuda._first_changed_block
        order = []

        def replay():
            order.append("tail")
            tail.replay()

        def check(raw, snapshot):
            order.append("check")
            return compare(raw, snapshot)

        with patch.object(plan, "tail", Mock(replay=replay)), patch.object(_cuda, "_first_changed_block", check):
            first_match = solve(matrix)
            self.assertEqual(order, ["check", "tail"])
            order.clear()
            matched = solve(matrix)
            self.assertEqual(order, ["tail", "check"])
            order.clear()
            recovered = solve(changed)
            self.assertEqual(order, ["tail", "check", "tail"])
            order.clear()
            solve(changed)
            self.assertEqual(order, ["tail"])
            order.clear()
            rechecked = solve(changed)
            self.assertEqual(order, ["check", "tail"])

        plan.snapshot = None
        fresh = solve(changed)
        for actual, reference in [(first_match, expected), (matched, expected),
                                  (recovered, fresh), (rechecked, fresh)]:
            for value, target in zip(actual, reference):
                torch.testing.assert_close(value, target, rtol=0, atol=0)
        self.assertFalse(torch.equal(fresh[1], expected[1]))

    def test_precomputed_ahc_feedback_preserves_states_at_capture_boundaries(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110):
            self.skipTest("The prepared AHC score uses native 110-SM Blackwell kernels")
        from benchmark.instances import load_instance
        from cimsim import _cuda
        from cimsim._sparse_cuda import _TextureProjection

        stream = torch.cuda.current_stream()
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        with patch.object(_TextureProjection, "step_scored", autospec=True,
                          side_effect=_TextureProjection.step_scored) as dispatch:
            plan = _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, False, False,
                              params, 200, True, align_sparse_columns=True)
        self.assertGreater(dispatch.call_count, 0)
        matrix = load_instance("random_N1000_d010")[0].astype(np.float32)
        sp = plan.sparse
        with patch.object(sp, "_project_with_feedback"):
            for publish in (False, True):
                with patch.dict(sp._prepared_updates, {publish: Mock()}) as updates:
                    sp.step_scored(0, publish)
                    grid, block, _ = updates[publish].call_args.args
                    self.assertEqual(grid[0] * block[0] * 2, 64 * sp.tiles * 32)
        buffers = (plan.state, plan.errors, plan.best_s, plan.field, plan.stable, plan.change,
                   *plan.tile_best, *plan.tile_quadratic, sp.x_columns, sp.flip_words,
                   sp.positive_words, sp.nonfinite)
        for case in ("normal", "no_improvement", "nonfinite"):
            with self.subTest(case=case):
                plan.host_j.copy_(torch.from_numpy(matrix))
                if case == "nonfinite":
                    plan.host_j[18, 31] = float("nan")
                plan._prepare_matrix()
                torch.manual_seed(1509)
                plan.initial_x.uniform_(-5e-4, 5e-4)
                plan.initialize()
                plan.step(0)
                plan.step(1)
                if case == "no_improvement":
                    for energy in plan.tile_best:
                        energy.fill_(float("-inf"))
                    plan.best_s.zero_()
                initial = [v.clone() for v in buffers]
                for start, stop in ((2, 17), (17, 32)):
                    for t in range(start, stop):
                        plan.step(t, use_spin_words=True, publish_spins=t == stop - 1)
                    expected = [v.view(torch.int32).clone() for v in buffers]
                    for v, old in zip(buffers, initial):
                        v.copy_(old)
                    for t in range(start, stop):
                        sp.step_scored((t - 1) % 2, t == stop - 1)
                    for v, gold in zip(buffers, expected):
                        torch.testing.assert_close(v.view(torch.int32), gold, rtol=0, atol=0)
                    initial = [v.clone() for v in buffers]
                # Padding in the final sign word cannot represent a flipped coordinate.
                sp.positive_words[:, -1].bitwise_or_(-256)
                sp.step_scored(1, True)
                self.assertFalse(bool((sp.flip_words[:, -1] & -256).any()))

    def test_sparse_tail_uses_spin_words_and_publishes_dense_views(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 110):
            self.skipTest("The packed update requires the 110-SM Blackwell device")
        from cimsim import _cuda

        n = 813
        stream = torch.cuda.current_stream()
        params = (.05, .2, 1., .05, .07, .2, 0., 0.)
        plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False, params, 100, True)
        rng = np.random.default_rng(8102)
        matrix = rng.uniform(-1., 1., (n, n)).astype(np.float32)
        matrix[rng.random(matrix.shape) > .18] = 0.
        plan.host_j.copy_(torch.from_numpy(matrix))
        plan.matrix_graph.replay()
        torch.manual_seed(101)
        plan.speculative.replay()
        bits = torch.arange(n, device=stream.device)
        buffers = (plan.state, plan.stable, plan.errors, plan.best_s, plan.change,
                   *plan.tile_best, *plan.tile_quadratic)

        def check_dense_views():
            sp = plan.sparse
            positive = ((sp.positive_words[:, bits // 32] >> (bits % 32)) & 1).bool()
            flipped = ((sp.flip_words[:, bits // 32] >> (bits % 32)) & 1).bool()
            signs = torch.where(positive, 1., -1.)
            torch.testing.assert_close(plan.sig, signs, rtol=0, atol=0)
            torch.testing.assert_close(plan.stable, torch.where(flipped, 0., signs), rtol=0, atol=0)

        check_dense_views()
        plan.tail.replay()
        reference = [buf.clone().view(torch.int32) for buf in buffers]
        plan.recovery.replay()
        plan.sig.fill_(float("nan"))
        plan.stable.fill_(float("nan"))
        plan.tail.replay()
        check_dense_views()
        for buf, expected in zip(buffers, reference):
            torch.testing.assert_close(buf.view(torch.int32), expected, rtol=0, atol=0)

    def test_sparse_final_energy_preserves_the_fp32_reduction_order(self):
        from importlib.util import find_spec
        from cimsim import _cuda

        if (find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12
                or torch.__version__ != "2.8.0+cu128"):
            self.skipTest("Requires the validated Blackwell row reduction")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for n in (769, 813, 971, 996, 1000, 1024):
                with self.subTest(spins=n):
                    plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False,
                                      (.05, .2, 1., .05, .07, .2, 0., 0.), 6, True)
                    product = torch.randn_like(plan.best_s)
                    product *= torch.exp2(torch.randint_like(product, -60, 60))
                    spins = torch.randint_like(product, -1, 2)
                    for special in (False, True):
                        if special:
                            product[::4, ::97] = float("inf")
                            product[1::4, ::113] = float("nan")
                            product[2::4].view(torch.int32).random_(-300, 300)
                            product[3::4] = -0.
                        expected = (product * spins).sum(1).mul_(-.5)
                        with patch.object(torch, "mm", return_value=product), patch.object(
                                torch, "sum", side_effect=AssertionError("Unfused final reduction")):
                            actual = plan.energies(spins, out=plan.result_energy)
                        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)

    def test_sparse_ahc_returns_one_byte_per_spin_and_independent_fp32_arrays(self):
        from importlib.util import find_spec
        from cimsim import _cuda

        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for n in (769, 1000):
                with self.subTest(spins=n):
                    b = 64
                    plan = _cuda._Loop(n, b, stream.device, stream.cuda_stream, False, False,
                                      (.05, .2, 1., .05, .07, .2, 0., 0.), 32, True)
                    self.assertEqual(plan.host_spins.dtype, torch.int8)
                    self.assertTrue(plan.host_spins.is_pinned())
                    storage = plan.host_spins.untyped_storage()
                    self.assertEqual(storage.nbytes(), b * n + 4 * b)
                    self.assertEqual(storage.data_ptr(), plan.host_energies.untyped_storage().data_ptr())
                    matrix = np.zeros((n, n), dtype=np.float32)
                    matrix[0, 1] = matrix[1, 0] = 0.5
                    plan.run_sparse(matrix)
                    stream.synchronize()
                    result = _cuda._read_constant_result(plan, 0.)
                    expected = plan.best_s.cpu().numpy()
                    self.assertEqual(result.all_best_spins.dtype, np.float32)
                    self.assertTrue(result.all_best_spins.flags.c_contiguous)
                    np.testing.assert_array_equal(result.all_best_spins.view(np.uint32), expected.view(np.uint32))
                    np.testing.assert_array_equal(result.all_best_energies, -.5 * expected[:, 0] * expected[:, 1])
                    plan.best_s.zero_()
                    plan.harvest()
                    stream.synchronize()
                    zeros = _cuda._read_constant_result(plan, 0.)
                    np.testing.assert_array_equal(zeros.all_best_spins.view(np.uint32), 0)
                    np.testing.assert_array_equal(result.all_best_spins, expected)

    def test_sparse_final_score_selects_the_best_spins_in_one_kernel(self):
        from importlib.util import find_spec
        from cimsim import _cuda

        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("The sparse AHC path requires Blackwell and CuPy")
        stream = torch.cuda.current_stream()
        for n in (769, 1000):
            with self.subTest(spins=n):
                plan = _cuda._Loop(n, 64, stream.device, stream.cuda_stream, False, False,
                                  (.05, .2, 1., .05, .07, .2, 0., 0.), 6, True)
                torch.manual_seed(19)
                plan.host_j.uniform_(-.2, .2)
                plan.host_j.masked_fill_(plan.host_j.abs() < .17, 0.)
                plan._prepare_matrix()
                plan.initial_x.uniform_(-5e-4, 5e-4)
                plan.initialize()
                for tick in range(5):
                    plan.step(tick)
                old = 0
                plan.tile_best[old][::3] = float("inf")
                plan.tile_best[old][1::3] = -float("inf")
                plan.tile_best[old][2::3] = float("nan")
                outputs = (plan.change, plan.tile_quadratic[1], plan.tile_best[1], plan.best_s)
                initial = [v.clone() for v in outputs]
                plan.sparse.project(use_masks=True, score_only=True)
                _cuda._advance_tile[(plan.sparse.tiles, 8)](
                    plan.state, plan.field, plan.errors, plan.best_s, *plan.tile_best,
                    *plan.tile_quadratic, plan.change, plan.stable, plan.sparse.flip_words,
                    plan.sparse.positive_words, plan.sparse.x_columns, plan.sparse.nonfinite,
                    n, 64, *plan.tile_params, True, num_warps=4, enable_fp_fusion=False)
                expected = [v.clone().view(torch.int32) for v in outputs]
                for dest, saved in zip(outputs, initial):
                    dest.copy_(saved)
                with patch.object(_cuda, "_advance_tile", Mock()):
                    plan.step(5, score_only=True)
                for value, reference in zip(outputs, expected):
                    torch.testing.assert_close(value.view(torch.int32), reference, rtol=0, atol=0)

    def test_sparse_warp_update_preserves_ieee_state_and_masks(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(0).multi_processor_count != 110):
            self.skipTest("The update kernel targets the 110-SM Blackwell device")
        from cimsim import _cuda

        n, batch = 813, 64
        stream = torch.cuda.current_stream()
        params = (.037, .35, .72, .09, .13, .31, 0., 0.)
        plan = _cuda._Loop(n, batch, stream.device, stream.cuda_stream, False, False,
                          params, 40, True)
        self.assertIsNotNone(plan.warp_update_args)
        rng = np.random.default_rng(701)
        j = rng.standard_normal((n, n)).astype(np.float32)
        j[rng.random(j.shape) > .12] = 0.
        plan.host_j.copy_(torch.from_numpy(j))
        plan._prepare_matrix()
        torch.manual_seed(11)
        plan.initial_x.uniform_(-5e-4, 5e-4)
        plan.initialize()
        for tick in range(3):
            plan.step(tick)
        raw = np.array([1, 0x80000001, 0, 0x80000000, 0x7f800000,
                        0x7fc00000, 0xff800000, 0x00800000], dtype=np.uint32)
        special = torch.from_numpy(raw.view(np.float32)).to(stream.device)
        plan.x[0, :8].copy_(special)
        plan.errors[1, -8:].copy_(special)
        plan.sparse.x_columns.copy_(plan.x.T)
        plan.sparse.nonfinite[0] = 1
        buffers = (plan.state, plan.errors, plan.best_s, plan.stable, plan.change,
                   *plan.tile_best, *plan.tile_quadratic, plan.sparse.x_columns,
                   plan.sparse.flip_words, plan.sparse.positive_words, plan.sparse.nonfinite)
        before = [buf.clone() for buf in buffers]
        with patch.object(plan, "warp_update_args", None):
            plan.step(3)
        expected = [buf.clone().view(torch.int32) for buf in buffers]
        for buf, initial in zip(buffers, before):
            buf.copy_(initial)
        plan.step(3)
        for buf, result in zip(buffers, expected):
            torch.testing.assert_close(buf.view(torch.int32), result, rtol=0, atol=0)

    def test_sparse_warp_update_keeps_subnormal_feedback_coefficient(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(0).multi_processor_count != 110):
            self.skipTest("The update kernel targets the 110-SM Blackwell device")
        from cimsim import _cuda

        n, batch = 813, 64
        stream = torch.cuda.current_stream()
        beta = 2. ** -128
        params = (1., 1., 0., beta, 0., 0., 0., 0.)
        plan = _cuda._Loop(n, batch, stream.device, stream.cuda_stream, False, False,
                          params, 32, True)
        plan.host_j.zero_()
        plan._prepare_matrix()
        plan.initial_x.fill_(1e16)
        plan.initialize()
        plan.step(0)
        previous = plan.errors.clone()
        expected = previous + ((-beta) * (plan.x * plan.x)) * previous
        self.assertTrue((expected < previous).all())
        plan.step(1)
        torch.testing.assert_close(plan.errors.view(torch.int32), expected.view(torch.int32),
                                   rtol=0, atol=0)

    def test_sparse_warp_update_preserves_exceptional_parameter_handling(self):
        from importlib.util import find_spec
        if (find_spec("cupy") is None or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(0).multi_processor_count != 110):
            self.skipTest("The update kernel targets the 110-SM Blackwell device")
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        for beta in (float("nan"), 1e50):
            with self.subTest(beta=beta):
                params = (.05, .2, 1., beta, .1, .2, 0., 0.)
                plan = _cuda._Loop(769, 64, stream.device, stream.cuda_stream, False, False,
                                  params, 40, True)
                self.assertIsNone(plan.warp_update_args)

    def test_tiled_ahc_uses_solver_parameters_and_partial_last_word(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        import threading
        from cimsim import _cuda
        from cimsim._sparse_cuda import _TextureProjection

        rng = np.random.default_rng(819)
        j = rng.uniform(-1, 1, (813, 813))
        j[rng.random(j.shape) > .13] = 0
        options = dict(batch_size=64, dt=.037, num_timesteps=3, eps=.13, beta=.09,
                       r=.35, mu=.72, a0=.31, device="cuda", save_trajectories=False)
        with patch.object(_cuda, "_sparse_column_group", return_value=0):
            torch.manual_seed(62)
            expected = solve_ahc(j, **options)
        with patch.object(_cuda, "_local", threading.local()), patch.object(
                _TextureProjection, "project", autospec=True, side_effect=_TextureProjection.project) as project:
            torch.manual_seed(62)
            actual = solve_ahc(j, **options)
        self.assertTrue(project.called)
        np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
        np.testing.assert_allclose(actual.all_best_energies, expected.all_best_energies, atol=.005, rtol=2e-5)

    def test_short_cac_uploads_each_matrix_on_the_callers_stream(self):
        import threading
        from cimsim import _cuda

        n = 515
        matrix = np.zeros((n, n), dtype=np.float32)
        opts = dict(batch_size=32, num_timesteps=128, device="cuda",
                    r=-19., mu=0., beta=0., save_trajectories=False)
        actual_copy = torch.Tensor.copy_
        observations = []
        stream = torch.cuda.Stream()

        def observe(dst, src, *args, **kwargs):
            if (dst.is_cuda and src.device.type == "cpu" and
                    src.shape == (n, n) and src.is_pinned()):
                observations.append((torch.cuda.is_current_stream_capturing(),
                                     torch.cuda.current_stream().cuda_stream))
            return actual_copy(dst, src, *args, **kwargs)

        with torch.cuda.stream(stream), patch.object(_cuda, "_local", threading.local()), \
                patch.object(torch.Tensor, "copy_", observe):
            for weight in (0.5, -2.0, 1.5):
                matrix[0, -1] = matrix[-1, 0] = weight
                torch.manual_seed(531)
                result = solve_cac(matrix, **opts)
                spins = result.all_best_spins
                np.testing.assert_array_equal(result.all_best_energies, -weight * spins[:, 0] * spins[:, -1])
        self.assertEqual(observations, [(False, stream.cuda_stream)] * 3)

    def test_graph_scores_the_result_before_copying_spins_to_host(self):
        import threading
        from cimsim import _cuda

        matrix = np.eye(70, dtype=np.float32)
        events = []
        copy = torch.Tensor.copy_
        energies = _cuda._Loop.energies

        def score(plan, spins):
            events.append("score")
            return energies(plan, spins)

        def observe(dst, src, *args, **kwargs):
            if dst.device.type == "cpu" and src.is_cuda and dst.shape == (2, 70):
                events.append("download")
            return copy(dst, src, *args, **kwargs)

        with patch.object(_cuda, "_local", threading.local()), \
                patch.object(_cuda._Loop, "energies", score), patch.object(torch.Tensor, "copy_", observe):
            result = solve_ahc(matrix, device="cuda", batch_size=2, num_timesteps=1,
                               save_trajectories=False)
        self.assertEqual(events, ["score", "download"])
        np.testing.assert_array_equal(result.all_best_energies, np.full(2, -35.))

    def test_grouped_projection_covers_partial_row_and_column_tiles(self):
        import threading
        import triton
        from cimsim import _cuda, solve

        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell is required")
        n, trials = 1025, 65
        matrix = np.zeros((n, n), dtype=np.float32)
        matrix[-1, 0] = matrix[0, -1] = 3.
        grids = []
        project = _cuda._project_delta

        class ObserveGrid:
            def __getitem__(self, grid):
                grids.append(grid[0])
                return project[grid]

        torch.manual_seed(718)
        with patch.object(_cuda, "_local", threading.local()), \
                patch.object(_cuda, "_project_delta", ObserveGrid()):
            result = solve(matrix, device="cuda", batch_size=trials, algorithm="ahc", num_timesteps=1)
        next_draw = torch.rand(8, device="cuda")
        batch = 4 * trials
        products = triton.cdiv(batch, 64) * triton.cdiv(n, 64) * 8
        self.assertIn(products + batch * triton.cdiv(n, 256), grids)
        spins = result.all_best_spins
        np.testing.assert_array_equal(result.all_best_energies, -3. * spins[:, 0] * spins[:, -1])

        torch.manual_seed(718)
        with patch("cimsim.solver._uses_split_projection", return_value=False):
            independent = solve(matrix, device="cuda", batch_size=trials,
                                algorithm="ahc", num_timesteps=1)
        np.testing.assert_array_equal(spins, independent.all_best_spins)
        np.testing.assert_array_equal(result.all_best_energies, independent.all_best_energies)
        torch.testing.assert_close(torch.rand(8, device="cuda"), next_draw, rtol=0, atol=0)

    def test_long_ahc_overlaps_dependent_kernels_and_preserves_worker_state(self):
        from contextlib import ExitStack
        from benchmark.instances import load_instance
        from cimsim import _cuda

        try:
            from cuda.bindings import runtime
            from triton.backends.nvidia.compiler import CUDAOptions
        except ImportError:
            self.skipTest("CUDA graph inspection bindings are required")
        device = torch.device("cuda", torch.cuda.current_device())
        if (torch.cuda.get_device_capability(device) != (12, 0)
                or torch.cuda.get_device_properties(device).multi_processor_count != 110
                or not hasattr(CUDAOptions, "launch_pdl")):
            self.skipTest("RTX PRO 5000 and Triton PDL support are required")
        stream = torch.cuda.current_stream()
        matrix = load_instance("random_N1000_d010")[0]
        params = (.05, .2, 1., .05, (.04, .07, .12, .20), .2, 0., 0.)
        plan = _cuda._ConcurrentAHC(1000, 256, device, stream.cuda_stream, True, params, 257)
        plan.host_j.copy_(torch.from_numpy(matrix))
        plan.host_h.copy_(torch.linspace(-.1, .1, 1000))
        workers = [worker for worker, _ in plan.workers]

        def capture():
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                plan._steps(7, torch.cuda.current_stream())
            return graph

        dependent = capture()
        status, _, _, _, count = runtime.cudaGraphGetEdges_v2(dependent.raw_cuda_graph(), 0)
        self.assertEqual(int(status), 0)
        status, _, _, edges, _ = runtime.cudaGraphGetEdges_v2(dependent.raw_cuda_graph(), count)
        self.assertEqual(int(status), 0)
        kind = runtime.cudaGraphDependencyType.cudaGraphDependencyTypeProgrammatic
        self.assertGreaterEqual(sum(edge.type == kind for edge in edges), 4 * 2 * 5)
        dependent.instantiate()
        with ExitStack() as stack:
            for worker in workers:
                stack.enter_context(patch.object(worker, "worker_launch", {}))
                worker.step(0)
                worker.step(1)
            serial = capture()
            serial.instantiate()

        torch.manual_seed(384)
        for idx, worker in enumerate(workers):
            worker.initialize(prepare_inputs=idx == 0)
        buffers = [tensor for worker in workers for tensor in (
            worker.state, worker.errors, worker.best_s, worker.best_e, worker.quadratic,
            worker.stable, worker.flips, worker.counts, worker.change, worker.field)]
        for _ in range(3):
            before = [tensor.clone() for tensor in buffers]
            serial.replay()
            expected = [tensor.view(torch.int32).clone() for tensor in buffers]
            for tensor, saved in zip(buffers, before):
                tensor.copy_(saved)
            dependent.replay()
            for tensor, saved in zip(buffers, expected):
                torch.testing.assert_close(tensor.view(torch.int32), saved, rtol=0, atol=0)

    def test_long_ensemble_replays_four_streams_and_joins_partial_chunks(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda, solve

        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell is required")
        matrix, _ = load_instance("random_N1000_d010")
        field = np.linspace(-0.3, 0.4, len(matrix), dtype=np.float32)
        streams = set()
        original = _cuda._Loop.step

        def observe(plan, tick=0, score_only=False):
            if len(plan.x) == 64 and tick == 1 and torch.cuda.is_current_stream_capturing():
                streams.add(torch.cuda.current_stream().cuda_stream)
            return original(plan, tick, score_only)

        work = torch.cuda.Stream()
        options = dict(device="cuda", batch_size=64, algorithm="ahc")
        with torch.cuda.stream(work), patch.object(_cuda, "_local", threading.local()):
            for steps, seed in ((15, 119), (16, 528)):
                matrix[-1, 1] += 0.25
                field[0] += 0.1
                torch.manual_seed(seed)
                with patch.object(_cuda._Loop, "step", observe):
                    result = solve(matrix, h=field, num_timesteps=steps, **options)
                draw = torch.rand(8, device="cuda")
                torch.manual_seed(seed)
                with patch("cimsim.solver._uses_split_projection", return_value=False):
                    reference = solve(matrix, h=field, num_timesteps=steps, **options)
                np.testing.assert_array_equal(result.all_best_spins, reference.all_best_spins)
                np.testing.assert_array_equal(result.all_best_energies, reference.all_best_energies)
                torch.testing.assert_close(torch.rand_like(draw), draw, rtol=0, atol=0)
        self.assertEqual(len(streams), 4)

    def test_smart_overlaps_grouped_ahc_with_cac_on_the_callers_stream(self):
        from benchmark.instances import load_instance
        from cimsim import _cuda, solve

        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell is required")
        matrix, _ = load_instance("random_N1000_d010")
        field = np.linspace(-0.3, 0.4, len(matrix), dtype=np.float32)
        options = dict(device="cuda", batch_size=64, num_timesteps=301, h=field)
        caller = torch.cuda.Stream()
        ahc_streams, cac_streams = [], []
        run_ahc, run_loop = _cuda._ConcurrentAHC.run, _cuda._Loop.run

        def record_ahc(plan, ticks, stream):
            ahc_streams.append(stream.cuda_stream)
            return run_ahc(plan, ticks, stream)

        def record_cac(plan, ticks, stream):
            if plan.cac:
                cac_streams.append(stream.cuda_stream)
            return run_loop(plan, ticks, stream)

        with torch.cuda.stream(caller):
            for seed in (814, 815):
                matrix[0, -1] += 0.25
                torch.manual_seed(seed)
                expected = [solve(matrix, algorithm=kind, **options) for kind in ("ahc", "cac")]
                next_draw = torch.rand(8, device="cuda")
                torch.manual_seed(seed)
                with patch.object(_cuda._ConcurrentAHC, "run", record_ahc), patch.object(
                        _cuda._Loop, "run", record_cac):
                    result = solve(matrix, **options)
                np.testing.assert_array_equal(result.all_best_spins,
                                              np.concatenate([r.all_best_spins for r in expected]))
                np.testing.assert_array_equal(result.all_best_energies,
                                              np.concatenate([r.all_best_energies for r in expected]))
                torch.testing.assert_close(torch.rand_like(next_draw), next_draw, rtol=0, atol=0)
        self.assertEqual(len(ahc_streams), 2)
        self.assertEqual(len(set(ahc_streams)), 1)
        self.assertNotEqual(ahc_streams[0], caller.cuda_stream)
        self.assertEqual(cac_streams, [caller.cuda_stream] * 6)

    def test_long_cac_checks_for_exact_zero_at_the_chunk_boundary(self):
        import threading
        from benchmark.instances import load_instance
        from cimsim import _cuda

        matrix, _ = load_instance("random_N1000_d010")
        for weight, gamma, expect_zero in ((1., .005, True), (3., .05, False)):
            with self.subTest(scale=weight, gamma=gamma):
                opts = dict(batch_size=64, num_timesteps=311, gamma=gamma,
                            device="cuda", save_trajectories=False)
                couplings = matrix * weight
                torch.manual_seed(2026)
                with patch.object(_cuda._Loop, "zero_terminal", return_value=False):
                    reference = solve_cac(couplings, **opts)
                next_draw = torch.rand(8, device="cuda")
                checks = []
                probe = _cuda._Loop.zero_terminal

                def observe(plan):
                    checks.append(probe(plan))
                    return checks[-1]

                torch.manual_seed(2026)
                with patch.object(_cuda, "_local", threading.local()), \
                        patch.object(_cuda._Loop, "zero_terminal", observe):
                    actual = solve_cac(couplings, **opts)
                self.assertEqual(checks, [expect_zero])
                np.testing.assert_array_equal(reference.all_best_spins, actual.all_best_spins)
                np.testing.assert_array_equal(reference.all_best_energies, actual.all_best_energies)
                torch.testing.assert_close(torch.rand(8, device="cuda"), next_draw, rtol=0, atol=0)

    def test_long_cac_stops_only_when_every_amplitude_is_nan(self):
        from benchmark.instances import load_instance
        from cimsim import _cuda

        matrix, _ = load_instance("random_N1000_d010")
        run = _cuda._Loop.run
        for couplings, options, expected_chunks in (
                (matrix, dict(gamma=.05), 1),
                (20 * np.eye(513, dtype=np.float32),
                 dict(r=-19., mu=0., beta=1., gamma=0.), 4)):
            chunks = []

            def full(plan, ticks, stream):
                plan.initialize()
                full_chunks, tail = divmod(ticks, _cuda._CHUNK)
                for _ in range(full_chunks):
                    plan.graph.replay()
                for tick in range(tail):
                    plan.step(tick)
                plan.harvest()

            def observe(plan, ticks, stream):
                replay = plan.graph.replay

                def chunk():
                    chunks.append(None)
                    replay()

                with patch.object(plan.graph, "replay", chunk):
                    return run(plan, ticks, stream)

            opts = dict(device="cuda", batch_size=64, num_timesteps=502,
                        save_trajectories=False, **options)
            torch.manual_seed(2026)
            with patch.object(_cuda._Loop, "run", full):
                expected = solve_cac(couplings, **opts)
            next_draw = torch.rand(8, device="cuda")
            torch.manual_seed(2026)
            with patch.object(_cuda._Loop, "run", observe):
                actual = solve_cac(couplings, **opts)
            np.testing.assert_array_equal(actual.all_best_energies, expected.all_best_energies)
            np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
            torch.testing.assert_close(torch.rand_like(next_draw), next_draw, rtol=0, atol=0)
            self.assertEqual(len(chunks), expected_chunks)

    def test_cac_copies_terminal_status_after_the_scored_prefix_result(self):
        import threading
        from cimsim import _cuda

        events = []
        copy = torch.Tensor.copy_

        def observe(dst, src, *args, **kwargs):
            if dst.device.type == "cpu" and src.is_cuda:
                if dst.shape == (2, 67):
                    events.append("spins")
                if dst.shape == () and dst.dtype == torch.bool:
                    events.append("status")
            return copy(dst, src, *args, **kwargs)

        matrix = np.zeros((67, 67), dtype=np.float32)
        with patch.object(_cuda, "_local", threading.local()), patch.object(torch.Tensor, "copy_", observe):
            result = solve_cac(matrix, batch_size=2, num_timesteps=200, r=-19.,
                               beta=0., mu=0., device="cuda", save_trajectories=False)
        self.assertEqual(events[:2], ["spins", "status"])
        np.testing.assert_array_equal(result.all_best_energies, np.zeros(2))

    def test_saturated_cac_verifies_scores_and_recovers_the_original_draw(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0) or find_spec("cupy") is None:
            self.skipTest("The saturated prefix uses native Blackwell FP32 and CuPy")
        matrix, _ = load_instance("random_N1000_d010")
        weak = matrix * .0001
        edited = matrix.copy()
        edited[257, 618] += .5
        stream = torch.cuda.current_stream()
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        plans = [_cuda._Loop(1000, 64, stream.device, stream.cuda_stream, True, False, params, 200)
                 for _ in range(2)]
        plans[0].required_matches = 1000
        for i, inputs in enumerate([matrix] * 7 + [edited] + [weak] * 12 + [matrix] * 12):
            outputs = []
            for plan in plans:
                torch.manual_seed(2026 + i % 9)
                plan.run_checked_cac(inputs, 200, stream)
                stream.synchronize()
                outputs.append((plan.host_spins.clone(), plan.host_energies.clone(),
                                torch.rand(8, device=stream.device)))
            for a, b in zip(*outputs):
                torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), rtol=0, atol=0)
            if i in (6, 19, 31):
                proof = plans[1].saturated_scores
                self.assertIsNotNone(proof)
                self.assertEqual(proof.rejected, i == 19)
                self.assertEqual(bool(proof.host_status.item() & 2), i == 19)

    def test_rare_cac_score_miss_keeps_the_verified_matrix_eligible(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if torch.cuda.get_device_capability() != (12, 0) or find_spec("cupy") is None:
            self.skipTest("The saturated prefix uses native Blackwell FP32 and CuPy")
        matrix = load_instance("random_N1000_d010")[0]
        stream = torch.cuda.current_stream()
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        reference, checked = (
            _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, True, False, params, 200)
            for _ in range(2))
        reference.required_matches = 1000
        for seed in (2026, 2027, 2028, 2029, 2030, 55108, 55110, 2031):
            outputs = []
            for plan in (reference, checked):
                torch.manual_seed(seed)
                plan.run_checked_cac(matrix, 200, stream)
                stream.synchronize()
                outputs.append((plan.host_spins.clone(), plan.host_energies.clone(),
                                torch.rand(8, device=stream.device)))
            for a, b in zip(*outputs):
                torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), rtol=0, atol=0)
            if seed in (55108, 55110, 2031):
                self.assertEqual(checked.saturated_scores.host_status.item() & 2, 0)
                self.assertFalse(checked.saturated_scores.rejected)

    def test_direct_cac_score_respects_threshold_and_existing_status(self):
        from importlib.util import find_spec
        if torch.cuda.get_device_capability() != (12, 0) or find_spec("cupy") is None:
            self.skipTest("The saturated prefix uses native Blackwell FP32 and CuPy")
        import cupy as cp
        from cimsim._cac_saturation import _SaturatedScores

        device = torch.device("cuda")
        signs = torch.where(torch.arange(1000, device=device) % 3 == 1, 1., -1.)
        matrix = -.001 * (signs[:, None] * signs[None, :])
        energy = float(-.5 * (signs.double() @ matrix.double() @ signs.double()))
        best = torch.empty(64, device=device)
        scores = _SaturatedScores(matrix, best, (.05, .8, 1., .25, 1.1e-4, 3., 3., 10.))
        bits = torch.nn.functional.pad(signs > 0, (0, 24)).reshape(32, 32)
        scores.signs.copy_(((bits.long() << torch.arange(32, device=device)).sum(1)).int())
        scores.planes.zero_()
        scores.sums.zero_()
        scores.scales.fill_(1.)
        scores.limit.fill_(1.)
        for gap, failure in ((258., False), (256., True)):
            with self.subTest(gap=gap):
                best.fill_(energy - gap)
                scores.status.zero_()
                scores.status[0] = 1
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    scores._verify((1, 1), (256,), scores._args)
                self.assertEqual(int(scores.status[0]), 1 | (2 if failure else 0))

        matrix.zero_()
        matrix.diagonal().fill_(-2.**-141)
        best.fill_(-257.)
        scores.status.zero_()
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            scores._verify((1, 1), (256,), scores._args)
        self.assertEqual(int(scores.status[0]), 0)

        matrix.fill_(2.**-141)
        matrix.diagonal().fill_(-2.**-141)
        scores.signs.zero_()
        scores.status.zero_()
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            scores._verify((1, 1), (256,), scores._args)
        self.assertEqual(int(scores.status[0]), 2)

    def test_saturated_score_bound_survives_a_small_symmetric_edit(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda

        if (torch.cuda.get_device_capability() != (12, 0) or find_spec("cupy") is None):
            self.skipTest("The saturated prefix uses native Blackwell FP32 and CuPy")
        from cimsim import _cac_saturation as saturation

        stream = torch.cuda.current_stream()
        matrix = load_instance("random_N1000_d010")[0]
        device_matrix = torch.from_numpy(matrix).to(device=stream.device, dtype=torch.float32)
        best = torch.zeros(64, device=stream.device)
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        scores = saturation._SaturatedScores(device_matrix, best, params)
        def check_limit():
            shifts = torch.arange(32, device=stream.device)
            bits = (scores.planes.long().unsqueeze(-1) >> shifts) & 1
            weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, -128], device=stream.device)
            integers = (bits * weights[None, :, None, None]).sum(1).flatten(1)[:, :len(matrix)]
            features = integers.T.double() * scores.scales.double()
            maximum = torch.linalg.eigvalsh(device_matrix.double() + features @ features.T)[-1]
            self.assertGreaterEqual(scores.limit.item(), maximum.item())

        with patch.object(saturation, "_score_features", wraps=saturation._score_features) as build:
            scores.encode(object(), stream)
            self.assertFalse(scores.rejected)
            check_limit()
            first_limit = scores.limit.item()
            device_matrix[257, 618] += .125
            device_matrix[618, 257].copy_(device_matrix[257, 618])
            scores.encode(object(), stream)
            self.assertFalse(scores.rejected)
            check_limit()
            self.assertGreaterEqual(scores.limit.item(), first_limit + .124)
            self.assertEqual(build.call_count, 1)
            device_matrix[22, 37] += .25
            scores.encode(object(), stream)
            self.assertTrue(scores.rejected)
            self.assertEqual(build.call_count, 1)

    def test_saturated_feedback_reuses_one_update_kernel_across_ticks(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda
        from triton.backends.nvidia.compiler import CUDAOptions

        stream = torch.cuda.current_stream()
        if (torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110
                or find_spec("cupy") is None):
            self.skipTest("RTX PRO 5000 with CuPy is required")
        matrix = load_instance("random_N1000_d010")[0]
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        plan = _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, True, False, params, 200)
        plan._upload_cac_matrix(matrix)
        compiled = []
        projection_pdl = []
        update_pdl = []
        projected_rows = []
        projection = _cuda._coupling_partials
        update = _cuda._advance_saturated

        class RecordProjection:
            def __getitem__(self, grid):
                launch = projection[grid]

                def record(*args, **kwargs):
                    projected_rows.append(args[3])
                    if args[3] == 64:
                        projection_pdl.append(bool(kwargs.get("launch_pdl")))
                    return launch(*args, **kwargs)

                return record

        class RecordKernels:
            def __getitem__(self, grid):
                launch = update[grid]

                def record(*args, **kwargs):
                    update_pdl.append(bool(kwargs.get("launch_pdl")))
                    compiled.append(launch(*args, **kwargs))

                return record

        with patch.object(_cuda, "_advance_saturated", RecordKernels()), patch.object(_cuda, "_coupling_partials", RecordProjection()):
            plan._capture_saturated_cac()
        scores = plan.saturated_scores
        self.assertEqual(len(compiled), scores.stop - scores.start)
        self.assertEqual(len(set(compiled)), 1)
        # All probe ticks update only amplitudes, including those previously scoring spins.
        self.assertEqual(projected_rows.count(64), scores.stop - scores.start)
        expected = [hasattr(CUDAOptions, "launch_pdl")] * (scores.stop - scores.start)
        self.assertEqual(projection_pdl, expected)
        self.assertEqual(update_pdl, expected)

    def test_saturated_cac_uses_the_native_row_reduction_for_both_energy_evaluations(self):
        from importlib.util import find_spec
        from benchmark.instances import load_instance
        from cimsim import _cuda

        stream = torch.cuda.current_stream()
        if (torch.__version__ != "2.8.0+cu128" or find_spec("cupy") is None
                or torch.cuda.get_device_capability() != (12, 0)
                or torch.cuda.get_device_properties(stream.device).multi_processor_count != 110):
            self.skipTest("Requires the validated Blackwell CAC row reduction")
        params = (.05, .8 - (1000 / 220.) ** 2, 1., .25, 1.1e-4, 3., 3., 10.)
        plan = _cuda._Loop(1000, 64, stream.device, stream.cuda_stream, True, False, params, 200)
        plan._upload_cac_matrix(load_instance("random_N1000_d010")[0])
        products, separate_sums = [], []
        mm, reduce = torch.mm, torch.sum

        def record_product(left, right, *, out=None):
            if left is plan.best_s and right is plan.j:
                products.append(out.data_ptr() if out is not None else None)
            return mm(left, right, out=out)

        def record_sum(value, *args, **kwargs):
            if value.shape == plan.best_s.shape:
                separate_sums.append(value.shape)
            return reduce(value, *args, **kwargs)

        with patch.object(torch, "mm", record_product), patch.object(torch, "sum", record_sum):
            plan._capture_saturated_cac()
        self.assertEqual(separate_sums, [])
        self.assertEqual(products, [plan.field.data_ptr()] * 2)
