"""Compare the optimized CUDA path with the trajectory-producing reference."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cimsim import solve_ahc, solve_cac


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CudaSolverTest(unittest.TestCase):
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

    def test_texture_projection_keeps_overfull_columns_and_partial_tiles(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim._sparse_cuda import _TextureProjection

        n, batch = 773, 64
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
            projection.project()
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
            uploads.append(True)
            pack(plan)

        reference_input = j.copy()
        with patch.object(_TextureProjection, "pack", observe):
            for step in range(6):
                if step == 4:
                    j[-1, -2] += 8
                    h[-2] += 2
                matrix = np.asfortranarray(j) if step == 2 else j
                with patch.object(_cuda, "_use_sparse_projection", return_value=False):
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
                if step == 3:
                    self.assertEqual(len(uploads), before)
                if step == 4:
                    self.assertGreater(len(uploads), before)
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
        project.project(use_masks=True, score_only=True)
        a, z = [torch.tensor(v, device="cuda").double() for v in (old, new)]
        delta = ((z @ j.double()) * z - (a @ j.double()) * a).sum(1)
        torch.testing.assert_close(out.sum(1).double()*4, delta, atol=.003, rtol=3e-5)

    def test_tiled_ahc_uses_solver_parameters_and_partial_last_word(self):
        from importlib.util import find_spec
        if find_spec("cupy") is None or torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("Blackwell with CuPy is required")
        from cimsim import _cuda

        rng = np.random.default_rng(819)
        j = rng.uniform(-1, 1, (813, 813))
        j[rng.random(j.shape) > .13] = 0
        options = dict(batch_size=64, dt=.037, num_timesteps=3, eps=.13, beta=.09,
                       r=.35, mu=.72, a0=.31, device="cuda", save_trajectories=False)
        with patch.object(_cuda, "_use_sparse_projection", return_value=False):
            torch.manual_seed(62)
            expected = solve_ahc(j, **options)
        launch = _cuda._advance_tile
        calls = []

        class Recorded:
            def __getitem__(self, grid):
                calls.append(grid)
                return launch[grid]

        with patch.object(_cuda, "_advance_tile", Recorded()):
            torch.manual_seed(62)
            actual = solve_ahc(j, **options)
        self.assertTrue(calls)
        np.testing.assert_array_equal(actual.all_best_spins, expected.all_best_spins)
        np.testing.assert_allclose(actual.all_best_energies, expected.all_best_energies, atol=.005, rtol=2e-5)
