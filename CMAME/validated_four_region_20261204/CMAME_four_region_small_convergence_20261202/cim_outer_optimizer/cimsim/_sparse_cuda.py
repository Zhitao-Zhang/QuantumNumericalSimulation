"""Native FP32 sparse projections for short, 64-trajectory Blackwell solves."""
from pathlib import Path

import numpy as np
import cupy as cp
from cupy.cuda import runtime, texture
import torch

from ._native_fp32 import _cupy_launch, _spin_product_reduction, _spin_products_source


_PACK_COLUMNS = 16


def _wide_sparse_fields(n, sm_count):
    return n > 28 * 32 and sm_count == 110


class _TextureProjection:
    def __init__(self, matrix, field, symmetric, counts, flips, stable, change, *, align_columns=False):
        n = len(matrix)
        self.tiles = (n + 31) // 32
        device = matrix.device
        # Wider blocks pay off beyond 28 packed column tiles on the 110-SM Blackwell GPU.
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        native_updates = sm_count == 110 and torch.cuda.get_device_capability(device) == (12, 0)
        border_prefix = native_updates and align_columns and n == 1000
        wide = _wide_sparse_fields(n, sm_count)
        field_columns = 40 if wide else 32
        self._field_groups = 8 * ((n + field_columns - 1) // field_columns)
        self._field_threads = 8 * field_columns
        self.x_columns = torch.empty((n, 64), device=device, dtype=torch.float32)
        self.nonfinite = torch.zeros(64, device=device, dtype=torch.int32)
        self.flip_words = torch.empty((64, self.tiles), device=device, dtype=torch.int32)
        self.positive_words = torch.empty_like(self.flip_words)
        # Long columns reuse the dense matrix on the aligned Blackwell path.
        packet_count = 29 if border_prefix else (256 + 2) // 3
        packets = torch.empty((4, self.tiles, packet_count, 32, 4), device=device, dtype=torch.int32)
        lengths = torch.empty((4, self.tiles, 32), device=device, dtype=torch.int32)
        array = cp.asarray(self.x_columns)
        channel = texture.ChannelFormatDescriptor(32, 32, 32, 32, runtime.cudaChannelFormatKindSigned)
        resource = texture.ResourceDescriptor(runtime.cudaResourceTypeLinear, arr=array,
                                              chDesc=channel, sizeInBytes=array.nbytes)
        address_mode = runtime.cudaAddressModeBorder if border_prefix else runtime.cudaAddressModeClamp
        descriptor = texture.TextureDescriptor((address_mode,),
                                               runtime.cudaFilterModePoint,
                                               runtime.cudaReadModeElementType)
        handle = texture.TextureObject(resource, descriptor)
        projection = Path(__file__).with_name("_texture_projection.cu").read_text()
        source = _spin_products_source() + projection
        names = {(masked, score_only): f"project_and_score<{int(masked)},{int(score_only)}>"
                 for masked in (False, True) for score_only in (False, True)}
        options = (f"-DN={n}", f"-DPACKETS_PER_COLUMN={packet_count}",
                   f"-DFIELD_COLUMNS={field_columns}", f"-DPACK_COLUMNS={_PACK_COLUMNS}")
        if align_columns:
            options += ("-DALIGN_SPARSE_COLUMNS",)
        updates = {}
        if native_updates:
            updates = {(read, publish): f"advance_ahc<{int(read)},{int(publish)}>"
                       for read, publish in ((False, True), (True, False), (True, True))}
        prepared = {}
        if border_prefix:
            options += ("-DUSE_BORDER_PREFIX",)
            prepared = {publish: f"advance_ahc<1,{int(publish)},1>" for publish in (False, True)}
        kernels = (*names.values(), *updates.values(), *prepared.values())
        module = cp.RawModule(code=source, options=options, name_expressions=kernels)
        # The dense first step also uses four 256-row partitions at these widths.
        self.packed_initial = align_columns and bool(updates) and 960 < n <= 1024
        if self.packed_initial:
            self._prepare_columns = module.get_function("prepare_initial_columns")
            self._initial_projection = module.get_function("project_initial_fields")
            self._initial_args = (handle,) + tuple(cp.asarray(v) for v in (
                packets, lengths, matrix, field, self.nonfinite))
        self._initialize = module.get_function("initialize_ahc")
        self.sum_spin_products = _spin_product_reduction(_cupy_launch(module.get_function("sum_spin_products")))
        self._finish = module.get_function("finish_ahc_score")
        self._finish_args = tuple(cp.asarray(v) for v in (symmetric, change, self.flip_words, self.positive_words))
        self._pack = module.get_function("pack_columns")
        self._updates = {mode: module.get_function(name) for mode, name in updates.items()}
        self._projections = {mode: module.get_function(name) for mode, name in names.items()}
        self._pack_args = tuple(cp.asarray(v) for v in (matrix, packets, lengths))
        self._project_args = (handle,) + tuple(cp.asarray(v) for v in (
            packets, lengths, field, symmetric, counts, flips, stable, change, matrix, self.nonfinite,
            self.flip_words, self.positive_words))

        self.scored_steps = None
        if prepared:
            self._project_with_feedback = module.get_function("project_with_feedback")
            self._prepared_updates = {k: module.get_function(v) for k, v in prepared.items()}
            self._feedback_rows = cp.asarray(torch.empty((64, 2), device=device, dtype=torch.float32))
            self._pending_best = cp.asarray(torch.zeros((64, self.tiles), device=device, dtype=torch.int64))
            self._feedback_inputs = (handle,) + tuple(cp.asarray(v) for v in (
                packets, lengths, field, matrix, self.nonfinite, symmetric, change,
                self.flip_words, self.positive_words))

    def finish(self, spins, best_spins, best, quadratic, old, result_spins):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            buffers = (spins, best_spins, best[old], best[1 - old], quadratic[old], quadratic[1 - old],
                       result_spins)
            args = self._finish_args + tuple(cp.asarray(v) for v in buffers)
            self._finish((64,), (256,), args)

    def initialize_ahc(self, initial, state, errors, best_spins, best_energy):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            args = tuple(cp.asarray(v) for v in (initial, state, errors, best_spins, best_energy))
            self._initialize(((initial.numel() + 255) // 256,), (256,), args)

    def project_first(self, draws, state, errors, best_spins, best_energy):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            args = tuple(cp.asarray(v) for v in (
                draws, state, errors, best_spins, best_energy, self.x_columns, self.nonfinite))
            self._prepare_columns((self.tiles * 8 + 64,), (256,), args)
            self._initial_projection((self._field_groups,), (self._field_threads,), self._initial_args)

    def prepare_update_args(self, state, field, errors, best_spins, best, quadratic, change, stable, params):
        if not self._updates:
            return None
        dt, r, mu, beta, feedback, target = params
        values = (dt, r - 1., mu, -beta, feedback, target, dt * feedback)
        # Preserve the Triton scalar semantics for NaNs and values outside the native FP32 range.
        if not all(abs(x) <= float(np.finfo(np.float32).max) for x in values):
            return None
        coefficients = tuple(np.float32(x) for x in values)
        updates = tuple(tuple(cp.asarray(v) for v in (
            state, field, errors, best_spins, best[old], best[1-old], quadratic[old], quadratic[1-old],
            change, stable, self.flip_words, self.positive_words, self.x_columns, self.nonfinite
        )) + coefficients for old in (0, 1))

        if hasattr(self, "_project_with_feedback"):
            self.scored_steps = tuple((
                self._feedback_inputs + tuple(cp.asarray(v) for v in (
                    best[old], best[1-old], quadratic[old], quadratic[1-old]))
                + (self._feedback_rows, coefficients[4], coefficients[5]),
                updates[old] + (self._feedback_rows, self._pending_best)
            ) for old in (0, 1))
        return updates

    def step_scored(self, old, publish_spins):
        project, update = self.scored_steps[old]
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self._project_with_feedback((self._field_groups + 64,), (self._field_threads,), project)
            # Four warp rows update two spin words each.
            self._prepared_updates[publish_spins]((self.tiles // 2 * 16,), (128,), update)

    def advance(self, args, use_spin_words, publish_spins):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kernel = self._updates[use_spin_words, publish_spins]
            kernel((self.tiles * 8,), (256,), args + (np.uint64(0), np.uint64(0)))

    def pack(self):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self._pack((self.tiles * 32 // _PACK_COLUMNS, 4), (256,), self._pack_args)

    def project(self, use_masks=False, score_only=False):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            groups = 64 if score_only else self._field_groups + 64
            threads = 256 if score_only else self._field_threads
            self._projections[use_masks, score_only]((groups,), (threads,), self._project_args)
