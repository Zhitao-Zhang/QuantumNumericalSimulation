"""Native FP32 sparse projections for short, 64-trajectory Blackwell solves."""
from pathlib import Path

import numpy as np

import cupy as cp
from cupy.cuda import runtime, texture
import torch


class _TextureProjection:
    def __init__(self, matrix, field, symmetric, counts, flips, stable, change):
        n = len(matrix)
        self.tiles = (n + 31) // 32
        device = matrix.device
        self.x_columns = torch.empty((n, 64), device=device, dtype=torch.float32)
        self.nonfinite = torch.zeros(64, device=device, dtype=torch.int32)
        self.flip_words = torch.empty((64, self.tiles), device=device, dtype=torch.int32)
        self.positive_words = torch.empty_like(self.flip_words)
        edges = torch.empty((4, self.tiles, 256, 32, 2), device=device, dtype=torch.int32)
        lengths = torch.empty((4, self.tiles, 32), device=device, dtype=torch.int32)
        array = cp.asarray(self.x_columns)
        channel = texture.ChannelFormatDescriptor(32, 32, 32, 32, runtime.cudaChannelFormatKindSigned)
        resource = texture.ResourceDescriptor(runtime.cudaResourceTypeLinear, arr=array,
                                              chDesc=channel, sizeInBytes=array.nbytes)
        descriptor = texture.TextureDescriptor((runtime.cudaAddressModeClamp,),
                                               runtime.cudaFilterModePoint,
                                               runtime.cudaReadModeElementType)
        handle = texture.TextureObject(resource, descriptor)
        source = Path(__file__).with_name("_texture_projection.cu").read_text()
        module = cp.RawModule(code=source, options=(f"-DN={n}",))
        self._pack = module.get_function("pack_columns")
        self._project = module.get_function("project_and_score")
        self._pack_args = tuple(cp.asarray(v) for v in (matrix, edges, lengths))
        self._project_args = (handle,) + tuple(cp.asarray(v) for v in (
            edges, lengths, field, symmetric, counts, flips, stable, change, matrix, self.nonfinite,
            self.flip_words, self.positive_words))

    def pack(self):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self._pack((self.tiles * 4, 4), (256,), self._pack_args)

    def project(self, use_masks=False, score_only=False):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            groups = 64 if score_only else self.tiles * 8 + 64
            self._project((groups,), (256,), self._project_args + (np.int32(use_masks), np.int32(score_only)))
