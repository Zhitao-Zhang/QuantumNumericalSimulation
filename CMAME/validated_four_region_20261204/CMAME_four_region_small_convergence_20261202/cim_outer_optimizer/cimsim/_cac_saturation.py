"""Certify the energy gap across the saturated interval of a short CAC solve."""
import math

import numpy as np
import torch

from ._native_fp32 import _cac_kernels


_RANK = 256


def _gram(matrix):
    # Short native dots and a balanced sum keep the a posteriori residual bound tight.
    blocks = [part @ part.T for part in matrix.split(64, dim=1)]
    while len(blocks) > 1:
        blocks = [blocks[i] + blocks[i+1] if i+1 < len(blocks) else blocks[i]
                  for i in range(0, len(blocks), 2)]
    return blocks[0]


def _squared_norm_bound(matrix):
    # Two nonnegative reductions of at most 1,000 FP32 terms each.
    return float(matrix.square().sum(1).sum()) * 1.001 + 1e-20


def _score_features(matrix):
    """Find F and verify in native FP32 that J + F F.T <= limit * I."""
    n = len(matrix)
    shift = float(np.float32(2.05 * math.sqrt(_squared_norm_bound(matrix) / n)))
    if shift < 1e-6:
        return None
    identity = torch.eye(n, device=matrix.device)
    operator = identity - matrix / shift
    columns = torch.arange(_RANK, device=matrix.device) * n // _RANK
    basis = operator[:, columns]
    for _ in range(4):
        basis = operator @ basis
    projected = operator @ basis
    factor, info = torch.linalg.cholesky_ex(basis.T @ projected)
    if int(info):
        return None
    features = torch.linalg.solve_triangular(factor, projected.T, upper=False).T * math.sqrt(shift)
    # Put the strongest directions first so a trajectory can pass after a short prefix.
    if not bool(torch.isfinite(features).all()):
        return None
    try:
        _, directions = torch.linalg.eigh(features.T @ features)
    except torch.linalg.LinAlgError:
        # A failed speculative basis leaves the checked CAC prefix available.
        return None
    features = features @ directions.flip((1,))
    scales = 2. ** torch.ceil(torch.log2(features.abs().amax(0) / 127.))
    if not bool(((scales > 0.) & torch.isfinite(scales)).all()):
        return None
    coefficients = torch.round(features / scales).clamp(-127, 127).int()
    dyadic = coefficients * scales

    # For C the computed Cholesky factor, bound the spectral norm of
    # limit*I - J - F F.T - C C.T by its measured Frobenius residual plus
    # roundoff. C C.T is positive semidefinite regardless of factor accuracy.
    limit = float(np.float32(1.035 * shift))
    feature_gram = _gram(dyadic)
    remaining = limit * identity - matrix - feature_gram
    factor, info = torch.linalg.cholesky_ex(remaining)
    if int(info):
        return None
    residual = remaining - _gram(factor)
    squares = _squared_norm_bound(dyadic) + _squared_norm_bound(factor)
    unit = 2. ** -24
    # At most 64 products, 64 adds and four levels of pairwise reduction.
    gamma = 142 * unit / (1 - 142 * unit)
    error = (math.sqrt(_squared_norm_bound(residual)) + gamma * squares
             + 8 * unit * (abs(limit) * math.sqrt(n) + math.sqrt(_squared_norm_bound(matrix)) + squares)
             + 1e-4)
    upper = float(np.nextafter(np.float32(limit + error), np.float32(np.inf)))
    if not math.isfinite(upper):
        return None
    words = torch.nn.functional.pad(coefficients.T.contiguous(), (0, (-n) % 32)).view(_RANK, -1, 32)
    shifts = torch.arange(32, device=matrix.device)
    planes = torch.stack([((((words >> bit) & 1).long() << shifts).sum(2)).int()
                          for bit in range(8)], 1)
    return planes, coefficients.sum(0).int(), scales, upper


class _SaturatedScores:
    start, stop = 4, 54

    def __init__(self, matrix, best, params):
        self.matrix = matrix
        device = matrix.device
        n, b = len(matrix), len(best)
        words = (n + 31) // 32
        self.signs = torch.empty((self.stop-self.start, b, words), device=device, dtype=torch.int32)
        # The verifier uses the second word to bound direct checks in this draw.
        self.status = torch.empty(2, device=device, dtype=torch.int32)
        self.host_status = torch.empty(1, pin_memory=True, dtype=torch.int32)
        self.planes = torch.empty((_RANK, 8, words), device=device, dtype=torch.int32)
        self.sums = torch.empty(_RANK, device=device, dtype=torch.int32)
        self.scales = torch.empty(_RANK, device=device)
        self.limit = torch.empty(1, device=device)
        self.feature_matrix = None
        self.feature_limit = 0.
        self.rejected = False
        self.snapshot = None

        # The hypothetical scalar gains are checked against the actual controls at entry.
        dt, _, _, _, gamma, alpha, rho, _ = params
        e, xi = np.float32(1), np.float32(0)
        gains = []
        for tick in range(self.stop):
            target = np.float32(alpha if tick <= 1 else alpha + rho)
            next_e = np.float32(e + np.float32(dt) * ((-xi * -target) * e))
            next_xi = np.float32(xi + np.float32(gamma * dt))
            gains.append((e, next_e, xi, next_xi))
            e, xi = next_e, next_xi
        self.gains = torch.tensor(np.asarray(gains), device=device)
        self._verify, self.sum_spin_products = _cac_kernels(device, n, b, _RANK)
        self._args = (self.signs, self.planes, self.sums, self.scales, self.limit, best, self.status, matrix)

    def encode(self, snapshot, stream):
        self.snapshot = snapshot
        self.rejected = True
        matrix = self.matrix
        if not torch.equal(matrix, matrix.T) or not bool((matrix.abs() <= 1.).all()):
            return
        if self.feature_matrix is not None:
            # The maximum absolute row sum also bounds the symmetric edit's spectral norm.
            edit = float((matrix - self.feature_matrix).abs().sum(1).amax()) * 1.001 + 1e-8
            # Rebuild for larger perturbations to avoid a progressively weaker energy bound.
            if edit <= self.feature_limit / 16:
                self.limit.fill_(np.nextafter(np.float32(self.feature_limit + edit), np.float32(np.inf)).item())
                self.rejected = False
                return
        data = _score_features(matrix)
        if data is not None:
            planes, sums, scales, self.feature_limit = data
            self.planes.copy_(planes)
            self.sums.copy_(sums)
            self.scales.copy_(scales)
            self.limit.fill_(self.feature_limit)
            self.feature_matrix = matrix.clone()
            self.rejected = False

    def verify(self):
        ticks, batch = self.signs.shape[:2]
        self._verify((batch, ticks), (256,), self._args)
