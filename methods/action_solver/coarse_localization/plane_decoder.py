"""Exact planar factorization of the unchanged native RVT cube scores.

Only cache geometry is retained. Contributions are recomputed for every input
heatmap. The original decoder supplies input validation, full-batch softmax,
bounded score batches, native per-row topk, and the nonplanar fallback.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import torch


_NATIVE_PATH = Path(__file__).resolve().with_name("native_cube_decoder.py")
_NATIVE_SHA256 = "641cdad871411ea5e17a84a109b3a5e9d889ba8d03d83595ec6eacd480ef4ae0"
if hashlib.sha256(_NATIVE_PATH.read_bytes()).hexdigest() != _NATIVE_SHA256:
    raise RuntimeError("Original exact native decoder source fingerprint differs")
_SPEC = importlib.util.spec_from_file_location(
    "_plane_original_native_decoder", _NATIVE_PATH
)
_native = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_native)

_PLANE_KERNEL = None
_COMBINE_KERNEL = None


def _plane_contributions_kernel(
    heatmaps, indices, weights, planes, PIXELS: tl.constexpr, BLOCK: tl.constexpr
):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    valid = element < 3 * PIXELS
    view = element // PIXELS
    offset = element * 4
    base = heatmaps + (row * 3 + view) * PIXELS
    i0 = tl.load(indices + offset + 0, valid, 0)
    i1 = tl.load(indices + offset + 1, valid, 0)
    i2 = tl.load(indices + offset + 2, valid, 0)
    i3 = tl.load(indices + offset + 3, valid, 0)
    w0 = tl.load(weights + offset + 0, valid, 0)
    w1 = tl.load(weights + offset + 1, valid, 0)
    w2 = tl.load(weights + offset + 2, valid, 0)
    w3 = tl.load(weights + offset + 3, valid, 0)
    p0 = tl.load(base + i0, valid, 0) * w0
    p1 = tl.load(base + i1, valid, 0) * w1
    p2 = tl.load(base + i2, valid, 0) * w2
    p3 = tl.load(base + i3, valid, 0) * w3
    # Preserve the original CUDA sum4 reduction tree before the FP32 store.
    value = (p0 + p2) + (p1 + p3)
    tl.store(planes + row * 3 * PIXELS + element, value, valid)


def _combine_plane_kernel(
    planes,
    scores,
    N: tl.constexpr,
    S: tl.constexpr,
    AXIS0: tl.constexpr,
    AXIS1: tl.constexpr,
    AXIS2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    valid = point < N
    pixels = S * S
    if AXIS0 == 0:
        point0 = point % pixels
    elif AXIS0 == 1:
        point0 = (point // pixels) * S + point % S
    else:
        point0 = point // S
    if AXIS1 == 0:
        point1 = point % pixels
    elif AXIS1 == 1:
        point1 = (point // pixels) * S + point % S
    else:
        point1 = point // S
    if AXIS2 == 0:
        point2 = point % pixels
    elif AXIS2 == 1:
        point2 = (point // pixels) * S + point % S
    else:
        point2 = point // S
    value0 = tl.load(planes + (row * 3 + 0) * pixels + point0, valid, 0)
    value1 = tl.load(planes + (row * 3 + 1) * pixels + point1, valid, 0)
    value2 = tl.load(planes + (row * 3 + 2) * pixels + point2, valid, 0)
    # Explicit views avoid reassigning a constexpr in an unrolled loop.
    # Keep the native view order and the initial addition to FP32 zero.
    score = tl.full((BLOCK,), 0, tl.float32)
    score = score + value0
    score = score + value1
    score = score + value2
    score = score * 0.3333333432674408
    tl.store(scores + row * N + point, score, valid)


def _cuda_kernels():
    global _PLANE_KERNEL, _COMBINE_KERNEL, tl
    if _PLANE_KERNEL is None:
        try:
            import triton
            import triton.language as tl
        except ImportError as exc:
            raise RuntimeError("Exact planar CUDA decoding requires Triton") from exc
        _PLANE_KERNEL = triton.jit(_plane_contributions_kernel)
        _COMBINE_KERNEL = triton.jit(_combine_plane_kernel)
    return _PLANE_KERNEL, _COMBINE_KERNEL


class PlanarCubeDecoder(_native.NativeCubeDecoder):
    """Factor only caches whose four indices and weight bits are axis invariant.

    ``mode`` is ``uninitialized``, ``planar``, or ``fallback``. ``plane_axes``
    reports the omitted cube axis for each original view after validation.
    Untracked inference caches always use the original exact scorer.
    """

    def __init__(self, backend):
        super().__init__(backend)
        self.mode = "uninitialized"
        self.plane_axes = None
        self.fallback_reason = None
        self._plane_signature = None
        self._plane_sources = None
        self._plane_indices = None
        self._plane_weights = None

    def _planar_cache(self, maps):
        tensors = self._cache(maps)
        signature = _native._cache_signature(tensors)
        if signature is not None and signature == self._plane_signature:
            return self.mode == "planar"

        self.mode = "fallback"
        self.plane_axes = None
        self._plane_signature = signature
        self._plane_sources = tensors
        self._plane_indices = self._plane_weights = None
        if signature is None:
            self.fallback_reason = "native cache has no mutation counter"
            return False

        s = self.resolution
        indices = tensors[0].view(3, s, s, s, 4)
        weights = tensors[1].view(3, s, s, s, 4)
        weight_bits = weights.view(torch.int32)
        axes = []
        for view in range(3):
            for axis in range(3):
                # expand creates a strided view, not an S^3 temporary. Compare
                # integer weight bits so signed zeros cannot pass as equal.
                reference_i = indices[view].select(axis, 0).unsqueeze(axis)
                reference_w = weight_bits[view].select(axis, 0).unsqueeze(axis)
                if torch.equal(
                    indices[view], reference_i.expand_as(indices[view])
                ) and torch.equal(
                    weight_bits[view], reference_w.expand_as(weight_bits[view])
                ):
                    axes.append(axis)
                    break
            else:
                self.fallback_reason = "native cache is not exactly axis invariant"
                return False

        self._plane_indices = torch.stack(
            [
                indices[view].select(axis, 0).reshape(s * s, 4)
                for view, axis in enumerate(axes)
            ]
        )
        self._plane_weights = torch.stack(
            [
                weights[view].select(axis, 0).reshape(s * s, 4)
                for view, axis in enumerate(axes)
            ]
        )
        self.plane_axes = tuple(axes)
        self.mode = "planar"
        self.fallback_reason = None
        return True

    def _cpu_scores(self, maps, scores):
        s = self.resolution
        planes = []
        for view in range(3):
            flat = maps[:, view].reshape(len(maps), -1)
            gathered = torch.gather(
                flat, 1, self._plane_indices[view].reshape(1, -1).expand(len(maps), -1)
            )
            values = gathered.reshape(len(maps), s * s, 4, 1)
            # Use CPU's original native sum arithmetic, which differs from CUDA.
            planes.append(
                (values * self._plane_weights[view][None, :, :, None])
                .sum(2)
                .reshape(len(maps), s * s)
            )
        for start in range(0, self.point_count, 65536):
            end = min(start + 65536, self.point_count)
            point = torch.arange(start, end, device=maps.device)
            offsets = (point % (s * s), (point // (s * s)) * s + point % s, point // s)
            for row in range(len(maps)):
                # The original mean sees contiguous [3, chunk, 1] features and
                # a strided last reduction dimension after permuting.
                features = torch.stack(
                    [
                        planes[view][row, offsets[axis]]
                        for view, axis in enumerate(self.plane_axes)
                    ]
                )[:, :, None]
                scores[row, start:end] = features.permute(2, 1, 0).mean(-1)[0]

    def _scores(self, maps):
        if not self._planar_cache(maps):
            return super()._scores(maps)
        maps = maps.contiguous()
        scores = torch.empty(
            (len(maps), self.point_count), dtype=torch.float32, device=maps.device
        )
        if maps.device.type == "cpu":
            self._cpu_scores(maps, scores)
        else:
            plane_kernel, combine_kernel = _cuda_kernels()
            pixels = self.resolution**2
            planes = torch.empty(
                (len(maps), 3, pixels), dtype=torch.float32, device=maps.device
            )
            plane_kernel[((3 * pixels + 255) // 256, len(maps))](
                maps,
                self._plane_indices,
                self._plane_weights,
                planes,
                PIXELS=pixels,
                BLOCK=256,
                num_warps=4,
                enable_fp_fusion=False,
            )
            combine_kernel[((self.point_count + 255) // 256, len(maps))](
                planes,
                scores,
                N=self.point_count,
                S=self.resolution,
                AXIS0=self.plane_axes[0],
                AXIS1=self.plane_axes[1],
                AXIS2=self.plane_axes[2],
                BLOCK=256,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return scores
