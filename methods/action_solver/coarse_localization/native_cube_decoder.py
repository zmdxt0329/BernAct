"""Exact native cube decoding without materializing 12 samples per cube node.

The backend owns RVT's original point, pixel-index, and inverse-distance weight
caches. Spatial softmax and per-row ``torch.topk`` remain PyTorch operations,
including topk's device-specific behavior for equal maxima. CUDA only fuses
the cached gather, four-product sum, and three-view mean into one score pass.
Triton and CUDA are never imported or queried by the CPU path.
"""

from __future__ import annotations

import torch


_SCORE_KERNEL = None


def _native_score_kernel(heatmaps, indices, weights, scores,
                         N: tl.constexpr, PIXELS: tl.constexpr,
                         BLOCK: tl.constexpr):
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    valid = point < N
    score = tl.full((BLOCK,), 0, tl.float32)
    for view in tl.static_range(3):
        offset = (view * N + point) * 4
        i0 = tl.load(indices + offset + 0, valid, 0)
        i1 = tl.load(indices + offset + 1, valid, 0)
        i2 = tl.load(indices + offset + 2, valid, 0)
        i3 = tl.load(indices + offset + 3, valid, 0)
        w0 = tl.load(weights + offset + 0, valid, 0)
        w1 = tl.load(weights + offset + 1, valid, 0)
        w2 = tl.load(weights + offset + 2, valid, 0)
        w3 = tl.load(weights + offset + 3, valid, 0)
        base = heatmaps + (row * 3 + view) * PIXELS
        p0 = tl.load(base + i0, valid, 0) * w0
        p1 = tl.load(base + i1, valid, 0) * w1
        p2 = tl.load(base + i2, valid, 0) * w2
        p3 = tl.load(base + i3, valid, 0) * w3
        # PyTorch 2.11 CUDA Reduce.cuh uses block_width=4 and descending
        # shuffle offsets 2,1 for the contiguous native sum over four values.
        view_score = (p0 + p2) + (p1 + p3)
        # Native mean's reduction dimension is strided by N, so each output
        # accumulates the three views in their original order before scaling.
        score = score + view_score
    score = score * 0.3333333432674408
    tl.store(scores + row * N + point, score, valid)


def _cuda_score_kernel():
    global _SCORE_KERNEL, tl
    if _SCORE_KERNEL is None:
        try:
            import triton
            import triton.language as tl
        except ImportError as exc:
            raise RuntimeError("Exact CUDA cube decoding requires Triton") from exc
        _SCORE_KERNEL = triton.jit(_native_score_kernel)
    return _SCORE_KERNEL


def _cache_signature(tensors):
    result = []
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            return None
        try:
            version = tensor._version
        except RuntimeError:
            # Inference tensors have no mutation counter. Revalidate their
            # contents on every use instead of silently trusting mutations.
            return None
        result.append((id(tensor), tensor.data_ptr(), tuple(tensor.shape),
                       tuple(tensor.stride()), tensor.dtype, tensor.device,
                       version))
    return tuple(result)


class NativeCubeDecoder:
    """Decode FP32 logits[B,3,S,S] at the backend's unchanged cube resolution.

    Production uses S=224. Smaller native caches are supported for focused CPU
    and CUDA verification. A cold backend is initialized once by its original
    ``get_feat_frm_hm_cube`` method; prebuilt native caches avoid that one-time
    allocation peak. No persistent copy of the backend cache is made.
    """

    def __init__(self, backend):
        size = getattr(backend, "img_size", None)
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(value) is not int or value < 2 for value in size)
                or size[0] != size[1] or getattr(backend, "num_img", None) != 3
                or not callable(getattr(backend, "get_feat_frm_hm_cube", None))):
            raise ValueError("A native square three-view RVT backend is required")
        self.backend = backend
        self.resolution = size[0]
        self.point_count = self.resolution ** 3
        self._validated_signature = None

    def _check_input(self, tensor):
        if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 4
                or len(tensor) == 0
                or tuple(tensor.shape[1:]) != (3, self.resolution, self.resolution)
                or tensor.dtype != torch.float32
                or tensor.device.type not in {"cpu", "cuda"}):
            raise ValueError("Native cube decoding requires finite FP32[B,3,S,S]")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Native cube decoding requires finite FP32[B,3,S,S]")

    def _cache(self, maps):
        names = ("_fix_pts_cam", "_fix_pts_cam_wei", "_pts")
        tensors = tuple(getattr(self.backend, name, None) for name in names)
        missing = tuple(tensor is None for tensor in tensors)
        if all(missing):
            self.backend.get_feat_frm_hm_cube(
                maps[:1].contiguous(), fix_cam=True, dyn_cam_info=None)
            tensors = tuple(getattr(self.backend, name, None) for name in names)
        elif any(missing):
            raise ValueError("Native cube cache is only partially initialized")
        signature = _cache_signature(tensors)
        if (signature is not None and signature == self._validated_signature
                and all(tensor.device == maps.device for tensor in tensors)):
            return tensors
        indices, weights, points = tensors
        n = self.point_count
        if (any(not isinstance(tensor, torch.Tensor) for tensor in tensors)
                or indices.shape != (3, 4 * n) or indices.dtype != torch.int64
                or weights.shape != (3, n, 4) or weights.dtype != torch.float32
                or points.shape != (n, 3) or points.dtype != torch.float32
                or any(tensor.device != maps.device or not tensor.is_contiguous()
                       for tensor in tensors)):
            raise ValueError("Native cube cache shape, dtype, layout, or device differs")
        if (bool((indices < 0).any())
                or bool((indices >= self.resolution ** 2).any())
                or not bool(torch.isfinite(weights).all())
                or bool((weights < 0).any())
                or not bool(torch.isfinite(points).all())):
            raise ValueError("Native cube cache has invalid indices or nonfinite values")
        self._validated_signature = signature
        return tensors

    def _scores(self, maps):
        indices, weights, _ = self._cache(maps)
        maps = maps.contiguous()
        scores = torch.empty((len(maps), self.point_count), dtype=torch.float32,
                             device=maps.device)
        if maps.device.type == "cuda":
            kernel = _cuda_score_kernel()
            kernel[((self.point_count + 255) // 256, len(maps))](
                maps, indices, weights, scores,
                N=self.point_count, PIXELS=self.resolution ** 2, BLOCK=256,
                num_warps=4, enable_fp_fusion=False)
        else:
            # Keep the CPU's native torch reduction arithmetic. Chunking only
            # separates independent points, bounding the gather/product memory.
            for row in range(len(maps)):
                flat = maps[row].reshape(3, -1)
                for start in range(0, self.point_count, 65536):
                    end = min(start + 65536, self.point_count)
                    values = torch.gather(flat, 1, indices[:, 4 * start:4 * end])
                    values = values.reshape(3, end - start, 4, 1)
                    features = (values * weights[:, start:end, :, None]).sum(2)
                    scores[row, start:end] = features.permute(2, 1, 0).mean(-1)[0]
        return scores

    @torch.no_grad()
    def scores(self, maps):
        """Score already-normalized native heatmaps; useful for parity checks."""
        self._check_input(maps)
        with torch.autocast(maps.device.type, enabled=False):
            return self._scores(maps)

    @torch.no_grad()
    def decode(self, logits):
        """Return the exact native selected cache point for each logits row."""
        self._check_input(logits)
        with torch.autocast(logits.device.type, enabled=False):
            maps = logits.flatten(2).softmax(-1).reshape_as(logits)
            selected = []
            # Current observations arrive as full microbatches112/80. Keep the
            # original full-batch softmax but bound the independent cube score
            # workspace to16 rows (~686MiB at224^3), never112 (~4.69GiB).
            for start in range(0, len(maps), 16):
                scores = self._scores(maps[start:start + 16])
                points = self.backend._pts
                # Keep native topk's exact [1,N] input shape and tie behavior.
                selected.extend(points[torch.topk(scores[i:i + 1], 1)[1]].reshape(1, 3)
                                for i in range(len(scores)))
                del scores
            return torch.cat(selected, dim=0)
