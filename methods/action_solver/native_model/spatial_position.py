"""Native spatial logits and differentiable joint-view position expectation.

Only the observation feature tensor enters the learned head. Geometry is
precomputed from the original RVT cameras/sampler on CPU, without a renderer,
data, checkpoint, or CUDA construction. The caller owns initialization RNG.
"""

from pathlib import Path
import ast
import copy
import hashlib
import importlib.util

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


from bernact_paths import UPSTREAM

RAFT = UPSTREAM / "RVT/rvt/mvt/raft_utils.py"
SOURCE = UPSTREAM / "RVT/rvt/libs/point-renderer/point_renderer"
_MODULES = None


def _source_modules():
    global _MODULES
    if _MODULES is None:
        modules = []
        for name in ("ops", "rvt_ops"):
            spec = importlib.util.spec_from_file_location(
                "_joint_position_" + name, SOURCE / (name + ".py")
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        _MODULES = tuple(modules)
    return _MODULES


_class_tree = next(
    node
    for node in ast.parse(RAFT.read_text()).body
    if isinstance(node, ast.ClassDef) and node.name == "ConvexUpSample"
)
_class_ast = ast.Module(body=[copy.deepcopy(_class_tree)], type_ignores=[])
_namespace = dict(torch=torch, nn=nn, F=F)
exec(compile(ast.fix_missing_locations(_class_ast), str(RAFT), "exec"), _namespace)
ConvexUpSample = _namespace["ConvexUpSample"]


def source_receipt():
    return dict(
        convex_upsample_AST_exact=True,
        convex_upsample_AST_sha256=hashlib.sha256(
            ast.dump(_class_ast, include_attributes=False).encode()
        ).hexdigest(),
        sources={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                RAFT,
                SOURCE / "ops.py",
                SOURCE / "rvt_ops.py",
                SOURCE / "rvt_renderer.py",
            )
        },
        sampling="Original four-neighbor inverse distance, out-of-image zero; not bilinear",
        head_precision="autocast disabled FP32",
        moment_precision="autocast disabled FP64",
        moment_backward="Exact first-order logit covariance and native four-neighbor responsibilities; no higher-order support",
    )


class NativePositionHead(nn.Module):
    """Shared original ConvexUpSample applied independently to all three views."""

    def __init__(self):
        super().__init__()
        self.upsample = ConvexUpSample(128, 1, 14, with_bn=False)

    def forward(self, big):
        if big.ndim != 5 or tuple(big.shape[1:]) != (3, 128, 16, 16):
            raise ValueError("Require big features[B,3,128,16,16]")
        with torch.autocast(device_type=big.device.type, enabled=False):
            logits = self.upsample(big.float().reshape(-1, 128, 16, 16))
        return logits.reshape(len(big), 3, 224, 224)


class _JointProbabilityMean(torch.autograd.Function):
    """Same joint mean, with a bounded first-order logit derivative.

    Direct quotient autodiff can overflow an intermediate 1/Z for a positive
    subnormal Z. Instead use d E[X]/d log f = Cov(X, indicator(f)), followed by
    each native sampled factor's four-pixel responsibilities and log-softmax.
    Every normalization divides its numerator directly by its denominator;
    no reciprocal, clamp, detached learned path, or alternate decoder is used.
    """

    @staticmethod
    def forward(ctx, logits, indices, weights, lattice):
        batch, _, r, _ = logits.shape
        probabilities = torch.softmax(logits.double().flatten(-2), -1)
        gather_index = indices.flatten(-2).unsqueeze(0).expand(batch, -1, -1)
        values = probabilities.gather(-1, gather_index).reshape(batch, 3, r * r, 4)
        factors = (
            (values * weights.double().unsqueeze(0)).sum(-1).reshape(batch, 3, r, r)
        )
        peaks = factors.flatten(-2).amax(-1)
        if not bool((torch.isfinite(peaks) & (peaks > 0)).all()):
            raise FloatingPointError(
                "Joint position partition has a zero/nonfinite factor"
            )
        scaled = factors / peaks[:, :, None, None]
        a, b, c = scaled.unbind(1)
        marginal_xy = a * torch.bmm(c, b.transpose(-1, -2))
        marginal_xz = c * torch.bmm(a, b)
        partition = marginal_xy.sum((-1, -2))
        if not bool((torch.isfinite(partition) & (partition > 0)).all()):
            raise FloatingPointError("Joint position partition is zero or nonfinite")
        xy, xz = (
            marginal_xy / partition[:, None, None],
            marginal_xz / partition[:, None, None],
        )
        qhat = torch.stack(
            (
                (xy.sum(-1) * lattice).sum(-1),
                (xy.sum(-2) * lattice).sum(-1),
                (xz.sum(-2) * lattice).sum(-1),
            ),
            -1,
        )
        log_partition = partition.log() + peaks.log().sum(-1)
        ctx.save_for_backward(
            probabilities,
            factors,
            scaled,
            marginal_xy,
            marginal_xz,
            partition,
            qhat,
            indices,
            weights,
            lattice,
        )
        ctx.input_dtype = logits.dtype
        # These are diagnostics, never auxiliary loss paths. qhat retains the
        # complete exact first-order gradient to every input logit.
        ctx.mark_non_differentiable(partition, log_partition, peaks)
        return qhat, partition, log_partition, peaks

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, _grad_partition, _grad_log_partition, _grad_peaks):
        (
            probabilities,
            factors,
            scaled,
            mxy,
            mxz,
            partition,
            qhat,
            indices,
            weights,
            lattice,
        ) = ctx.saved_tensors
        with torch.autocast(device_type=probabilities.device.type, enabled=False):
            batch, _, r, _ = factors.shape
            a, b, c = scaled.unbind(1)
            x, y, z = (
                lattice[None, :, None],
                lattice[None, None, :],
                lattice[None, None, :],
            )
            gx, gy, gz = (grad_q[:, i, None, None] for i in range(3))
            mean_dot = (qhat * grad_q).sum(-1)[:, None, None]
            mass = partition[:, None, None]
            myz = b * torch.bmm(a.transpose(-1, -2), c)
            # Weighted conditional coordinate masses, divided directly by Z.
            xy_z = a * torch.bmm(c * z, b.transpose(-1, -2))
            yz_x = b * torch.bmm((a * x).transpose(-1, -2), c)
            xz_y = c * torch.bmm(a * y, b)
            ga = (mxy / mass) * (gx * x + gy * y - mean_dot) + gz * (xy_z / mass)
            gb = (myz / mass) * (gy * x + gz * z - mean_dot) + gx * (yz_x / mass)
            gc = (mxz / mass) * (gx * x + gz * z - mean_dot) + gy * (xz_y / mass)
            log_factor_grad = torch.stack((ga, gb, gc), 1).flatten(-2)

            gather_index = indices.flatten(-2).unsqueeze(0).expand(batch, -1, -1)
            pixel_values = probabilities.gather(-1, gather_index).reshape(
                batch, 3, r * r, 4
            )
            sampled = factors.flatten(-2)
            # A zero factor has zero joint mass. Its 0/0 responsibility is
            # exactly inactive, not a fallback or probability floor.
            denominator = torch.where(sampled > 0, sampled, torch.ones_like(sampled))
            responsibility = (
                pixel_values * weights.double().unsqueeze(0) / denominator.unsqueeze(-1)
            )
            contribution = (log_factor_grad.unsqueeze(-1) * responsibility).flatten(-2)
            log_probability_grad = torch.zeros_like(probabilities).scatter_add(
                -1, gather_index, contribution
            )
            logit_grad = (
                log_probability_grad
                - probabilities * log_probability_grad.sum(-1, keepdim=True)
            )
        return logit_grad.reshape(batch, 3, r, r).to(ctx.input_dtype), None, None, None


class JointPositionMoment(nn.Module):
    """Expectation on the real native cube of A_xy * B_yz * C_xz.

    Matrix contractions retain joint three-view consistency with O(R^2)
    storage. Peak scaling cancels in normalized moments. An exact first-order
    logit covariance derivative includes that cancellation even for tied
    maxima. Zero/nonfinite mass raises, without a fallback.
    """

    def __init__(self, resolution=224):
        super().__init__()
        if not isinstance(resolution, int) or resolution < 2:
            raise ValueError("resolution must be an integer >=2")
        self.resolution = resolution
        ops, rvt_ops = _source_modules()
        tree = ast.parse((SOURCE / "rvt_renderer.py").read_text())
        cameras = next(
            ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "cam_dict" for t in node.targets
            )
        )
        views = next(
            ast.literal_eval(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "three_views"
            and isinstance(node.body[0], ast.Assign)
        )
        assert views == ["top", "front", "right"]
        poses = torch.stack(
            [
                ops.lookat_to_cam_pose(
                    cameras[v]["eye"], cameras[v]["at"], cameras[v]["up"]
                )
                for v in views
            ]
        )
        self.register_buffer("inverse_poses", torch.linalg.inv(poses))
        self.register_buffer(
            "intrinsics",
            ops.orthographic_intrinsics_from_scales(
                torch.tensor([[2.0, 2.0]] * 3), (resolution, resolution)
            ),
        )
        lattice = torch.linspace(
            -1 + 1 / resolution, 1 - 1 / resolution, resolution, dtype=torch.float32
        )
        self.register_buffer("lattice", lattice.double())
        first, second = torch.meshgrid(lattice, lattice, indexing="ij")
        indices, weights, projections = [], [], []
        for view, axes in enumerate(((0, 1), (1, 2), (0, 2))):
            points = torch.zeros(resolution**2, 3, dtype=torch.float32)
            points[:, axes[0]], points[:, axes[1]] = first.flatten(), second.flatten()
            pixels = self.project_points(points)[:, view].unsqueeze(0).contiguous()
            _, index, weight = rvt_ops.select_feat_from_hm(
                pixels, torch.ones(1, 1, resolution, resolution)
            )
            indices.append(index.reshape(resolution**2, 4))
            weights.append(weight[0])
            projections.append(pixels[0])
        self.register_buffer("sample_indices", torch.stack(indices))
        self.register_buffer("sample_weights", torch.stack(weights))
        self.register_buffer("pair_projections", torch.stack(projections))

    def project_points(self, points):
        """Native local points[B,3] -> FP32 pixels[B,3 views,2], also for CE."""
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError("Require local points[B,3]")
        ops, _ = _source_modules()
        with torch.autocast(device_type=points.device.type, enabled=False):
            projected = ops.project_points_3d_to_pixels(
                points.float(), self.inverse_poses, self.intrinsics, True
            )[0]
        return projected.permute(1, 0, 2)

    def forward(self, logits):
        r = self.resolution
        if logits.ndim != 4 or tuple(logits.shape[1:]) != (3, r, r):
            raise ValueError("Require logits[B,3,R,R] at this moment resolution")
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Native position logits must be finite")
        with torch.autocast(device_type=logits.device.type, enabled=False):
            qhat, partition, log_partition, peaks = _JointProbabilityMean.apply(
                logits, self.sample_indices, self.sample_weights, self.lattice
            )
            diagnostics = dict(
                partition_scaled=partition,
                log_partition_probability=log_partition,
                partition_probability=log_partition.exp(),
                factor_peaks=peaks,
                low_partition=partition <= 1e-12,
            )
        return qhat, diagnostics
