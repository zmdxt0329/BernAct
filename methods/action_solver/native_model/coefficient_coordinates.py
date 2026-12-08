"""Invertible complete coefficient coordinates; original balanced physical loss.

No projection or affine subspace: all54b and486F outputs remain free. The raw
network output is CPU float64 before mu+sigma*z, preserving small residuals.
"""

import math
from pathlib import Path
import torch


def training_statistics(b, F):
    if b.shape[1:] != (1, 3, 3, 3, 2) or F.shape != (*b.shape, 3, 3) or len(b) != 100:
        raise ValueError("Require complete aligned TRAIN100 coefficient tensors")
    b = b.detach().cpu().double()
    F = F.detach().cpu().double()
    mu_b = b.mean(0, keepdim=True)
    mu_F = F.mean(0, keepdim=True)
    vb = float((b - mu_b).square().mean())
    vF = float((F - mu_F).square().mean())
    if not all(math.isfinite(v) and v > 0 for v in (vb, vF)):
        raise ValueError("Positive finite block variances required")
    return dict(
        mu_b=mu_b,
        mu_F=mu_F,
        sigma_b=math.sqrt(vb),
        sigma_F=math.sqrt(vF),
        vb=vb,
        vF=vF,
        K=vb * vF / (vb + vF),
        lambda_b=vF / (vb + vF),
        lambda_F=vb / (vb + vF),
    )


class CoefficientCoordinates:
    def __init__(self, stats):
        self.mu_b = stats["mu_b"].detach().cpu().double().clone()
        self.mu_F = stats["mu_F"].detach().cpu().double().clone()
        self.sigma_b = float(stats["sigma_b"])
        self.sigma_F = float(stats["sigma_F"])
        self.K = float(stats["K"])
        if self.mu_b.shape != (1, 1, 3, 3, 3, 2) or self.mu_F.shape != (
            *self.mu_b.shape,
            3,
            3,
        ):
            raise ValueError("Full coefficient means required")
        if not all(
            math.isfinite(x) and x > 0 for x in (self.sigma_b, self.sigma_F, self.K)
        ):
            raise ValueError("Coordinates must be invertible")
        if not bool(
            torch.isfinite(self.mu_b).all() and torch.isfinite(self.mu_F).all()
        ):
            raise ValueError("Nonfinite means")

    def _check(self, b, F):
        if (
            b.ndim != 6
            or b.shape[1:] != self.mu_b.shape[1:]
            or F.shape != (*b.shape, 3, 3)
            or len(b) == 0
        ):
            raise ValueError("All54b and486F coefficients required")

    def physical(self, b, F):
        self._check(b, F)
        # Conversion precedes addition/multiplication, even inside FP16 autocast.
        b = b.to(device="cpu", dtype=torch.float64)
        F = F.to(device="cpu", dtype=torch.float64)
        return self.mu_b + self.sigma_b * b, self.mu_F + self.sigma_F * F

    def standardized(self, b, F):
        self._check(b, F)
        return (
            (b.detach().cpu().double() - self.mu_b) / self.sigma_b,
            (F.detach().cpu().double() - self.mu_F) / self.sigma_F,
        )

    def loss(self, raw_b, raw_F, label_b, label_F):
        self._check(raw_b, raw_F)
        target_b, target_F = self.standardized(label_b, label_F)
        zb = raw_b.to(device="cpu", dtype=torch.float64)
        zF = raw_F.to(device="cpu", dtype=torch.float64)
        b, F = self.physical(zb, zF)
        eb = (b - label_b.detach().cpu().double()).flatten(1)
        eF = (F - label_F.detach().cpu().double()).flatten(1)
        zbe = (zb - target_b).flatten(1)
        zFe = (zF - target_F).flatten(1)
        bz = zbe.square().mean(1)
        Fz = zFe.square().mean(1)
        b_mse = eb.square().mean(1)
        F_mse = eF.square().mean(1)
        per = self.K * (bz + Fz)
        physical_weighted = (self.K / self.sigma_b**2) * b_mse + (
            self.K / self.sigma_F**2
        ) * F_mse
        metrics = dict(
            loss=per,
            weighted_loss=per,
            physical_weighted_loss=physical_weighted,
            standardized_group_sum=bz + Fz,
            standardized_b_mse=bz,
            standardized_F_mse=Fz,
            raw_540_mse=torch.cat((eb, eF), 1).square().mean(1),
            b_mse=b_mse,
            F_mse=F_mse,
            b_contribution=self.K * bz,
            F_contribution=self.K * Fz,
            raw_b_contribution=0.1 * b_mse,
            raw_F_contribution=0.9 * F_mse,
            coefficient_max_abs_error=torch.cat((eb, eF), 1).abs().amax(1),
        )
        return per.mean(), {k: v.detach() for k, v in metrics.items()}


def load_coordinates():
    from common import STATS_ROOT, statistics

    statistics()
    payload = torch.load(
        STATS_ROOT / "coefficient_statistics.pt", map_location="cpu", weights_only=True
    )
    return CoefficientCoordinates(payload)


def install_output_transform(model, coordinates=None):
    """Instance-local output hook, zero new trainables/state keys, before DDP.

    The original raw forward and architecture remain unchanged. All downstream
    canonical labels/scoring/solver receive physical CPU64 fields only.
    """
    from pose_field.network import TorchField, CoarseOutput
    from pose_field.field_decoding import ContinuousFields

    if getattr(model, "_coefficient_coordinates_installed", False):
        raise ValueError("Output transform already installed")
    coordinates = load_coordinates() if coordinates is None else coordinates

    def physical_output(module, args, raw):
        b, F = coordinates.physical(raw.final.b, raw.final.F)
        field = TorchField(b, F)
        result = ContinuousFields(
            CoarseOutput(field), field, raw.boxes, raw.frame_origins, raw.frame_scale
        )
        result.standardized_source_fields = raw
        return result

    model.register_forward_hook(physical_output)
    model._coefficient_coordinates_installed = True
    return dict(
        kind="complete540_invertible_TRAIN100_coordinates",
        physical_U0_changed=True,
        raw_trainable_U0_unchanged=True,
        sigma_b=coordinates.sigma_b,
        sigma_F=coordinates.sigma_F,
        K=coordinates.K,
        conversion="raw head FP16 -> original CPU64 fields -> CPU64 mu+sigma*z",
        solver_inputs="physical fields only; original scale1 target/score units and solver configuration",
    )
