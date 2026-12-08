"""Unreduced per-row native FIELD and LOCAL training objectives."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from native_model.joint_position import linear_basis
from native_model.rotation_auxiliary import euler_bin_labels
from action_solver.local_action_field.field_c1.canonical_objective import (
    canonical_coefficients,
)

VARIANT_WEIGHTS = {"C_blend_F": (0.5, 0.5, 0.0, 0.0)}


def _native_heatmap(pt, res, sigma, thres_sigma_times=3):
    """
    Pytorch code to generate heatmaps from point. Points with values less than
    thres are made 0
    :type pt: torch.FloatTensor of size (num_pt, 2)
    :type res: int or (int, int)
    :param sigma: the std of the gaussian distribition. if it is -1, we
        generate a hm with one hot vector
    :type sigma: float
    :type thres: float
    """
    num_pt, x = pt.shape
    assert x == 2

    if isinstance(res, int):
        resx = resy = res
    else:
        resx, resy = res

    _hmx = torch.arange(0, resy).to(pt.device)
    _hmx = _hmx.view([1, resy]).repeat(resx, 1).view([resx, resy, 1])
    _hmy = torch.arange(0, resx).to(pt.device)
    _hmy = _hmy.view([resx, 1]).repeat(1, resy).view([resx, resy, 1])
    hm = torch.cat([_hmx, _hmy], dim=-1)
    hm = hm.view([1, resx, resy, 2]).repeat(num_pt, 1, 1, 1)

    pt = pt.view([num_pt, 1, 1, 2])
    hm = torch.exp(-1 * torch.sum((hm - pt) ** 2, -1) / (2 * (sigma**2)))
    thres = np.exp(-1 * (thres_sigma_times**2) / 2)
    hm[hm < thres] = 0.0

    hm /= torch.sum(hm, (1, 2), keepdim=True) + 1e-6

    # TODO: make a more efficient version
    if sigma == -1:
        _hm = hm.view(num_pt, resx * resy)
        hm = torch.zeros((num_pt, resx * resy), device=hm.device)
        temp = torch.arange(num_pt).to(hm.device)
        hm[temp, _hm.argmax(-1)] = 1

    return hm


@torch.no_grad()
def heatmap_targets(local_points, project_points):
    """Exact native sigma1.5/truncation3 target, sum/(sum+1e-6) per view."""
    if (
        local_points.ndim != 2
        or local_points.shape[1] != 3
        or not bool(torch.isfinite(local_points).all())
    ):
        raise ValueError("Require finite expert local points[B,3]")
    pixels = project_points(local_points.detach().to(dtype=torch.float32))
    if pixels.shape != (len(local_points), 3, 2):
        raise ValueError("Require native three-view pixel projection")
    heatmap = _native_heatmap(
        pixels.reshape(-1, 2), (224, 224), sigma=1.5, thres_sigma_times=3
    )
    return heatmap.reshape(len(local_points), 3, 224, 224)


def _heatmap_ce(fields, targets, context):
    logits = context["logits"]
    if (
        logits.ndim != 4
        or tuple(logits.shape[1:]) != (3, 224, 224)
        or logits.dtype != torch.float32
    ):
        raise ValueError("Require current FP32 native logits[B,3,224,224]")
    local = (
        targets["p"].detach().to(device=logits.device, dtype=torch.float64)
        - fields.frame_origins.detach().to(device=logits.device, dtype=torch.float64)
    ) * 4.0
    labels = heatmap_targets(local, context["project_points"]).to(
        device=logits.device, dtype=torch.float32
    )
    with torch.autocast(device_type=logits.device.type, enabled=False):
        per = (
            -(labels.flatten(2) * logits.float().flatten(2).log_softmax(-1))
            .sum(-1)
            .mean(1)
        )
    return per.to(device="cpu", dtype=torch.float64)


def field_coefficient_loss(fields, targets, variant):
    """Return actual-batch mean total and complete detached [B] components.

    No new forward, sample, target generator, solver, or SVD is invoked. In E,
    R0 is the existing full-score predicted reference, explicitly detached here;
    only the model's live delta has the direct rotation supervision path.
    """
    if variant not in VARIANT_WEIGHTS:
        raise ValueError("Unknown loss variant: " + str(variant))
    if not hasattr(fields, "standardized_source_fields") or not hasattr(
        fields, "geometry_context"
    ):
        raise ValueError(
            "Require physical final fields, standardized source and same-forward context"
        )
    context = fields.geometry_context
    if context.get("arm") != "field_heatmap":
        raise ValueError("Require approved field_heatmap model arm")
    raw = fields.standardized_source_fields
    if getattr(raw, "geometry_context", None) is not context:
        raise ValueError(
            "Geometry context must belong to current final standardized output"
        )
    c = context["coefficient_coordinates"]
    labels = canonical_coefficients(fields, targets)
    target_b, target_F = c.standardized(labels.b, labels.F)
    # The original full final-field diagnostics retain their physical meanings.
    _, final_metrics = c.loss(raw.final.b, raw.final.F, labels.b, labels.F)
    zb = raw.final.b.to(device="cpu", dtype=torch.float64)
    zF = raw.final.F.to(device="cpu", dtype=torch.float64)
    pre_b = context["pre_link_standardized_b"].to(device="cpu", dtype=torch.float64)
    pre_F = context["pre_link_standardized_F"].to(device="cpu", dtype=torch.float64)
    c._check(pre_b, pre_F)
    if pre_b.shape != zb.shape or pre_F.shape != zF.shape:
        raise ValueError("Require aligned same-forward pre/post coefficient fields")
    bpost = c.K * (zb - target_b).flatten(1).square().mean(1)
    fpost = c.K * (zF - target_F).flatten(1).square().mean(1)
    fpre = c.K * (pre_F - target_F).flatten(1).square().mean(1)
    L = linear_basis()
    old_b3 = (c.K / 54.0) * ((pre_b - target_b).flatten(1) @ L.T).square().sum(1)
    delta = context["rotation_delta"].to(device="cpu", dtype=torch.float64)
    reference = (
        context["reference_rotation"].detach().to(device="cpu", dtype=torch.float64)
    )
    Rgt = torch.as_tensor(targets["R"]).detach().to(device="cpu", dtype=torch.float64)
    if (
        delta.shape != (len(zb), 3, 3)
        or reference.shape != delta.shape
        or Rgt.shape != delta.shape
    ):
        raise ValueError(
            "Require aligned delta, detached reference and canonical target rotations"
        )
    rot = c.K / (9.0 * c.sigma_F**2) * (delta @ reference - Rgt).square().sum((1, 2))
    wp, wf, wo, wr = VARIANT_WEIGHTS[variant]
    bp_weighted = bpost
    fp_weighted = wp * fpost
    fr_weighted = wf * fpre
    old_weighted = wo * old_b3
    rot_weighted = wr * rot
    b_contribution = bp_weighted + old_weighted
    F_contribution = fp_weighted + fr_weighted
    field_loss = b_contribution + F_contribution
    ce = _heatmap_ce(fields, targets, context)
    total = field_loss + ce + rot_weighted
    values = dict(
        final_metrics,
        loss=field_loss,
        weighted_loss=field_loss,
        field_loss=field_loss,
        # Same physical/standardized equivalence as original coordinates, now
        # applied to the chosen coefficient terms, including the 3-mode term.
        physical_weighted_loss=field_loss,
        standardized_group_sum=field_loss / c.K,
        b_contribution=b_contribution,
        F_contribution=F_contribution,
        bpost=bpost,
        fpost=fpost,
        fpre=fpre,
        old_b3=old_b3,
        rot_corrected=rot,
        bpost_weighted=bp_weighted,
        fpost_weighted=fp_weighted,
        fpre_weighted=fr_weighted,
        old_b3_weighted=old_weighted,
        rot_weighted=rot_weighted,
        heatmap_ce=ce,
        total=total,
    )
    return total, {key: value.detach() for key, value in values.items()}


def rotation_auxiliary_loss(logits, matrices, K):
    """Return live per-sample normalized CE, and detached per-sample metrics."""
    if logits.ndim != 4 or tuple(logits.shape[1:]) != (27, 3, 72) or len(logits) == 0:
        raise ValueError("Require rotation auxiliary logits[B,27,3,72]")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite rotation auxiliary logits")
    labels = euler_bin_labels(matrices)
    if labels.shape != (len(logits), 3):
        raise ValueError("Require aligned logits and expert rotation batch")
    labels = labels.to(device=logits.device)[:, None, :].expand(-1, 27, -1)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        ce = F.cross_entropy(
            logits.float().reshape(-1, 72), labels.reshape(-1), reduction="none"
        )
        ce = ce.reshape(len(logits), 27, 3).mean((1, 2))
        per = ce * (K / math.log(72))
        correct = (logits.argmax(-1) == labels).float()
        axes = correct.mean(1)
    metrics = dict(
        rotation_aux_ce=ce,
        rotation_aux_loss=per,
        rotation_aux_accuracy=axes.mean(1),
        rotation_aux_accuracy_x=axes[:, 0],
        rotation_aux_accuracy_y=axes[:, 1],
        rotation_aux_accuracy_z=axes[:, 2],
    )
    return per, {key: value.detach() for key, value in metrics.items()}


def coefficient_loss(fields, targets, variant, K):
    if variant != "rotation_aux":
        raise ValueError("Unknown auxiliary loss variant: " + str(variant))
    context = getattr(fields, "geometry_context", {})
    if context.get("auxiliary_arm") != variant:
        raise ValueError("Auxiliary loss must match current model arm")
    logits = context.get("rotation_auxiliary_logits")
    if not isinstance(logits, torch.Tensor):
        raise ValueError("Require live same-forward rotation auxiliary logits")
    # Keep the original C graph and metric meanings without reimplementing its loss.
    original_total, original_metrics = field_coefficient_loss(
        fields, targets, "C_blend_F"
    )
    per, auxiliary_metrics = rotation_auxiliary_loss(logits, targets["R"], K)
    if original_metrics["total"].shape != per.shape:
        raise ValueError("Original and auxiliary objective batches differ")
    live_auxiliary = per.to(device="cpu", dtype=torch.float64)
    total = original_total + live_auxiliary
    metrics = dict(original_metrics, **auxiliary_metrics)
    metrics["total"] = original_metrics["total"] + live_auxiliary.detach()
    return total, metrics


def position_loss(logits, qP, target_p, centers, coordinates, moment):
    """Actual-batch mean of exact Bpost position modes and native heatmap CE."""
    if (
        logits.ndim != 4
        or tuple(logits.shape[1:]) != (3, 224, 224)
        or qP.shape != (len(logits), 3)
        or target_p.shape != qP.shape
        or centers.shape != qP.shape
    ):
        raise ValueError("Incompatible position loss inputs")
    K, sigma = float(coordinates.K), float(coordinates.sigma_b)
    if not all(math.isfinite(v) and v > 0 for v in (K, sigma)):
        raise ValueError("Require positive finite TRAIN K and sigma_b")
    local = 4 * (
        target_p.detach().to(device=qP.device, dtype=torch.float64)
        - centers.detach().to(device=qP.device, dtype=torch.float64)
    )
    modes = (K / 54) * ((12 / sigma) * (qP.double() - local)).square().sum(-1)
    with torch.no_grad():
        pixels = moment.project_points(local.float()).to(
            device=logits.device, dtype=torch.float32
        )
        y, x = torch.meshgrid(
            torch.arange(224, device=logits.device),
            torch.arange(224, device=logits.device),
            indexing="ij",
        )
        dist = (x[None, None] - pixels[:, :, 0, None, None]).square() + (
            y[None, None] - pixels[:, :, 1, None, None]
        ).square()
        labels = torch.exp(-dist / (2 * 1.5**2))
        labels = torch.where(
            labels < math.exp(-9 / 2), torch.zeros_like(labels), labels
        )
        labels = labels / (labels.sum((-1, -2), keepdim=True) + 1e-6)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        ce = (
            -(labels.flatten(2) * logits.float().flatten(2).log_softmax(-1))
            .sum(-1)
            .mean(1)
        )
    ce = ce.to(device=modes.device, dtype=torch.float64)
    return (modes + ce).mean(), dict(modes=modes, heatmap_ce=ce)
