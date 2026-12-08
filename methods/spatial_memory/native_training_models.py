"""Construction of the original five fresh native actors from the official weights."""

import random
from types import SimpleNamespace

import numpy as np
import torch

from native_model import (
    coefficient_coordinates,
    field_model,
    frozen_rvt2,
    global_adapter,
    global_head,
    global_model,
    local_position,
)
from tensor_digest import tensor_digest
from . import native_objectives, native_optimizer, training_assets


def _global_branch(cfg, model_config, packet, device, weights):
    model = (
        global_model.build_model(
            frozen_rvt2.suffix_state(weights),
            frozen_rvt2.global_head_checkpoint(weights),
        )
        .to(device)
        .train()
    )
    optimizer = torch.optim.AdamW(
        global_adapter.optimizer_groups(model), betas=(0.9, 0.999), eps=1e-8
    )
    precision = {}

    def forward(ids, first):
        logits = model(
            packet["global_tokens"][ids].to(device),
            packet["global_features"][ids].to(device),
        )
        loss, per_sample = global_head.native_heatmap_ce(
            logits, packet["target_uv"][ids].to(device)
        )
        precision.update(
            prefix_dtype=str(packet["global_tokens"].dtype),
            old_global_dtype=str(packet["global_features"].dtype),
            logits_dtype=str(logits.dtype),
            cuda_autocast_enabled=torch.is_autocast_enabled("cuda"),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            grad_scaler_constructed=False,
        )
        return loss, dict(heatmap_ce=per_sample), model.last_u0_receipt

    return (
        model,
        optimizer,
        forward,
        tensor_digest,
        precision,
        dict(precision="FP32 suffix/head, MATH SDPA, TF32false, clip1"),
    )


def _local_branch(cfg, model_config, packet, stats, device, weights):
    model = (
        local_position.build_branch(
            "private_lora",
            frozen_rvt2.local_head_state(weights),
            frozen_rvt2.suffix_state(weights),
        )
        .to(device)
        .train()
    )
    optimizer = native_optimizer.private_optimizer(
        model,
        dict(
            head_lr=cfg["position_head_lr"],
            lora_lr=cfg["lora_lr"],
            weight_decay=cfg["weight_decay"],
        ),
    )
    coordinates = SimpleNamespace(K=stats["K"], sigma_b=stats["sigma_b"])
    precision = {}

    def forward(ids, first):
        logits, q, diagnostic = model(
            packet["big_features"][ids].to(device),
            packet["local_tokens"][ids].to(device),
            verify_zero=first,
        )
        if logits.dtype != torch.float32 or q.dtype != torch.float64:
            raise ValueError("Original FP32 local head and FP64 moment required")
        loss, values = native_objectives.position_loss(
            logits,
            q,
            packet["target_p"][ids].to(device),
            packet["centers"][ids].to(device),
            coordinates,
            model.moment,
        )
        precision.update(
            big_features_dtype=str(packet["big_features"].dtype),
            suffix_tokens_dtype=str(packet["local_tokens"].dtype),
            logits_dtype=str(logits.dtype),
            q_dtype=str(q.dtype),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            grad_scaler_constructed=False,
        )
        return loss, values, diagnostic.get("zero_anchor_gate")

    return (
        model,
        optimizer,
        forward,
        tensor_digest,
        precision,
        dict(
            precision="FP16 suffix, FP32 head, FP64 moment, no scaler or finite clipping",
            K=coordinates.K,
            sigma_b=coordinates.sigma_b,
        ),
    )


def _field_branch(cfg, model_config, packet, stats, device):
    coordinates = coefficient_coordinates.CoefficientCoordinates(stats)
    cfg_vision = model_config["vision"]
    model = field_model.RotationAuxPolicy(
        cfg_vision,
        model_config["domain"],
        model_config["joint_readout"],
        model_config["coefficient_head"],
        renderer=None,
        coefficient_coordinates=coordinates,
    )
    state_digest = field_model.S.state_digest
    raw_u0 = state_digest(
        {n: p for n, p in model.named_parameters() if p.requires_grad}
    )
    if raw_u0 != model_config["experiment"]["expected_trainable_U0_sha256"]:
        raise ValueError("Original registered fresh FIELD initialization differs")
    full_u0 = state_digest(model.state_dict())
    model.to(device).train()

    def forbidden(*args, **kwargs):
        raise RuntimeError("FIELD trains from the supplied frozen observation tensors")

    model.encode_frozen = model._renderer = model.frontend.forward = forbidden
    for visual in (
        model.frontend.global_encoder,
        model.frontend.local_encoder,
        model.frontend.heatmap_head,
    ):
        visual.forward = forbidden
    normalization = coefficient_coordinates.install_output_transform(model, coordinates)

    def preserve_geometry(module, args, physical):
        context = physical.standardized_source_fields.geometry_context
        if context.get("coefficient_coordinates") is not coordinates:
            raise ValueError("FIELD physical output changed coefficient coordinates")
        physical.geometry_context = context

    model.register_forward_hook(preserve_geometry)
    model.configure_reader_checkpointing(False)
    model.config["rotation_auxiliary"]["K"] = stats["K"]
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = native_optimizer.build_optimizer(
        model, parameters, model_config["training"], fused=False
    )
    optimizer_receipt = native_optimizer.audit_optimizer(
        model, optimizer, model_config["training"]
    )
    for group in optimizer.param_groups:
        group["_schedule_peak"] = group["peak_lr"]
        group["lr"] *= 1.0 / cfg["warmup_updates"]
    precision = {}
    boxes = model.decoder_boxes.detach().cpu()

    def forward(ids, first):
        frozen = {
            key: packet[key][ids].to(device).float()
            for key in ("big_features", "hand_features", "centers", "language_eot")
        }
        targets = {
            key: packet["target_" + key][ids].to(device) for key in ("p", "R", "g")
        }
        with torch.autocast("cuda", enabled=False):
            fields = model(
                None,
                None,
                None,
                packet["proprio"][ids].to(device),
                boxes,
                language_features=None,
                frozen_features=frozen,
            )
            if first:
                fields.geometry_context["qhat"].retain_grad()
            loss, values = native_objectives.coefficient_loss(
                fields, targets, "rotation_aux", stats["K"]
            )
        precision.update(
            frozen_input_dtypes={
                key: str(value.dtype) for key, value in frozen.items()
            },
            proprio_dtype=str(packet["proprio"].dtype),
            head_logits_dtype=str(fields.geometry_context["logits"].dtype),
            loss_dtype=str(loss.dtype),
            cuda_autocast_enabled=torch.is_autocast_enabled("cuda"),
            grad_scaler_constructed=False,
            CPU_geometry_and_coefficient_loss="original_float64",
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            reader_checkpointing=False,
        )
        return loss, values, fields

    return (
        model,
        optimizer,
        forward,
        state_digest,
        precision,
        dict(
            auxiliary_rotation_coordinates="world",
            auxiliary_metric_prefix="rotation_aux_",
            field_variant="original_world_F_world_aux",
            full_field_U0=full_u0,
            raw_trainable_U0=raw_u0,
            physical_parameterization_unchanged_from_original=True,
            trained_FIELD_checkpoint_loaded=False,
            normalization=normalization,
            reader_checkpointing=dict(enabled=False),
            optimizer_receipt=optimizer_receipt,
            auxiliary_K=stats["K"],
        ),
    )


def _wrap(name, arguments):
    model, optimizer, forward, digest, precision, extra = arguments
    for group in optimizer.param_groups:
        group.setdefault("_schedule_peak", group["lr"])
    return SimpleNamespace(
        component=name,
        model=model,
        network=model,
        opt=optimizer,
        scaler=None,
        forward=forward,
        named={n: p for n, p in model.named_parameters() if p.requires_grad},
        digest=digest,
        scheduler=None,
        extra=extra,
        forward_precision=precision,
    )


def build_components(components, cfg, templates, stats, device):
    c = components.C
    model_config = components.model_configuration(cfg, stats)
    c.write(c.run_dir(cfg["mode"]) / "model_configuration.json", model_config)
    runtime_stats = dict(stats)
    for key in ("mu_b", "mu_F"):
        runtime_stats[key] = torch.as_tensor(stats[key], dtype=torch.float64)
    weights = frozen_rvt2.load_rvt2_state(training_assets.rvt2_path())
    mvt1, mvt2 = (frozen_rvt2.stage_state(weights, name) for name in ("mvt1", "mvt2"))
    branches = {}
    for name in components.COMPONENTS:
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed(cfg["seed"])
        packet = templates[name]
        if name == "global":
            branch = _wrap(
                name, _global_branch(cfg, model_config, packet, device, mvt1)
            )
        elif name == "local":
            branch = _wrap(
                name,
                _local_branch(cfg, model_config, packet, runtime_stats, device, mvt2),
            )
        elif name == "field":
            branch = _wrap(
                name, _field_branch(cfg, model_config, packet, runtime_stats, device)
            )
        else:
            branch = components._axis_branch(
                cfg,
                packet,
                runtime_stats,
                device,
                dict(J=c.BASE_AXIS, tensor_digest=tensor_digest),
            )
        actual = (
            len(branch.named),
            sum(value.numel() for value in branch.named.values()),
        )
        if (
            actual != components.EXPECTED[name]
            or branch.opt.state
            or branch.scaler is not None
        ):
            raise ValueError(
                f"Fresh native trainable/optimizer contract failed for {name}"
            )
        branch.extra.update(
            joint=True,
            mode=cfg["mode"],
            history_mutated=False,
            statistics_sha256=c.sha(c.run_dir(cfg["mode"]) / "statistics.json"),
        )
        branches[name] = components.NativeComponent(branch, packet, torch)
    groups = components.merge_parameter_groups(
        {
            name: dict(named=branch.named, groups=branch.opt.param_groups)
            for name, branch in branches.items()
        }
    )
    optimizer = torch.optim.AdamW(groups, fused=False)
    for branch in branches.values():
        branch.branch.opt = optimizer
        branch.branch.scheduler = None
    return branches, optimizer, model_config
