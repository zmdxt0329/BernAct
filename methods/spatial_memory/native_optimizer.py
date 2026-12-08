"""Named AdamW and group-aware LR schedule for the isolated V04 control.

Only optimizer membership/hyperparameters and LR scheduling are owned here.
Model initialization, clipping, AMP, data, losses and decoder remain caller-owned.
"""

import hashlib
from pathlib import Path
import torch
from torch import nn

PEAK_LRS = {"heads": 1 / 3000, "readout": 1e-4}
PREFIX_CATEGORIES = {"head": "heads", "readout": "readout"}
WEIGHT_DECAY = 1e-4


def _require(value, message):
    if not value:
        raise ValueError(message)


def normalization_parameter_names(model):
    """Use actual Norm module types, including opaque attribute names."""
    types = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.batchnorm._BatchNorm,
        nn.modules.instancenorm._InstanceNorm,
    )
    if hasattr(nn, "RMSNorm"):
        types = (*types, nn.RMSNorm)
    result = set()
    for prefix, module in model.named_modules():
        if isinstance(module, types) or "norm" in type(module).__name__.lower():
            result.update(
                (prefix + "." if prefix else "") + name
                for name, _ in module.named_parameters(recurse=False)
            )
    result.update(
        name
        for name, _ in model.named_parameters()
        if name.rsplit(".", 1)[-1].endswith("_query")
    )
    return result


def _training_contract(training):
    _require(
        training.get("optimizer") == "torch_adamw_grouped",
        "Expected isolated named AdamW configuration",
    )
    _require(
        training.get("learning_rates") == PEAK_LRS,
        "Named group peak LR contract differs",
    )
    _require(
        training.get("learning_rate") == PEAK_LRS["heads"],
        "Legacy scalar peak must equal heads peak",
    )
    _require(tuple(training.get("betas", ())) == (0.9, 0.999), "AdamW betas differ")
    _require(
        training.get("epsilon") == 1e-8
        and training.get("weight_decay") == WEIGHT_DECAY,
        "AdamW epsilon/decay differs",
    )
    _require(
        training.get("adamw_no_decay") == "bias_norm_query", "No-decay contract differs"
    )


def build_optimizer(model, parameters, training, *, fused=False):
    """Verify the original train_epochs parameter objects, then group by name."""
    if not isinstance(model, nn.Module):
        raise TypeError("Expected the bare nn.Module")
    if type(fused) is not bool:
        raise TypeError("fused must be an explicit bool")
    _training_contract(training)
    supplied = list(parameters)
    _require(
        all(isinstance(p, nn.Parameter) for p in supplied),
        "Factory input contains a non-Parameter",
    )
    _require(
        len({id(p) for p in supplied}) == len(supplied),
        "Factory input repeats a Parameter object",
    )
    named = list(model.named_parameters())
    actual = [(name, p) for name, p in named if p.requires_grad]
    expected = {id(p) for _, p in actual}
    _require(
        len(actual) > 0 and {id(p) for p in supplied} == expected,
        "Factory input must cover all actual trainable Parameter objects exactly once",
    )
    _require(all(p.is_leaf for _, p in actual), "Expected original leaf Parameters")
    norms = normalization_parameter_names(model)
    groups = {}
    for name, parameter in actual:
        prefix = name.split(".", 1)[0]
        _require(prefix != "frontend", "Original frontend must stay completely frozen")
        _require(
            prefix in PREFIX_CATEGORIES, "Unknown trainable parameter prefix: " + name
        )
        category = PREFIX_CATEGORIES[prefix]
        leaf = name.rsplit(".", 1)[-1].lower()
        norm_like = any("norm" in piece.lower() for piece in name.split(".")[:-1])
        no_decay = (
            "bias" in leaf or leaf in ("query", "queries") or name in norms or norm_like
        )
        key = (category, no_decay)
        if key not in groups:
            peak = PEAK_LRS[category]
            groups[key] = dict(
                params=[],
                param_names=[],
                category=category,
                group_name=category + ("/no_decay" if no_decay else "/decay"),
                lr=peak,
                peak_lr=peak,
                weight_decay=0.0 if no_decay else WEIGHT_DECAY,
            )
        groups[key]["params"].append(parameter)
        groups[key]["param_names"].append(name)
    ordered = [
        groups[key]
        for category in PEAK_LRS
        for no_decay in (False, True)
        if (key := (category, no_decay)) in groups
    ]
    optimizer = torch.optim.AdamW(
        ordered,
        lr=PEAK_LRS["heads"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
        fused=fused,
    )
    parameters_once = [p for group in optimizer.param_groups for p in group["params"]]
    _require(
        len(parameters_once) == len(expected)
        and {id(p) for p in parameters_once} == expected,
        "AdamW actual group coverage changed",
    )
    optimizer.factory_manifest = dict(
        format="V04_optimizer_LR_control_named_AdamW_v1",
        algorithm="torch.optim.AdamW",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        peak_lr=PEAK_LRS["heads"],
        fused=fused,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
        trainable_tensors=len(actual),
        trainable_elements=sum(p.numel() for _, p in actual),
        frozen_frontend_names=[
            name
            for name, p in named
            if name.startswith("frontend.") and not p.requires_grad
        ],
        groups=[
            dict(
                group_name=g["group_name"],
                category=g["category"],
                peak_lr=g["peak_lr"],
                weight_decay=g["weight_decay"],
                param_names=list(g["param_names"]),
                tensor_count=len(g["params"]),
                elements=sum(p.numel() for p in g["params"]),
            )
            for g in optimizer.param_groups
        ],
        unchanged_by_factory="No clipping/scaler/model/supervision/decoder/data/RNG action.",
    )
    return optimizer


def private_optimizer(branch, cfg):
    import torch

    groups = []
    for prefix, lr in (("head.", cfg["head_lr"]), ("delta.live.", cfg["lora_lr"])):
        for decay in (True, False):
            params = [
                p
                for name, p in branch.named_parameters()
                if p.requires_grad
                and name.startswith(prefix)
                and (p.ndim > 1 and not name.endswith(".bias")) == decay
            ]
            if params:
                groups.append(
                    dict(
                        params=params,
                        lr=lr,
                        base_lr=lr,
                        weight_decay=cfg["weight_decay"] if decay else 0.0,
                    )
                )
    covered = [id(p) for g in groups for p in g["params"]]
    if len(set(covered)) != len(covered) or set(covered) != {
        id(p) for p in branch.parameters() if p.requires_grad
    }:
        raise ValueError("Optimizer must cover each private trainable exactly once")
    result = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    if result.state:
        raise ValueError("Optimizer must start empty")
    return result


def audit_optimizer(model, optimizer, training):
    expected_rates = {"heads": 1 / 3000, "readout": 1e-4}
    if training["learning_rates"] != expected_rates:
        raise ValueError("Original S optimizer peaks changed")
    named = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}
    actual = []
    rows = []
    for group in optimizer.param_groups:
        names = group["param_names"]
        category = group["category"]
        if (
            category not in expected_rates
            or group["peak_lr"] != expected_rates[category]
        ):
            raise ValueError("Actual optimizer category/peak changed")
        if len(names) != len(group["params"]):
            raise ValueError("Optimizer name/object coverage differs")
        for name, p in zip(names, group["params"]):
            if named.get(id(p), (None, None))[0] != name:
                raise ValueError("Optimizer has stale or misnamed parameter")
            if {"head": "heads", "readout": "readout"}.get(
                name.split(".", 1)[0]
            ) != category:
                raise ValueError("Actual readout/head category differs")
            if (
                name.rsplit(".", 1)[-1].lower().endswith("_query")
                and group["weight_decay"] != 0
            ):
                raise ValueError(
                    "Task-specific query must retain original query no-decay"
                )
            actual.append(id(p))
        rows.append(
            dict(
                group_name=group["group_name"],
                category=category,
                peak_lr=group["peak_lr"],
                weight_decay=group["weight_decay"],
                tensor_count=len(names),
                elements=sum(p.numel() for p in group["params"]),
            )
        )
    if len(actual) != len(set(actual)) or set(actual) != set(named):
        raise ValueError("All actual trainables must appear exactly once")
    categories = sorted({r["category"] for r in rows})
    if categories != ["heads", "readout"]:
        raise ValueError("Both trainable module categories are required")
    return dict(
        actual_categories=categories,
        groups=rows,
        exact_parameter_coverage=True,
        task_query_no_decay_suffix="_query",
        optimizer_state_entries=len(optimizer.state),
    )
