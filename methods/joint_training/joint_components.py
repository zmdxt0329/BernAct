"""Native losses, same-step component forwarding, and optimizer grouping."""

import copy
from contextlib import contextmanager
from types import SimpleNamespace

import joint_common as C

COMPONENTS = ("global", "local", "field", "axis")
FORWARD_ORDER = ("global", "field", "local", "axis")
EXPECTED = {
    "global": (22, 1693413),
    "local": (22, 1693413),
    "field": (252, 78450665),
    "axis": (10, 1647594),
}


def merge_parameter_groups(specifications):
    """Copy every native option and reject overlapping or incomplete coverage."""
    result, all_seen = [], set()
    for component, spec in specifications.items():
        expected = {id(value) for value in spec["named"].values()}
        names_by_identity = {id(value): name for name, value in spec["named"].items()}
        seen = []
        for index, group in enumerate(spec["groups"]):
            values = list(group["params"])
            identities = [id(value) for value in values]
            if len(set(identities)) != len(identities) or any(
                value in all_seen for value in identities
            ):
                raise ValueError("Optimizer duplicate parameter: " + component)
            if any(value not in expected for value in identities):
                raise ValueError(
                    "Optimizer coverage differs from native trainables: " + component
                )
            all_seen.update(identities)
            seen.extend(identities)
            copied = {key: value for key, value in group.items() if key != "params"}
            # PyTorch requires every group either to have param_names or omit
            # them. FIELD supplies native names; the other native factories do
            # not. Give all groups unambiguous joint names in parameter order,
            # while retaining FIELD's original labels as audit metadata.
            if "param_names" in group:
                copied["native_param_names"] = list(group["param_names"])
                if len(copied["native_param_names"]) != len(values):
                    raise ValueError(
                        "Native optimizer parameter-name count differs: " + component
                    )
            copied["param_names"] = [
                component + "." + names_by_identity[value] for value in identities
            ]
            copied.update(params=values, component=component, native_group_index=index)
            result.append(copied)
        if set(seen) != expected or len(seen) != len(expected):
            raise ValueError(
                "Optimizer coverage differs from native trainables: " + component
            )
    return result


def _require_rows(packet, rows):
    if packet.get("row_ids") != list(rows):
        raise ValueError("Batch logical row identity/order differs")


def eligible_indices(packet, component):
    """Select supported loss rows before native labels or model construction."""
    size = len(packet["row_ids"])
    mask = packet.get("valid_mask")
    if mask is None:
        flags = [True] * size
    else:
        flags = mask.tolist() if hasattr(mask, "tolist") else list(mask)
        if len(flags) != size or any(type(value) is not bool for value in flags):
            raise ValueError(
                "One explicit boolean eligibility flag per logical row required"
            )
        if type(packet.get("valid_count")) is not int or packet["valid_count"] != sum(
            flags
        ):
            raise ValueError("Eligibility mask and valid_count disagree")
    indices = [index for index, valid in enumerate(flags) if valid]
    if component == "global" and len(indices) != size:
        raise ValueError("GLOBAL requires all logical rows to support its native loss")
    return indices


def forward_joint(branches, inputs, rows, epoch, first=False):
    """All four native losses see exactly the same logical rows before backward."""
    rows = list(rows)
    losses, values, outputs = {}, {}, {}
    packet = inputs.get_global(rows)
    _require_rows(packet, rows)
    losses["global"], values["global"], outputs["global"] = branches[
        "global"
    ].forward_batch(packet, first)
    c1 = inputs.decode_global(outputs["global"])
    packet = inputs.get_field(rows, epoch, c1)
    _require_rows(packet, rows)
    losses["field"], values["field"], outputs["field"] = branches[
        "field"
    ].forward_batch(packet, first)
    packet = inputs.get_local(rows, epoch, c1)
    _require_rows(packet, rows)
    losses["local"], values["local"], outputs["local"] = branches[
        "local"
    ].forward_batch(packet, first)
    packet = inputs.get_axis(rows, epoch, outputs["field"])
    _require_rows(packet, rows)
    losses["axis"], values["axis"], outputs["axis"] = branches["axis"].forward_batch(
        packet, first
    )
    # FIELD's original CPU float64 geometry loss remains on its native graph;
    # the transfer joins that graph with the GPU losses for one backward call.
    total = losses["global"]
    for component in FORWARD_ORDER[1:]:
        value = losses[component]
        if hasattr(total, "device"):
            value = value.to(total.device)
        total = total + value
    # Native means are independent. Backpropagate each mean times its own
    # eligible count; logical-update normalization happens after all microbatches.
    summed = losses["global"] * branches["global"].last_weighted_denominator
    for component in FORWARD_ORDER[1:]:
        value = losses[component] * branches[component].last_weighted_denominator
        if hasattr(summed, "device"):
            value = value.to(summed.device)
        summed = summed + value
    return dict(
        losses=losses,
        values=values,
        outputs=outputs,
        total_loss=total,
        backward_loss=summed,
        row_ids=rows,
        epoch=epoch,
        forward_order=list(FORWARD_ORDER),
        weighted_denominators={
            name: branches[name].last_weighted_denominator for name in COMPONENTS
        },
        effective_batch_sizes={
            name: getattr(branches[name], "last_valid_count", len(rows))
            for name in COMPONENTS
        },
        eligible_row_ids={
            name: getattr(branches[name], "last_valid_rows", rows)
            for name in COMPONENTS
        },
    )


@contextmanager
def backend_precision(torch, component):
    """Keep each native branch's backend flags local, including backward flags."""
    before = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = component != "global"
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
        ) = before


def model_configuration(cfg, stats):
    """Original architecture plus this experiment's budget and TRAIN statistics."""
    value = copy.deepcopy(C.read(C.BASE_TRAIN / "model_config.json"))
    training = value["training"]
    training.update(
        epochs=cfg["epochs"],
        warmup_updates=cfg["warmup_updates"],
        global_batch_size=cfg["batch_size"],
        per_device_batch_size=cfg["per_device_batch_size"],
        minimum_lr_ratio=cfg["minimum_lr_ratio"],
        weight_decay=cfg["weight_decay"],
        last_batch_policy="keep_all_rows_including_tail",
    )
    training["learning_rates"] = dict(
        heads=cfg["field_head_lr"], readout=cfg["reader_lr"]
    )
    training["learning_rate"] = cfg["field_head_lr"]
    value["data"]["scene_bounds"] = list(cfg["scene_bounds"])
    value["data"]["tasks"] = list(cfg["tasks"])
    experiment = value["experiment"]
    experiment.update(
        train_count=cfg["n_base"],
        training_count=cfg["n_base"],
        epochs=cfg["epochs"],
        total_updates=C.plan(cfg)["total_updates"],
        schedule_total_updates=C.plan(cfg)["schedule_total_updates"],
        total_training_exposures=C.plan(cfg)["total_exposures"],
    )
    for key in ("K", "sigma_b", "sigma_F", "mu_b", "mu_F"):
        item = stats[key]
        experiment[key] = item.tolist() if hasattr(item, "tolist") else item
    variance = stats["sigma_b"] ** 2 + stats["sigma_F"] ** 2
    experiment["loss_weights"] = dict(
        lambda_b=stats["sigma_F"] ** 2 / variance,
        lambda_F=stats["sigma_b"] ** 2 / variance,
    )
    experiment.update(
        statistics_file=str(C.run_dir(cfg["mode"]) / "statistics.json"),
        statistics_sha256=C.sha(C.run_dir(cfg["mode"]) / "statistics.json"),
    )
    experiment["architecture"]["rotation_auxiliary"]["K"] = stats["K"]
    return value


def _axis_branch(cfg, packet, stats, device, namespace):
    import numpy as np
    import torch

    head_source = C.load("_joint_native_axis_head", C.BASE_AXIS / "axis_head.py")
    targets = C.load("_joint_native_axis_targets", C.BASE_AXIS / "axis_targets.py")
    spatial = C.load(
        "_joint_native_axis_spatial", namespace["J"] / "code/spatial_position.py"
    )
    moment = (
        spatial.JointPositionMoment(resolution=224)
        .to(device)
        .requires_grad_(False)
        .eval()
    )
    head = head_source.build_axis_head(torch).to(device).float().train()
    named = dict(head.named_parameters())
    decay, no_decay = [], []
    for name, parameter in named.items():
        (
            no_decay
            if parameter.ndim < 2
            or name.endswith("bias")
            or "norm" in name.lower()
            or "query" in name.lower()
            else decay
        ).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg["weight_decay"], group_name="decay"),
            dict(params=no_decay, weight_decay=0.0, group_name="bias_norm_query"),
        ],
        lr=cfg["axis_lr"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    for group in optimizer.param_groups:
        group["_schedule_peak"] = cfg["axis_lr"]
    precision = {}

    def forward(ids, first):
        # LiveInputs checks geometric support before any unsafe Gaussian
        # construction. Native inspect_labels independently checks its result.
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            labels, pixels, _ = targets.make_labels(
                torch,
                np,
                moment,
                packet["target_p"][ids].to(device),
                packet["target_R"][ids].to(device),
                packet["centers"][ids].to(device),
                cfg["axis_length_world_m"] * 2.0,
            )
            diagnostic = targets.inspect_labels(torch, labels, pixels)
            if diagnostic["valid"] is not True:
                raise targets.TargetPreflightFailure(
                    "Axis native labels invalid: " + repr(diagnostic)
                )
        with torch.autocast("cuda", enabled=False):
            logits = head(packet["features"][ids].to(device).float())
            per18 = -(labels.flatten(-2) * logits.flatten(-2).log_softmax(-1)).sum(-1)
            per = per18.mean((1, 2))
            loss = per
        precision.update(
            input_dtype="torch.float32",
            logits_dtype=str(logits.dtype),
            labels_dtype=str(labels.dtype),
            loss_dtype=str(loss.dtype),
            amp=False,
            grad_scaler=False,
            gradient_clipping=False,
            cuda_matmul_allow_tf32=False,
            cudnn_allow_tf32=True,
            loss_reduction="mean18_then_batch",
        )
        return loss, dict(native_CE_mean18=per.detach()), diagnostic

    return SimpleNamespace(
        component="axis",
        model=head,
        network=head,
        opt=optimizer,
        scaler=None,
        forward=forward,
        named=named,
        digest=namespace["tensor_digest"],
        scheduler=None,
        extra=dict(
            architecture=head_source.architecture_metadata(),
            input_scale=4,
            ell_world_m=cfg["axis_length_world_m"],
            ell_n=cfg["axis_length_world_m"] * 2.0,
            fresh=True,
            C4_loss=False,
            loss="native_soft_target_CE_mean18_then_batch",
            extra_losses=False,
            decoder_calls=0,
            gradient_clipping=False,
        ),
        forward_precision=precision,
        _moment=moment,
    )


class NativeComponent:
    def __init__(self, branch, packet, torch):
        self.branch, self.packet, self.torch = branch, packet, torch
        self.last_output = None
        self._native_forward_count = 0
        if branch.component == "global":
            # The historical loss returns its U0 guard instead of logits.
            # A read-only output hook exposes the exact same-forward logits.
            self._hook = branch.model.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self.last_output = output

    def __getattr__(self, name):
        return getattr(self.branch, name)

    def _full_field_output(self, packet, indices, gate):
        """Detached full-row qR for downstream crops; no unsupported targets."""
        if len(indices) == len(packet["row_ids"]):
            return gate
        torch = self.torch
        parameter = next(iter(self.named.values()))
        qhat = parameter.new_zeros((len(packet["row_ids"]), 3)).double()
        selected = set(indices)
        missing = [
            index for index in range(len(packet["row_ids"])) if index not in selected
        ]
        # Native position qR depends only on big_features. This path performs no
        # reader/coefficient/rotation forward and constructs no target labels.
        # NativePositionHead contains ConvexUpSample (with_bn=False), no dropout;
        # the missing-row inference therefore consumes no dropout RNG state.
        with (
            backend_precision(torch, "field"),
            torch.no_grad(),
            torch.autocast("cuda", enabled=False),
        ):
            if indices:
                qhat[indices] = gate.geometry_context["qhat"].detach()
            big = packet["big_features"][missing].to(parameter.device).float()
            logits = self.model.head.position_heatmap(big)
            predicted, _ = self.model.position_moment(logits)
            qhat[missing] = predicted.detach()
        return SimpleNamespace(
            geometry_context=dict(
                qhat=qhat.detach(),
                full_logical_rows=True,
                eligible_row_ids=list(self.last_valid_rows),
                ineligible_qhat_source="same_current_native_position_head_no_grad",
            )
        )

    def forward_batch(self, packet, first):
        self.packet.clear()
        self.packet.update(packet)
        indices = eligible_indices(packet, self.component)
        self.last_logical_count = len(packet["row_ids"])
        self.last_valid_count = len(indices)
        self.last_weighted_denominator = 0.0
        self.last_valid_rows = [packet["row_ids"][index] for index in indices]
        if not indices:
            # No native labels, graph, gradients or AdamW momentum/decay for
            # an all-invalid component. Other branches still share one step.
            self.last_gate = dict(
                active=False, valid_count=0, logical_count=self.last_logical_count
            )
            zero = next(iter(self.named.values())).new_zeros(())
            output = (
                self._full_field_output(packet, indices, None)
                if self.component == "field"
                else self.last_gate
            )
            return zero, dict(valid_count=0, all_invalid_no_native_forward=True), output
        first_native = first or self._native_forward_count == 0
        with backend_precision(self.torch, self.component):
            loss, values, gate = self.branch.forward(indices, first_native)
        if self.component == "global":
            per = values["heatmap_ce"]
        elif self.component == "local":
            per = values["modes"] + values["heatmap_ce"]
        else:
            per = loss
        from joint_training.batch_policy import weighted_numerator

        weights = [packet["sample_weights"][index] for index in indices]
        numerator, denominator = weighted_numerator(per, weights)
        self.last_weighted_denominator = denominator
        loss = numerator / denominator
        self._native_forward_count += 1
        self.last_gate = gate
        output = (
            self.last_output
            if self.component == "global"
            else (
                self._full_field_output(packet, indices, gate)
                if self.component == "field"
                else gate
            )
        )
        return loss, values, output

    def release_batch(self):
        self.last_output = None
        self.last_gate = None
        self.packet.clear()
        readout = getattr(self.model, "readout", None)
        if readout is not None and hasattr(readout, "last_node_audit"):
            readout.last_node_audit = None
