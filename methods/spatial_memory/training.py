"""Small memory integration helpers; native scalar losses stay unchanged."""

from collections import Counter
import copy
import math
from spatial_memory import runtime


def initialize(
    cfg,
    inputs,
    branches,
    optimizer,
    initial,
    frozen,
    collision,
    output,
    verify_first_cache=False,
):
    import torch
    from spatial_memory.model import build_memory, LazyContextBridge, install_hooks
    from spatial_memory.history import SpatialHistoryEncoder

    runtime.validate_initials(initial, frozen, collision.digest(collision.named))
    original = [
        {k: v for k, v in group.items() if k != "params"}
        for group in optimizer.param_groups
    ]
    memory = build_memory(
        cfg["memory_kind"], cfg["memory"]["seed"], inputs.device
    ).train()
    named = dict(memory.named_parameters())
    expected_contract = cfg["memory"].copy()
    actual_contract = runtime.configure_model_contract(cfg, memory)
    if expected_contract != actual_contract:
        raise ValueError("CPU/GPU memory architecture contract differs")
    peak = cfg["memory"]["lr"]
    optimizer.add_param_group(
        dict(
            params=list(named.values()),
            lr=peak,
            _schedule_peak=peak,
            weight_decay=cfg["weight_decay"],
            betas=(0.9, 0.999),
            eps=1e-8,
            component="memory",
            param_names=["memory." + name for name in named],
        )
    )
    if original != [
        {k: v for k, v in group.items() if k != "params"}
        for group in optimizer.param_groups[:13]
    ]:
        raise ValueError("Native thirteen optimizer groups changed")
    actors = {name: branch.named for name, branch in branches.items()}
    actors["memory"] = named
    covered = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if (
        len(optimizer.param_groups) != 14
        or len(covered) != len(set(covered))
        or set(covered) != {id(p) for actor in actors.values() for p in actor.values()}
        or sum(p.numel() for actor in actors.values() for p in actor.values())
        != runtime.TRAINABLE_ELEMENTS
    ):
        raise ValueError("Six actor ownership/count differs")
    bridge = LazyContextBridge(memory)
    hooks = install_hooks(branches, bridge)
    history = SpatialHistoryEncoder(
        inputs, branches["global"], variant=cfg["variant"], output=output
    )
    # Materialize and checksum the observation cache before immutable checkpoint
    # bindings are assembled. This is startup work, never repeated per update.
    if hasattr(history, "prepare"):
        history.prepare()
    else:
        history._ensure_cache()
    wrapped = runtime.MemoryInputs(
        inputs, history, bridge, verify_first_cache=verify_first_cache
    )
    from joint_training.runtime import WeightedInputs

    weighted = WeightedInputs(wrapped, [1.0] * cfg["total_rows"])
    return memory, bridge, history, actors, weighted, hooks


def memory_gradient(named, active, parameter_steps):
    import torch

    values = {name: p.grad for name, p in named.items()}
    if not active:
        if any(value is not None for value in values.values()):
            raise ValueError("All-invalid memory must have no gradient/Adam decay")
        return dict(active=False, gradient_elements=0, encoder_l1=0.0, adapter_l1=0.0)
    present = {name: value for name, value in values.items() if value is not None}
    if not present or not bool(
        torch.stack([torch.isfinite(v).all() for v in present.values()]).all()
    ):
        raise ValueError("Active memory requires finite native context gradients")
    norms = {name: float(value.abs().sum()) for name, value in present.items()}
    encoder = sum(value for name, value in norms.items() if "_adapter." not in name)
    adapter = sum(value for name, value in norms.items() if "_adapter." in name)
    if adapter <= 0:
        raise ValueError("Active native losses did not reach memory adapters")
    trained_active_adapter = any(
        parameter_steps[name] > 0
        for name in present
        if name.endswith("_adapter.weight")
    )
    if trained_active_adapter and encoder <= 0:
        raise ValueError(
            "After zero-adapter first step, native losses must reach memory encoder"
        )
    return dict(
        active=True,
        gradient_elements=sum(v.numel() for v in present.values()),
        encoder_l1=encoder,
        adapter_l1=adapter,
        per_tensor_l1=norms,
        first_zero_adapter_step=not trained_active_adapter,
    )


def finish_memory_update(bridge, actors, valid, rows, denominators, parameter_steps):
    """Gate memory ownership by observed tokens and actual native supervision.

    Native FIELD/Axis denominators include every eligible native row, including
    rows whose empty memory produces zero residual and zero memory derivative.
    """
    receipt = bridge.finish(denominators)
    eligible = receipt.get("memory_eligible_row_ids")
    native_union = set(valid["field"]) | set(valid["axis"])
    if (
        not isinstance(eligible, list)
        or any(type(row) is not int for row in eligible)
        or len(eligible) != len(set(eligible))
        or not set(eligible).issubset(native_union)
        or eligible != [row for row in rows if row in set(eligible)]
    ):
        raise ValueError(
            "Observed memory rows must align with actual native supervised rows"
        )
    count = receipt.get("has_memory_count")
    if type(count) is not int or not len(eligible) <= count <= len(rows):
        raise ValueError("Actual logical observed-memory row count differs")
    if receipt.get("active") is not bool(eligible):
        raise ValueError(
            "Memory activity must equal actual observed supervised eligibility"
        )
    valid["memory"] = eligible
    gate = memory_gradient(actors["memory"], bool(eligible), parameter_steps)
    for name, parameter in actors["memory"].items():
        parameter_steps[name] += int(parameter.grad is not None)
    return receipt, gate


def memory_adam_receipt(named, optimizer, parameter_steps):
    states = {}
    for name, parameter in named.items():
        expected = parameter_steps[name]
        state = optimizer.state.get(parameter, {})
        if not expected:
            if state:
                raise ValueError(
                    "Unused memory tensor unexpectedly acquired Adam state: " + name
                )
        elif "step" not in state or float(state["step"]) != expected:
            raise ValueError("Memory Adam tensor step differs: " + name)
        states[name] = expected
    return dict(
        parameter_steps=states,
        state_entries=sum(bool(v) for v in states.values()),
        all_match_recorded_parameter_updates=True,
    )


def metadata_extra(cfg, model_config, history):
    value = dict(
        memory_contract=cfg["memory"],
        memory_kind=cfg["memory_kind"],
        memory_shape_contract=cfg["memory"]["shape_contract"],
    )
    value["history_identity"] = copy.deepcopy(history.identity)
    model_config["experiment"]["memory_contract"] = cfg["memory"]
    model_config["experiment"]["memory_kind"] = cfg["memory_kind"]
    model_config["experiment"]["memory_shape_contract"] = cfg["memory"][
        "shape_contract"
    ]
    if cfg["variant"] == "field_c1":
        from field_c1.coordinates import contract

        value["field_c1_contract"] = contract()
    return value
