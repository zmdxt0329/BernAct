"""Instance-only inference depth/expansion control. Pure stdlib; no solver execution."""

from dataclasses import asdict, replace

POLICY = "inference_depth64_exp8192_known_cap_failure_v1"


def override_decoder(raw_config, config_type):
    original = config_type.from_value(raw_config)
    if (
        original.max_depth,
        original.epsilon,
        original.tau,
        original.max_root_expansions,
        original.max_root_nodes,
    ) != (48, 1e-8, 0.0, 2048, 4096):
        raise ValueError(
            "Depth/expansion comparison requires original48/eps1e-8/tau0/exp2048/nodes4096"
        )
    effective = replace(original, max_depth=64, max_root_expansions=8192)
    before = asdict(original)
    after = asdict(effective)
    if {key for key in before if before[key] != after[key]} != {
        "max_depth",
        "max_root_expansions",
    }:
        raise ValueError("Only instance max_depth and max_root_expansions may change")
    return effective


def budget_receipt(effective_decoder):
    actual = asdict(effective_decoder)
    if (
        actual["max_depth"],
        actual["epsilon"],
        actual["tau"],
        actual["max_root_expansions"],
        actual["max_root_nodes"],
    ) != (64, 1e-8, 0.0, 8192, 4096):
        raise ValueError("Unexpected effective inference budget")
    return dict(
        policy=POLICY,
        raw_max_depth=48,
        raw_max_root_expansions=2048,
        effective_decoder=actual,
        only_override=["max_depth", "max_root_expansions"],
    )
