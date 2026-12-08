"""Pinned single-root certificate policy. Pure stdlib; never executes a solver."""

import math

POLICY = "certified_action_or_known_cap_failure_v1"


class KnownCertificateBudgetFailure(Exception):
    def __init__(self, payload):
        self.payload = payload
        super().__init__(
            "Trustworthy finite certificate cap reached; no action submitted"
        )


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_action(action):
    if not isinstance(action, dict):
        raise ValueError("Solver action must be structured")
    for key in ("position", "local_position"):
        x = action.get(key)
        if not isinstance(x, list) or len(x) != 3 or not all(number(v) for v in x):
            raise ValueError("Invalid candidate " + key)
    R = action.get("rotation")
    if (
        not isinstance(R, list)
        or len(R) != 3
        or any(
            not isinstance(row, list)
            or len(row) != 3
            or not all(number(v) for v in row)
            for row in R
        )
    ):
        raise ValueError("Invalid candidate rotation")
    if type(action.get("gripper")) is not int or action["gripper"] not in (0, 1):
        raise ValueError("Invalid candidate gripper")
    L, U, gap = (action.get(k) for k in ("search_L", "search_U", "search_gap"))
    if (
        not all(number(v) for v in (L, U, gap))
        or U < L
        or gap < 0
        or not math.isclose(U - L, gap, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError("Invalid certificate bounds/gap")
    if action.get("replay_path_equal") is not True or any(
        not number(action.get(k)) or not 0 <= action[k] <= 2e-12
        for k in (
            "replay_position_error",
            "replay_rotation_error",
            "replay_score_error",
        )
    ):
        raise ValueError("Untrustworthy candidate replay")
    usage = action.get("budget_usage")
    if (
        not isinstance(usage, list)
        or len(usage) != 1
        or not isinstance(usage[0], dict)
        or usage[0].get("root_id") != "0"
    ):
        raise ValueError("Expected one fixed root usage")
    root = usage[0]
    for key in (
        "expansions",
        "candidates",
        "center_probes",
        "continuous_starts",
        "remaining_nodes",
    ):
        if type(root.get(key)) is not int or root[key] < 0:
            raise ValueError("Invalid root usage " + key)
    if root["candidates"] < 1 or root["continuous_starts"] < 1:
        raise ValueError("Missing actual candidate usage")
    return root


def classify_pair(original, transported, budget):
    # Validate BOTH complete numeric records before considering any known cap.
    actions = (original, transported)
    roots = [validate_action(action) for action in actions]
    cfg = budget["effective_decoder"]
    if (
        cfg["max_depth"],
        cfg["max_root_expansions"],
        cfg["max_root_nodes"],
        cfg["epsilon"],
        cfg["tau"],
    ) != (64, 8192, 4096, 1e-8, 0.0):
        raise ValueError("Unexpected fixed comparison budget")
    failures = []
    for stage, action, root in zip(
        ("original_peak", "transported_action"), actions, roots
    ):
        status, reason = action.get("search_status"), action.get("search_reason")
        if (
            root["expansions"] > cfg["max_root_expansions"]
            or root["remaining_nodes"] > cfg["max_root_nodes"]
        ):
            raise ValueError("Usage exceeds configured cap")
        if status == "accuracy":
            if (
                reason not in ("all_roots_complete", "global_score_gap")
                or action["search_gap"] > cfg["epsilon"]
                or root.get("status") != "accuracy"
                or root.get("reason") not in ("root_score_gap", "root_queue_exhausted")
            ):
                raise ValueError("Broken accuracy certificate")
            continue
        allowed = {
            ("budget", "incomplete_root:max_root_expansions"): "max_root_expansions",
            ("budget", "incomplete_root:max_root_nodes"): "max_root_nodes",
            (
                "resolution_limit",
                "incomplete_root:max_depth_with_unresolved_upper",
            ): "max_depth_with_unresolved_upper",
        }
        cap = allowed.get((status, reason))
        if (
            cap is None
            or action["search_gap"] <= cfg["epsilon"]
            or root.get("status") != status
            or root.get("reason") != cap
            or root["remaining_nodes"] < 1
        ):
            raise ValueError("Unrecognized or inconsistent uncertified result")
        if (
            cap == "max_root_expansions"
            and root["expansions"] != cfg["max_root_expansions"]
        ):
            raise ValueError("Expansion cap lacks actual usage")
        if (
            cap != "max_root_expansions"
            and root["expansions"] >= cfg["max_root_expansions"]
        ):
            raise ValueError("Earlier expansion cap would have fired")
        if (
            cap == "max_root_nodes"
            and root["remaining_nodes"] + 1 <= cfg["max_root_nodes"]
        ):
            raise ValueError("Node cap lacks actual usage")
        # Raw serializer does not expose node.depth. The exact pinned solver
        # emits this reason only at node.depth>=configured max_depth; do not
        # invent an observed depth counter in the receipt.
        failures.append(
            dict(
                solve_stage=stage,
                status=status,
                reason=reason,
                usage=dict(root),
                configured_max_depth=cfg["max_depth"],
                depth_counter_exported=False,
            )
        )
    return (
        None
        if not failures
        else dict(
            policy=POLICY,
            inference_budget=budget,
            failed_solves=failures,
            original_action=original,
            transported_action=transported,
            action_submitted=False,
            outcome="failure",
            halt_stage=False,
        )
    )


def normalize_episode(row, error):
    if error is None:
        return row
    if (
        type(error) is not KnownCertificateBudgetFailure
        or row.get("outcome") != "unknown"
        or row.get("halt_stage") is not True
        or row.get("error_stage") != "prediction"
        or row.get("error_type") != type(error).__name__
        or row.get("error") != str(error)
        or row.get("steps") != error.payload["decision_step"]
    ):
        raise ValueError("Typed same-episode prediction failure identity mismatch")
    result = dict(row)
    result.update(
        outcome="failure",
        reason="certificate_search_cap_exhausted",
        halt_stage=False,
        known_certificate_budget_failure=error.payload,
    )
    return result
