"""Retry eligible action searches using the numerical rescue policy."""

from dataclasses import asdict, replace
import time


def choose_rescue(original, rescue, event_sink):
    """Already-certified native actions are never recalculated or replaced."""
    eligible = original.get("search_status") == "budget" or (
        original.get("search_status") == "resolution_limit"
        and original.get("search_reason")
        in (
            "max_depth_with_unresolved_upper",
            "incomplete_root:max_depth_with_unresolved_upper",
        )
    )
    if not eligible:
        return original
    started = time.perf_counter()
    result = rescue()
    event_sink(
        dict(
            stage="solver_rescue",
            native_status=original.get("search_status"),
            native_reason=original.get("search_reason"),
            native_lower=original.get("search_L"),
            rescue_status=result.get("search_status"),
            rescue_reason=result.get("search_reason"),
            rescue_lower=result.get("search_L"),
            rescue_gap=result.get("search_gap"),
            rescue_seconds=time.perf_counter() - started,
            scope="inference_only",
        )
    )
    return result if result.get("search_status") == "accuracy" else original


def install_rescue(actor, policy, event_sink, stack):
    if policy == "native":
        return
    from action_solver.solver_recovery.solver_policy import install_solver_policy

    original = actor.solve

    def solve(b, F, boxes, origin, scale, decoder):
        first = original(b, F, boxes, origin, scale, decoder)

        def rescue():
            from pose_field.regional_search import RegionalSearchConfig

            native_config = RegionalSearchConfig.from_value(decoder)
            rescue_config = replace(native_config, numeric_workers=0)
            event_sink(
                dict(
                    stage="solver_rescue_execution_config",
                    original=asdict(native_config),
                    actual=asdict(rescue_config),
                    scheduling_only_change="numeric_workers_0_for_process_local_overlay",
                )
            )
            with install_solver_policy(policy, event_sink):
                return original(b, F, boxes, origin, scale, rescue_config)

        return choose_rescue(first, rescue, event_sink)

    actor.solve = solve
    stack.callback(setattr, actor, "solve", original)
