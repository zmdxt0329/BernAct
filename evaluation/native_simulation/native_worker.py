"""Run one BernAct evaluation shard with the upstream RLBench evaluator."""

from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
import types


HORIZON = 25


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    """Convert diagnostics without importing or depending on a numeric stack."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if hasattr(value, "detach"):
        return safe(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    if hasattr(value, "item"):
        return safe(value.item())
    return str(value)


def error_details(error):
    return dict(
        type=type(error).__name__, error=str(error), traceback=traceback.format_exc()
    )


class InferenceTimer:
    """CUDA-synchronized host-wall prediction latency, including failed solves."""

    def __init__(
        self, synchronize, sink, *, clock=time.perf_counter, timestamp=timestamp
    ):
        self.synchronize = synchronize
        self.sink = sink
        self.clock = clock
        self.timestamp = timestamp
        self.attempts = 0
        self.languages = set()
        self.last_record = None

    def run(self, prediction, metadata):
        language = metadata.get("language")
        record = dict(
            metadata,
            prediction_attempt=self.attempts,
            cold_first_prediction=self.attempts == 0,
            cold_language=language not in self.languages,
            started_at=self.timestamp(),
            status="pending",
            ignore_collisions=None,
            inference_seconds=None,
            prediction_called=False,
            synchronization="torch.cuda.synchronize before/after",
        )
        self.attempts += 1
        self.languages.add(language)
        started = None
        primary_error = None
        try:
            self.synchronize()
            started = self.clock()
            record["prediction_called"] = True
            result = prediction()
            record["ignore_collisions"] = int(result[1][-1])
            record["status"] = "ok"
            return result
        except BaseException as error:
            primary_error = error
            record.update(status="error", prediction_error=error_details(error))
            raise
        finally:
            try:
                if started is not None:
                    self.synchronize()
                    record["inference_seconds"] = self.clock() - started
            except BaseException as error:
                record.update(
                    status="synchronization_error",
                    synchronization_error=error_details(error),
                )
                if primary_error is None:
                    raise
            finally:
                record["finished_at"] = self.timestamp()
                record.update(
                    seconds=record["inference_seconds"],
                    first_prediction=record["cold_first_prediction"],
                    language_cold=record["cold_language"],
                    successful_prediction=record["status"] == "ok",
                    collision_variant="joint_trained",
                )
                self.last_record = safe(record)
                self.sink(self.last_record)


def known_budget_class(predictor):
    candidate = getattr(predictor, "known_budget_failure_class", None)
    if candidate is None:
        method = getattr(predictor, "predict", None)
        candidate = getattr(method, "__globals__", {}).get(
            "KnownCertificateBudgetFailure"
        )
    return (
        candidate
        if isinstance(candidate, type) and issubclass(candidate, Exception)
        else None
    )


class NativePolicyAdapter:
    """Minimal YARR agent: native prepped tensors and TEST targets are not inputs."""

    training = False

    def __init__(self, predictor, act_result_type, timer):
        self.predictor = predictor
        self.act_result_type = act_result_type
        self.timer = timer
        self.env = None
        self.entry = {}
        self.decision = 0
        self.pending_policy_failure = None
        self.last_prediction = None
        self.train_compatibility_calls = 0

    def bind_environment(self, env, entry):
        self.env, self.entry = env, dict(entry)

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        # Upstream calls train() after evaluation. Never thaw inference modules.
        self.train_compatibility_calls += 1
        self.training = False
        return self

    def reset(self):
        self.decision = 0
        self.pending_policy_failure = None
        self.last_prediction = None

    def act(self, step, observation, deterministic=False):
        if deterministic is not True:
            raise ValueError("Native TEST policy must be deterministic")
        if self.env is None or self.decision >= HORIZON:
            raise RuntimeError("Policy action outside a bound native horizon25 episode")
        raw = getattr(self.env, "_evaluation_raw_observation", None)
        if raw is None:
            raise RuntimeError("Native same-frame raw observation is unavailable")
        language = self.env._lang_goal
        if not isinstance(language, str) or not language:
            raise RuntimeError("Native reset did not supply a language goal")
        decision = self.decision
        self.decision += 1
        metadata = dict(
            self.entry, decision_step=decision, language=language, horizon=HORIZON
        )

        def predict_action():
            # Native eval decorates its entire rollout with no_grad. The pinned
            # predictor guards its frozen neural forwards itself; its continuous
            # candidate refinement requires the original ambient grad context.
            with self.predictor.torch.enable_grad():
                prediction = self.predictor.predict(
                    raw, language, decision, horizon=HORIZON
                )
            action = self.predictor.apply(
                self.predictor.native.normalized_action_to_rlbench(
                    prediction, self.predictor.scene_bounds
                )
            )
            if len(action) != 9 or float(action[-1]) not in (0.0, 1.0):
                raise ValueError(
                    "The native policy must return nine action values and a binary collision flag"
                )
            return prediction, action

        try:
            prediction, action = self.timer.run(predict_action, metadata)
        except Exception as error:
            expected = known_budget_class(self.predictor)
            if expected is None or type(error) is not expected:
                raise
            self.pending_policy_failure = dict(
                reason="certificate_search_cap_exhausted",
                error_type=type(error).__name__,
                error=str(error),
                payload=safe(getattr(error, "payload", None)),
                action_submitted=False,
            )
            return self.act_result_type(None)
        self.last_prediction = prediction
        return self.act_result_type(action)


def retained_depth_factory(original_factory, camera_names):
    """Keep the depth already rendered for native point clouds, in native units."""

    def create(*args, **kwargs):
        config = original_factory(*args, **kwargs)
        for name in camera_names:
            camera = getattr(config, name + "_camera")
            if not camera.point_cloud or camera.depth_in_meters:
                raise ValueError(
                    "Expected native normalized-depth point-cloud configuration"
                )
            camera.depth = True
        return config

    return create


def metric_observation_copy(observation, camera_names):
    """Use exactly the native near+depth*(far-near) conversion on a shallow copy."""
    metric = copy.copy(observation)
    for name in camera_names:
        depth = getattr(observation, name + "_depth", None)
        if depth is None:
            raise RuntimeError("Current native normalized depth is missing: " + name)
        near = observation.misc[name + "_camera_near"]
        far = observation.misc[name + "_camera_far"]
        setattr(metric, name + "_depth", near + depth * (far - near))
    return metric


def capture_environment_class(
    native_env_type, adapter, action_sink, transition_type, raw_transform=None
):
    """Observe native methods; use native reset/extract/step unchanged for actions."""

    class RawObservationEnvironment(native_env_type):
        def extract_obs(self, observation, *args, **kwargs):
            self._evaluation_original_raw_observation = observation
            self._evaluation_raw_observation = observation
            extracted = super().extract_obs(observation, *args, **kwargs)
            if raw_transform is not None:
                self._evaluation_raw_observation = raw_transform(observation)
            return extracted

        def step(self, act_result):
            started = time.perf_counter()
            before = dict(getattr(self, "_error_type_counts", {}))
            inference = adapter.timer.last_record or {}
            record = dict(
                adapter.entry,
                decision_step=adapter.decision - 1,
                started_at=timestamp(),
                action=safe(act_result.action),
                action_submitted=False,
                ignore_collisions=1,
                inference_seconds=inference.get("inference_seconds"),
                prediction_attempt=inference.get("prediction_attempt"),
            )
            try:
                if adapter.pending_policy_failure is not None:
                    failure = adapter.pending_policy_failure
                    adapter.pending_policy_failure = None
                    transition = transition_type(
                        self._previous_obs_dict,
                        0.0,
                        True,
                        info=dict(policy_failure=failure, action_submitted=False),
                    )
                    record.update(
                        execution_status="policy_failure", policy_failure=failure
                    )
                else:
                    record["action_submitted"] = True
                    transition = super().step(act_result)
                    after = getattr(self, "_error_type_counts", {})
                    errors = {
                        key: after.get(key, 0) - before.get(key, 0)
                        for key in set(before) | set(after)
                        if after.get(key, 0) > before.get(key, 0)
                    }
                    if errors:
                        native_error = getattr(self, "_last_exception", None)
                        detail = dict(
                            counter_delta=errors,
                            type=type(native_error).__name__ if native_error else None,
                            error=str(native_error) if native_error else None,
                        )
                        transition.info["native_action_error"] = detail
                        record.update(
                            execution_status="native_action_error",
                            native_action_error=detail,
                        )
                    else:
                        record["execution_status"] = "executed"
                record.update(
                    reward=float(transition.reward), terminal=bool(transition.terminal)
                )
                transition.info["native_step_seconds"] = time.perf_counter() - started
                return transition
            except BaseException as error:
                record.update(
                    execution_status="unknown",
                    infrastructure_error=error_details(error),
                )
                raise
            finally:
                record.update(
                    native_step_seconds=time.perf_counter() - started,
                    finished_at=timestamp(),
                )
                action_sink(safe(record))

    return RawObservationEnvironment


def logged_generator(original, adapter, plan, tasks, outcome_sink):
    """Wrap the original generator for accounting; never drive or copy its loop."""
    next_episode = 0

    def generate(generator_self, *args, **kwargs):
        nonlocal next_episode
        env = kwargs["env"]
        if next_episode >= len(plan):
            raise RuntimeError(
                "Native evaluator requested more episodes than the fixed plan"
            )
        entry = plan[next_episode]
        next_episode += 1
        if kwargs["eval_demo_seed"] != entry["episode_number"]:
            raise RuntimeError("Native evaluator episode seed differs from fixed plan")
        adapter.bind_environment(env, entry)
        started, started_at = time.perf_counter(), timestamp()
        counter_before = dict(getattr(env, "_error_type_counts", {}))
        predictions_before = adapter.timer.attempts
        transitions, last, native_steps = 0, None, 0.0
        row = dict(
            entry,
            started_at=started_at,
            attempted=True,
            success=None,
            outcome="unknown",
            reason="native_rollout_not_completed",
            infrastructure_error=None,
            horizon=HORIZON,
        )
        try:
            for transition in original(generator_self, *args, **kwargs):
                actual_task = tasks[transition.info["active_task_id"]]
                if actual_task != entry["task"]:
                    raise RuntimeError(
                        "Native active task differs from fixed episode plan"
                    )
                last = transition
                transitions += 1
                native_steps += float(transition.info.get("native_step_seconds", 0.0))
                yield transition
            if last is None:
                raise RuntimeError("Native rollout returned no transition")
            success = float(last.reward) > 99
            policy_failure = last.info.get("policy_failure")
            native_error = last.info.get("native_action_error")
            if success:
                reason = "official_success"
            elif policy_failure:
                reason = policy_failure["reason"]
            elif native_error:
                errors = native_error["counter_delta"]
                reason = (
                    "native_ik_error"
                    if errors.get("IKError")
                    else "native_configuration_path_error"
                    if errors.get("ConfigurationPathError")
                    else "native_invalid_action_error"
                )
            elif last.timeout:
                reason = "horizon_exhausted"
            else:
                reason = "native_terminal_without_success"
            row.update(
                success=success,
                outcome="success" if success else "failure",
                reason=reason,
                native_reward=float(last.reward),
                timeout=bool(last.timeout),
                policy_failure=policy_failure,
                native_action_error=native_error,
            )
        except BaseException as error:
            row.update(
                reason="infrastructure_or_policy_error",
                infrastructure_error=error_details(error),
            )
            raise
        finally:
            after = getattr(env, "_error_type_counts", {})
            row.update(
                transitions=transitions,
                language=getattr(env, "_lang_goal", None),
                prediction_attempts=adapter.timer.attempts - predictions_before,
                native_step_seconds=native_steps,
                planner_error_counter_delta={
                    key: after.get(key, 0) - counter_before.get(key, 0)
                    for key in set(after) | set(counter_before)
                    if after.get(key, 0) != counter_before.get(key, 0)
                },
                episode_seconds=time.perf_counter() - started,
                finished_at=timestamp(),
            )
            outcome_sink(safe(row))

    return generate


def summarize(rows, plan):
    expected = {entry["episode_uid"]: entry for entry in plan}
    if len(expected) != len(plan):
        raise ValueError("Duplicate planned episode UID")
    observed = {}
    for row in rows:
        uid = row["episode_uid"]
        if uid not in expected or uid in observed:
            raise ValueError("Duplicate or unplanned episode outcome: " + uid)
        if any(row.get(key) != value for key, value in expected[uid].items()):
            raise ValueError("Outcome differs from the fixed episode plan: " + uid)
        observed[uid] = row
    unknown = [
        uid
        for uid in expected
        if uid not in observed
        or observed[uid].get("infrastructure_error")
        or type(observed[uid].get("success")) is not bool
    ]
    successes = sum(row.get("success") is True for row in rows)
    failures = sum(
        row.get("success") is False and not row.get("infrastructure_error")
        for row in rows
    )
    result = dict(
        planned_episodes=len(plan),
        observed_episodes=len(rows),
        attempted_episodes=len(rows),
        unknown_episodes=len(unknown),
        unknown_episode_uids=unknown,
        successes=successes,
        failures=failures,
        complete=not unknown,
        success_rate=successes / len(plan) if plan and not unknown else None,
        success_percent=100 * successes / len(plan) if plan and not unknown else None,
        known_outcome_denominator=successes + failures,
        known_outcome_success_rate=successes / (successes + failures)
        if successes + failures
        else None,
    )
    task_names = list(dict.fromkeys(entry["task"] for entry in plan))
    result["per_task"] = {}
    for task in task_names:
        selected = [entry for entry in plan if entry["task"] == task]
        task_rows = [row for row in rows if row["task"] == task]
        task_unknown = sum(entry["episode_uid"] in unknown for entry in selected)
        task_success = sum(row.get("success") is True for row in task_rows)
        result["per_task"][task] = dict(
            planned=len(selected),
            observed=len(task_rows),
            successes=task_success,
            unknown=task_unknown,
            success_percent=100 * task_success / len(selected)
            if not task_unknown
            else None,
        )
    return result


def duration_statistics(values):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return dict(
            count=0,
            sum_seconds=0.0,
            mean_seconds=None,
            median_seconds=None,
            p95_seconds=None,
        )
    return dict(
        count=len(values),
        sum_seconds=sum(values),
        mean_seconds=statistics.mean(values),
        median_seconds=statistics.median(values),
        p95_seconds=values[max(0, math.ceil(0.95 * len(values)) - 1)],
    )


def inference_statistics(records, rows):
    outcomes = {row["episode_uid"]: row.get("outcome", "unknown") for row in rows}
    groups = dict(
        all=records,
        cold_first_prediction=[r for r in records if r["cold_first_prediction"]],
        cold_language=[r for r in records if r["cold_language"]],
        steady=[
            r
            for r in records
            if not r["cold_first_prediction"] and not r["cold_language"]
        ],
        success_episodes=[
            r for r in records if outcomes.get(r["episode_uid"]) == "success"
        ],
        failure_episodes=[
            r for r in records if outcomes.get(r["episode_uid"]) == "failure"
        ],
        unknown_episodes=[
            r for r in records if outcomes.get(r["episode_uid"], "unknown") == "unknown"
        ],
    )
    return {
        name: dict(
            duration_statistics(record.get("inference_seconds") for record in group),
            attempted_predictions=len(group),
            failed_predictions=sum(r["status"] != "ok" for r in group),
        )
        for name, group in groups.items()
    }


def run_native_repeat(
    native,
    adapter,
    plan,
    tasks,
    test_root,
    native_output,
    eval_episodes,
    outcome_sink,
    action_sink,
    transition_type,
):
    original_env = native.CustomMultiTaskRLBenchEnv
    original_generator = native.RolloutGenerator.generator
    original_utils = native.utils
    native.utils = types.SimpleNamespace(**vars(original_utils))
    native.utils.create_obs_config = retained_depth_factory(
        original_utils.create_obs_config, native.CAMERAS
    )
    native.CustomMultiTaskRLBenchEnv = capture_environment_class(
        original_env,
        adapter,
        action_sink,
        transition_type,
        raw_transform=lambda observation: metric_observation_copy(
            observation, native.CAMERAS
        ),
    )
    native.RolloutGenerator.generator = logged_generator(
        original_generator, adapter, plan, tasks, outcome_sink
    )
    try:
        return native.eval(
            agent=adapter,
            tasks=tasks,
            eval_datafolder=str(test_root),
            start_episode=0,
            eval_episodes=eval_episodes,
            episode_length=HORIZON,
            replay_ground_truth=False,
            device=0,
            headless=True,
            logging=True,
            log_dir=str(native_output),
            verbose=True,
            save_video=False,
        )
    finally:
        native.RolloutGenerator.generator = original_generator
        native.CustomMultiTaskRLBenchEnv = original_env
        native.utils = original_utils


def summary_iterator(path):
    from tensorboard.backend.event_processing.event_file_loader import (
        RawEventFileLoader,
    )
    from tensorboard.compat.proto.event_pb2 import Event

    # Raw decoding preserves simple_value as returned by TensorFlow's reader.
    for record in RawEventFileLoader(str(path)).Load():
        yield Event.FromString(record)


def load_native_eval():
    from bernact_paths import UPSTREAM
    from runtime_environment import machine

    for path in reversed(machine.import_paths()):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    simulator_packages = machine.simulator_import_path()
    if simulator_packages.is_dir() and str(simulator_packages) not in sys.path:
        sys.path.append(str(simulator_packages))

    source = UPSTREAM / "RVT/rvt/eval.py"
    tree = ast.parse(source.read_text())
    logger_imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "tensorflow.python.summary.summary_iterator"
    ]
    if len(logger_imports) != 1:
        raise RuntimeError("Unexpected upstream evaluator logger import")
    tree.body.remove(logger_imports[0])
    module = types.ModuleType("_bernact_rvt2_eval")
    module.__file__ = str(source)
    module.summary_iterator = summary_iterator
    sys.modules[module.__name__] = module
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


def run_worker(request, route):
    """Numeric/simulator boundary: called only by root-launched fresh workers."""
    E = route
    mode, epoch, repeat = (request[key] for key in ("mode", "epoch", "repeat"))
    output = E.owned(request["output"])
    if not output.is_relative_to(E.output_root(mode).resolve()):
        raise ValueError(
            "Output must belong to the selected mode's isolated evaluation leaf"
        )
    if output.exists() and any(
        path.name not in {"cache", "worker.log", "authorization.json"}
        for path in output.iterdir()
    ):
        raise FileExistsError(
            "Fresh worker output required; prior outcomes are immutable"
        )
    output.mkdir(parents=True, exist_ok=True)
    assigned = E.gpu(mode)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != assigned["uuid"]:
        raise RuntimeError(
            "Fresh process must select its assigned GPU UUID before Python startup"
        )
    # Isolate incidental relative simulator/library files and all deferred caches.
    for key in ("HF_HOME", "NUMBA_CACHE_DIR", "PIP_CACHE_DIR", "XDG_DATA_HOME"):
        folder = output / "cache" / key.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    for key in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "__GL_SHADER_DISK_CACHE_PATH",
    ):
        path = os.environ.get(key)
        if not path or not Path(path).resolve().is_relative_to(output / "cache"):
            raise RuntimeError(
                "Worker cache environment was not isolated before startup: " + key
            )
    os.chdir(output)
    tasks = list(request["tasks"])
    plan = E.episode_plan(mode, epoch, repeat, tasks=tasks)
    if request["diagnostic"]:
        plan = [entry for entry in plan if entry["episode_number"] == 0]
    expected_count = 1 if request["diagnostic"] else 25
    if (
        len(tasks) != 1
        or len(plan) != expected_count
        or request["eval_episodes"] != expected_count
    ):
        raise ValueError(
            "A native shard must run one task with the requested TEST episode count"
        )
    rows, inferences, actions = [], [], []
    started, started_at = time.perf_counter(), timestamp()
    fatal = None
    predictor = None
    sources = authorization = None
    final_proof = dict(
        parameters_and_buffers_unchanged=False,
        optimizer_steps_performed=0,
        all_modules_eval=False,
        checkpoint_adoption_audited=False,
    )
    timings = dict(
        model_loading_seconds=None,
        native_import_seconds=None,
        evaluation_seconds=None,
        final_audit_seconds=None,
    )
    protocol = dict(
        request,
        episode_plan=plan,
        task_names=tasks,
        planned_episodes=len(plan),
        physical_gpu=assigned["index"],
        gpu_uuid=assigned["uuid"],
        pid=os.getpid(),
        repeat_seed=repeat,
        source_split="test",
        training=False,
        labels_used_online=False,
        fixed_ignore_collisions=None,
        videos=False,
        replay_ground_truth=False,
        concurrency_limit=os.environ.get("EVAL_CONCURRENCY_LIMIT"),
        active_at_launch=os.environ.get(
            "EVAL_ACTIVE_AT_LAUNCH", os.environ.get("ACTIVE_AT_LAUNCH")
        ),
        started_at=started_at,
        seed_note="External repeat seed matches prior official campaign; native reset restores saved demo RNG",
        native_action_mode="MoveArmThenGripper(EndEffectorPoseViaPlanning2(), Discrete())",
        native_control="Original RVT eval/RolloutGenerator/reset_to_demo/env.step/reward/statistics",
        declared_interfaces=[
            "Same-frame observed13D custom policy state",
            "Apply the current predicted binary collision flag after native action conversion",
            "Restore autograd only across native predictor call for continuous candidate refinement; original neural no_grad/frozen guards retained and native rollout gradient mode restored",
            "Retain4native camera depth arrays without changing normalized depth/pointcloud generation; copy-to-metric near+depth*(far-near)",
            "Exact KnownCertificateBudgetFailure becomes terminalzero native Transition with no action/planner submission",
        ],
        inference_definition="CUDA-synchronized predict+normalized_action_to_rlbench+validation; excludes native env.step and loading",
        cold_note="Cold first/language calls remain actual calls and are separated from steady timing; no extra warmup rollouts",
    )
    E.write(output / "plan.json", safe(protocol), exclusive=True)

    def status(state, **extra):
        E.write(
            output / "status.json",
            safe(
                dict(
                    mode=mode,
                    epoch=epoch,
                    repeat=repeat,
                    diagnostic=request["diagnostic"],
                    status=state,
                    pid=os.getpid(),
                    attempted_episodes=len(rows),
                    planned_episodes=len(plan),
                    actual_prediction_attempts=len(inferences),
                    elapsed_seconds=time.perf_counter() - started,
                    updated_at=timestamp(),
                    **extra,
                )
            ),
        )

    def event_sink(value):
        E.append(output / "events.jsonl", safe(value))

    def inference_sink(value):
        inferences.append(value)
        E.append(output / "inferences.jsonl", value)

    def action_sink(value):
        actions.append(value)
        E.append(output / "actions.jsonl", value)

    def outcome_sink(value):
        rows.append(value)
        E.append(output / "episodes.jsonl", value)
        status("running", stage="episode_completed", last_episode=value["episode_uid"])

    try:
        status("verifying", stage="authorization")
        source_manifest_sha = E.verify_sources()
        sources = E.source_receipt()
        authorization = E.checkpoint_commit(mode, epoch)
        if authorization is None:
            raise RuntimeError("Checkpoint epoch has not been completely committed")
        if (output / "authorization.json").exists():
            if E.read(output / "authorization.json") != authorization:
                raise ValueError(
                    "Supervisor authorization differs from exact current committed checkpoint"
                )
        else:
            E.write(output / "authorization.json", authorization, exclusive=True)
        E.write(
            output / "sources.json",
            dict(source_manifest_sha256=source_manifest_sha, sources=sources),
            exclusive=True,
        )
        status("loading", stage="native_import")
        import_started = time.perf_counter()
        native = load_native_eval()
        timings["native_import_seconds"] = time.perf_counter() - import_started
        # No numeric/simulator imports occur outside this runtime boundary.
        import torch
        import numpy as np
        from yarr.agents.agent import ActResult
        from yarr.utils.transition import Transition

        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if torch.cuda.device_count() != 1 or actual_uuid.lower().removeprefix(
            "gpu-"
        ) != assigned["uuid"].lower().removeprefix("gpu-"):
            raise RuntimeError(
                "Actual CUDA identity differs from root-assigned evaluation GPU"
            )
        E.write(
            output / "device_identity.json",
            dict(
                physical_gpu=assigned["index"],
                gpu_uuid=assigned["uuid"],
                actual_uuid=actual_uuid,
                visible_cuda_devices=1,
                torch_version=torch.__version__,
            ),
        )
        random.seed(repeat)
        np.random.seed(repeat)
        torch.manual_seed(repeat)
        status("loading", stage="model_loading")
        load_started = time.perf_counter()
        predictor = E.construct_predictor(
            mode, epoch, "cuda:0", event_sink, authorization
        )
        torch.cuda.synchronize()
        timings["model_loading_seconds"] = time.perf_counter() - load_started
        E.write(
            output / "checkpoint_proof.json",
            safe(
                dict(
                    predictor.checkpoint_adoption_proof,
                    checkpoint_adoption_audited=bool(
                        predictor.checkpoint_adoption_audited
                    ),
                    components=predictor.checkpoint_receipts,
                )
            ),
        )
        timer = InferenceTimer(torch.cuda.synchronize, inference_sink)
        adapter = NativePolicyAdapter(predictor, ActResult, timer)
        native_output = output / "native"
        native_output.mkdir()
        status("running", stage="native_evaluation")
        eval_started = time.perf_counter()
        try:
            scores = run_native_repeat(
                native,
                adapter,
                plan,
                tasks,
                E.test_root,
                native_output,
                request["eval_episodes"],
                outcome_sink,
                action_sink,
                Transition,
            )
        finally:
            timings["evaluation_seconds"] = time.perf_counter() - eval_started
        E.write(output / "native_scores.json", safe(dict(zip(tasks, scores))))
        if len(rows) != len(plan):
            raise RuntimeError(
                "Native evaluator returned before completing its fixed episode plan"
            )
    except BaseException as error:
        fatal = error_details(error)
        E.write(
            output / "fatal_error.json",
            safe(
                dict(
                    mode=mode,
                    epoch=epoch,
                    repeat=repeat,
                    diagnostic=request["diagnostic"],
                    infrastructure_error=fatal,
                    finished_at=timestamp(),
                )
            ),
        )
    finally:
        if predictor is not None:
            try:
                audit_started = time.perf_counter()
                frozen = E.assert_predictor_adopted(predictor)
                final_proof.update(
                    parameters_and_buffers_unchanged=True,
                    all_modules_eval=True,
                    checkpoint_adoption_audited=bool(
                        predictor.checkpoint_adoption_audited
                    ),
                    frozen=frozen,
                    components=predictor.checkpoint_receipts,
                )
                timings["final_audit_seconds"] = time.perf_counter() - audit_started
            except BaseException as error:
                final_proof["audit_error"] = error_details(error)
                if fatal is None:
                    fatal = final_proof["audit_error"]
                    E.write(
                        output / "fatal_error.json",
                        safe(
                            dict(infrastructure_error=fatal, stage="final_freeze_audit")
                        ),
                    )
        try:
            if sources is not None:
                E.verify_sources()
                final_proof["source_bytes_unchanged"] = True
        except BaseException as error:
            final_proof["source_audit_error"] = error_details(error)
            if fatal is None:
                fatal = final_proof["source_audit_error"]
                E.write(
                    output / "fatal_error.json",
                    safe(dict(infrastructure_error=fatal, stage="source_audit")),
                )
        final = summarize(rows, plan)
        final.update(
            outcomes_complete=final["complete"],
            complete=bool(
                final["complete"]
                and fatal is None
                and final_proof["parameters_and_buffers_unchanged"]
                and final_proof["checkpoint_adoption_audited"]
                and final_proof.get("source_bytes_unchanged")
            ),
            mode=mode,
            epoch=epoch,
            repeat=repeat,
            diagnostic=request["diagnostic"],
            infrastructure_error=fatal,
            final_state_proof=final_proof,
            inference=inference_statistics(inferences, rows),
            episode_runtime=duration_statistics(row["episode_seconds"] for row in rows),
            native_step_runtime=duration_statistics(
                action["native_step_seconds"] for action in actions
            ),
            timings=dict(timings, worker_total_seconds=time.perf_counter() - started),
            elapsed_seconds=time.perf_counter() - started,
            started_at=started_at,
            finished_at=timestamp(),
        )
        if not final["complete"]:
            final["success_rate"] = final["success_percent"] = None
        E.write(output / "final_state_proof.json", safe(final_proof), exclusive=True)
        E.write(output / "summary.json", safe(final), exclusive=True)
        status("complete" if final["complete"] else "halted_unknown", stage="finished")
    return 0 if final["complete"] else 1
