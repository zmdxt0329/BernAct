"""Matched FIELD-c1 five actors plus trained spatial attention E45 adoption."""

import copy
import json
import os
from pathlib import Path
from types import MethodType

from bernact_paths import FIELD_C1
import support as S
from tensor_digest import tensor_digest
from spatial_memory.checkpoint import _statistics_sha

ROOT = Path(__file__).resolve().parent
ELEMENTS = {
    "global": 1693413,
    "local": 1693413,
    "field": 78450665,
    "axis": 1647594,
    "collision": 565148,
    "memory": 766081,
}
STATE_KEYS = {
    "global": "private_state",
    "local": "private_state",
    "field": "trainable_state_dict",
    "axis": "state_dict",
    "collision": "state_dict",
    "memory": "state_dict",
}
COUNTS = {
    "global": 22,
    "local": 22,
    "field": 252,
    "axis": 10,
    "collision": 8,
    "memory": 39,
}
C1_CONTRACT_SHA = "3371264303b410896e9cc435dc229d0cfe3ecf198e0a025b19d3609caba33abc"
FROZEN_FEATURE_CONTRACT = dict(
    schema="collision_native_c0_meanmax_v1",
    dimension=2061,
    views=3,
    channels=128,
    order=[
        "big_mean_views_channels",
        "big_max_views_channels",
        "hand_mean_views_channels",
        "hand_max_views_channels",
        "language_eot512",
        "native_observed_proprio13",
    ],
    spatial_precision="float16_round_then_float32_pool",
    pool_device="cpu_for_bitwise_offline_online_reduction",
    spatial_center="original_native_c0_and_measured_EEF",
    proprio_coordinates="unaltered_native_FIELD_observed13_no_center_subtraction",
    labels="expert_demo[target_frame-1].ignore_collisions",
    history=False,
    actor="frozen_c1_epoch040",
)


def require(value, message):
    if not value:
        raise ValueError(message)


sha = S.sha
json_sha = S.json_sha
load = S.load


def validate_job(job):
    require(type(job) is dict, "Explicit memory evaluation job required")
    fixed = dict(
        variant="field_c1_spatial",
        epoch=45,
        physical_gpu=S.PHYSICAL_GPU,
        gpu_uuid=S.GPU_UUID,
        formal_1350=True,
        videos=True,
        eval_episodes=25,
        horizon=25,
        axis_policy="span_backoff",
        axis_threshold=0.5,
        solver_policy="combined",
        solver_rescue_only=True,
    )
    require(
        job.get("portable_runtime") is True
        and S.GPUS.get(S.PHYSICAL_GPU) == S.GPU_UUID
        and type(S.GPU_UUID) is str
        and all(
            type(job.get(key)) is type(value) and job[key] == value
            for key, value in fixed.items()
        ),
        "Expected a published E45 evaluation job on the selected GPU",
    )
    repeat = job.get("repeat")
    task = job.get("task")
    require(
        type(repeat) is int
        and repeat in range(S.REPEAT_COUNT)
        and type(task) is str
        and task in S.full_tasks()
        and job.get("id") == f"field_c1_spatial/{task}/r{repeat + 1}",
        "Exact task/repeat identity required",
    )
    require(
        S.artifact_path(job.get("snapshot", "")).resolve() == S.SNAPSHOT,
        "Only selected FIELD-c1 memory E45 snapshot required",
    )
    campaign = S.artifact_path(job.get("campaign_root", "")).resolve()
    output = S.artifact_path(job.get("output", "")).resolve()
    require(
        campaign.is_relative_to(S.RUNS)
        and campaign != S.RUNS
        and output == campaign / task / f"r{repeat + 1}" / "attempt001",
        "Owned task attempt required",
    )
    require(
        type(job.get("expected_binding")) is dict and bool(job["expected_binding"]),
        "Explicit snapshot binding required",
    )
    for key in ("expected_manifest_sha256", "evaluation_source_manifest_sha256"):
        value = job.get(key)
        require(
            type(value) is str
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            "Explicit SHA256 required: " + key,
        )
    require(
        S.artifact_path(job.get("evaluation_source_manifest", ""))
        .resolve()
        .is_relative_to(ROOT),
        "Owned evaluation declaration required",
    )
    return job


def validate_manifest(job, *, verify_files=True):
    root = S.artifact_path(job["snapshot"])
    path = root / "manifest.json"
    require(
        sha(path) == job["expected_manifest_sha256"],
        "Selected E45 snapshot manifest changed",
    )
    value = json.loads(path.read_text())
    require(
        value.get("schema") == "FIELD_c1_spatial_memory_atomic_epoch_snapshot_v1"
        and type(value.get("epoch")) is int
        and value["epoch"] == 45
        and type(value.get("completed_updates")) is int
        and value["completed_updates"] == 14040
        and json_sha(value.get("binding")) == json_sha(job["expected_binding"]),
        "Matched complete E45 snapshot required",
    )
    actor_names = {name + ".pt" for name in STATE_KEYS}
    names = set(value.get("files", {}))
    require(
        names == set(value.get("bytes", {}))
        and names in (actor_names, actor_names | {"resume.pt"}),
        "Complete selected snapshot payload manifest required",
    )
    if verify_files:
        for name in sorted(actor_names):
            path = root / name
            require(
                path.is_file()
                and type(value["bytes"][name]) is int
                and path.stat().st_size == value["bytes"][name]
                and sha(path) == value["files"][name],
                "Selected snapshot file changed: " + name,
            )
    return value


def authorization(job):
    validate_job(job)
    return dict(
        schema="matched_six_actor_memory_evaluation_authorization_v1",
        variant="field_c1_spatial",
        epoch=45,
        snapshot=job["snapshot"],
        snapshot_manifest_sha256=job["expected_manifest_sha256"],
        binding=copy.deepcopy(job["expected_binding"]),
        physical_gpu=S.PHYSICAL_GPU,
        gpu_uuid=S.GPU_UUID,
        labels_used_online=False,
    )


def check_environment():
    provider = S.RENDER_PROVIDER
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == S.GPU_UUID
        and (
            provider is None
            or os.environ.get("__NV_PRIME_RENDER_OFFLOAD_PROVIDER") == provider
        ),
        "Selected numerical and render GPU identities must agree",
    )


def check_gpu(torch, device):
    check_environment()
    require(
        str(device) == "cuda:0" and torch.cuda.device_count() == 1,
        "One selected CUDA device required",
    )
    require(
        str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        == S.GPU_UUID.lower().removeprefix("gpu-"),
        "Actual numerical GPU differs",
    )


def copy_state(torch, model, state, component, *, complete=False):
    named = dict(model.named_parameters())
    require(
        isinstance(state, dict)
        and len(state) == COUNTS[component]
        and set(state).issubset(named)
        and (not complete or set(state) == set(named)),
        "Complete selected state keys differ: " + component,
    )
    for name, value in state.items():
        require(
            isinstance(value, torch.Tensor)
            and value.shape == named[name].shape
            and value.dtype == named[name].dtype
            and bool(torch.isfinite(value).all()),
            "State tensor differs: " + component + "/" + name,
        )
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value)
    model.requires_grad_(False).eval()


def adoption_proof(job, components):
    return dict(
        schema="matched_memory_six_actor_evaluation_v1",
        variant="field_c1_spatial",
        epoch=45,
        snapshot=job["snapshot"],
        snapshot_manifest_sha256=job["expected_manifest_sha256"],
        binding=copy.deepcopy(job["expected_binding"]),
        components=copy.deepcopy(components),
        native_predict_method_unchanged=False,
        field_c1_contract=field_c1_inference().contract(),
        native_predict_changes="source_pinned_field_c1.inference_coordinate_and_collision_seams_only",
        native_FIELD_center="learned_c1",
        native_LOCAL_center="learned_c1",
        native_Axis_center="c1_plus_predicted_qR_over4",
        FIELD_origin="c1",
        LOCAL_origin="c1",
        Axis_center="FP32(c1)+FP32(qR)/4",
        memory=dict(
            memory_kind="spatial",
            window=4,
            hidden_size=256,
            parameters=766081,
            tokens_per_observation=192,
            spatial_grid=[8, 8],
            historical_feature_source="actual_frozen_canonical_GLOBAL_before_LoRA",
            field_hook="first_position_and_rotation_read_block_expanded27_query_residual512",
            axis_hook="upsampler_input_after_native_detach_spatial_3x128x16x16",
            field_context_shape=[1, 27, 512],
            axis_context_shape=[1, 3, 128, 16, 16],
            causal_observed_only=True,
            episode_reset="decision0",
            no_recurrent_hidden_state=True,
        ),
        native_endpoint_decoder_preserved=True,
        axis_policy="span_backoff",
        axis_threshold=0.5,
        solver_policy="combined",
        solver_rescue_only=True,
        labels_used_online=False,
        optimizer_steps_performed=0,
    )


def field_c1_inference():
    """Import the chart adapter and verify its source and stored metadata contract."""
    from action_solver.local_action_field.field_c1 import inference

    require(
        Path(inference.__file__).resolve() == FIELD_C1 / "inference.py"
        and S.matches_source(
            inference.__file__,
            "45b3eecf7c9c6ebd2b6adc0dee11038fbef5b63b309c9da8aeb03852fcf73e2d",
        ),
        "Exact FIELD-c1 inference adapter required",
    )
    require(
        json_sha(inference.contract()) == C1_CONTRACT_SHA,
        "Exact original FIELD-c1 chart contract required",
    )
    return inference


def validate_portable_payloads(torch, job, manifest):
    """Serve the six matched E45 files and the metadata embedded in them."""
    payloads, components = {}, {}
    binding = manifest["binding"]
    reference_metadata = None
    require(
        binding.get("variant") == "field_c1"
        and binding.get("memory_kind") == "spatial"
        and binding.get("field_c1_contract_sha256") == C1_CONTRACT_SHA,
        "A FIELD-c1 spatial memory checkpoint is required",
    )
    for name, state_key in STATE_KEYS.items():
        filename = name + ".pt"
        path = S.artifact_path(job["snapshot"]) / filename
        # The campaign validates the file hash and size before this tensor-only load.
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        require(
            type(payload) is dict
            and payload.get("binding") == job["expected_binding"]
            and payload.get("component") == name
            and payload.get("epoch") == 45
            and payload.get("completed_epochs") == 45
            and payload.get("epoch_complete") is True
            and payload.get("updates") == payload.get("joint_updates") == 14040
            and type(payload.get("optimizer_steps")) is int
            and 0 < payload["optimizer_steps"] <= 14040
            and payload.get("probe") is False,
            "Invalid selected E45 actor metadata: " + name,
        )
        require(
            payload.get("memory_kind") == "spatial"
            and payload.get("memory_contract") == binding["memory_contract"]
            and json_sha(payload.get("memory_contract"))
            == binding["memory_contract_sha256"]
            and json_sha(payload.get("field_c1_contract")) == C1_CONTRACT_SHA
            and json_sha(payload.get("config")) == binding["config_sha256"],
            "Selected actor model contract differs: " + name,
        )
        metadata = {
            key: payload[key]
            for key in (
                "model_configuration",
                "train_stats",
                "memory_contract",
                "field_c1_contract",
            )
        }
        if reference_metadata is None:
            reference_metadata = metadata
        require(
            json_sha(metadata) == json_sha(reference_metadata),
            "Selected actor configuration and normalization differ: " + name,
        )
        state = payload[state_key]
        require(
            isinstance(state, dict)
            and len(state) == COUNTS[name]
            and all(
                isinstance(value, torch.Tensor)
                and value.dtype == torch.float32
                and bool(torch.isfinite(value).all())
                for value in state.values()
            )
            and sum(value.numel() for value in state.values()) == ELEMENTS[name],
            "Invalid selected E45 actor state: " + name,
        )
        digest = tensor_digest(state)
        components[name] = dict(
            path=str(path),
            sha256=manifest["files"][filename],
            state_key=state_key,
            state_sha256=digest,
            final_state_sha256=digest,
            covered_tensors=len(state),
            elements=ELEMENTS[name],
            completed_epochs=45,
            updates=14040,
            component_optimizer_steps=payload["optimizer_steps"],
            effective_exposures=payload["effective_exposures"],
        )
        payloads[name] = payload
    return payloads, components


def c1_collision_proxy(inference, actor, payload, components, sink):
    """Use E45 collision weights with the proven separate original-c0 observation."""
    from native_model.collision import CollisionHead

    with actor.torch.random.fork_rng(devices=[]):
        actor.torch.random.default_generator.manual_seed(20260922)
        head = CollisionHead(2061).to(actor.device)
    stats = payload["collision_statistics"]
    require(
        payload["feature_contract"] == FROZEN_FEATURE_CONTRACT
        and set(stats) == {"mean", "std", "rows", "split"}
        and stats["split"] == "train"
        and type(stats["rows"]) is int
        and stats["rows"] > 0
        and all(
            isinstance(stats[name], actor.torch.Tensor)
            and stats[name].shape == (2061,)
            and stats[name].dtype == actor.torch.float32
            and bool(actor.torch.isfinite(stats[name]).all())
            for name in ("mean", "std")
        )
        and bool((stats["std"] > 0).all())
        and _statistics_sha(stats) == payload["binding"]["collision_statistics_sha256"],
        "Selected collision TRAIN feature normalization differs",
    )
    copy_state(actor.torch, head, payload["state_dict"], "collision", complete=True)
    actor._field_c1_collision_head = head
    actor._field_c1_collision_statistics = {
        key: (
            value.detach().clone().to(actor.device)
            if isinstance(value, actor.torch.Tensor)
            else value
        )
        for key, value in payload["collision_statistics"].items()
    }

    class Proxy(inference.PredictorProxy):
        def collision_freeze_receipt(self):
            model = self.actor._field_c1_collision_head
            stats = self.actor._field_c1_collision_statistics
            require(
                not any(p.requires_grad for p in model.parameters())
                and not any(m.training for m in model.modules())
                and not any(stats[n].requires_grad for n in ("mean", "std")),
                "Selected current collision head thawed",
            )
            state = dict(
                model.state_dict(),
                **{"normalization_" + n: stats[n] for n in ("mean", "std")},
            )
            digest = tensor_digest(state)
            require(
                digest == self.initial_collision_digest,
                "Selected current collision head/statistics changed",
            )
            return dict(
                state_and_statistics_sha256=digest,
                all_eval=True,
                all_parameters_frozen=True,
                optimizer_steps=0,
                feature_dimension=2061,
                variant="frozen_collision",
                epoch=45,
                FIELD_c1_features_used_for_collision=False,
            )

        def predict(self, *args, **kwargs):
            self.collision_freeze_receipt()
            result = super().predict(*args, **kwargs)
            self.collision_freeze_receipt()
            return result

    proxy = Proxy(actor, sink, FROZEN_FEATURE_CONTRACT)
    state = dict(
        head.state_dict(),
        **{
            "normalization_" + n: actor._field_c1_collision_statistics[n]
            for n in ("mean", "std")
        },
    )
    proxy.initial_collision_digest = tensor_digest(state)
    sink(
        dict(
            stage="current_joint_collision_head_adopted",
            adoption=dict(
                components["collision"],
                epoch=45,
                historical_trained_collision_weights_used=False,
            ),
            frozen=proxy.collision_freeze_receipt(),
        )
    )
    return proxy


def _rebuild_field(actor, payload, state):
    torch = actor.torch
    cfg = payload["model_configuration"]
    stats = payload["train_stats"]
    require(
        cfg["data"]["scene_bounds"] == actor.scene_bounds,
        "Original FIELD world chart required",
    )
    from native_model import (
        coefficient_coordinates as coordinates_module,
        field_model as model_module,
    )

    typed = dict(
        stats,
        mu_b=torch.as_tensor(stats["mu_b"], dtype=torch.float64),
        mu_F=torch.as_tensor(stats["mu_F"], dtype=torch.float64),
    )
    coordinates = coordinates_module.CoefficientCoordinates(typed)

    class EmptyFrontend(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError("Current native frozen features required")

    model = model_module.RotationAuxPolicy(
        cfg["vision"],
        cfg["domain"],
        cfg["joint_readout"],
        cfg["coefficient_head"],
        coefficient_coordinates=coordinates,
        frontend=EmptyFrontend(),
        renderer=None,
    )
    require(
        set(state) == {k for k, p in model.named_parameters() if p.requires_grad},
        "Complete FIELD trainable state required",
    )
    copy_state(torch, model, state, "field")
    coordinates_module.install_output_transform(model, coordinates)
    actor.field = model.to(actor.device).requires_grad_(False).eval()
    actor.coordinates = coordinates
    actor.config = cfg
    actor.boxes = actor.field.decoder_boxes.detach().cpu().double()
    require(
        torch.equal(
            actor.boxes,
            torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]], dtype=torch.float64),
        ),
        "Original decoder domain required",
    )


class MemoryPredictor:
    def __init__(self, proxy, job, states, components, memory, runtime, sink):
        self.proxy = proxy
        self.actor = proxy.actor
        self.job = copy.deepcopy(job)
        self.states = states
        self.components = components
        self.memory = memory
        self.runtime = runtime
        self.sink = sink
        self.checked_versions = {}
        actor = self.actor
        actor.checkpoint_receipts = copy.deepcopy(components)
        actor.checkpoint_adoption_proof = adoption_proof(job, components)
        actor.checkpoint_adoption_audited = False
        self.collision_initial = self.proxy.collision_freeze_receipt()

    def __getattr__(self, name):
        return getattr(self.proxy, name)

    @property
    def native(self):
        return self.actor.native

    @native.setter
    def native(self, value):
        self.actor.native = value

    def check(self, *, complete=False):
        models = dict(
            global_=self.actor.global_model,
            local=self.actor.local,
            field=self.actor.field,
            axis=self.actor.rotation_model,
            memory=self.memory,
        )
        for key, model in models.items():
            name = "global" if key == "global_" else key
            if name in ("global", "local") and not getattr(
                self.actor, name + "_restored"
            ):
                continue
            named = dict(model.named_parameters())
            state = self.states[name]
            require(
                set(state).issubset(named),
                "Selected actor parameter names changed: " + name,
            )
            versions = tuple(
                (
                    n,
                    id(named[n]),
                    named[n]._version,
                    tuple(named[n].shape),
                    str(named[n].dtype),
                    str(named[n].device),
                )
                for n in sorted(state)
            )
            previous = self.checked_versions.get(name)
            require(
                previous is None or previous == versions,
                "Selected actor tensor mutated: " + name,
            )
            if previous is None or complete:
                require(
                    tensor_digest({n: named[n] for n in state})
                    == self.components[name]["state_sha256"],
                    "Selected actor state changed: " + name,
                )
                self.checked_versions[name] = versions
            require(
                not any(p.requires_grad for p in model.parameters())
                and not any(m.training for m in model.modules()),
                "Selected actor thawed: " + name,
            )
        require(
            self.proxy.collision_freeze_receipt() == self.collision_initial,
            "Selected collision state changed",
        )
        restored = bool(
            self.actor.global_restored
            and self.actor.local_restored
            and not self.actor.checkpoints
        )
        if complete:
            require(restored, "Both selected pending position restores required")
        if restored and not self.actor.checkpoint_adoption_audited:
            frozen = self.actor.freeze_receipt()
            self.actor.checkpoint_adoption_audited = True
            self.sink(
                dict(
                    stage="matched_six_states_verified_after_native_restore",
                    proof=self.actor.checkpoint_adoption_proof,
                    frozen=frozen,
                    all_six_adopted=True,
                    collision=self.collision_initial,
                    memory=self.components["memory"],
                )
            )
        return restored

    def predict(self, observation, language, decision_step, horizon=25):
        self.check()
        self.runtime.begin(decision_step, language)
        success = False
        try:
            result = self.proxy.predict(observation, language, decision_step, horizon)
            success = True
            return result
        finally:
            self.runtime.finish(success)
            self.check()

    def apply(self, action):
        return self.proxy.apply(action)


def construct(job, device, sink, stack):
    validate_job(job)
    check_environment()
    import torch

    check_gpu(torch, device)
    manifest = validate_manifest(job, verify_files=True)
    from action_solver.solver_recovery.axis_policy import install_axis_policy
    from action_solver.solver_recovery.rescue import install_rescue
    from portable_model import build_actor
    from spatial_memory.memory_runtime import RolloutMemory
    from spatial_memory.model import build_memory

    payloads, components = validate_portable_payloads(torch, job, manifest)
    actor = build_actor(
        payloads,
        components,
        device,
        sink,
        S.RUNTIME.rvt2_weights(),
        S.RUNTIME.clip_weights(),
        job["expected_manifest_sha256"],
    )
    check_gpu(torch, actor.device)
    require(
        actor.frame_count == 0
        and not actor.global_restored
        and not actor.local_restored
        and set(actor.checkpoints) == {"global", "local"},
        "Native actor must be adopted before first prediction",
    )
    states = {name: payloads[name][key] for name, key in STATE_KEYS.items()}
    for name, model in (("global", actor.global_model), ("local", actor.local)):
        named = dict(model.named_parameters())
        require(set(states[name]).issubset(named), "Position parameter names differ")
        for key, value in states[name].items():
            require(
                named[key].shape == value.shape and named[key].dtype == value.dtype,
                "Position tensor shape differs",
            )
        actor.checkpoints[name] = states[name]
    _rebuild_field(actor, payloads["field"], states["field"])
    copy_state(torch, actor.rotation_model, states["axis"], "axis", complete=True)
    actor.rotation_checkpoint_receipt = components["axis"]
    actor.frozen_digests = {}
    inference = field_c1_inference()
    chart_receipt = inference.install_coordinate_semantics(actor)
    actor.bundle = dict(
        actor.bundle,
        adoption_id="field_c1_spatial_E045_" + job["expected_manifest_sha256"][:12],
        components=components,
        auxiliary_K=actor.coordinates.K,
    )
    memory = build_memory(
        "spatial", payloads["memory"]["memory_contract"]["seed"], actor.device
    )
    copy_state(torch, memory, states["memory"], "memory", complete=True)
    require(
        sum(p.numel() for p in memory.parameters()) == 766081
        and memory.architecture_metadata()["memory_kind"] == "spatial",
        "Trained spatial attention parameter count/kind required",
    )
    original_models = actor.models
    actor.models = MethodType(
        lambda instance: dict(original_models(), memory=memory), actor
    )
    stack.callback(setattr, actor, "models", original_models)
    proxy = c1_collision_proxy(
        inference, actor, payloads["collision"], components, sink
    )
    sink(dict(stage="FIELD_c1_coordinate_semantics_installed", receipt=chart_receipt))
    runtime = RolloutMemory(actor, memory, sink)
    stack.callback(runtime.close)
    wrapper = MemoryPredictor(proxy, job, states, components, memory, runtime, sink)
    wrapper.check()
    stack.enter_context(install_axis_policy(actor, "span_backoff", sink))
    install_rescue(actor, "combined", sink, stack)
    sink(
        dict(
            stage="matched_six_snapshot_adopted_before_first_action",
            proof=actor.checkpoint_adoption_proof,
        )
    )
    sink(
        dict(
            stage="inference_only_policy_installed",
            variant="field_c1_spatial",
            axis_policy="span_backoff",
            axis_threshold=0.5,
            solver_policy="combined",
            solver_rescue_only=True,
            solver_application="rescue_only_after_native_budget_exhaustion",
            weights_or_loss_changed=False,
            final_action_rotation_patch=False,
        )
    )
    return wrapper


def assert_adopted(predictor):
    predictor.check(complete=True)
    return dict(
        predictor.actor.freeze_receipt(),
        collision=predictor.proxy.collision_freeze_receipt(),
    )
