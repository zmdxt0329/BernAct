"""Construct the main E45 actor from its selected tensors and public backbones."""

from pathlib import Path
import sys

from bernact_paths import SOLVER
from action_solver.local_action_field.field_c1.native.predictor import (
    OnlineBestPredictor,
)
from action_solver.local_action_field.field_c1.native.search_policy import (
    budget_receipt,
    override_decoder,
)


def build_actor(payloads, components, device, sink, rvt2_path, clip_path, manifest_sha):
    """Initialize the native rollout state, with GLOBAL/LOCAL sealed behind U0 gates."""
    import numpy as np
    import torch

    if str(SOLVER) not in sys.path:
        sys.path.insert(0, str(SOLVER))
    from native_model import (
        axis_geometry,
        axis_head,
        axis_inputs,
        frozen_rvt2,
        fusion,
        global_adapter,
        global_decode,
        global_model,
        local_adapter,
        local_position,
        rotation_correction,
        single_renderer,
        solver,
        support_center,
    )
    from pose_field import rollout
    from pose_field.language import FrozenCLIPTextEncoder
    from pose_field.regional_search import RegionalSearchConfig

    actor = OnlineBestPredictor()
    actor.torch, actor.np, actor.native = torch, np, rollout
    actor.device, actor.event_sink = torch.device(device), sink
    actor.config = config = payloads["field"]["model_configuration"]
    actor.scene_bounds = config["data"]["scene_bounds"]
    actor.finger_limits = config["data"]["finger_position_limits_m"]
    if actor.scene_bounds != [-0.3, -0.5, 0.6, 0.7, 0.5, 1.6]:
        raise ValueError("Fixed BernAct scene coordinates differ")
    actor.decoder = override_decoder(config["decoder"], RegionalSearchConfig)
    actor.bundle = dict(
        adoption_id="field_c1_spatial_E045_" + manifest_sha[:12],
        components=components,
        auxiliary_K=payloads["field"]["train_stats"]["K"],
    )
    actor.sources = {"solver": Path(solver.__file__)}
    actor.assets = {"native_checkpoint": rvt2_path, "clip": clip_path}
    actor.frame_count = 0
    actor.frozen_digests = {}
    actor.global_restored = actor.local_restored = False
    actor.checkpoints = {
        name: payloads[name]["private_state"] for name in ("global", "local")
    }

    torch.set_num_threads(1)
    actor.precision(False)
    frozen_rvt2.verify_weights(clip_path, frozen_rvt2.CLIP_SHA256)
    official = frozen_rvt2.load_rvt2_state(rvt2_path)
    mvt1 = frozen_rvt2.stage_state(official, "mvt1")
    mvt2 = frozen_rvt2.stage_state(official, "mvt2")
    actor.global_adapter, actor.local_adapter = global_adapter, local_adapter
    actor.global_model = (
        global_model.build_model(
            frozen_rvt2.suffix_state(mvt1), frozen_rvt2.global_head_checkpoint(mvt1)
        )
        .eval()
        .to(actor.device)
    )
    actor.local = (
        local_position.build_branch(
            "private_lora",
            frozen_rvt2.local_head_state(mvt2),
            frozen_rvt2.suffix_state(mvt2),
        )
        .eval()
        .to(actor.device)
    )
    actor.restore_local = local_position.restore_private_state
    actor.renderer = single_renderer.SingleRenderer(
        config["domain"], config["vision"], device=str(actor.device)
    )
    actor.encoders = {
        stage: frozen_rvt2.build_encoder(config["vision"], stage, weights, actor.device)
        for stage, weights in (("mvt1", mvt1), ("mvt2", mvt2))
    }
    actor.native_head = frozen_rvt2.build_native_head(mvt1, actor.device)
    actor.text = FrozenCLIPTextEncoder(clip_path, device="cpu", expected_dim=512)
    actor.language_cache = {}
    actor.decode_global, actor.solve = global_decode.decode_global, solver.solve_fields
    actor.fusion, actor.sc = fusion, support_center
    actor.axis_inputs, actor.axis_geometry = axis_inputs, axis_geometry
    actor.rotation_pointwise = rotation_correction.reference_at_prediction
    actor.rotation_model = axis_head.build_axis_head(torch).to(actor.device).float()
    sink(
        dict(
            stage="models_loaded",
            inference_budget=budget_receipt(actor.decoder),
            adoption_id=actor.bundle["adoption_id"],
            auxiliary_K=actor.bundle["auxiliary_K"],
            coordinate_K=actor.bundle["auxiliary_K"],
            component_updates={
                name: entry["updates"] for name, entry in components.items()
            },
            native_proprio="13D input, original RVT2 official_proprio selects9:13",
            old_targets_or_actions_loaded=False,
        )
    )
    return actor
