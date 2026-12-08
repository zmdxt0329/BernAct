"""Fresh native FIELD-c1 spatial training bindings."""

import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from bernact_paths import (
    DRIVER_SUPPORT,
    EVAL_CODE,
    FIELD_C1,
    JOINT_TRAINING,
    MEMORY,
    METHODS,
    NATIVE_CUBE_DECODER,
    PLANAR_CUBE_DECODER,
    SOLVER,
    TRAIN_CODE,
    UPSTREAM,
    WEIGHTS,
    relative_reference,
)
from joint_training import runtime as joint_runtime

from . import training_assets

ROOT = TRAIN_CODE
KINDS = ("spatial",)
NATIVE_ELEMENTS = 84050233
TRAINABLE_ELEMENTS = None
FIELD_ROOT = FIELD_C1.parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def config(kind, *, physical_gpu=None, gpu_uuid=None):
    if kind not in KINDS:
        raise ValueError("Memory kind must be spatial")
    cfg = read(ROOT / "configs" / (kind + ".json"))
    cfg.update(
        model_config_path=str(training_assets.RECIPE / "model_config.json"),
        physical_gpu=physical_gpu,
        gpu_uuid=gpu_uuid,
    )
    return cfg


def plan(cfg):
    kind = cfg.get("memory_kind")
    if kind not in KINDS or cfg.get("variant") != "field_c1":
        raise ValueError("Fresh native FIELD-c1 and an approved memory kind required")
    if cfg.get("resume") is not False:
        raise ValueError("Fresh native initialization required")
    expected = dict(
        window=4,
        hidden_size=256,
        field_context_size=512,
        axis_context_size=128,
        adapter_initialization="zeros",
        historical_actions=False,
        seed=20260922,
    )
    memory = cfg.get("memory", {})
    if any(
        type(memory.get(k)) is not type(v) or memory[k] != v
        for k, v in expected.items()
    ):
        raise ValueError(
            "Approved causal memory dimensions, seed and zero adapters required"
        )
    if cfg.get("joint_loss_weights") != dict.fromkeys(
        ("global", "local", "field", "axis"), 1.0
    ):
        raise ValueError("Original native four loss weights required")
    if cfg.get("checkpoint_epochs") != [10, 20] + list(range(30, 61)):
        raise ValueError("Original retained epoch schedule required")
    if cfg.get("field_center_source") != "same_step_GLOBAL_native_detached_c1":
        raise ValueError("FIELD must use current native GLOBAL c1")
    for key in ("axis_context_architecture", "axis_target_contract"):
        if cfg.get(key) is not None:
            raise ValueError("Preserve original native Axis labels and architecture")
    coordinates = _coordinates()
    if json_sha(cfg.get("field_c1_contract")) != json_sha(coordinates.contract()):
        raise ValueError("Original exact FIELD-c1 chart contract required")
    budget = joint_runtime.plan(cfg)
    required = dict(
        microbatch_size=112,
        minimum_lr_ratio=0.01,
        collision_loss_weight=1.0,
        collision_head_lr=1e-4,
        collision_head_seed=20260922,
        weighting="ones",
        task_weighting=False,
    )
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError("Joint collision policy differs: " + key)
    return budget


def _coordinates():
    if str(FIELD_ROOT) not in sys.path:
        sys.path.append(str(FIELD_ROOT))
    return importlib.import_module("field_c1.coordinates")


def run_dir(kind, run_id):
    if (
        kind not in KINDS
        or not run_id
        or Path(run_id).name != run_id
        or run_id in (".", "..")
    ):
        raise ValueError("Known memory kind and simple run ID required")
    directory = training_assets.environment_path(
        "BERNACT_TRAIN_RUNS", WEIGHTS / "main/training_logs"
    )
    return directory / (kind + "_" + run_id)


def checkpoint_dir(kind, run_id):
    run_dir(kind, run_id)
    directory = training_assets.environment_path(
        "BERNACT_TRAIN_CHECKPOINTS", WEIGHTS / "main"
    )
    return directory / (kind + "_" + run_id)


def configure_model_contract(cfg, memory):
    global TRAINABLE_ELEMENTS
    from spatial_memory.checkpoint import memory_shape_contract

    named = dict(memory.named_parameters())
    count = sum(p.numel() for p in named.values())
    if not named or count <= 0:
        raise ValueError("Real trainable memory parameters required")
    actual = dict(
        cfg["memory"],
        added_parameters=count,
        shape_contract=memory_shape_contract(named),
    )
    cfg["memory"] = actual
    TRAINABLE_ELEMENTS = NATIVE_ELEMENTS + count
    return actual


def decode_global_planar(inputs, logits):
    from action_solver.coarse_localization.plane_decoder import PlanarCubeDecoder

    torch = inputs.torch
    inputs._ensure_renderer()
    began = time.monotonic()
    backend = inputs._renderer._get_backend()
    decoder = getattr(inputs, "_exact_native_decoder", None)
    if decoder is None or decoder.backend is not backend:
        decoder = inputs._exact_native_decoder = PlanarCubeDecoder(backend)
    with torch.no_grad(), torch.autocast(inputs.device.type, enabled=False):
        center = decoder.decode(logits.detach().float()).detach().float()
    if center.shape != (len(logits), 3) or not bool(torch.isfinite(center).all()):
        raise ValueError("Finite detached native FP32 GLOBAL c1 required")
    inputs.timing["global_decode_seconds"] += time.monotonic() - began
    return center


def bind(kind, gpu_uuid, run_id, physical_gpu=None):
    cfg = config(kind, physical_gpu=physical_gpu, gpu_uuid=gpu_uuid)
    plan(cfg)
    from spatial_memory.model import build_memory

    configure_model_contract(cfg, build_memory(kind, cfg["memory"]["seed"], "cpu"))
    c, components, native, live = joint_runtime.bind()
    c.ROOT = run_dir(kind, run_id).parent
    c.config = lambda mode: copy.deepcopy(cfg)
    c.plan = plan
    c.run_dir = lambda mode: run_dir(kind, run_id)
    from field_c1.live import C1InputsMixin
    from functools import partial

    for path in (
        SOLVER,
        UPSTREAM / "RVT/rvt",
        UPSTREAM / "RVT/rvt/libs/point-renderer",
    ):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from native_model import axis_head, spatial_position
    from . import axis_training_labels, native_training_inputs, native_training_models

    bundle = training_assets.prepared_bundle(training_assets.bundle_root())
    training_assets.verify_weights(text=False)
    c._spatial_input_receipt = bundle["manifest"]
    c.BASE_TRAIN = training_assets.RECIPE
    c.BASE_AXIS = training_assets.RECIPE
    old_read = c.read
    old_load = c.load

    def read_configuration(path):
        if Path(path) == training_assets.RECIPE / "model_config.json":
            return training_assets.model_config()
        return old_read(path)

    def load_axis_source(name, path):
        sources = {
            "axis_head.py": axis_head,
            "axis_targets.py": axis_training_labels,
            "spatial_position.py": spatial_position,
        }
        if (
            Path(path).is_relative_to(training_assets.RECIPE)
            and Path(path).name in sources
        ):
            return sources[Path(path).name]
        return old_load(name, path)

    c.read = read_configuration
    c.load = load_axis_source
    components.build_components = partial(
        native_training_models.build_components, components
    )

    class LiveInputs(
        native_training_inputs.PreparedInputsMixin, C1InputsMixin, live.LiveInputs
    ):
        decode_global = decode_global_planar

    live.LiveInputs = LiveInputs
    original_configuration = components.model_configuration

    def model_configuration(config, statistics):
        value = original_configuration(config, statistics)
        value["experiment"]["field_c1_contract"] = _coordinates().contract()
        value["experiment"]["memory_kind"] = kind
        return value

    components.model_configuration = model_configuration
    return c, components, native, live


def validate_initials(initials, frozen, collision):
    reference = read(training_assets.RECIPE / "initialization.json")
    if (
        initials != reference["initial_trainable_sha256"]
        or frozen != reference["frozen_sha256"]
        or collision != reference["head_fresh_sha256"]
    ):
        raise ValueError(
            "Original five native actor initialization/frozen basis differs"
        )


def source_manifest():
    paths = list(training_assets.RECIPE.glob("*.json"))
    paths += list((SOLVER / "native_model").glob("*.py"))
    paths += [
        path
        for path in (SOLVER / "pose_field").glob("*.py")
        if path.name != "rollout.py"
    ]
    paths += list(JOINT_TRAINING.glob("*.py"))
    paths += [ROOT / name for name in ("run", "launch.py", "prepare_training.py")]
    paths += [
        EVAL_CODE / "dispatch.sh",
        METHODS / "bernact_paths.py",
        METHODS / "tensor_digest.py",
        METHODS / "source_migrations.json",
    ]
    paths += [path for path in MEMORY.glob("*.py") if path.name != "memory_runtime.py"]
    paths += [ROOT / "configs/spatial.json"]
    paths += [
        FIELD_C1 / name
        for name in (
            "__init__.py",
            "canonical_objective.py",
            "coordinates.py",
            "live.py",
        )
    ]
    paths += [PLANAR_CUBE_DECODER, NATIVE_CUBE_DECODER]
    paths += [DRIVER_SUPPORT / "driver_runtime.py", DRIVER_SUPPORT / "machine.py"]
    sources = {
        relative_reference(path.resolve()): sha(path)
        for path in paths
        if path.is_file()
    }
    return dict(sources=sources, sha256=json_sha(sources))


def inspect(kind):
    cfg = config(kind)
    budget = plan(cfg)
    from spatial_memory.model import build_memory

    memory = build_memory(kind, cfg["memory"]["seed"], "cpu")
    contract = configure_model_contract(cfg, memory)
    return dict(
        kind=kind,
        config=cfg,
        budget=budget,
        trainable_elements=TRAINABLE_ELEMENTS,
        memory_elements=contract["added_parameters"],
        optimizer_groups=14,
        automatic_evaluation=False,
        cuda_initialized=False,
        source_manifest=source_manifest(),
        training_inputs=training_assets.inspect_inputs(),
    )


def _same_payload(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same_payload(a[k], b[k]) for k in a)
        )
    if isinstance(a, (tuple, list)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same_payload(x, y) for x, y in zip(a, b))
        )
    return a == b


class MemoryInputs:
    def __init__(self, inputs, history, bridge, verify_first_cache=False):
        self.inputs, self.history, self.bridge = inputs, history, bridge
        self.verify_first_cache = verify_first_cache

    def __getattr__(self, name):
        return getattr(self.inputs, name)

    def get_field(self, rows, epoch, *args):
        packet = self.inputs.get_field(rows, epoch, *args)
        payload, lengths = self.history.sequence(rows, packet)
        if self.verify_first_cache:
            again, again_lengths = self.history.sequence(rows, packet)
            if not _same_payload(payload, again) or not _same_payload(
                lengths, again_lengths
            ):
                raise ValueError("Cold/cached causal spatial memory inputs differ")
            self.inputs.C.write(
                self.inputs.run / "history_gpu_cache_parity.json",
                dict(rows=len(rows), exact_equal=True, history=self.history.report()),
            )
            self.verify_first_cache = False
        self.bridge.begin(payload, lengths, rows)
        self.bridge.prepare_field(packet)
        return packet

    def get_axis(self, rows, epoch, *args):
        packet = self.inputs.get_axis(rows, epoch, *args)
        self.bridge.prepare_axis(packet)
        return packet
