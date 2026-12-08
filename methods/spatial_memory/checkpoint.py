"""Atomic six-actor epoch snapshots, retaining the original actor payload keys.

The manifest binds the six jointly trained components and their statistics.
Seven hashed torch payloads (six actors and one full resume) publish with one manifest.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from bernact_paths import FIELD_C1
import random
import shutil
import tempfile


STATE_KEYS = {
    "global": "private_state",
    "local": "private_state",
    "field": "trainable_state_dict",
    "axis": "state_dict",
    "collision": "state_dict",
    "memory": "state_dict",
}
SNAPSHOT_SCHEMA = "FIELD_c1_spatial_memory_atomic_epoch_snapshot_v1"
RESUME_SCHEMA = "FIELD_c1_spatial_memory_full_resume_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Typed JSON checkpoint identity required") from error


def _json_sha(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def rng_state():
    import numpy as np
    import torch

    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all()
        if torch.cuda.is_initialized()
        else [],
    )


def _validate_rng(state):
    import numpy as np
    import torch

    try:
        random.Random().setstate(state["python"])
        np.random.RandomState(0).set_state(state["numpy"])
        torch.Generator(device="cpu").set_state(state["torch_cpu"])
        cuda = state["torch_cuda"]
        if not isinstance(cuda, list):
            raise ValueError("CUDA RNG list required")
        if cuda and (
            not torch.cuda.is_initialized() or len(cuda) != torch.cuda.device_count()
        ):
            raise ValueError("CUDA RNG topology differs")
        if any(
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.uint8
            or value.ndim != 1
            for value in cuda
        ):
            raise ValueError("CUDA RNG tensor metadata differs")
    except (KeyError, TypeError, RuntimeError, ValueError) as error:
        raise ValueError("Invalid or incompatible RNG state") from error


def restore_rng(state):
    import numpy as np
    import torch

    _validate_rng(state)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _save(path, payload):
    import torch

    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _statistics_sha(state):
    """Use the exact original TRAIN standardization digest, without legacy imports."""
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {k: v for k, v in state.items() if k not in ("mean", "std")}, sort_keys=True
        ).encode()
    )
    for key in ("mean", "std"):
        value = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def _validate_statistics(metadata, binding, expected=None):
    import torch

    state = metadata.get("collision_statistics")
    if not isinstance(state, dict) or set(state) != {"mean", "std", "rows", "split"}:
        raise ValueError("Complete original TRAIN collision statistics required")
    if (
        state["split"] != "train"
        or type(state["rows"]) is not int
        or state["rows"] < 1
        or not all(
            isinstance(state[k], torch.Tensor)
            and state[k].dtype == torch.float32
            and state[k].ndim == 1
            for k in ("mean", "std")
        )
        or state["mean"].shape != state["std"].shape
        or not state["mean"].numel()
        or not all(bool(torch.isfinite(state[k]).all()) for k in ("mean", "std"))
        or not bool((state["std"] > 0).all())
    ):
        raise ValueError("Collision TRAIN statistics metadata differs")
    digest = _statistics_sha(state)
    if binding.get("collision_statistics_sha256") != digest:
        raise ValueError("Collision statistics binding differs")
    if expected is not None and _statistics_sha(expected) != digest:
        raise ValueError("Restored collision TRAIN statistics differ")


def memory_shape_contract(parameters):
    import torch

    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Nonempty named memory parameters required")
    result = {}
    for name, value in parameters.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or not value.numel()
        ):
            raise ValueError("Named FP32 memory tensors required: " + str(name))
        result[name] = dict(
            shape=list(value.shape), dtype=str(value.dtype), numel=value.numel()
        )
    return result


def _validate_memory(parameters, expected):
    actual = memory_shape_contract(parameters)
    if not isinstance(expected, dict) or _json(actual) != _json(expected):
        raise ValueError("Memory architecture shape/dtype/count binding differs")


def _field_c1_reference():
    """Read the original c1 contract and fixed statistics; never call its writer."""
    source = FIELD_C1 / "coordinates.py"
    spec = importlib.util.spec_from_file_location(
        "_short_memory_original_field_coordinates", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.contract(), module.matches_reference_statistics


def _validate_metadata(metadata, binding, expected_statistics=None):
    if not isinstance(metadata, dict) or not isinstance(binding, dict):
        raise ValueError("Checkpoint metadata and binding required")
    variant = binding.get("variant")
    kind = binding.get("memory_kind")
    if variant != "field_c1" or kind != "spatial":
        raise ValueError("FIELD-c1 and spatial memory required")
    contract = binding.get("memory_contract")
    required = dict(
        window=4, hidden_size=256, field_context_size=512, axis_context_size=128
    )
    if not isinstance(contract, dict) or any(
        type(contract.get(k)) is not int or contract[k] != v
        for k, v in required.items()
    ):
        raise ValueError("Four-observation h256 FIELD512 Axis128 memory required")
    shapes = binding.get("memory_shape_contract")
    if (
        not isinstance(shapes, dict)
        or not shapes
        or _json(contract.get("shape_contract")) != _json(shapes)
    ):
        raise ValueError("Actual memory shape contract required")
    if (
        type(contract.get("added_parameters")) is not int
        or contract["added_parameters"] <= 0
        or sum(v.get("numel", -1) for v in shapes.values())
        != contract["added_parameters"]
    ):
        raise ValueError("Actual memory parameter count binding differs")
    config = metadata.get("config", {})
    if (
        not isinstance(config, dict)
        or config.get("variant") != variant
        or config.get("memory_kind") != kind
        or metadata.get("memory_kind") != kind
        or _json(metadata.get("memory_contract")) != _json(contract)
        or _json(metadata.get("memory_shape_contract")) != _json(shapes)
        or _json(config.get("memory")) != _json(contract)
        or binding.get("memory_contract_sha256") != _json_sha(contract)
    ):
        raise ValueError("Memory kind/config/metadata/binding identity differs")
    history = metadata.get("history_identity")
    if (
        not isinstance(history, dict)
        or history.get("memory_kind") != kind
        or binding.get("history_identity_sha256") != _json_sha(history)
    ):
        raise ValueError("Observation history/cache identity binding differs")
    _validate_statistics(metadata, binding, expected_statistics)
    if variant == "field_c1":
        original, matches_statistics = _field_c1_reference()
        expected = _json(original)
        model = metadata.get("model_configuration", {}).get("experiment", {})
        train_stats = metadata.get("train_stats", {})
        if any(
            _json(value) != expected
            for value in (
                metadata.get("field_c1_contract"),
                config.get("field_c1_contract"),
                train_stats.get("field_c1_contract"),
                model.get("field_c1_contract"),
            )
        ) or binding.get("field_c1_contract_sha256") != _json_sha(original):
            raise ValueError(
                "Original FIELD c1 chart and fixed normalization identity required"
            )
        if not matches_statistics(train_stats):
            raise ValueError(
                "Original exact fixed FIELD c1 normalization values required"
            )


def _validate_actors(actors, shapes):
    import torch

    if not isinstance(actors, dict) or set(actors) != set(STATE_KEYS):
        raise ValueError("Six actor states including spatial memory required")
    for name, values in actors.items():
        if (
            not isinstance(values, dict)
            or not values
            or any(not isinstance(v, torch.Tensor) for v in values.values())
        ):
            raise ValueError("Named actor tensors required: " + name)
    _validate_memory(actors["memory"], shapes)


def _validate_progress(progress):
    if not isinstance(progress, dict) or any(
        type(progress.get(k)) is not int or progress[k] < 0
        for k in ("completed_epoch", "completed_updates")
    ):
        raise ValueError("Completed epoch/update progress required")
    for name in ("component_updates", "effective_exposures"):
        values = progress.get(name)
        if (
            not isinstance(values, dict)
            or set(values) != set(STATE_KEYS)
            or any(type(v) is not int or v < 0 for v in values.values())
        ):
            raise ValueError("Explicit six-component counters required: " + name)


def _validate_live_optimizer(actors, optimizer):
    if len(optimizer.param_groups) != 14:
        raise ValueError("One AdamW optimizer with fourteen groups required")
    live = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = [id(p) for values in actors.values() for p in values.values()]
    if (
        len(live) != len(set(live))
        or len(expected) != len(set(expected))
        or set(live) != set(expected)
    ):
        raise ValueError("Exactly one optimizer owner per six-actor parameter required")


def _validate_saved_optimizer(state, optimizer):
    import torch

    if not isinstance(state, dict) or set(state) != {"state", "param_groups"}:
        raise ValueError("Full optimizer state required")
    saved_groups = state["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups) or any(
        len(a["params"]) != len(b["params"])
        for a, b in zip(saved_groups, optimizer.param_groups)
    ):
        raise ValueError("Optimizer group coverage differs")
    all_ids = [pid for group in saved_groups for pid in group["params"]]
    if len(all_ids) != len(set(all_ids)) or not set(state["state"]).issubset(
        set(all_ids)
    ):
        raise ValueError("Optimizer state ownership differs")
    for saved, live in zip(saved_groups, optimizer.param_groups):
        for key in (
            "param_names",
            "component",
            "native_group_index",
            "_schedule_peak",
            "weight_decay",
            "betas",
            "eps",
            "amsgrad",
            "maximize",
        ):
            if saved.get(key) != live.get(key):
                raise ValueError("Optimizer group metadata differs: " + key)
        for saved_id, parameter in zip(saved["params"], live["params"]):
            for key, value in state["state"].get(saved_id, {}).items():
                if isinstance(value, torch.Tensor):
                    if key == "step" and value.numel() != 1:
                        raise ValueError("Optimizer step tensor metadata differs")
                    if key != "step" and (
                        value.shape != parameter.shape or value.dtype != parameter.dtype
                    ):
                        raise ValueError("Optimizer state tensor metadata differs")


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_snapshot(root, actors, optimizer, progress, binding, metadata):
    _validate_actors(actors, binding.get("memory_shape_contract"))
    _validate_metadata(metadata, binding)
    _validate_progress(progress)
    _validate_live_optimizer(actors, optimizer)
    root = Path(root)
    target = root / ("epoch_%03d" % progress["completed_epoch"])
    if target.exists():
        raise FileExistsError("Preserve immutable checkpoint: " + str(target))
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=target.name + ".partial.", dir=root))
    try:
        hashes = {}
        epoch = progress["completed_epoch"]
        for name, parameters in actors.items():
            payload = dict(
                metadata,
                component=name,
                epoch=epoch,
                completed_epochs=epoch,
                epoch_complete=progress.get("epoch_complete", True),
                updates=progress["completed_updates"],
                joint_updates=progress["completed_updates"],
                optimizer_steps=progress["component_updates"][name],
                effective_exposures=progress["effective_exposures"][name],
                binding=binding,
                **{
                    STATE_KEYS[name]: {
                        k: v.detach().cpu().clone() for k, v in parameters.items()
                    }
                },
            )
            item = temporary / (name + ".pt")
            _save(item, payload)
            hashes[item.name] = sha(item)
        _save(
            temporary / "resume.pt",
            dict(
                schema=RESUME_SCHEMA,
                progress=progress,
                binding=binding,
                optimizer_state_dict=optimizer.state_dict(),
                rng_state=rng_state(),
                actors=hashes,
                metadata=metadata,
            ),
        )
        hashes["resume.pt"] = sha(temporary / "resume.pt")
        manifest = dict(
            schema=SNAPSHOT_SCHEMA,
            epoch=epoch,
            completed_updates=progress["completed_updates"],
            binding=binding,
            files=hashes,
            bytes={name: (temporary / name).stat().st_size for name in hashes},
        )
        with (temporary / "manifest.json").open("x") as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(temporary)
        os.rename(temporary, target)
        _fsync_directory(root)
        return target
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def restore_snapshot(
    path, actors, optimizer, binding, prepare_runtime=None, expected_statistics=None
):
    import torch

    _validate_actors(actors, binding.get("memory_shape_contract"))
    _validate_live_optimizer(actors, optimizer)
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError("Spatial memory snapshot schema differs")
    if _json(manifest.get("binding")) != _json(binding):
        raise ValueError("Resume variant/config/source/row/memory binding differs")
    required = {name + ".pt" for name in STATE_KEYS} | {"resume.pt"}
    if (
        set(manifest.get("files", {})) != required
        or set(manifest.get("bytes", {})) != required
    ):
        raise ValueError("Complete seven-payload snapshot required")
    for name, digest in manifest["files"].items():
        item = path / name
        if (
            not item.is_file()
            or item.stat().st_size != manifest["bytes"][name]
            or sha(item) != digest
        ):
            raise ValueError("Snapshot checksum/size/missing differs: " + name)
    payload = torch.load(path / "resume.pt", map_location="cpu", weights_only=False)
    if payload.get("schema") != RESUME_SCHEMA or _json(payload.get("binding")) != _json(
        binding
    ):
        raise ValueError("Spatial memory resume schema/binding differs")
    progress = payload["progress"]
    _validate_progress(progress)
    if (
        progress["completed_updates"] != manifest["completed_updates"]
        or progress["completed_epoch"] != manifest["epoch"]
    ):
        raise ValueError("Resume progress differs from manifest")
    if payload.get("actors") != {
        n: manifest["files"][n] for n in required if n != "resume.pt"
    }:
        raise ValueError("Resume actor manifest differs")
    _validate_metadata(payload["metadata"], binding, expected_statistics)
    states = {}
    # All seven payloads and all live targets are validated before any mutation.
    for name, parameters in actors.items():
        actor = torch.load(
            path / (name + ".pt"), map_location="cpu", weights_only=False
        )
        if (
            _json(actor.get("binding")) != _json(binding)
            or actor.get("component") != name
            or actor.get("epoch") != manifest["epoch"]
            or actor.get("updates") != manifest["completed_updates"]
            or actor.get("optimizer_steps") != progress["component_updates"][name]
            or actor.get("effective_exposures") != progress["effective_exposures"][name]
        ):
            raise ValueError("Actor identity/progress binding differs: " + name)
        _validate_metadata(actor, binding, expected_statistics)
        state = actor.get(STATE_KEYS[name])
        if not isinstance(state, dict) or set(state) != set(parameters):
            raise ValueError("Actor parameter keys differ: " + name)
        if any(
            not isinstance(state[k], torch.Tensor)
            or state[k].shape != v.shape
            or state[k].dtype != v.dtype
            for k, v in parameters.items()
        ):
            raise ValueError("Actor tensor metadata differs: " + name)
        if name == "memory":
            _validate_memory(state, binding.get("memory_shape_contract"))
        states[name] = state
    _validate_saved_optimizer(payload["optimizer_state_dict"], optimizer)
    _validate_rng(payload["rng_state"])
    with torch.no_grad():
        for name, parameters in actors.items():
            for key, parameter in parameters.items():
                parameter.copy_(states[name][key])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    # Rebuild lazy frozen frontends before restoring boundary RNG.
    if prepare_runtime is not None:
        prepare_runtime(progress)
    restore_rng(payload["rng_state"])
    return progress


def disk_estimate(trainable_parameters, snapshots=33):
    if type(trainable_parameters) is not int or trainable_parameters <= 0:
        raise ValueError("Actual measured trainable parameter count required")
    actor_bytes = trainable_parameters * 4
    optimizer_bytes = trainable_parameters * 8
    per_epoch = actor_bytes + optimizer_bytes + 16 * 2**20
    return dict(
        actor_tensor_bytes=actor_bytes,
        optimizer_tensor_bytes=optimizer_bytes,
        requested_snapshots=snapshots,
        estimated_bytes=(snapshots + 1) * per_epoch,
        conservative_61_snapshot_bytes=62 * per_epoch,
        one_atomic_epoch_reserve=True,
    )
