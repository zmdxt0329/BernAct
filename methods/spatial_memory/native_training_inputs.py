"""Portable static observations and original same-step native recrops."""

import math
import time
from pathlib import Path

from . import native_data, training_assets as assets


def build_frozen(model_config, device):
    from native_model import frozen_rvt2, global_adapter, local_adapter
    from native_model.single_renderer import SingleRenderer
    from pose_field.local_frontend import FrozenLocalFrontend

    options = dict(model_config["vision"])
    for key in (
        "backend",
        "freeze_global",
        "freeze_large_local",
        "region_pretrained_stage",
        "local_region_chunk_size",
        "local_activation_checkpointing",
        "pretrained_checkpoint",
    ):
        options.pop(key, None)
    checkpoint = assets.rvt2_path()
    source = frozen_rvt2.load_rvt2_state(checkpoint)
    frontend = FrozenLocalFrontend(dict(options, pretrained_checkpoint=None))
    for stage, module in [
        ("mvt1", frontend.global_encoder),
        ("mvt2", frontend.local_encoder),
        ("mvt1", frontend.heatmap_head),
    ]:
        module.load_state_dict(
            {key: source[f"{stage}.{key}"] for key in module.state_dict()}, strict=True
        )
    frontend.requires_grad_(False).eval().to(device)
    renderer = SingleRenderer(
        model_config["domain"], model_config["vision"], device=device
    )
    return (
        frontend,
        renderer,
        global_adapter.capture_prefix,
        local_adapter.encode_prefix,
    )


class PreparedInputsMixin:
    def _native_modules(self):
        return dict(contract=native_data, raw=native_data)

    def _load_static(self):
        bundle = assets.prepared_bundle(assets.bundle_root())
        manifest = bundle["manifest"]
        self._bundle = bundle
        self._pins = []
        self._sources.update(
            {name: digest for name, digest in manifest["documents"].items()}
        )
        self._metadata = bundle["metadata"]
        self._raw_sources = bundle["raw_manifest"]["rows"]
        self._static = dict(bundle["packet"])
        for name, spec in self._static["tensor_storage"].items():
            path = self._copy(spec)
            self._static[name] = self.torch.from_file(
                str(path),
                shared=False,
                size=math.prod(spec["shape"]),
                dtype=getattr(self.torch, spec["dtype"]),
            ).reshape(spec["shape"])

    def _copy(self, spec, folder=None):
        del folder
        key = spec["path"], spec["sha256"]
        if key not in self._verified_copies:
            began = time.monotonic()
            self._verified_copies[key] = assets.verified_payload(
                self._bundle["root"], spec, asset_cache() / "hash_proofs"
            )
            self.timing["ssd_copy_seconds"] += time.monotonic() - began
        return self._verified_copies[key]

    def _prepare_geometry(self):
        from native_model import axis_inputs, spatial_position
        from . import axis_training_labels

        self._moment = (
            spatial_position.JointPositionMoment(resolution=224)
            .to(self.device)
            .requires_grad_(False)
            .eval()
        )
        self._axis_center = axis_inputs.center_from_old_query
        self._axis_render = axis_inputs.render_target
        self._axis_targets = axis_training_labels

    def _ensure_renderer(self, *, encoder=False):
        if encoder and self._frontend is None:
            (
                self._frontend,
                self._renderer,
                self._global_capture,
                self._local_capture,
            ) = build_frozen(assets.model_config(), self.device)
            self._sources["official_rvt2"] = assets.RVT2_SHA
        elif self._renderer is None:
            from native_model.single_renderer import SingleRenderer

            cfg = assets.model_config()
            self._renderer = SingleRenderer(
                cfg["domain"], cfg["vision"], device=self.device
            )

    def excluded_observation(self):
        spec = self._bundle["manifest"]["history_only"]
        path = self._copy(spec)
        item = self.torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if item["sample_id"] != assets.EXCLUDED_UID:
            raise ValueError("Prepared history-only observation UID differs")
        return item


def asset_cache():
    return assets.environment_path(
        "BERNACT_TRAIN_CACHE", assets.DATA / "bernact/train_cache"
    )


def load_collision_features(core, inputs):
    """Pool the immutable original c0 and measured EEF features on CPU."""
    import fcntl
    import shutil
    import tempfile

    from joint_training import collision_cache as cache, collision_features as original

    records = inputs.records
    features = {
        key: inputs._static["tensor_storage"][key]["sha256"]
        for key in original.FEATURE_KEYS
    }
    label_sha = assets.json_digest([original.record_label(row) for row in records])
    identity = dict(
        schema="bernact_collision_observed_features_v1",
        observed=features,
        labels=label_sha,
    )
    folder = asset_cache() / "collision"
    folder.mkdir(parents=True, exist_ok=True)
    key = assets.json_digest(identity)
    destination = folder / key
    with (folder / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (destination / "manifest.json").is_file():
            staging = Path(tempfile.mkdtemp(prefix=f"{key}.partial.", dir=folder))
            try:
                labels = original.validate_records(records)
                writer = cache.CacheWriter(
                    staging / "cache",
                    records,
                    actor=dict(model="official_RVT2", sha256=assets.RVT2_SHA),
                    sources=identity,
                )
                for start in range(0, len(records), 128):
                    end = min(start + 128, len(records))
                    observed = {
                        key: inputs._static[key][start:end]
                        for key in original.FEATURE_KEYS
                    }
                    writer.append(original.featurize(observed), labels[start:end])
                writer.finish()
                (staging / "cache").rename(destination)
            finally:
                shutil.rmtree(staging)
    features, labels, manifest = cache.load_cache(
        destination, expected_rows=assets.TOTAL_ROWS
    )
    core.validate_cache_alignment(records, manifest, labels)
    if (
        manifest["sources"] != identity
        or manifest["target_entered_encoder"] is not False
        or manifest["actor_forward_calls"] != 0
    ):
        raise ValueError("Observed-only collision feature recipe differs")
    statistics = core.fit_statistics(features)
    receipt = dict(
        path=str(destination),
        manifest_sha256=cache.sha(destination / "manifest.json"),
        artifacts=manifest["artifacts"],
        uid_order_sha256=manifest["uid_order_sha256"],
        origin_actor=dict(model="official_RVT2", sha256=assets.RVT2_SHA),
        contract=manifest["contract"],
        sources=identity,
        target_entered_encoder=False,
        actor_forward_calls=0,
        basis="immutable_frozen_native_c0_EEF_features_independent_of_four_trainables",
        statistics_sha256=core.statistics_sha(statistics),
    )
    return features, labels, statistics, receipt
