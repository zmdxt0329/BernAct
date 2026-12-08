"""Causal, spatial observation windows over frozen global features."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

from bernact_paths import matches_source

from .training_assets import EXCLUDED_UID

EXCLUDED_EPISODE = "train/turn_tap/episode74"
OBSERVATION_KEYS = ("points", "colors", "proprio", "language_features")
ORIGINAL_CACHE_IMPLEMENTATION_SHA = (
    "bc912ac07df6cdecb0a92f26d5d99f5bc7e43cb913fa0ee7090a0441559e19a6"
)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _addresses_digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _field(record, primary, fallback=None):
    if primary in record:
        return record[primary]
    metadata = record.get("source_metadata", {})
    if primary in metadata:
        return metadata[primary]
    if fallback is not None:
        if fallback in record:
            return record[fallback]
        if fallback in metadata:
            return metadata[fallback]
    raise ValueError("Missing observation address field: " + primary)


class HistoryIndex:
    """Index canonical decisions, independently of the five variant-major blocks.

    ``window`` returns oldest-to-current observation references. Their metadata
    deliberately omits future frame numbers and labels. The sole permitted
    missing canonical observation is the already-excluded TRAIN target row;
    its measured frame0 observation is added only to this history index.
    """

    def __init__(self, records, history_only):
        self.records = tuple(records)
        self._rows = {}
        self._canonical = {}
        self._by_episode = {}
        for position, record in enumerate(self.records):
            row = record.get("row", position)
            if type(row) is not int or row < 0 or row in self._rows:
                raise ValueError("Unique nonnegative logical row IDs required")
            variant = record.get("variant", -1)
            if type(variant) is not int or variant not in (-1, 0, 1, 2, 3):
                raise ValueError("Canonical/four fixed variants required")
            if (variant == -1 and "transform" in record) or (
                variant >= 0 and "transform" not in record
            ):
                raise ValueError(
                    "Only fixed augmented rows carry their saved transform"
                )
            self._rows[row] = record
            if variant != -1:
                continue
            physical = record["physical_index"]
            episode = _field(record, "episode_uid")
            step = _field(record, "decision_step", "policy_timestep")
            frame = _field(record, "current_frame", "frame_index")
            if (
                type(physical) is not int
                or physical < 0
                or physical in self._canonical
                or not isinstance(episode, str)
                or not episode
                or type(step) is not int
                or step < 0
                or type(frame) is not int
                or frame < 0
            ):
                raise ValueError(
                    "Unique canonical physical/episode/decision/frame address required"
                )
            episode_rows = self._by_episode.setdefault(episode, {})
            if step in episode_rows:
                raise ValueError("Duplicate canonical episode/decision observation")
            reference = dict(
                physical_index=physical,
                source_physical_index=record.get("source_physical_index", physical),
                episode_uid=episode,
                decision_step=step,
                frame_index=frame,
                sample_id=record["sample_id"],
                history_only=False,
            )
            self._canonical[physical] = reference
            episode_rows[step] = reference
        if not self._canonical:
            raise ValueError("Nonempty canonical observations required")
        self.history_only = []
        known = self._by_episode.get(EXCLUDED_EPISODE)
        if known is not None and 0 not in known:
            if 1 not in known or known[1]["frame_index"] != 80:
                raise ValueError("Unexpected known excluded observation successor")
            reference = dict(
                physical_index=None,
                source_physical_index=1953,
                episode_uid=EXCLUDED_EPISODE,
                decision_step=0,
                frame_index=0,
                sample_id=EXCLUDED_UID,
                history_only=True,
                raw_path=history_only["path"],
                raw_sha256=history_only["sha256"],
            )
            known[0] = reference
            self.history_only.append(reference)
        for episode_rows in self._by_episode.values():
            ordered = sorted(episode_rows.items())
            if any(
                a[1]["frame_index"] >= b[1]["frame_index"]
                for a, b in zip(ordered, ordered[1:])
            ):
                raise ValueError(
                    "Decision observation frames must be strictly increasing"
                )
        for row, record in self._rows.items():
            reference = self._canonical.get(record["physical_index"])
            if reference is None or any(
                reference[key] != value
                for key, value in (
                    ("episode_uid", _field(record, "episode_uid")),
                    (
                        "decision_step",
                        _field(record, "decision_step", "policy_timestep"),
                    ),
                    ("frame_index", _field(record, "current_frame", "frame_index")),
                )
            ):
                raise ValueError(
                    "Augmentation block changed its canonical observation address"
                )
            self.window(row)  # Fail once, before training, on any unexplained gap.
        canonical_lengths = Counter(
            len(self.window(row))
            for row, r in self._rows.items()
            if r.get("variant", -1) == -1
        )
        logical_lengths = Counter(len(self.window(row)) for row in self._rows)
        addresses = [
            (
                row,
                self._rows[row]["physical_index"],
                self._rows[row].get("variant", -1),
                [
                    (r["episode_uid"], r["decision_step"], r["frame_index"])
                    for r in self.window(row)
                ],
            )
            for row in self._rows
        ]
        self.identity = dict(
            schema="causal_four_decision_history_index_v1",
            window=4,
            supervised_rows=len(self.records),
            canonical_rows=len(self._canonical),
            episodes=len(self._by_episode),
            history_only_observations=self.history_only,
            canonical_length_counts=dict(sorted(canonical_lengths.items())),
            logical_length_counts=dict(sorted(logical_lengths.items())),
            canonical_observation_occurrences=sum(
                k * v for k, v in canonical_lengths.items()
            ),
            logical_observation_occurrences=sum(
                k * v for k, v in logical_lengths.items()
            ),
            past_observation_occurrences=sum(
                (k - 1) * v for k, v in logical_lengths.items()
            ),
            addresses_sha256=_addresses_digest(addresses),
            unexplained_missing_history=0,
            supervised_exclusion_restored=False,
            future_labels_used=False,
        )

    def anchor(self, anchor_row):
        row = anchor_row["row"] if isinstance(anchor_row, dict) else anchor_row
        if type(row) is not int or row not in self._rows:
            raise ValueError("Known supervised logical anchor row required")
        return self._rows[row]

    def window(self, anchor_row):
        anchor = self.anchor(anchor_row)
        episode = _field(anchor, "episode_uid")
        step = _field(anchor, "decision_step", "policy_timestep")
        frame = _field(anchor, "current_frame", "frame_index")
        observations = self._by_episode[episode]
        result = []
        for previous in range(max(0, step - 3), step + 1):
            if previous not in observations:
                raise ValueError(
                    f"Missing causal observation: {episode} decision{previous}"
                )
            reference = observations[previous]
            if reference["frame_index"] > frame:
                raise ValueError("Future observation cannot enter a causal window")
            result.append(dict(reference))
        return tuple(result)


def observation_inputs(raw):
    """Cross the raw boundary using only the four existing observed inputs."""
    inputs = raw["inputs"]
    if not all(key in inputs for key in OBSERVATION_KEYS):
        raise ValueError("Four native current-observation input fields required")
    return {key: inputs[key] for key in OBSERVATION_KEYS}


@contextmanager
def _evaluating(module):
    flags = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in flags:
            child.training = training


@contextmanager
def _inference_state(torch, device, global_branch):
    """Preserve training flags, forward receipts, Python/NumPy/Torch RNG and flags."""
    model = None if global_branch is None else global_branch.model
    modules = [] if model is None else [(m, m.training) for m in model.modules()]
    saved = []
    for owner, names in (
        (global_branch, ("last_output",)),
        (model, ("verify_u0", "last_u0_receipt")),
    ):
        if owner is not None:
            for name in names:
                if hasattr(owner, name):
                    saved.append((owner, name, getattr(owner, name)))
    backend = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
    )
    python_rng = random.getstate()
    numpy = sys.modules.get("numpy")
    numpy_rng = None if numpy is None else numpy.random.get_state()
    selected = torch.device(device)
    devices = (
        []
        if selected.type != "cuda"
        else [
            selected.index
            if selected.index is not None
            else torch.cuda.current_device()
        ]
    )
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            if model is not None:
                model.eval()
                if hasattr(model, "verify_u0"):
                    model.verify_u0 = False
            yield
    finally:
        for module, training in modules:
            module.training = training
        for owner, name, value in saved:
            setattr(owner, name, value)
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
        ) = backend
        random.setstate(python_rng)
        if numpy_rng is not None:
            numpy.random.set_state(numpy_rng)


def patch_rays(grid=8):
    """Native16 feature-plane coordinates after regular16->grid average pooling.

    A native feature index u maps to scene x=u/8-1 (with view-specific signs).
    Two-cell pooling at grid8 has source mean indices .5,2.5,...14.5. Unknown
    depth is represented by a ray direction, never a fabricated observed point.
    """
    import torch

    if type(grid) is not int or grid < 1 or 16 % grid:
        raise ValueError("Memory grid must divide native16")
    mean_index = (torch.arange(grid).float() + 0.5) * (16 / grid) - 0.5
    yy, xx = torch.meshgrid(mean_index, mean_index, indexing="ij")
    horizontal, vertical = xx.reshape(-1) / 8 - 1, 1 - yy.reshape(-1) / 8
    zero = torch.zeros_like(horizontal)
    origin = torch.cat(
        (
            torch.stack((horizontal, vertical, zero), -1),
            torch.stack((zero, horizontal, vertical), -1),
            torch.stack((-horizontal, zero, vertical), -1),
        )
    )
    directions = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    ).repeat_interleave(grid * grid, 0)
    return origin, directions, torch.arange(3).repeat_interleave(grid * grid)


def transform_positions(value, transform):
    import torch

    if transform is None:
        return value.clone()
    a = torch.as_tensor(transform["A"], dtype=torch.float64, device=value.device)
    p = torch.as_tensor(transform["pivot"], dtype=torch.float64, device=value.device)
    t = torch.as_tensor(
        transform["translation"], dtype=torch.float64, device=value.device
    )
    if a.shape != (3, 3) or p.shape != (3,) or t.shape != (3,):
        raise ValueError("Saved rigid transform shape differs")
    return ((value.double() - p) @ a.T + p + t).to(value)


def transform_rays(origins, directions, transform):
    import torch

    result = transform_positions(origins, transform)
    if transform is None:
        return result, directions.clone()
    a = torch.as_tensor(transform["A"], dtype=torch.float64, device=directions.device)
    return result, (directions.double() @ a.T).to(directions)


class SpatialHistoryEncoder:
    def __init__(self, inputs, global_branch, variant="field_c1", output=None):
        import torch

        if variant != "field_c1":
            raise ValueError("Spatial memory requires FIELD-c1")
        self.inputs, self.global_branch, self.torch = inputs, global_branch, torch
        self.kind = inputs.cfg["memory_kind"]
        if self.kind != "spatial":
            raise ValueError("Spatial memory required")
        extra = inputs._bundle["manifest"]["history_only"]
        self.index = HistoryIndex(inputs.records, extra)
        self.output = Path(output) if output is not None else inputs.run
        self.grid = 8
        self.n_base = inputs.cfg["n_base"]
        self.cost, self.timing = Counter(), Counter()
        self._closed = False
        self.cache = None
        self.rays, self.directions, self.views = patch_rays(self.grid)
        storage = inputs._static["tensor_storage"]["global_features"]
        # Equivalent source revisions may reuse the original cached features.
        implementation = ORIGINAL_CACHE_IMPLEMENTATION_SHA
        if not matches_source(__file__, implementation):
            implementation = _sha(__file__)
        self.cache_contract = dict(
            schema="canonical_frozen_global_patch8_ray_memory_v1",
            global_feature_sha256=storage["sha256"],
            frozen_checkpoint_sha256=inputs._static.get("base_checkpoint_sha256"),
            history_implementation_sha256=implementation,
            history_only_raw_sha256=extra["sha256"],
            shape=[self.n_base + 1, 3 * self.grid * self.grid, 128],
            dtype="float16",
            feature_recipe="canonical_global_fp16_to_fp32_avgpool16to8_then_fp16",
            extra="known_excluded_observation_history_only_at_last_slot",
            causal_index_sha256=self.index.identity["addresses_sha256"],
        )
        self.identity = dict(
            schema="field_c1_position_addressable_history_v1",
            memory_kind=self.kind,
            window=4,
            history_index=self.index.identity,
            feature_cache_contract=self.cache_contract,
            historical_visual_frame="canonical_observation_source_views",
            geometric_augmentation="same_anchor_rigid_transform_on_points_and_rays",
            visual_augmentation="source_features_not_reencoded_under_anchor_transform",
            input_fields=[
                "observed_frozen_global_features",
                "observed_proprio",
                "saved_anchor_transform",
            ],
            targets_entered_encoder=False,
            learned_history_feature_cache=False,
            current_packet="native_current_features_unchanged",
            historical_c1_inference=False,
            historical_local_reencoding=False,
            spatial_depth="orthographic_rays_not_fabricated_3d_depth",
            explicit_object_identity=False,
        )

    def _encode_extra(self):
        torch, inputs = self.torch, self.inputs
        raw = inputs.excluded_observation()
        if raw["sample_id"] != EXCLUDED_UID:
            raise ValueError("Known history-only observation identity changed")
        observed = observation_inputs(raw)
        inputs._ensure_renderer(encoder=True)
        with (
            _inference_state(torch, inputs.device, self.global_branch),
            _evaluating(inputs._frontend),
        ):
            points = observed["points"].to(inputs.device)
            colors = observed["colors"].to(inputs.device)
            state = observed["proprio"][None].to(inputs.device)
            language = observed["language_features"][None].to(inputs.device)
            with torch.autocast("cuda", dtype=torch.float16):
                images = inputs._renderer.render_global(points, colors)[None].half()
                _, features = inputs._global_capture(
                    inputs._frontend.global_encoder, images, language, state
                )
        self.extra_proprio = observed["proprio"].cpu().float()
        self.cost["extra_frozen_global_encoder_rows"] += 1
        return features.detach().cpu().half()

    def _ensure_cache(self):
        if self.cache is not None:
            return
        import numpy as np

        torch = self.torch
        from .native_training_inputs import asset_cache

        folder = asset_cache() / "frozen_global_patch8"
        folder.mkdir(parents=True, exist_ok=True)
        digest = _json_sha(self.cache_contract)
        entry = folder / digest
        data, receipt = entry / "features.bin", entry / "receipt.json"
        began = time.monotonic()
        with (folder / (digest + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            shape = self.cache_contract["shape"]
            nbytes = int(np.prod(shape)) * 2
            if data.exists() and receipt.exists():
                saved = json.loads(receipt.read_text())
                if (
                    saved["contract"] != self.cache_contract
                    or data.stat().st_size != nbytes
                ):
                    raise ValueError(
                        "Existing canonical spatial cache contract/size differs"
                    )
                if _sha(data) != saved["sha256"]:
                    raise ValueError("Existing canonical spatial cache bytes differ")
            elif data.exists() or receipt.exists():
                raise ValueError("Incomplete existing spatial cache publication")
            else:
                staging = folder / (digest + ".partial." + str(os.getpid()))
                staging.mkdir()
                temporary = staging / "features.bin"
                mapped = np.memmap(
                    temporary, mode="w+", dtype=np.float16, shape=tuple(shape)
                )
                old_threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(min(4, os.cpu_count() or 1))
                    source = self.inputs._static["global_features"]
                    for start in range(0, self.n_base, 128):
                        values = source[start : min(start + 128, self.n_base)].float()
                        pooled = torch.nn.functional.adaptive_avg_pool2d(
                            values.flatten(0, 1), (8, 8)
                        )
                        pooled = (
                            pooled.reshape(-1, 3, 128, 8, 8)
                            .permute(0, 1, 3, 4, 2)
                            .reshape(-1, 192, 128)
                        )
                        mapped[start : start + len(pooled)] = pooled.half().numpy()
                    extra = self._encode_extra()
                    pooled = torch.nn.functional.adaptive_avg_pool2d(
                        extra.flatten(0, 1).float(), (8, 8)
                    )
                    mapped[self.n_base] = (
                        pooled.reshape(3, 128, 8, 8)
                        .permute(0, 2, 3, 1)
                        .reshape(192, 128)
                        .half()
                        .numpy()
                    )
                    mapped.flush()
                    del mapped
                    with temporary.open("rb") as stream:
                        os.fsync(stream.fileno())
                    value = dict(
                        contract=self.cache_contract,
                        sha256=_sha(temporary),
                        nbytes=nbytes,
                        extra_proprio=self.extra_proprio.tolist(),
                        created_at=time.time(),
                    )
                    with (staging / "receipt.json").open("x") as stream:
                        stream.write(json.dumps(value, indent=2) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.rename(staging, entry)
                finally:
                    torch.set_num_threads(old_threads)
                    temporary.unlink(missing_ok=True)
                    (staging / "receipt.json").unlink(missing_ok=True)
                    if staging.exists():
                        staging.rmdir()
            saved = json.loads(receipt.read_text())
            self.extra_proprio = torch.tensor(
                saved["extra_proprio"], dtype=torch.float32
            )
            self.cache = torch.from_file(
                str(data), shared=False, size=int(np.prod(shape)), dtype=torch.float16
            ).reshape(shape)
            self.identity["cache_receipt"] = dict(
                path=str(receipt), sha256=_sha(receipt), payload_sha256=saved["sha256"]
            )
        self.timing["cache_prepare_seconds"] += time.monotonic() - began

    def prepare(self):
        # Always create the same frozen frontend before the trainer's final
        # RNG seeding, on cache hits as well as misses. Otherwise a later first
        # current crop could consume model-construction RNG only on warm runs.
        self.inputs._ensure_renderer(encoder=True)
        self._ensure_cache()
        return self.identity

    def sequence(self, rows, current_field_packet):
        torch = self.torch
        if self._closed:
            raise RuntimeError("Spatial history is closed")
        rows = list(rows)
        if (
            not rows
            or len(rows) != len(set(rows))
            or current_field_packet.get("row_ids") != rows
        ):
            raise ValueError("Distinct native current row order required")
        self._ensure_cache()
        began = time.monotonic()
        count = len(self.views)
        payload = dict(
            tokens=torch.zeros((len(rows), 4, count, 128), dtype=torch.float16),
            positions=torch.zeros((len(rows), 4, count, 3)),
            ray_directions=torch.zeros((len(rows), 4, count, 3)),
            valid=torch.zeros((len(rows), 4, count), dtype=torch.bool),
            view_ids=torch.full((len(rows), 4, count), -1, dtype=torch.long),
            confidence=torch.zeros((len(rows), 4, count)),
            proprio=torch.zeros((len(rows), 4, 13)),
            time_offsets=torch.zeros((len(rows), 4)),
        )
        lengths = torch.empty(len(rows), dtype=torch.long)
        for batch, row in enumerate(rows):
            anchor = self.index.anchor(row)
            transform = anchor.get("transform")
            window = self.index.window(row)
            lengths[batch] = len(window)
            ray_origins, ray_dirs = transform_rays(
                self.rays, self.directions, transform
            )
            for step, reference in enumerate(window):
                physical = reference["physical_index"]
                source_index = self.n_base if physical is None else physical
                state = (
                    self.extra_proprio
                    if physical is None
                    else self.inputs._static["proprio"][physical]
                )
                state = state.clone().float()
                state[:3] = transform_positions(state[None, :3], transform)[0]
                if transform is not None:
                    a = torch.as_tensor(transform["A"], dtype=torch.float64)
                    columns = a @ torch.stack((state[3:6], state[6:9]), dim=1).double()
                    state[3:6], state[6:9] = (
                        columns[:, 0].to(state),
                        columns[:, 1].to(state),
                    )
                payload["proprio"][batch, step] = state
                payload["time_offsets"][batch, step] = (
                    reference["decision_step"] - window[-1]["decision_step"]
                )
                payload["tokens"][batch, step] = self.cache[source_index]
                payload["positions"][batch, step] = ray_origins
                payload["ray_directions"][batch, step] = ray_dirs
                payload["view_ids"][batch, step] = self.views
                payload["valid"][batch, step] = True
                payload["confidence"][batch, step] = 1
        payload["lengths"] = lengths
        self.cost["sequence_calls"] += 1
        self.cost["current_packet_alignment_rows"] += len(rows)
        self.cost["tokens_requested"] += int(payload["valid"].sum())
        self.timing["sequence_seconds"] += time.monotonic() - began
        return payload, lengths

    def report(self):
        return dict(
            identity=self.identity, cost=dict(self.cost), timing=dict(self.timing)
        )

    def close(self):
        if not self._closed:
            self.inputs.C.write(
                self.output / "spatial_history_final.json", self.report()
            )
            self.cache = None
            self._closed = True
