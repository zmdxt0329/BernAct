"""Shared observation packets and detached native crops for spatial training."""

from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import time

from spatial_memory.native_data import FIXED_TABLE, SCENE_BOUNDS, TENSOR_LAYOUT
from spatial_memory.training_assets import EXCLUDED_UID, N_BASE, TOTAL_ROWS as ROWS

TENSOR_KEYS = tuple(TENSOR_LAYOUT)


def json_sha(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def row_address(index):
    if type(index) is not int or not 0 <= index < ROWS:
        raise ValueError("Original compact logical row0..59764 required")
    return index % N_BASE, index // N_BASE - 1


def validate_transform(record, original_c0):
    pivot = list(map(float, original_c0))
    if len(pivot) != 3 or not all(math.isfinite(value) for value in pivot):
        raise ValueError("Finite immutable original canonical c0 pivot required")
    variant = record["variant"]
    if type(variant) is not int or variant not in (-1, 0, 1, 2, 3):
        raise ValueError("Original canonical/four fixed variant address required")
    if variant == -1:
        if "transform" in record:
            raise ValueError("Canonical row cannot have a rigid transform")
        return pivot
    transform = record["transform"]
    yaw, tx, ty = FIXED_TABLE[variant]
    if (
        transform.get("pivot") != pivot
        or transform.get("variant_id") != variant
        or transform.get("yaw_deg") != yaw
        or transform.get("translation_mm") != [tx, ty, 0.0]
    ):
        raise ValueError(
            "Saved transform must retain its original canonical c0 pivot and fixed table"
        )
    return pivot


def center_contract(mode):
    if mode != "c1":
        raise ValueError("The published trainer requires same-step learned c1 crops")
    return dict(
        mode=mode,
        field_train_center="original_native_c0",
        local_train_center="same_step_GLOBAL_native_detached_c1",
        axis_train_center="same_step_FIELD_native_c0_plus_FP32_qhat_div4",
        local_uses_same_step_global_c1=True,
        axis_uses_same_step_field_qhat=True,
        raw_pointcloud_native_render_provenance=True,
        feature_map_bilinear_crops=False,
        detached_crop_boundaries=True,
        saved_fixed_c0_pivots=True,
        teacher_noise_redrawn=False,
        teacher_features_cached_per_logical_batch=True,
        training_rows=ROWS,
        canonical_rows=N_BASE,
        unsupported_live_crop_policy="per_component_loss_valid_mask_retaining_all_logical_rows",
        unsupported_rendering_skipped=True,
        loss_mean_over_eligible_rows_only=True,
    )


def masks_unsupported(mode, component):
    return mode == "c1" and component in ("field", "local", "axis")


def field_qhat(fields):
    direct = getattr(fields, "geometry_context", None)
    if isinstance(direct, dict) and "qhat" in direct:
        return direct["qhat"]
    standardized = getattr(fields, "standardized_source_fields", None)
    nested = getattr(standardized, "geometry_context", None)
    if isinstance(nested, dict) and "qhat" in nested:
        return nested["qhat"]
    raise ValueError(
        "Same-step native FIELD output with geometry_context qhat required"
    )


def pixel_support(pixels, *, axis):
    """Validate support BEFORE native Gaussian normalization can create NaNs."""
    valid = True
    minimum = None
    maximum = None
    for point in pixels:
        if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
            valid = False
            continue
        x, y = map(float, point)
        minimum = min(x, y) if minimum is None else min(minimum, x, y)
        maximum = max(x, y) if maximum is None else max(maximum, x, y)
        if axis:
            valid &= 4.5 <= x <= 218.5 and 4.5 <= y <= 218.5
        else:
            # Native truncate(radius=3*sigma=4.5) must hit at least one pixel.
            nearest_x = max(0, min(223, math.floor(x + 0.5)))
            nearest_y = max(0, min(223, math.floor(y + 0.5)))
            valid &= (nearest_x - x) ** 2 + (nearest_y - y) ** 2 <= 4.5**2
    return dict(
        valid=bool(valid and pixels),
        pixel_min=minimum,
        pixel_max=maximum,
        rule="native_axis_margin4.5..218.5"
        if axis
        else "native_truncated_gaussian_positive_mass",
    )


def eligible_offsets(valid_mask, *, rows):
    """Keep the logical batch intact while choosing only supported loss inputs."""
    values = valid_mask.tolist() if hasattr(valid_mask, "tolist") else list(valid_mask)
    if len(values) != rows or any(type(value) is not bool for value in values):
        raise ValueError(
            "One explicit boolean validity flag per logical batch row required"
        )
    return [offset for offset, value in enumerate(values) if value]


def validate_rows(records, *, n_base=N_BASE):
    """Bind every compact row to its immutable canonical UID and rigid pivot."""
    if len(records) != 5 * n_base:
        raise ValueError("All canonical and four rigid variants required")
    uids = set()
    for index, row in enumerate(records):
        physical = index % n_base
        variant = index // n_base - 1
        if (
            row.get("row") != index
            or row.get("physical_index") != physical
            or row.get("variant") != variant
            or row.get("decision_horizon") != 25
            or row.get("split") != ("train" if variant == -1 else "train_aug")
            or row.get("source_split", "train") != "train"
        ):
            raise ValueError(
                "Original compact TRAIN row/variant/horizon identity differs"
            )
        uid = row.get("sample_id")
        canonical = records[physical]
        canonical_uid = row.get("canonical_uid", row.get("base_sample_id"))
        if any(
            EXCLUDED_UID in str(value)
            for value in (uid, canonical_uid, row.get("base_sample_id"))
        ):
            raise ValueError(
                "Authorized exclusion must remain excluded with all four variants"
            )
        if not isinstance(uid, str) or not uid or uid in uids:
            raise ValueError("Unique original logical UID required")
        uids.add(uid)
        if (
            canonical_uid
            != canonical.get("canonical_uid", canonical.get("base_sample_id"))
            or row.get("source_physical_index")
            != canonical.get("source_physical_index")
            or row.get("decision_step") != canonical.get("decision_step")
        ):
            raise ValueError(
                "Original canonical UID/decision/source transition differs"
            )
        pivot = canonical.get("native_pivot")
        if (
            not isinstance(pivot, list)
            or len(pivot) != 3
            or not all(math.isfinite(float(x)) for x in pivot)
            or row.get("native_pivot") != pivot
        ):
            raise ValueError("Immutable original native c0 pivot required")
        if variant == -1:
            if "transform" in row:
                raise ValueError("Canonical row must retain no rigid transform")
        else:
            transform = row["transform"]
            yaw, tx, ty = FIXED_TABLE[variant]
            if (
                transform.get("pivot") != pivot
                or transform.get("variant_id") != variant
                or transform.get("yaw_deg") != yaw
                or transform.get("translation_mm") != [tx, ty, 0.0]
            ):
                raise ValueError(
                    "Original fixed table and canonical pivot must remain unchanged"
                )
    return True


class LiveInputs:
    """Compose these packet helpers with the prepared-input and c1 mixins."""

    def __init__(self, cfg, device):
        import joint_common as C

        C.plan(cfg)
        import torch

        self.C = C
        self.torch = torch
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.device = device
        self.run = C.run_dir(self.mode)
        self.run.mkdir(parents=True, exist_ok=True)
        self.contract = center_contract(self.mode)
        self.timing = dict(
            initialization_seconds=0.0,
            ssd_copy_seconds=0.0,
            raw_seconds=0.0,
            local_encode_seconds=0.0,
            axis_encode_seconds=0.0,
            global_decode_seconds=0.0,
            epoch_stage_seconds=0.0,
        )
        self.coverage = {
            name: dict(batches=0, rows=0, invalid_rows=0)
            for name in ("global", "field", "local", "axis")
        }
        self._verified_copies = {}
        self._raw_lru = OrderedDict()
        self._verified_raw = {}
        self._current_batch_raw = None
        self._frontend = None
        self._renderer = None
        self._moment = None
        self._closed = False
        self._native = self._native_modules()
        began = time.monotonic()
        self._sources = {}
        self._load_static()
        self.records = self._static["records"]
        self._validate_rows(self._static)
        self._prepare_geometry()
        self._prepare_statistics()
        self.source_identity = dict(
            schema="joint18_native_live_inputs_v2",
            mode=self.mode,
            center_contract=self.contract,
            sources=self._sources,
            static_tensor_storage=self._static["tensor_storage"],
            uid_order_sha256=json_sha([row["sample_id"] for row in self.records]),
            records_sha256=json_sha(self.records),
            statistics_sha256=C.sha(self.run / "statistics.json"),
            all_rows_retained=True,
            original_canonical11953_only=True,
            augmentation_pivots_unchanged=True,
            live_axis_uses_pretrained_or_external_final_FIELD=False,
        )
        self.timing["initialization_seconds"] = time.monotonic() - began
        C.write(self.run / "inputs_identity.json", self.source_identity)
        C.write(self.run / "inputs_timing.json", self.timing)

    def _validate_rows(self, packet):
        validate_rows(packet["records"])
        for index, row in enumerate(packet["records"]):
            physical, variant = row_address(index)
            pivot = packet["centers"][physical].double().tolist()
            validate_transform(row, pivot)
            if row.get("native_pivot") != pivot:
                raise ValueError(
                    "Saved native c0 pivot differs from exact canonical storage"
                )
            if variant >= 0:
                expected = self._native["contract"].transform_spec(
                    variant, pivot, packet.get("scene_bounds", SCENE_BOUNDS)
                )
                if row["transform"] != expected:
                    raise ValueError("Original saved fixed transform bytes differ")

    def _ids(self, ids):
        ids = list(ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Distinct same-step logical batch rows required")
        for index in ids:
            row_address(index)
        return ids

    def _select(self, packet, ids, keys):
        tensor_names = set(TENSOR_KEYS) | {"native_centers"}
        value = {key: item for key, item in packet.items() if key not in tensor_names}
        value.update({key: packet[key][ids] for key in keys})
        value.update(
            records=[packet["records"][index] for index in ids],
            row_ids=list(ids),
            logical_row_ids=list(ids),
            logical_total_rows=ROWS,
            total_rows=len(ids),
            frame_scale=4.0,
            center_contract=self.contract,
        )
        return value

    def _support(self, component, packet, *, epoch=None):
        torch = self.torch
        ids = packet["row_ids"]
        p = packet["target_p"].to(self.device)
        centers = packet.get("centers")
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            if component == "global":
                local = p.double()
                pixels = packet["target_uv"].to(self.device)
            else:
                centers = centers.to(self.device)
                if component == "axis":
                    points = self._axis_targets.endpoint_points(
                        torch, p, packet["target_R"].to(self.device), centers, 0.06
                    )
                    local = points
                    pixels = self._moment.project_points(
                        points.reshape(-1, 3).float()
                    ).reshape(len(ids), 18, 2)
                else:
                    local = 4 * (p.double() - centers.double())
                    pixels = self._moment.project_points(local.float())
            finite = torch.isfinite(local).reshape(len(ids), -1).all(-1)
            inside = (local.abs() <= 1).reshape(len(ids), -1).all(-1)
            pixel_values = pixels.detach().cpu().tolist()
        bad = []
        valid_mask = []
        for offset, index in enumerate(ids):
            item = pixel_support(pixel_values[offset], axis=component == "axis")
            item.update(finite=bool(finite[offset]), inside=bool(inside[offset]))
            item["valid"] = (
                item["valid"]
                and item["finite"]
                and (component == "axis" or item["inside"])
            )
            valid_mask.append(item["valid"])
            if not item["valid"]:
                bad.append(
                    dict(
                        row=index,
                        sample_id=packet["records"][offset]["sample_id"],
                        component=component,
                        epoch=epoch,
                        diagnostic=item,
                        center=None
                        if centers is None
                        else centers[offset].detach().cpu().tolist(),
                        local_target=local[offset].detach().cpu().tolist(),
                    )
                )
        return self._publish_support(component, packet, valid_mask, bad, epoch=epoch)

    def _publish_support(self, component, packet, valid_mask, bad, *, epoch=None):
        ids = packet["row_ids"]
        eligible = eligible_offsets(valid_mask, rows=len(ids))
        packet["valid_mask"] = self.torch.tensor(valid_mask, dtype=self.torch.bool)
        packet["valid_count"] = len(eligible)
        result = self.coverage[component]
        result["batches"] += 1
        result["rows"] += len(ids)
        result["invalid_rows"] += len(bad)
        result["valid_rows"] = result.get("valid_rows", 0) + len(eligible)
        masked = masks_unsupported(self.mode, component)
        event = dict(
            component=component,
            epoch=epoch,
            row_ids=ids,
            logical_rows=len(ids),
            valid_rows=len(eligible),
            loss_eligible_rows=len(eligible),
            invalid_rows=bad,
            valid_mask=list(valid_mask),
            loss_denominator=len(eligible),
            checked_before_native_Gaussian_or_coefficient_loss=True,
            unsupported_row_policy="exclude_only_this_component_loss"
            if masked
            else "fail_before_loss",
            clipped=False,
            dropped=False,
            logical_rows_dropped=False,
        )
        self.C.append(self.run / "input_validity.jsonl", event)
        if bad:
            self.C.write(self.run / "invalid_input_support.json", event)
            if not masked:
                raise ValueError(
                    "Unsupported native "
                    + component
                    + " label support; exact rows recorded before Gaussian/loss; no rows clipped or dropped"
                )
        return packet["valid_mask"]

    def templates(self):
        ids = list(range(self.cfg.get("per_device_batch_size", self.cfg["batch_size"])))
        original = self._static
        keys = TENSOR_KEYS
        template = self._select(original, ids, keys)
        # Fresh factory construction uses native shapes; actual live packets replace
        # these dictionaries before every loss forward in the joint trainer.
        axis = dict(template, features=template["big_features"])
        return {
            "global": self._select(self._static, ids, keys),
            "field": dict(template),
            "local": dict(template),
            "axis": axis,
        }

    def get_global(self, ids):
        ids = self._ids(ids)
        packet = self._select(
            self._static,
            ids,
            (
                "global_tokens",
                "global_features",
                "target_uv",
                "target_p",
                "target_R",
                "target_g",
            ),
        )
        self._support("global", packet)
        return packet

    def _raw_base(self, physical):
        if physical in self._raw_lru:
            self._raw_lru.move_to_end(physical)
            return self._raw_lru[physical]
        source = self._raw_sources[physical]
        if source["physical_index"] != physical:
            raise ValueError("Original raw source compact physical address changed")
        path = self._copy(source)
        base = self.torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        old_index = source["source_physical_index"]
        metadata = self._metadata["rows"][physical]
        if (
            base["physical_index"] != old_index
            or base["variant"] != -1
            or base["metadata"] != metadata
            or base["sample_id"] != self.records[physical]["sample_id"]
            or metadata["physical_index"] != old_index
            or base["raw_source_assets_verified"] is not True
            or base["language"]["features_encoded"] is not True
        ):
            raise ValueError(
                "Raw canonical source/address/metadata/observed language changed"
            )
        base = dict(
            base,
            physical_index=physical,
            source_physical_index=old_index,
            raw_cache_source=copy.deepcopy(source),
        )
        self._verified_raw[physical] = source["sha256"]
        self._raw_lru[physical] = base
        while len(self._raw_lru) > 18:
            self._raw_lru.popitem(last=False)
        return base

    def _raw_batch(self, ids):
        if self._current_batch_raw is not None and self._current_batch_raw[0] == tuple(
            ids
        ):
            return self._current_batch_raw[1]
        began = time.monotonic()
        result = []
        for index in ids:
            physical, variant = row_address(index)
            base = self._raw_base(physical)
            pivot = validate_transform(
                self.records[index], self._static["centers"][physical].double().tolist()
            )
            record = (
                base
                if variant == -1
                else self._native["raw"].transformed_record(
                    base, pivot, variant, self._metadata
                )
            )
            if variant >= 0 and record["transform"] != self.records[index]["transform"]:
                raise ValueError(
                    "Regenerated raw rigid transform differs from original saved transform"
                )
            for key in ("p", "R", "g"):
                generated = record["targets"][key].detach().cpu()
                saved = self._static["target_" + key][index]
                if (
                    generated.shape != saved.shape
                    or not bool(self.torch.isfinite(generated).all())
                    or float((generated.double() - saved.double()).abs().max()) > 1e-12
                    or key == "g"
                    and not self.torch.equal(generated.long(), saved.long())
                ):
                    raise ValueError(
                        "Regenerated exact original target differs: " + key
                    )
            if not self.torch.equal(
                record["inputs"]["proprio"].float(), self._static["proprio"][index]
            ):
                raise ValueError("Regenerated exact original state13 differs")
            result.append(record["inputs"])
        self._current_batch_raw = (tuple(ids), result)
        self.timing["raw_seconds"] += time.monotonic() - began
        return result

    @contextmanager
    def _encoding_precision(self):
        torch = self.torch
        before = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
        )
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                yield
        finally:
            (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark,
            ) = before

    def _encode(self, ids, centers, *, axis):
        torch = self.torch
        self._ensure_renderer(encoder=True)
        if (
            centers.shape != (len(ids), 3)
            or centers.dtype != torch.float32
            or centers.requires_grad
            or not bool(torch.isfinite(centers).all())
        ):
            raise ValueError("Native render centers must be detached finite FP32[B,3]")
        encoder = self._frontend.local_encoder
        if any(p.requires_grad for p in encoder.parameters()) or any(
            m.training for m in encoder.modules()
        ):
            raise ValueError(
                "Only original frozen eval MVT2 may encode current native crops"
            )
        inputs = self._raw_batch(ids)
        features = []
        tokens = []
        chunk_size = self.cfg.get("encode_batch_size", 16)
        if type(chunk_size) is not int or not 1 <= chunk_size <= 192:
            raise ValueError("Frozen encoding chunk1..192 required")
        for start in range(0, len(ids), chunk_size):
            stop = min(start + chunk_size, len(ids))
            items = inputs[start:stop]
            batch = [
                {key: value.to(self.device) for key, value in item.items()}
                for item in items
            ]
            language = torch.stack([item["language_features"] for item in batch])
            proprio = torch.stack([item["proprio"] for item in batch])
            with self._encoding_precision():
                if axis:
                    images = torch.cat(
                        [
                            self._axis_render(
                                self._renderer,
                                item["points"],
                                item["colors"],
                                centers[start + j : start + j + 1],
                                4,
                            )
                            for j, item in enumerate(batch)
                        ]
                    )
                    feature = encoder(
                        images, language_features=language, proprio=proprio
                    )
                else:
                    images = self._renderer.render_large(
                        [item["points"] for item in batch],
                        [item["colors"] for item in batch],
                        centers[start:stop],
                    )
                    token, feature = self._local_capture(
                        encoder, images, language, proprio
                    )
                    tokens.append(token.detach().cpu())
            if (
                feature.shape != (stop - start, 3, 128, 16, 16)
                or feature.dtype != torch.float16
                or not bool(torch.isfinite(feature).all())
            ):
                raise ValueError("Original full frozen MVT2 feature contract differs")
            features.append(feature.detach().cpu())
        return torch.cat(features), None if axis else torch.cat(tokens)

    def _encode_valid(self, ids, centers, valid_mask, *, axis):
        """Never render unsupported rows; scatter native frozen values to B slots."""
        eligible = eligible_offsets(valid_mask, rows=len(ids))
        torch = self.torch
        if len(eligible) == len(ids):
            return self._encode(ids, centers, axis=axis)
        features = torch.zeros((len(ids), 3, 128, 16, 16), dtype=torch.float16)
        tokens = (
            None if axis else torch.zeros((len(ids), 845, 512), dtype=torch.float16)
        )
        if eligible:
            selected_features, selected_tokens = self._encode(
                [ids[offset] for offset in eligible], centers[eligible], axis=axis
            )
            features[eligible] = selected_features
            if not axis:
                tokens[eligible] = selected_tokens
        return features, tokens

    def close(self):
        if self._closed:
            return
        self.C.write(self.run / "inputs_timing.json", self.timing)
        self.C.write(
            self.run / "inputs_coverage.json",
            dict(
                components=self.coverage,
                raw_canonical_sources_verified=len(self._verified_raw),
                clipped=False,
                dropped=False,
                center_contract=self.contract,
            ),
        )
        self._current_batch_raw = None
        self._raw_lru.clear()
        self._static = None
        self._frontend = None
        self._renderer = None
        self._moment = None
        self._closed = True
