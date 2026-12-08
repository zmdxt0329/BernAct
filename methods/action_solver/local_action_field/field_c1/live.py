"""Native same-step c1 FIELD/LOCAL packets; unchanged spatial Axis labels."""

from collections import Counter
import time

from field_c1.coordinates import contract, fixed_statistics


class C1InputsMixin:
    def _prepare_statistics(self):
        self.contract = dict(
            self.contract,
            **contract(),
            field_train_center="same_step_GLOBAL_native_detached_c1",
            axis_train_center="same_step_FIELD_c1_plus_FP32_qR_div4",
            unsupported_rendering_skipped=False,
            unsupported_field_rendering="encode_observed_all_rows_for_downstream_qR",
            unsupported_axis_rendering="skip_only_unsupported_Axis_rows",
        )
        self.statistics = fixed_statistics(self.run / "statistics.json")
        from field_c1.coordinates import NORMALIZATION_SOURCE, NORMALIZATION_SHA256

        self._sources[str(NORMALIZATION_SOURCE.resolve())] = NORMALIZATION_SHA256
        self._field_c1_batch = None
        self._support_counts = Counter()
        self.timing["field_encode_seconds"] = 0.0

    def _support(self, component, packet, *, epoch=None):
        mask = super()._support(component, packet, epoch=epoch)
        # The native support routine already transfers its boolean mask. These
        # counters add no device synchronization or per-row feature transfer.
        counts = getattr(self, "_support_counts", None)
        if counts is not None:
            flags = mask.tolist()
            for record, valid in zip(packet["records"], flags):
                metadata = record.get("source_metadata", {})
                task = record.get("task", metadata.get("task", "unspecified"))
                stage = record.get("stage", metadata.get("stage", "unspecified"))
                counts[(component, str(task), str(stage), "logical")] += 1
                counts[
                    (component, str(task), str(stage), "valid" if valid else "invalid")
                ] += 1
        return mask

    def get_field(self, ids, epoch, c1):
        ids = self._ids(ids)
        torch = self.torch
        if self.mode != "c1":
            raise ValueError("This ablation requires same-step learned c1")
        center = c1.detach().to(device=self.device, dtype=torch.float32)
        if center.shape != (len(ids), 3) or not bool(torch.isfinite(center).all()):
            raise ValueError(
                "Same-step detached finite FP32 c1 for every logical row required"
            )
        packet = self._select(
            self._static,
            ids,
            (
                "hand_features",
                "proprio",
                "language_eot",
                "target_p",
                "target_R",
                "target_g",
            ),
        )
        packet.update(centers=center.detach().cpu(), epoch=epoch)
        self._support("field", packet, epoch=epoch)
        # All logical rows need a real current native big feature: unsupported
        # coefficient targets still require the current position head's no-grad
        # qR for their independent Axis crop. Never zero-scatter these rows.
        began = time.monotonic()
        feature, tokens = self._encode(ids, center, axis=False)
        self.timing["field_encode_seconds"] += time.monotonic() - began
        packet.update(
            big_features=feature,
            local_tokens=tokens,
            field_frame_source="same_step_GLOBAL_native_detached_c1",
            native_observed_encoding_rows=len(ids),
            trainable_LOCAL_features_used=False,
        )
        self._field_c1_batch = (epoch, tuple(ids), packet)
        return packet

    def _current_field(self, ids, epoch):
        value = getattr(self, "_field_c1_batch", None)
        if value is None or value[:2] != (epoch, tuple(ids)):
            raise ValueError(
                "FIELD/LOCAL/Axis must share the same logical same-step c1 packet"
            )
        return value[2]

    def get_local(self, ids, epoch, c1):
        ids = self._ids(ids)
        field = self._current_field(ids, epoch)
        expected = c1.detach().to(device="cpu", dtype=self.torch.float32)
        if not self.torch.equal(expected, field["centers"]):
            raise ValueError("LOCAL and FIELD must use identical detached c1 bits")
        packet = dict(field)
        self._support("local", packet, epoch=epoch)
        packet["native_frozen_crop_reused_from_FIELD"] = True
        return packet

    def get_axis(self, ids, epoch, fields):
        ids = self._ids(ids)
        torch = self.torch
        field = self._current_field(ids, epoch)
        # Resolve through the original ABI: full-row qR includes native no-grad
        # position predictions for unsupported FIELD rows.
        from live_inputs import field_qhat

        qhat = field_qhat(fields)
        if qhat.shape != (len(ids), 3):
            raise ValueError("Same-step FIELD qR row count differs")
        origin = field["centers"].to(self.device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            center = torch.cat(
                [
                    self._axis_center(torch, origin[j : j + 1], qhat[j : j + 1])
                    for j in range(len(ids))
                ]
            )
        packet = self._select(
            self._static,
            ids,
            ("proprio", "language_eot", "target_p", "target_R", "target_g"),
        )
        packet.update(
            centers=center.detach().cpu(),
            epoch=epoch,
            field_centers=field["centers"],
            axis_target_contract="original_spatial_endpoint_labels_no_recentering",
        )
        valid_mask = self._support("axis", packet, epoch=epoch)
        began = time.monotonic()
        feature, _ = self._encode_valid(ids, center, valid_mask, axis=True)
        self.timing["axis_encode_seconds"] += time.monotonic() - began
        packet["features"] = feature
        return packet

    def close(self):
        if not self._closed:
            rows = [
                dict(component=c, task=t, stage=s, count_kind=k, count=v)
                for (c, t, s, k), v in sorted(self._support_counts.items())
            ]
            self.C.write(
                self.run / "support_by_task_stage.json",
                dict(
                    schema="native_support_cumulative_by_task_stage_v1",
                    counts=rows,
                    stage_policy="saved_stage_if_present_else_unspecified_no_invented_labels",
                    logical_rows_dropped=False,
                ),
            )
        self._field_c1_batch = None
        return super().close()
