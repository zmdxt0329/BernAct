"""Online action prediction from the complete Bernstein score field."""

import hashlib
import time

from bernact_paths import file_digest as sha
from tensor_digest import tensor_digest

from .cert_budget_failure import KnownCertificateBudgetFailure, classify_pair
from .rotation_correction import axis_rotation_at_query, correct_physical_field
from .search_policy import budget_receipt


def copy_trainables(torch, model, state, expected_count):
    named = {n: t for n, t in model.named_parameters() if t.requires_grad}
    if set(named) != set(state) or len(named) != expected_count:
        raise ValueError("Exact trained parameter keys/count required")
    with torch.no_grad():
        for name, t in named.items():
            v = state[name]
            if (
                t.shape != v.shape
                or t.dtype != v.dtype
                or not bool(torch.isfinite(v).all())
            ):
                raise ValueError(
                    "Checkpoint tensor shape/dtype/finite mismatch: " + name
                )
            t.copy_(v)


class OnlineBestPredictor:
    def __init__(self):
        self.axis_rotation_at_query = axis_rotation_at_query
        self.correct_physical_field = correct_physical_field

    def precision(self, global_stage):
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.torch.backends.cudnn.allow_tf32 = not global_stage
        self.torch.backends.cudnn.benchmark = False

    def tensor_bits(self, x):
        return x.detach().cpu().contiguous().numpy().tobytes()

    def models(self):
        return dict(
            field=self.field,
            global_=self.global_model,
            local=self.local,
            native_head=self.native_head,
            rotation_model=self.rotation_model,
            **self.encoders,
        )

    def freeze_receipt(self):
        for name, model in self.models().items():
            if any(p.requires_grad for p in model.parameters()) or any(
                m.training for m in model.modules()
            ):
                raise ValueError("Inference weights must be fully frozen/eval")
            digest = tensor_digest(model.state_dict())
            if name in self.frozen_digests and digest != self.frozen_digests[name]:
                raise ValueError("Inference mutated model weights: " + name)
            self.frozen_digests[name] = digest
        return dict(self.frozen_digests)

    def predict(self, observation, language, decision_step, horizon=25):
        torch, np = self.torch, self.np
        started = time.monotonic()
        self.precision(False)
        from pose_field.rendering import rgbd_to_point_cloud

        sample = self.native.observation_to_sample(
            observation,
            scene_bounds=self.scene_bounds,
            decision_step=decision_step,
            horizon=horizon,
            finger_position_limits_m=self.finger_limits,
        )
        points, colors = rgbd_to_point_cloud(sample["cameras"])
        bounds = torch.tensor(self.scene_bounds, dtype=torch.float32).reshape(2, 3)
        valid = ((points >= bounds[0]) & (points <= bounds[1])).all(-1)
        points, colors = points[valid], colors[valid]
        points = (points - bounds.mean(0)) * (2 / (bounds[1] - bounds[0]).max())
        if len(points) == 0:
            raise ValueError("Current observation has no workspace points")
        points, colors = points.to(self.device), colors.to(self.device)
        proprio = sample["proprio"][None].to(self.device)
        if proprio.shape != (1, 13):
            raise ValueError("Full current13D state required")
        if language not in self.language_cache:
            self.language_cache[language] = self.text(language).detach().cpu()
        language_features = self.language_cache[language][None].to(self.device)
        native_gate = {}
        with torch.no_grad():
            images = self.renderer.render_global(points, colors)[None].to(
                device=self.device, dtype=torch.float16
            )
            with torch.autocast("cuda", dtype=torch.float16):
                prefix1, anchor1 = self.global_adapter.capture_prefix(
                    self.encoders["mvt1"], images, language_features, proprio
                )
                old_logits = self.native_head(anchor1)
                maps = old_logits.flatten(2).softmax(-1).reshape_as(old_logits)
                c0 = self.renderer.heatmap_to_center(maps).detach().float()
            self.precision(True)
            with torch.autocast("cuda", enabled=False):
                if not self.global_restored:
                    self.global_model.position_features(prefix1, anchor1, verify=True)
                    copy_trainables(
                        torch, self.global_model, self.checkpoints.pop("global"), 22
                    )
                    self.global_model.verify_u0 = False
                    self.global_model.requires_grad_(False).eval()
                    self.global_restored = True
                    native_gate["global_U0_zero_anchor_exact"] = True
                c1 = (
                    self.decode_global(
                        self.renderer._get_backend(),
                        self.global_model(prefix1, anchor1),
                    )
                    .detach()
                    .float()
                )
            self.precision(False)
            with torch.autocast("cuda", dtype=torch.float16):
                old_images = self.renderer.render_large([points], [colors], c0)
                prefix0, big0 = self.local_adapter.encode_prefix(
                    self.encoders["mvt2"], old_images, language_features, proprio
                )
                hand_images = self.renderer.render_large(
                    [points], [colors], proprio[:, :3]
                )
                hand = self.encoders["mvt2"](
                    hand_images, language_features=language_features, proprio=proprio
                )
                changed = (
                    c0.shape != c1.shape
                    or c0.dtype != c1.dtype
                    or self.tensor_bits(c0) != self.tensor_bits(c1)
                )
                if changed:
                    new_images = self.renderer.render_large([points], [colors], c1)
                    prefix, big = self.local_adapter.encode_prefix(
                        self.encoders["mvt2"], new_images, language_features, proprio
                    )
                else:
                    prefix, big = prefix0, big0
                reference = self.local.delta.reference(prefix)
                if (
                    big.dtype != torch.float16
                    or prefix.dtype != torch.float16
                    or reference.dtype != torch.float16
                    or not torch.equal(big, reference)
                ):
                    raise ValueError(
                        "Same-call native local anchor/reference exact gate failed"
                    )
                native_gate["local_native_reference_exact"] = True
                if not self.local_restored:
                    live = self.local.delta.live(prefix)
                    if not torch.equal(live, reference):
                        raise ValueError("Local U0 live/reference mismatch")
                    with torch.autocast("cuda", enabled=False):
                        adapted = big.float() + (live.float() - reference.float())
                    if not torch.equal(adapted, big.float()) or not bool(
                        (live.float() - reference.float()).eq(0).all()
                    ):
                        raise ValueError("Local U0 zero anchor mismatch")
                    self.restore_local(self.local, self.checkpoints.pop("local"))
                    self.local.requires_grad_(False).eval()
                    self.local_restored = True
                    native_gate["local_U0_zero_anchor_exact"] = True
                self._field_c1_collision_observed = dict(
                    big_features=big0.detach(),
                    hand_features=hand.detach(),
                    proprio=proprio.detach(),
                    centers=c0.detach(),
                )
                frozen = dict(
                    big_features=big.float(),
                    hand_features=hand.float(),
                    centers=c1.float(),
                )
                if (
                    torch.backends.cuda.matmul.allow_tf32
                    or not torch.backends.cudnn.allow_tf32
                ):
                    raise ValueError(
                        "Field TF32 flags differ from the formal training policy"
                    )
                with torch.autocast("cuda", enabled=False):
                    fields = self.field(
                        None,
                        None,
                        None,
                        proprio.float(),
                        self.boxes,
                        language_features=None,
                        frozen_features=frozen,
                    )
                logits, qP, _ = self.local(big, prefix)
            qR = (
                fields.standardized_source_fields.geometry_context["qhat"][0]
                .detach()
                .cpu()
                .double()
            )
            self.rotation_context = self.axis_rotation_at_query(
                self, fields, c1, points, colors, proprio, language_features
            )
            if logits.dtype != torch.float32 or qP.dtype != torch.float64:
                raise ValueError("Original local head/moment precision changed")
            b = fields.final.b[0, 0].detach().cpu().double().numpy().copy()
            F = fields.final.F[0, 0].detach().cpu().double().numpy().copy()
            origin = fields.frame_origins[0].detach().cpu().double()
            scale = fields.frame_scale
        if scale != 4.0 or not torch.equal(origin, c1[0].cpu().double()):
            raise ValueError("Field chart mismatch")
        braw, Fraw = b.tobytes(), F.tobytes()
        bc, Fc = self.sc.support_center(b, F, constant=3.0)
        if b.tobytes() != braw or F.tobytes() != Fraw or Fc.tobytes() != Fraw:
            raise ValueError("SC mutated raw field/F")
        Fsolve, rotation_receipt = self.correct_physical_field(
            np, self.rotation_context, b, F, bc, Fc
        )
        bcraw, Fsolveraw = bc.tobytes(), Fsolve.tobytes()
        anchor = self.solve(bc, Fsolve, self.boxes, origin, 4.0, self.decoder)
        self.event_sink(
            dict(
                stage="source_chart_corrected_peak_solved",
                decision_step=decision_step,
                action=anchor,
            )
        )
        mix = self.fusion.fuse_positions(
            c0[0].cpu().numpy(),
            c1[0].cpu().numpy(),
            qR.numpy(),
            qP[0].detach().cpu().numpy(),
        )
        geometry = self.fusion.geometry_plan(
            c1[0].cpu().numpy(), mix, anchor["local_position"], self.boxes.numpy(), 4.0
        )
        final = self.solve(
            bc,
            Fsolve,
            self.boxes,
            torch.tensor(geometry["actual_origin"], dtype=torch.float64),
            4.0,
            self.decoder,
        )
        self.event_sink(
            dict(
                stage="transported_action_solved",
                decision_step=decision_step,
                action=final,
                geometry=geometry,
                fusion=mix,
            )
        )

        def capture_certificate_failure(solve_stage):
            # Same error-only exact coefficients and origins, with both results.
            self.event_sink(
                dict(
                    stage="certificate_failure_field_float64",
                    decision_step=decision_step,
                    failed_solve_stage=solve_stage,
                    inference_budget=budget_receipt(self.decoder),
                    coefficient_dtype="float64",
                    b_shape=list(bc.shape),
                    F_shape=list(Fsolve.shape),
                    solve_b_sha256=hashlib.sha256(bc.tobytes()).hexdigest(),
                    solve_F_sha256=hashlib.sha256(Fsolve.tobytes()).hexdigest(),
                    b=bc.tolist(),
                    F=Fsolve.tolist(),
                    boxes=self.boxes.tolist(),
                    frame_scale=4.0,
                    original_origin=origin.tolist(),
                    transported_origin=geometry["actual_origin"],
                    original_action=anchor,
                    transported_action=final,
                    raw_b_sha256=hashlib.sha256(braw).hexdigest(),
                    raw_F_sha256=hashlib.sha256(Fraw).hexdigest(),
                    support_center_constant=3.0,
                    global_left_rotation=rotation_receipt,
                    certified_g=final.get("gripper"),
                    certified_R=final.get("rotation"),
                    labels_or_GT_included=False,
                    solver_source_sha256=sha(self.sources["solver"]),
                )
            )

        try:
            known_cap = classify_pair(anchor, final, budget_receipt(self.decoder))
            if (
                b.tobytes() != braw
                or F.tobytes() != Fraw
                or Fc.tobytes() != Fraw
                or bc.tobytes() != bcraw
                or Fsolve.tobytes() != Fsolveraw
            ):
                raise ValueError("Solving mutated original or corrected coefficients")
            R_same = (
                np.asarray(anchor["rotation"], dtype=np.float64).tobytes()
                == np.asarray(final["rotation"], dtype=np.float64).tobytes()
            )
            if not R_same or anchor["gripper"] != final["gripper"]:
                raise ValueError("Whole-field transport changed selected R/g")
        except (ValueError, KeyError, TypeError):
            capture_certificate_failure("pair_validation")
            raise
        if known_cap is not None:
            capture_certificate_failure(known_cap["failed_solves"][0]["solve_stage"])
            known_cap["decision_step"] = decision_step
            error = KnownCertificateBudgetFailure(known_cap)
            self.known_budget_failure = error
            raise error
        self.frame_count += 1
        if self.frame_count == 1:
            self.event_sink(
                dict(
                    stage="first_actual_prediction_weights_frozen",
                    digests=self.freeze_receipt(),
                )
            )
        diagnostics = dict(
            frame=self.frame_count,
            decision_step=decision_step,
            decision_progress=float(proprio[0, -1]),
            field_original_peak=anchor,
            final_action=final,
            fusion=mix,
            geometry=geometry,
            native_gate=native_gate,
            global_left_rotation=dict(
                rotation_receipt,
                certified_g=final.get("gripper"),
                certified_R=final.get("rotation"),
                first_solve_g=anchor.get("gripper"),
                first_solve_R=anchor.get("rotation"),
            ),
            c0=c0[0].cpu().tolist(),
            c1=c1[0].cpu().tolist(),
            qR=qR.tolist(),
            qP=qP[0].detach().cpu().tolist(),
            support_center_calls=1,
            complete_solver_calls=2,
            R_bytes_preserved=R_same,
            gripper_preserved=True,
            raw_b_sha256=hashlib.sha256(braw).hexdigest(),
            raw_F_sha256=hashlib.sha256(Fraw).hexdigest(),
            prediction_seconds=time.monotonic() - started,
            coarse_changed=changed,
            bundle_adoption_id=self.bundle["adoption_id"],
        )
        self.event_sink(dict(stage="prediction_complete", **diagnostics))
        return self.native.Prediction(
            int(final["gripper"]),
            np.asarray(final["rotation"], dtype=np.float64),
            np.asarray(final["position"], dtype=np.float64),
            diagnostics,
        )
