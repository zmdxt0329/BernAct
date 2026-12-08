"""Original C/A relative correction policy, plus training-only classification.

The field_heatmap context and 540-field action decoder remain the old APIs.
The independent auxiliary_arm chooses a bound, instance-local new variant.
"""

from . import rotation_correction as A
from . import rotation_auxiliary as auxiliary

EXPECTED_LEGACY_MODEL_SHA256 = (
    "05aad43ad84b820826b938ffdc6a0a436268b37ad0c48d07af06c3cfa3aa3de4"
)
EXPECTED_LEGACY_TRAINABLE_SHA256 = (
    "ec5274c820f4a5776ba1bd29ff4959efc38ade4f9a82461a73a051b20e741097"
)

Q, R, S = A.Q, A.R, A.S
torch, nn = A.torch, A.nn
TorchField = A.TorchField
EXPECTED_FRONTEND = A.EXPECTED_FRONTEND
ARMS = auxiliary.ARMS


def architecture(arm):
    if arm not in ARMS:
        raise ValueError("Unknown auxiliary arm: " + str(arm))
    language = arm == "rotation_aux_language"
    spec = A.architecture("field_heatmap")
    spec.update(
        auxiliary_arm=arm,
        experiment_variant=arm,
        trainable_elements=78450665 + (198144 if language else 0),
        trainable_tensors=252 + (6 if language else 0),
        total_elements=78450665 + (198144 if language else 0),
        total_tensors=252 + (6 if language else 0),
        head_elements=35686673 + 900824 + (198144 if language else 0),
        previous_C_trainable_elements=77549841,
        previous_C_trainable_tensors=246,
        rotation_auxiliary_elements=900824,
        rotation_auxiliary_tensors=6,
        position_language_adapter_elements=198144 if language else 0,
        position_language_adapter_tensors=6 if language else 0,
        rotation_auxiliary=dict(
            module="head.rotation_auxiliary",
            input="live_original_final_F_SiLU",
            input_shape=["B", 27, 1536],
            layers="LN1536,Linear512,SiLU,Linear216",
            logits_shape=["B", 27, 3, 72],
            initialization_seed=auxiliary.AUXILIARY_SEED,
            precision="FP32_autocast_disabled",
            target="native_XYZW_xyz_round_wrap_default_sensitive_gimble_fix",
            loss="K*mean_27nodes_3axes_CE/ln72",
            K=auxiliary.AUXILIARY_K,
            training_diagnostic_only=True,
            action_path="unchanged_b_F_continuous_decoder",
        ),
        position_language_adapter=(
            dict(
                module="head.position_language_adapter",
                input="actual_cached_CLIP_per_token_EOT512_native_token_argmax",
                layers="LN512,Linear256,SiLU,Linear256",
                gamma_beta_dimensions=[128, 128],
                initialization_seed=auxiliary.LANGUAGE_SEED,
                final_layer_initialization="zero",
                precision="FP32_autocast_disabled",
                formula="x*(1+gamma)+beta",
                scope="position_heatmap_input_only;shared_across_three_views",
                initial_map="identity",
            )
            if language
            else None
        ),
    )
    return spec


def _resolve_arm(arm, auxiliary_arm, default):
    candidates = [
        value
        for value in (arm, auxiliary_arm, default)
        if value is not None and value != "field_heatmap"
    ]
    if (
        not candidates
        or any(value not in ARMS for value in candidates)
        or len(set(candidates)) != 1
    ):
        raise ValueError("Specify one unambiguous auxiliary arm: " + repr(candidates))
    return candidates[0]


def _validate_registered_U0(
    production, official_frontend, state_digest, trainable_digest
):
    # Cached evaluation supplies a deliberately empty frontend, constructs
    # temporary arbitrary weights, then strictly attaches all checkpoint heads.
    # Only a fresh official construction claims the registered C initialization.
    enforced = bool(production and official_frontend)
    if enforced and (
        state_digest != EXPECTED_LEGACY_MODEL_SHA256
        or trainable_digest != EXPECTED_LEGACY_TRAINABLE_SHA256
    ):
        raise RuntimeError(
            "Original C U0 does not match its registered initialization receipt"
        )
    return enforced


class Policy(A.DualCorrectionPolicy):
    default_auxiliary_arm = None

    def __init__(
        self,
        vision_config,
        domain_config,
        readout_config=None,
        head_config=None,
        *,
        coefficient_coordinates,
        frontend=None,
        renderer=None,
        arm=None,
        auxiliary_arm=None,
    ):
        selected = _resolve_arm(arm, auxiliary_arm, self.default_auxiliary_arm)
        super().__init__(
            vision_config,
            domain_config,
            readout_config,
            head_config,
            coefficient_coordinates=coefficient_coordinates,
            frontend=frontend,
            renderer=renderer,
        )
        legacy_state_digest = S.state_digest(self.state_dict())
        legacy = {name: p for name, p in self.named_parameters() if p.requires_grad}
        legacy_trainable_digest = S.state_digest(legacy)
        legacy_requires_grad = {
            name: p.requires_grad for name, p in self.named_parameters()
        }
        auxiliary.attach_auxiliary_modules(self.head, selected)
        prefixes = ("head.rotation_auxiliary.", "head.position_language_adapter.")
        current_state = {
            name: value
            for name, value in self.state_dict().items()
            if not name.startswith(prefixes)
        }
        if S.state_digest(current_state) != legacy_state_digest:
            raise RuntimeError(
                "Adding auxiliary modules changed complete original C state"
            )
        actual = dict(self.named_parameters())
        if any(
            actual[name].requires_grad != value
            for name, value in legacy_requires_grad.items()
        ):
            raise RuntimeError(
                "Adding auxiliary modules changed original requires_grad"
            )
        if (
            S.state_digest({name: actual[name] for name in legacy})
            != legacy_trainable_digest
        ):
            raise RuntimeError(
                "Adding auxiliary modules changed original C trainable U0"
            )
        production = (sum(p.numel() for p in legacy.values()), len(legacy)) == (
            77549841,
            246,
        )
        receipt_enforced = _validate_registered_U0(
            production, frontend is None, legacy_state_digest, legacy_trainable_digest
        )
        self.auxiliary_arm = selected
        self.experiment_variant = selected
        if self.arm != "field_heatmap":
            raise RuntimeError("Original field_heatmap context must be preserved")
        trainable = {name: p for name, p in self.named_parameters() if p.requires_grad}
        aux = {name: p for name, p in trainable.items() if name.startswith(prefixes[0])}
        film = {
            name: p for name, p in trainable.items() if name.startswith(prefixes[1])
        }
        for values, expected in (
            (aux, (900824, 6)),
            (film, (198144, 6) if selected == "rotation_aux_language" else (0, 0)),
        ):
            if (sum(p.numel() for p in values.values()), len(values)) != expected:
                raise ValueError("New auxiliary capacity differs")
        spec = architecture(selected)
        count = sum(p.numel() for p in trainable.values())
        if production and (count, len(trainable)) != (
            spec["trainable_elements"],
            spec["trainable_tensors"],
        ):
            raise ValueError("Production auxiliary policy capacity differs")
        self.config.update(
            auxiliary_arm=selected,
            experiment_variant=selected,
            rotation_auxiliary=spec["rotation_auxiliary"],
            position_language_adapter=spec["position_language_adapter"],
        )
        self.capacity_initialization_audit.update(
            auxiliary_arm=selected,
            experiment_variant=selected,
            trainable_elements=count,
            trainable_tensors=len(trainable),
            total_elements=count,
            total_tensors=len(trainable),
            head_elements=sum(p.numel() for p in self.head.parameters()),
            previous_C_model_sha256=legacy_state_digest,
            previous_C_trainable_sha256=legacy_trainable_digest,
            previous_C_trainable_elements=sum(p.numel() for p in legacy.values()),
            previous_C_trainable_tensors=len(legacy),
            previous_C_U0_preserved_after_new_modules=True,
            previous_C_full_state_U0_exactly_preserved=True,
            previous_C_registered_U0_receipt_enforced=receipt_enforced,
            rotation_auxiliary_elements=sum(p.numel() for p in aux.values()),
            rotation_auxiliary_tensors=len(aux),
            rotation_auxiliary_trainable_sha256=S.state_digest(aux),
            rotation_auxiliary_seed=auxiliary.AUXILIARY_SEED,
            position_language_adapter_elements=sum(p.numel() for p in film.values()),
            position_language_adapter_tensors=len(film),
            position_language_adapter_trainable_sha256=S.state_digest(film)
            if film
            else None,
            position_language_adapter_seed=auxiliary.LANGUAGE_SEED if film else None,
            auxiliary_rng="private_CPU_fork_rng",
            initial_field_output_relation_to_C="identical",
            only_final_b_F_and_native_heatmap_CE_supervised=False,
            coefficient_objective="C_blend_F",
            rotation_auxiliary_supervision=True,
            auxiliary_classification_used_for_actions=False,
        )

    def forward(
        self,
        global_images,
        points,
        colors,
        proprio,
        boxes=None,
        language_features=None,
        frozen_features=None,
    ):
        frozen = (
            self.encode_frozen(
                global_images, points, colors, proprio, language_features
            )
            if frozen_features is None
            else frozen_features
        )
        original_forward = super().forward
        return auxiliary.run_auxiliary_forward(
            self.head,
            lambda: original_forward(
                global_images,
                points,
                colors,
                proprio,
                boxes,
                language_features,
                frozen_features=frozen,
            ),
            frozen,
            self.auxiliary_arm,
        )


class RotationAuxPolicy(Policy):
    default_auxiliary_arm = "rotation_aux"


class RotationAuxLanguagePolicy(Policy):
    default_auxiliary_arm = "rotation_aux_language"


FieldHeatmapPolicy = Policy


def model_types(arm, *, auxiliary_arm=None):
    selected = _resolve_arm(arm, auxiliary_arm, None)
    return (
        RotationAuxPolicy if selected == "rotation_aux" else RotationAuxLanguagePolicy
    ), S._original.SingleRenderer
