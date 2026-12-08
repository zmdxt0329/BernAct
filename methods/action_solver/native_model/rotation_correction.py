"""Fresh Q position policy with one observation-conditioned global SO(3) correction.

The complete read-only Q constructor runs before the new private CPU RNG. The
returned field is standardized final b/F; the existing external hook alone
applies the original TRAIN-only coordinates to this returned field.
"""

import math

from . import joint_position as Q

ROTATION_HEAD_SEED = 20261032
ARMS = ("field_heatmap",)

R, S = Q.R, Q.S
torch, nn = Q.torch, Q.nn
TorchField = Q.TorchField
EXPECTED_FRONTEND = Q.EXPECTED_FRONTEND
# Existing external consumers may inspect these original helpers.
linear_basis = Q.linear_basis
replace_linear_modes = Q.replace_linear_modes


def architecture(arm):
    if arm not in ARMS:
        raise ValueError("Unknown dual-correction arm: " + str(arm))
    spec = Q.architecture(arm)
    spec.update(
        trainable_elements=77549841,
        trainable_tensors=246,
        total_elements=77549841,
        total_tensors=246,
        head_elements=35686673,
        previous_Q_trainable_elements=76487417,
        previous_Q_trainable_tensors=234,
        rotation_correction_elements=1062424,
        rotation_correction_tensors=12,
        rotation_correction=dict(
            module="head.rotation_correction",
            input_order=[
                "big_q_local_384",
                "big_globalmax_384",
                "hand_origin_local_384",
                "hand_globalmax_384",
                "detached_reference_R0_9",
            ],
            input_dimensions=1545,
            hidden_dimensions=[512, 512],
            output_dimensions=6,
            layers="LN1545,Linear512,LN512,SiLU,Dropout.1,Linear512,LN512,SiLU,Dropout.1,Linear6",
            initialization_seed=ROTATION_HEAD_SEED,
            initial_rotation="identity",
            precision="MLP_FP32_autocast_disabled;column_Gram_Schmidt_CPU64",
            sampling="native_pixel_over14_four_neighbor_inverse_distance_out_of_range_zero",
            reference="predicted_q_detached;physical_b_plus_SO3_support_selects_g;R0_detached",
            action="one_global_physical_left_rotation_all_27x2_controls",
            physical_formula="Fpre=muF+sigmaF*zF;Fpost=deltaR@Fpre;zFpost=(Fpost-muF)/sigmaF",
            extra_losses=False,
        ),
        output_coordinates="standardized final b/F -> external original mu+sigma once",
    )
    return spec


class RotationCorrectionHead(nn.Module):
    """1545 -> 512 -> 512 -> 6; identity output with trainable hidden layers."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(1545),
            nn.Linear(1545, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 6),
        )
        nn.init.zeros_(self.layers[-1].weight)
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != 1545:
            raise ValueError("Require rotation conditioning features[B,1545]")
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.layers(features.float())


def rotation_6d_to_matrix(six):
    """CPU64 Gram-Schmidt of two columns, with live cross-device autograd."""
    if six.ndim != 2 or six.shape[1] != 6:
        raise ValueError("Require rotation six-D[B,6]")
    v = six.to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(v).all()):
        raise FloatingPointError("Nonfinite six-D rotation")
    first, second = v[:, :3], v[:, 3:]
    n1 = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    if bool((n1 <= 1e-12).any()):
        raise FloatingPointError("Degenerate first rotation column")
    e1 = first / n1
    second = second - (e1 * second).sum(-1, keepdim=True) * e1
    n2 = torch.linalg.vector_norm(second, dim=-1, keepdim=True)
    if bool((n2 <= 1e-12).any()):
        raise FloatingPointError("Degenerate second rotation column")
    e2 = second / n2
    return torch.stack((e1, e2, torch.linalg.cross(e1, e2, dim=-1)), dim=-1)


def apply_rotation_correction(z_F, delta, mu_F, sigma_F):
    """Rotate physical controls, then manually standardize without detaching."""
    if z_F.ndim != 8 or tuple(z_F.shape[1:]) != (1, 3, 3, 3, 2, 3, 3):
        raise ValueError("Require standardized F[B,1,3,3,3,2,3,3]")
    if tuple(mu_F.shape) != (1, 1, 3, 3, 3, 2, 3, 3) or delta.shape != (len(z_F), 3, 3):
        raise ValueError("Require full original mean F and aligned delta[B,3,3]")
    if not math.isfinite(float(sigma_F)) or float(sigma_F) <= 0:
        raise ValueError("Require finite positive original scalar sigma_F")
    z = z_F.to(device="cpu", dtype=torch.float64)
    mu = mu_F.to(device="cpu", dtype=torch.float64)
    rotation = delta.to(device="cpu", dtype=torch.float64)
    pre = mu + float(sigma_F) * z
    post = rotation.reshape(len(z), 1, 1, 1, 1, 1, 3, 3) @ pre
    return (post - mu) / float(sigma_F), pre, post


@torch.no_grad()
def reference_at_prediction(b, F, qhat):
    """Old physical b/F at predicted q: both g supports, then original argmax.

    This is a detached condition only. Plain determinant-corrected SVD accepts
    fresh/nonunique matrices too; the derivative-only curvature gate is not
    applicable to a reference rotation that has no backward path.
    """
    b = b.detach().to(device="cpu", dtype=torch.float64)
    F = F.detach().to(device="cpu", dtype=torch.float64)
    q = qhat.detach().to(device="cpu", dtype=torch.float64)
    if (
        q.shape != (len(b), 3)
        or b.shape[1:] != (1, 3, 3, 3, 2)
        or F.shape != (*b.shape, 3, 3)
    ):
        raise ValueError("Require aligned old physical field and predicted q[B,3]")
    u = (q + 1) / 2
    basis = torch.stack(((1 - u).square(), 2 * u * (1 - u), u.square()), dim=-1)
    bx, by, bz = basis.unbind(1)
    scalar = torch.einsum("bi,bj,bk,bijkg->bg", bx, by, bz, b[:, 0])
    matrices = torch.einsum("bi,bj,bk,bijkgmn->bgmn", bx, by, bz, F[:, 0])
    left, singular, right_t = torch.linalg.svd(matrices, full_matrices=False)
    sign = torch.where(torch.linalg.det(left @ right_t) < 0, -1.0, 1.0)
    correction = torch.stack(
        (torch.ones_like(sign), torch.ones_like(sign), sign), dim=-1
    )
    rotations = (left * correction[..., None, :]) @ right_t
    support = singular[..., :2].sum(-1) + sign * singular[..., 2]
    gripper = (scalar + support).argmax(-1)
    return rotations[torch.arange(len(b)), gripper], gripper


def rotation_features(big, hand, qhat, reference_rotation, project_points):
    """Native local samples and per-view maxima in the approved 1545D order."""
    if (
        big.ndim != 5
        or tuple(big.shape[1:]) != (3, 128, 16, 16)
        or hand.shape != big.shape
    ):
        raise ValueError("Require aligned big/hand features[B,3,128,16,16]")
    batch = len(big)
    native = Q.spatial_module()._source_modules()[1]
    with torch.autocast(device_type=big.device.type, enabled=False):
        # Address and R0 are conditioning only; old q->b and F->Fpost stay live.
        q = qhat.detach().to(device=big.device, dtype=torch.float32)

        def local(features, points):
            pixel = (
                project_points(points).to(device=features.device, dtype=torch.float32)
                / 14.0
            )
            sampled = native.select_feat_from_hm(
                pixel.reshape(batch * 3, 1, 2),
                features.float().reshape(batch * 3, 128, 16, 16),
            )[0]
            return sampled.reshape(batch, 384)

        return torch.cat(
            (
                local(big, q),
                big.float().amax((-2, -1)).flatten(1),
                local(hand, torch.zeros_like(q)),
                hand.float().amax((-2, -1)).flatten(1),
                reference_rotation.detach()
                .to(device=big.device, dtype=torch.float32)
                .flatten(1),
            ),
            dim=-1,
        )


class DualCorrectionPolicy(Q.FieldHeatmapPolicy):
    """All original Q action modules and the new correction are jointly trainable."""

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
    ):
        super().__init__(
            vision_config,
            domain_config,
            readout_config,
            head_config,
            coefficient_coordinates=coefficient_coordinates,
            frontend=frontend,
            renderer=renderer,
        )
        c = coefficient_coordinates
        if (
            not hasattr(c, "mu_F")
            or not hasattr(c, "sigma_F")
            or tuple(c.mu_F.shape) != (1, 1, 3, 3, 3, 2, 3, 3)
        ):
            raise ValueError("Full original TRAIN-only F coordinates required")
        if not math.isfinite(float(c.sigma_F)) or float(c.sigma_F) <= 0:
            raise ValueError("Finite positive original sigma_F required")
        previous = {n: p for n, p in self.named_parameters() if p.requires_grad}
        previous_digest = S.state_digest(previous)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(ROTATION_HEAD_SEED)
            self.head.rotation_correction = RotationCorrectionHead()
        actual = dict(self.named_parameters())
        if S.state_digest({n: actual[n] for n in previous}) != previous_digest:
            raise RuntimeError("Adding rotation correction changed complete Q U0")
        named = {n: p for n, p in self.named_parameters() if p.requires_grad}
        new = {
            n: p for n, p in named.items() if n.startswith("head.rotation_correction.")
        }
        if (sum(p.numel() for p in new.values()), len(new)) != (1062424, 12):
            raise ValueError("Rotation correction capacity differs")
        production = (sum(p.numel() for p in previous.values()), len(previous)) == (
            76487417,
            234,
        )
        if production and (sum(p.numel() for p in named.values()), len(named)) != (
            77549841,
            246,
        ):
            raise ValueError("Production dual-correction capacity differs")
        self.config.update(
            rotation_correction=architecture(self.arm)["rotation_correction"]
        )
        self.capacity_initialization_audit.update(
            trainable_elements=sum(p.numel() for p in named.values()),
            trainable_tensors=len(named),
            total_elements=sum(p.numel() for p in named.values()),
            total_tensors=len(named),
            previous_Q_trainable_elements=sum(p.numel() for p in previous.values()),
            previous_Q_trainable_tensors=len(previous),
            previous_Q_trainable_sha256=previous_digest,
            previous_Q_U0_preserved_after_new_modules=True,
            rotation_correction_elements=sum(p.numel() for p in new.values()),
            rotation_correction_tensors=len(new),
            rotation_correction_trainable_sha256=S.state_digest(new),
            rotation_correction_seed=ROTATION_HEAD_SEED,
            rotation_correction_rng="private_CPU_fork_rng",
            rotation_correction_initial_delta="identity",
            head_elements=sum(p.numel() for p in self.head.parameters()),
            raw_output_U0_relation_to_Q="identity_up_to_FP64_roundoff",
            physical_output_U0_relation_to_Q="identity_up_to_FP64_roundoff",
            previous_Q_parameter_U0_exactly_preserved=True,
            output_coordinates=architecture(self.arm)["output_coordinates"],
            all_action_modules_jointly_trainable=True,
            only_final_b_F_and_native_heatmap_CE_supervised=True,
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
        raw = super().forward(
            global_images,
            points,
            colors,
            proprio,
            boxes,
            language_features,
            frozen_features=frozen,
        )
        context = raw.geometry_context
        c = self.coefficient_coordinates
        physical_b = c.mu_b + c.sigma_b * raw.final.b
        physical_F = c.mu_F + c.sigma_F * raw.final.F
        reference, g = reference_at_prediction(physical_b, physical_F, context["qhat"])
        features = rotation_features(
            frozen["big_features"],
            frozen["hand_features"],
            context["qhat"],
            reference,
            context["project_points"],
        )
        six = self.head.rotation_correction(features)
        delta = rotation_6d_to_matrix(six)
        zpost, pre, post = apply_rotation_correction(
            raw.final.F, delta, c.mu_F, c.sigma_F
        )
        field = TorchField(raw.final.b, zpost)
        result = S._original.ContinuousFields(
            S._original.CoarseOutput(field),
            field,
            raw.boxes,
            raw.frame_origins,
            raw.frame_scale,
        )
        context.update(
            rotation_delta=delta,
            reference_rotation=reference,
            reference_gripper=g,
            pre_rotation_physical_F=pre,
            post_rotation_physical_F=post,
            rotation_6d=six,
            Fpre=pre,
            Fpost=post,
            delta_R=delta,
            R0=reference,
            g_ref=g,
        )
        result.geometry_context = context
        return result


FieldHeatmapPolicy = DualCorrectionPolicy
Policy = DualCorrectionPolicy


def model_types(arm):
    architecture(arm)
    return DualCorrectionPolicy, S._original.SingleRenderer
