"""Fresh R75 plus a native spatial head; only three physical b modes are linked.

The policy returns standardized z. Its caller applies the original TRAIN-only
mu+sigma exactly once. No target or statistics file enters this forward.
The 51-mode b complement and all F outputs retain their original free heads;
three shared-g linear modes instead have the bounded native lattice support.
"""

import math
from types import MethodType

from . import dual_readout as R
from . import spatial_position

ARMS = ("field_only", "field_heatmap")
NEW_HEAD_SEED = 20261031
S = R.S
from pose_field.network import TorchField

torch, nn = R.torch, R.nn
EXPECTED_FRONTEND = R.EXPECTED_FRONTEND


def spatial_module():
    return spatial_position


def architecture(arm):
    if arm not in ARMS:
        raise ValueError("Unknown joint-position arm: " + str(arm))
    spec = R.architecture("dual75")
    spec.update(
        arm=arm,
        trainable_elements=76487417,
        trainable_tensors=234,
        legacy_trainable_elements=74851348,
        legacy_trainable_tensors=224,
        head_elements=34624249,
        position_heatmap_elements=1636069,
        position_heatmap_tensors=10,
        position_head=dict(
            module="head.position_heatmap",
            native="ConvexUpSample(128,1,14,with_bn=False)",
            big_only=True,
            logits_shape=["B", 3, 224, 224],
            logits_precision="FP32_autocast_disabled",
            moment="native_inverse_distance_joint_product_probability_mean",
            moment_precision="FP64",
            initialization_seed=NEW_HEAD_SEED,
        ),
        coefficient_link=dict(
            raw_coordinates="standardized_z_before_external_mu_sigma_once",
            shared_g_linear_modes=3,
            b_complement_free_dimensions=51,
            F_free_dimensions=486,
            formula="z_new=z_old+(((12*qhat-L*mu_b)/sigma_b)-L*z_old)@L",
            linear_modes_bounded_by_native_lattice=True,
            all_540_globally_free=False,
        ),
        reader_checkpoint_default=True,
    )
    return spec


def linear_basis():
    axis = torch.arange(-1, 2, dtype=torch.float64)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    return (
        xyz.permute(3, 0, 1, 2).unsqueeze(-1).expand(3, 3, 3, 3, 2).reshape(3, 54) / 6
    )


def replace_linear_modes(z_b, qhat, mu_b, sigma_b):
    """Differentiable CPU64 raw-z correction with a shared scalar block sigma."""
    if z_b.ndim != 6 or tuple(z_b.shape[1:]) != (1, 3, 3, 3, 2) or len(z_b) == 0:
        raise ValueError("Require standardized b[B,1,3,3,3,2]")
    if not math.isfinite(float(sigma_b)) or float(sigma_b) <= 0:
        raise ValueError("Require finite positive original scalar sigma_b")
    z = z_b.to(device="cpu", dtype=torch.float64)
    q = qhat.to(device="cpu", dtype=torch.float64)
    mu = mu_b.to(device="cpu", dtype=torch.float64)
    if q.shape != (len(z), 3) or mu.shape != (1, 1, 3, 3, 3, 2):
        raise ValueError("Require aligned qhat[B,3] and full original mean b")
    if not bool(
        torch.isfinite(z).all() and torch.isfinite(q).all() and torch.isfinite(mu).all()
    ):
        raise ValueError("Nonfinite raw field, moment or mean")
    L = linear_basis()
    flat = z.flatten(1)
    wanted = (12 * q - mu.flatten(1) @ L.T) / float(sigma_b)
    return (flat + (wanted - flat @ L.T) @ L).reshape_as(z)


def _direct_block(self, block, query, memory):
    return block(query, memory)


class JointPositionPolicy(R.Dual75Policy):
    # R75's constructor resolves its own architecture(self.arm), so retain its
    # original class arm until super().__init__ has finished completely.
    experiment_arm = None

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
        c = coefficient_coordinates
        if (
            not hasattr(c, "mu_b")
            or not hasattr(c, "sigma_b")
            or not callable(getattr(c, "loss", None))
        ):
            raise TypeError("Explicit original CoefficientCoordinates object required")
        if (
            tuple(c.mu_b.shape) != (1, 1, 3, 3, 3, 2)
            or not math.isfinite(float(c.sigma_b))
            or float(c.sigma_b) <= 0
        ):
            raise ValueError("Malformed original TRAIN-only coordinates")
        super().__init__(
            vision_config,
            domain_config,
            readout_config,
            head_config,
            frontend=frontend,
            renderer=renderer,
        )
        legacy = {n: p for n, p in self.named_parameters() if p.requires_grad}
        legacy_digest = S.state_digest(legacy)
        spatial = spatial_module()
        # CPU-only private RNG stream: old action U0 and caller RNG unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(NEW_HEAD_SEED)
            self.head.position_heatmap = spatial.NativePositionHead()
        self.position_moment = spatial.JointPositionMoment(resolution=224)
        if (
            S.state_digest({n: dict(self.named_parameters())[n] for n in legacy})
            != legacy_digest
        ):
            raise RuntimeError("Adding spatial head changed original R75 U0")
        self.coefficient_coordinates = c
        self.arm = self.experiment_arm
        self.reader_checkpointing = True
        self.config.update(
            arm=self.arm,
            position_head=architecture(self.arm)["position_head"],
            coefficient_link=architecture(self.arm)["coefficient_link"],
            reader_checkpointing=True,
        )
        named = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        new = [(n, p) for n, p in named if n.startswith("head.position_heatmap.")]
        if len(new) != 10 or sum(p.numel() for _, p in new) != 1636069:
            raise ValueError("Exact native position-head parameter count differs")
        production = (
            self.readout.config["embed_dim"] == 512
            and self.readout.config["output_dim"] == 768
            and self.readout.config["fusion_depth"] == 5
            and self.readout.config["read_depth"] == 4
            and list(self.config["head"]["hidden_dims"])
            == [1536, 2048, 2048, 2048, 1536]
        )
        if production and (len(named), sum(p.numel() for _, p in named)) != (
            234,
            76487417,
        ):
            raise ValueError("Joint position production capacity differs")
        self.capacity_initialization_audit.update(
            arm=self.arm,
            trainable_tensors=len(named),
            trainable_elements=sum(p.numel() for _, p in named),
            legacy_trainable_tensors=len(legacy),
            legacy_trainable_elements=sum(p.numel() for p in legacy.values()),
            legacy_trainable_sha256=legacy_digest,
            legacy_U0_preserved_after_new_modules=True,
            position_heatmap_tensors=len(new),
            position_heatmap_elements=sum(p.numel() for _, p in new),
            position_heatmap_trainable_sha256=S.state_digest(dict(new)),
            new_head_seed=NEW_HEAD_SEED,
            new_head_rng="private_CPU_fork_rng",
            head_elements=sum(p.numel() for p in self.head.parameters()),
            output_coordinates="standardized raw540 after three-mode replacement -> external original mu+sigma once",
            raw_U0_equal_between_arms=True,
            physical_U0_equal_between_arms=True,
            raw_U0_equal_to_R75=False,
            physical_U0_equal_to_R75=False,
            all_540_globally_free=False,
            linear_modes_bounded_by_native_lattice=True,
            reader_checkpointing=True,
            training_checkpoint_loaded=False,
        )

    def configure_reader_checkpointing(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("reader checkpointing flag must be bool")
        if enabled:
            self.readout.__dict__.pop("_block", None)
        else:
            self.readout._block = MethodType(_direct_block, self.readout)
        self.reader_checkpointing = enabled
        self.config["reader_checkpointing"] = enabled
        self.capacity_initialization_audit["reader_checkpointing"] = enabled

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
        centers = (
            frozen["centers"].detach().to(device=proprio.device, dtype=torch.float32)
        )
        state = S._original.local_state(proprio, centers)
        embedding = self.readout(frozen["big_features"], frozen["hand_features"], state)
        values = self.head(embedding, state)
        original = S._original.pack_field(R.geometry.nodes_to_raw540(values)[:, None])
        logits = self.head.position_heatmap(frozen["big_features"])
        qhat, partition = self.position_moment(logits)
        c = self.coefficient_coordinates
        b = replace_linear_modes(original.b, qhat, c.mu_b, c.sigma_b)
        field = TorchField(b, original.F)
        result = S._original.ContinuousFields(
            S._original.CoarseOutput(field), field, self.decoder_boxes, centers, 4.0
        )
        result.geometry_context = dict(
            logits=logits,
            qhat=qhat,
            partition=partition,
            arm=self.arm,
            coefficient_coordinates=c,
            project_points=self.position_moment.project_points,
            pre_link_standardized_b=original.b,
            pre_link_standardized_F=original.F,
        )
        return result


class FieldOnlyPolicy(JointPositionPolicy):
    experiment_arm = "field_only"


class FieldHeatmapPolicy(JointPositionPolicy):
    experiment_arm = "field_heatmap"


def model_types(arm):
    architecture(arm)
    return (
        FieldOnlyPolicy if arm == "field_only" else FieldHeatmapPolicy
    ), S._original.SingleRenderer
