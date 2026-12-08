"""Field coordinate fusion and collision classification for the published actor."""

from pathlib import Path
from types import SimpleNamespace

from bernact_paths import matches_source

from .coordinates import contract, fuse_positions
from .native.cert_budget_failure import KnownCertificateBudgetFailure


NATIVE = Path(__file__).resolve().parent / "native"
PREDICTOR_SHA256 = "cff2ab3cbdf1a79384e2e377223647e9ca1d8588383804b4a58a8d2e4d621c9c"
ROTATION_SHA256 = "e85f413a7ad9af29f070f4d8065d07189c3797897e7de723d0a05d5869fc0669"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def install_coordinate_semantics(actor):
    """Use the learned coarse center for the field and preserve original-c0 collision evidence."""
    _require(
        not getattr(actor, "_field_c1_coordinates_installed", False),
        "FIELD c1 adapter already installed",
    )
    _require(
        Path(actor.predict.__func__.__code__.co_filename).resolve()
        == NATIVE / "predictor.py",
        "Install FIELD c1 before decoder/solver-policy overlays",
    )
    _require(
        matches_source(NATIVE / "predictor.py", PREDICTOR_SHA256),
        "Exact original best prediction source required",
    )
    _require(
        matches_source(NATIVE / "rotation_correction.py", ROTATION_SHA256),
        "Exact original native Axis query source required",
    )
    actor.fusion = SimpleNamespace(
        fuse_positions=fuse_positions, geometry_plan=actor.fusion.geometry_plan
    )
    actor._field_c1_coordinates_installed = True
    return dict(
        field_c1_contract=contract(),
        native_prediction_sha256=PREDICTOR_SHA256,
        collision_input="preserved_old_native_c0_big0_measured_EEF",
        additional_encoder_calls=0,
    )


class PredictorProxy:
    """Classify preserved native c0/EEF inputs once, then project collision bit."""

    known_budget_failure_class = KnownCertificateBudgetFailure

    def __init__(self, actor, sink, feature_contract):
        self.actor = actor
        self.sink = sink
        self.feature_contract = feature_contract
        self.pending = None
        self.last_features = None

    def __getattr__(self, name):
        return getattr(self.actor, name)

    @property
    def native(self):
        return self.actor.native

    @native.setter
    def native(self, value):
        self.actor.native = value

    def predict(self, observation, language, decision_step, horizon=25):
        self.pending = None
        self.last_features = None
        self.actor._field_c1_collision_observed = None
        result = self.actor.predict(observation, language, decision_step, horizon)
        observed = self.actor._field_c1_collision_observed
        _require(
            isinstance(observed, dict),
            "Current immutable native c0 collision observation was not retained",
        )
        tokens = self.actor.language_cache[language]
        eot = len(self.actor.text._tokenizer.encode(language)) + 1
        _require(
            tokens.shape == (77, 512) and 1 <= eot < 77,
            "Original full CLIP/EOT required",
        )
        from native_model import collision

        inputs = {
            key: observed[key] for key in ("big_features", "hand_features", "proprio")
        }
        inputs["language_eot"] = tokens[eot : eot + 1]
        x = collision.featurize(inputs)
        self.last_features = x.detach().cpu()
        statistics = self.actor._field_c1_collision_statistics
        with self.actor.torch.no_grad():
            logits = self.actor._field_c1_collision_head(
                collision.standardize(x.to(self.actor.device).float(), statistics)
            )
        _require(
            logits.shape == (1, 2) and bool(self.actor.torch.isfinite(logits).all()),
            "Finite binary collision logits required",
        )
        self.pending = int(logits.argmax(1).item())
        self.sink(
            dict(
                stage="FIELD_c1_original_c0_collision_decision",
                decision_step=decision_step,
                native_c0=observed["centers"][0].detach().cpu().tolist(),
                logits=logits.detach().cpu().tolist(),
                argmax=self.pending,
                encoder_calls_added=0,
                FIELD_c1_features_used_for_collision=False,
                feature_contract=self.feature_contract,
            )
        )
        return result

    def apply(self, action):
        _require(
            self.pending is not None,
            "No current original-c0 collision decision available",
        )
        from native_model.collision import replace_collision

        flag = self.pending
        self.pending = None
        return replace_collision(action, flag)
