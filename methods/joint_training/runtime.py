"""Load the helper modules for a single BernAct training run."""

import importlib.util
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def plan(cfg):
    fixed = dict(
        n_base=11953,
        total_rows=59765,
        epochs=100,
        stop_after_epoch=60,
        scheduler_epochs=100,
        batch_size=192,
        global_batch_size=192,
        warmup_updates=1000,
        seed=20260922,
    )
    for key, value in fixed.items():
        if type(cfg.get(key)) is not int or cfg[key] != value:
            raise ValueError("Native fixed policy differs: " + key)
    if (
        cfg["mode"] != "c1"
        or cfg["drop_last"]
        or cfg["automatic_evaluation"]
        or cfg["videos"]
    ):
        raise ValueError("TRAIN-only complete C1 traversal required")
    physical = cfg["microbatch_size"]
    if cfg["per_device_batch_size"] != physical or cfg[
        "gradient_accumulation_steps"
    ] != math.ceil(192 / physical):
        raise ValueError("Microbatch budget differs")
    return dict(
        fixed,
        epochs=60,
        total_updates=18720,
        schedule_total_updates=31200,
        updates_per_epoch=312,
        total_exposures=3585900,
        each_row_exposures=60,
        each_canonical_exposures=300,
        tail_batch_size=53,
        logical_batch_size=192,
        microbatch_size=physical,
        per_device_batch_size=physical,
        gradient_accumulation_steps=math.ceil(192 / physical),
        drop_last=False,
        ddp=False,
    )


def bind():
    common = _load("joint_common", "joint_common.py")
    components = _load("joint_components", "joint_components.py")
    native = _load("_bernact_native_training_steps", "training_steps.py")
    live = _load("live_inputs", "live_inputs.py")

    def setup(_config):
        env = dict(os.environ)
        for key in (
            "TMPDIR",
            "TMP",
            "TEMP",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_RUNTIME_DIR",
            "MPLCONFIGDIR",
            "TORCH_HOME",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
        ):
            folder = common.run_dir("c1") / "cache" / key.lower()
            folder.mkdir(parents=True, exist_ok=True)
            env[key] = str(folder)
            if key == "XDG_RUNTIME_DIR":
                folder.chmod(0o700)
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        return env

    common.setup = setup
    return common, components, native, live


class WeightedInputs:
    def __init__(self, inputs, weights):
        self.inputs = inputs
        self.weights = weights

    def __getattr__(self, name):
        original = getattr(self.inputs, name)
        if name not in ("get_global", "get_field", "get_local", "get_axis"):
            return original

        def get(rows, *args, **kwargs):
            packet = original(rows, *args, **kwargs)
            packet["sample_weights"] = [self.weights[row] for row in rows]
            return packet

        return get
