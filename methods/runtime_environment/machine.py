"""Machine settings shared by the portable BernAct training and evaluation launchers."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from bernact_paths import DATA, FFMPEG, UPSTREAM, VENDOR, WORKSPACE
from . import driver_runtime


_GPU_UUID = re.compile(
    r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE
)
_CACHE_KEYS = (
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
    "__GL_SHADER_DISK_CACHE_PATH",
    "HF_HOME",
    "NUMBA_CACHE_DIR",
    "PIP_CACHE_DIR",
)


def python():
    value = os.environ.get("BERNACT_PYTHON") or sys.executable
    candidate = shutil.which(os.path.expanduser(value))
    if candidate is None:
        raise ValueError(f"Executable Python not found: {value}")
    # Calling a resolved venv symlink loses the environment's site-packages.
    return Path(candidate).absolute()


def ffmpeg():
    value = os.environ.get("BERNACT_FFMPEG") or (
        str(FFMPEG) if FFMPEG.is_file() else "ffmpeg"
    )
    executable = shutil.which(os.path.expanduser(value))
    if executable is None:
        raise FileNotFoundError(
            f"Executable ffmpeg not found: {value}. Set BERNACT_FFMPEG."
        )
    return Path(executable).resolve()


def driver_environment(env):
    result = dict(env)
    value = result.get("BERNACT_DRIVER_OVERLAY")
    if value and value != "system":
        overlay = Path(value).expanduser().resolve()
        if not (overlay / "lib").is_dir():
            raise ValueError(
                f"NVIDIA driver library directory missing: {overlay / 'lib'}"
            )
        _prepend_paths(result, "LD_LIBRARY_PATH", [overlay / "lib"])
        if (overlay / "bin").is_dir():
            _prepend_paths(result, "PATH", [overlay / "bin"])
        if (overlay / "10_nvidia.json").is_file():
            result["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(overlay / "10_nvidia.json")
    return result


def nvidia_smi(env):
    value = env.get("BERNACT_NVIDIA_SMI") or "nvidia-smi"
    executable = shutil.which(os.path.expanduser(value), path=env.get("PATH"))
    if executable is None:
        raise RuntimeError(f"NVIDIA management utility not found: {value}")
    return executable


def inventory():
    env = driver_environment(os.environ)
    rows = list(
        driver_runtime.gpu_memory_rows(executable=nvidia_smi(env), env=env, timeout=15)
    )
    available = dict(rows)
    if (
        len(available) != len(rows)
        or len(set(available.values())) != len(rows)
        or any(
            gpu < 0 or not _GPU_UUID.fullmatch(uuid) for gpu, uuid in available.items()
        )
    ):
        raise ValueError("Unexpected NVIDIA physical device index or UUID")
    return available


def _parse_devices(selection, available):
    uuids = {uuid.lower(): index for index, uuid in available.items()}
    chosen = {}
    for token in map(str.strip, selection.split(",")):
        index = int(token) if token.isdecimal() else uuids.get(token.lower())
        if index not in available:
            raise ValueError(
                f"GPU {token!r} is unavailable. Available physical GPUs: {list(available)}"
            )
        if index in chosen:
            raise ValueError(f"GPU {token!r} was selected more than once")
        chosen[index] = available[index]
    return chosen


def selected_gpus(selection=None):
    """Resolve requested physical indices or full UUIDs against this host."""
    available = inventory()
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is not None:
        if not visibility.strip() or visibility.strip() == "-1":
            raise ValueError("CUDA_VISIBLE_DEVICES hides all GPUs")
        available = _parse_devices(visibility, available)
    selection = (
        selection if selection is not None else os.environ.get("BERNACT_DEVICES")
    )
    if selection is not None:
        return _parse_devices(selection, available)
    if not available:
        raise RuntimeError("No NVIDIA CUDA devices are available")
    if visibility is not None:
        return available
    return {gpu: available[gpu] for gpu in sorted(available)[:2]}


def gpu_map_from_environment():
    """Read the selected assignment passed by the launcher without touching CUDA."""
    value = os.environ.get("BERNACT_GPU_MAP")
    if not value:
        return {}
    mapping = json.loads(value)
    if (
        type(mapping) is not dict
        or any(
            not key.isdecimal()
            or str(int(key)) != key
            or type(uuid) is not str
            or not _GPU_UUID.fullmatch(uuid)
            for key, uuid in mapping.items()
        )
        or len(set(mapping.values())) != len(mapping)
    ):
        raise ValueError("Invalid evaluation GPU assignment")
    return {int(key): uuid for key, uuid in mapping.items()}


def free_gpu_bytes(gpu, uuid):
    env = driver_environment(os.environ)
    rows = list(
        driver_runtime.gpu_memory_rows(
            "memory.free", executable=nvidia_smi(env), devices=uuid, env=env, timeout=15
        )
    )
    if len(rows) != 1 or rows[0][:2] != (gpu, uuid) or not rows[0][2].isdecimal():
        raise ValueError(
            f"Physical GPU identity or memory changed for device {gpu} ({uuid})"
        )
    return int(rows[0][2]) * 2**20


def require_idle(gpu, uuid, minimum_free_bytes=None):
    env = driver_environment(os.environ)
    apps = driver_runtime.nvidia_query(
        "--query-compute-apps=pid",
        executable=nvidia_smi(env),
        devices=uuid,
        env=env,
        timeout=15,
    )
    if apps.stdout.strip():
        raise RuntimeError(
            f"Physical GPU {gpu} ({uuid}) is already running compute processes"
        )
    free = free_gpu_bytes(gpu, uuid)
    if minimum_free_bytes is not None and free < minimum_free_bytes:
        raise RuntimeError(
            f"Physical GPU {gpu} has {free / 2**30:.1f} GiB free. "
            f"This run requires {minimum_free_bytes / 2**30:g} GiB."
        )
    return free


def minimum_gpu_bytes():
    value = float(os.environ.get("BERNACT_MIN_GPU_MEMORY_GIB", "12"))
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            "BERNACT_MIN_GPU_MEMORY_GIB must be a finite nonnegative number"
        )
    return int(value * 2**30)


def path_setting(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


def rlbench_split(split):
    root = path_setting("BERNACT_RLBENCH_ROOT", DATA / "rlbench_official_peract_v1/raw")
    candidates = (root / split, root / "raw" / split)
    if root.name == split:
        candidates = (root, *candidates)
    return next((path for path in candidates if path.is_dir()), candidates[0])


def rvt2_weights():
    return path_setting(
        "BERNACT_RVT2_WEIGHTS", UPSTREAM / "checkpoints/rvt2/model_99.pth"
    )


def clip_weights():
    return path_setting("BERNACT_CLIP_WEIGHTS", UPSTREAM / "checkpoints/clip/RN50.pt")


def coppeliasim_root():
    root = path_setting(
        "BERNACT_COPPELIASIM_ROOT",
        os.environ.get("COPPELIASIM_ROOT")
        or UPSTREAM / "CoppeliaSim_Player_V4_1_0_Ubuntu20_04",
    )
    if not root.is_dir():
        raise FileNotFoundError(
            f"CoppeliaSim directory not found: {root}. Set COPPELIASIM_ROOT."
        )
    return root


def render_provider(gpu, env=None):
    env = os.environ if env is None else env
    return (
        env.get(
            f"BERNACT_RENDER_PROVIDER_{gpu}",
            env.get(
                "BERNACT_RENDER_PROVIDER", env.get("__NV_PRIME_RENDER_OFFLOAD_PROVIDER")
            ),
        )
        or None
    )


def import_paths():
    rvt = UPSTREAM / "RVT"
    libraries = rvt / "rvt/libs"
    candidates = (
        VENDOR / "rvt2_eval",
        rvt,
        rvt / "rvt",
        libraries / "PyRep",
        libraries / "RLBench",
        libraries / "YARR",
        libraries / "peract_colab",
        libraries / "point-renderer",
        UPSTREAM / "CLIP",
        VENDOR / "rvt_6ep_20261022",
        VENDOR / "field_solver",
    )
    return [path for path in candidates if path.is_dir()]


def simulator_import_path():
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return WORKSPACE / "envs/rlbench/lib" / version / "site-packages"


def _prepend_paths(env, name, paths):
    values = [str(path) for path in paths] + env.get(name, "").split(os.pathsep)
    env[name] = os.pathsep.join(dict.fromkeys(filter(None, values)))


def worker_environment(gpu, uuid, output):
    env = dict(os.environ)
    simulator = coppeliasim_root()
    env.update(
        CUDA_VISIBLE_DEVICES=uuid,
        MEMORY_EVAL_GPU=str(gpu),
        COPPELIASIM_ROOT=str(simulator),
        QT_QPA_PLATFORM_PLUGIN_PATH=env.get(
            "QT_QPA_PLATFORM_PLUGIN_PATH", str(simulator)
        ),
        QT_QPA_PLATFORM=env.get("QT_QPA_PLATFORM", "xcb"),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTORCH_CUDA_ALLOC_CONF=env.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
    )
    for key in ("DISPLAY", "XAUTHORITY"):
        value = env.get("BERNACT_" + key) or env.get("RLBENCH_" + key) or env.get(key)
        if value:
            env[key] = value
    provider = render_provider(gpu, env)
    if provider:
        env.update(
            __NV_PRIME_RENDER_OFFLOAD="1",
            __NV_PRIME_RENDER_OFFLOAD_PROVIDER=provider,
            __GLX_VENDOR_LIBRARY_NAME="nvidia",
        )
    else:
        env.pop("__NV_PRIME_RENDER_OFFLOAD_PROVIDER", None)
    _prepend_paths(env, "PYTHONPATH", import_paths())
    x11 = UPSTREAM / "x11/usr/lib/x86_64-linux-gnu"
    _prepend_paths(
        env, "LD_LIBRARY_PATH", [simulator, *([x11] if x11.is_dir() else [])]
    )
    for key in _CACHE_KEYS:
        path = output / "cache" / key.lower().strip("_")
        path.mkdir(parents=True, exist_ok=True)
        if key == "XDG_RUNTIME_DIR":
            path.chmod(0o700)
        env[key] = str(path)
    for key in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    return driver_environment(env)
