"""Shared paths, episode counts, and source checks for the published evaluator."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
method_root = str(ROOT.parent / "methods")
if method_root not in sys.path:
    sys.path.insert(0, method_root)

from bernact_paths import (
    DRIVER_SUPPORT,
    EVAL_NATIVE,
    MEMORY,
    METHODS,
    RESULTS,
    SOLVER,
    TRAIN_CODE,
    UPSTREAM,
    WEIGHTS,
    artifact_path,
    file_digest,
    matches_source,
    relative_reference,
)
from runtime_environment import machine as RUNTIME
from task_specs import official_tasks as full_tasks, partition_tasks

PYTHON = RUNTIME.python()
RUNS = RESULTS / "main"
REPEAT_COUNT = 3
TASK_COUNT = 18
EPISODES_PER_TASK = 25
EPISODES_PER_REPEAT = TASK_COUNT * EPISODES_PER_TASK
PLANNED_EPISODES = REPEAT_COUNT * EPISODES_PER_REPEAT
GPUS = RUNTIME.gpu_map_from_environment()
PHYSICAL_GPU = int(os.environ.get("MEMORY_EVAL_GPU", next(iter(GPUS), -1)))
GPU_UUID = GPUS.get(PHYSICAL_GPU)
RENDER_PROVIDER = RUNTIME.render_provider(PHYSICAL_GPU)
SNAPSHOT = RUNTIME.path_setting(
    "BERNACT_CHECKPOINT", WEIGHTS / "main/spatial_train001/epoch_045"
)
VIDEO = ROOT / "video"
NATIVE = EVAL_NATIVE
SOURCE_SCHEMA = "bernact_main_eval_portable_sources_v3"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, artifact_path(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def aliases(mapping):
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


LIFE = load("_bernact_process_lifecycle", ROOT / "process_management" / "campaign.py")


def read(path):
    return LIFE.read(artifact_path(path))


def write(path, value, *, exclusive=False):
    path = Path(path).resolve()
    if not (path.is_relative_to(ROOT) or path.is_relative_to(RUNS)):
        raise ValueError("Write escaped the evaluation directories")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha(path):
    return file_digest(artifact_path(path))


def json_sha(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def video_module():
    stream = load("_bernact_video_stream", VIDEO / "streaming_video.py")
    with aliases({"streaming_video": stream}):
        return load("_bernact_native_video", VIDEO / "native_video.py")


def verify_sources(path, expected_sha256):
    if sha(path) != expected_sha256:
        raise ValueError("Evaluation source manifest changed")
    declaration = read(path)
    sources = declaration.get("sources")
    if (
        declaration.get("schema") != SOURCE_SCHEMA
        or not isinstance(sources, dict)
        or not sources
    ):
        raise ValueError("A complete current evaluation source manifest is required")
    for filename, digest in sources.items():
        if sha(filename) != digest:
            raise ValueError("Evaluation source changed: " + filename)
    return declaration


def freeze_sources(path):
    rvt = UPSTREAM / "RVT/rvt"
    files = {
        ROOT / "run",
        ROOT / "dispatch.sh",
        METHODS / "bernact_paths.py",
        METHODS / "tensor_digest.py",
        METHODS / "source_migrations.json",
        TRAIN_CODE / "configs/spatial.json",
        rvt / "eval.py",
        RUNTIME.ffmpeg(),
    }
    for directory in (
        ROOT,
        MEMORY,
        SOLVER,
        DRIVER_SUPPORT,
        rvt / "libs/point-renderer",
        rvt / "libs/PyRep/pyrep",
        rvt / "libs/RLBench/rlbench",
        rvt / "libs/YARR/yarr",
        rvt / "libs/peract/helpers",
        rvt / "libs/peract_colab",
    ):
        files.update(directory.rglob("*.py"))
    for directory in (rvt, rvt / "models", rvt / "mvt", rvt / "utils"):
        files.update(directory.glob("*.py"))
    for extension in ("*.yaml", "*.yml"):
        files.update((rvt / "configs").glob(extension))
    sources = {relative_reference(file): sha(file) for file in sorted(files)}
    write(path, dict(schema=SOURCE_SCHEMA, sources=sources), exclusive=True)
    return sha(path)


def verify_test_data(tasks, episode_count):
    root = RUNTIME.rlbench_split("test")
    for task in tasks:
        base = root / task / "all_variations/episodes"
        for number in range(episode_count):
            episode = base / f"episode{number}"
            for name in ("low_dim_obs.pkl", "variation_number.pkl"):
                if not (episode / name).is_file():
                    raise FileNotFoundError(
                        f"Missing RLBench TEST data: {episode / name}. "
                        "Set BERNACT_RLBENCH_ROOT to the dataset root."
                    )
