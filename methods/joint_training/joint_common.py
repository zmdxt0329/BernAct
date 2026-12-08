"""Shared run and artifact I/O for the joint training branches."""

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from bernact_paths import artifact_path

ROOT = Path(__file__).resolve().parent
_HASH_CACHE = {}


def read(path):
    return json.loads(artifact_path(path).read_text())


def write(path, value, exclusive=False):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(
            "Writes must remain inside the new isolated experiment: " + str(path)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp." + str(os.getpid()))
    try:
        with temporary.open("x") as stream:
            stream.write(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Append outside isolated experiment")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def timestamp():
    now = datetime.now(timezone.utc)
    return dict(
        utc=now.isoformat(),
        asia_shanghai=now.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(),
        unix=now.timestamp(),
    )


def sha(path):
    path = artifact_path(path).resolve()
    st = path.stat()
    identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    cacheable = st.st_size >= 16 * 2**20 and path.suffix in (".pt", ".bin", ".npy")
    previous = _HASH_CACHE.get(str(path)) if cacheable else None
    if previous is not None and previous[0] == identity:
        return previous[1]
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    after = path.stat()
    if (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ) != identity:
        raise ValueError("File changed while hashing: " + str(path))
    value = h.hexdigest()
    if cacheable:
        _HASH_CACHE[str(path)] = (identity, value)
    return value


def load(name, path):
    path = artifact_path(path).resolve()
    existing = sys.modules.get(name)
    if (
        existing is not None
        and Path(getattr(existing, "__file__", "")).resolve() == path
    ):
        return existing
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
