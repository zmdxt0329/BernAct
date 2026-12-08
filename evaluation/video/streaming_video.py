"""Caller-owned adaptation of the pinned v06 CPU streaming recorder.

Imports here are stdlib-only. The reused recorder creates a separate cinematic
camera only when start() runs inside the existing native simulator runtime.
"""

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

from bernact_paths import (
    FFMPEG as PINNED_FFMPEG,
    artifact_path,
    file_digest,
    matches_source,
)
from runtime_environment import machine

SOURCE = Path(__file__).resolve().with_name("video.py")
SOURCE_SHA256 = "8ae805151ad20ebb08b6d5ece823a14d421658d6abb1472fe256c802f12ea7d8"
PORTABLE = os.environ.get("BERNACT_PORTABLE") == "1"
FFMPEG = machine.ffmpeg() if PORTABLE else PINNED_FFMPEG
FFMPEG_SHA256 = (
    file_digest(FFMPEG)
    if PORTABLE
    else "700073daef5c23bbcb18c2eae60553a454a5221ec19b4a88c8c367a664671a7c"
)
_BASES = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def owned(path, root):
    path, root = artifact_path(path).resolve(), artifact_path(root).resolve()
    if (
        root.is_relative_to(SOURCE.parent)
        or not path.is_relative_to(root)
        or path == root
    ):
        raise ValueError(
            "Video output must belong to the caller new campaign video root"
        )
    return path


def _write(root, path, value):
    path = owned(path, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".tmp.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _exclusive_finalize(temporary, target):
    # Same directory/filesystem: publish atomically without replacing any file.
    os.link(temporary, target)
    temporary.unlink()


def _verify_portable_encoder(path):
    path = Path(path).resolve()
    if path != FFMPEG or file_digest(path) != FFMPEG_SHA256:
        raise ValueError("Configured CPU ffmpeg changed during evaluation")
    return dict(
        path=str(path),
        sha256=FFMPEG_SHA256,
        bytes=path.stat().st_size,
        gpu_encoding=False,
    )


def _base(root):
    root = Path(root).resolve()
    if root in _BASES:
        return _BASES[root]
    raw = SOURCE.read_bytes()
    recorder_digest = hashlib.sha256(raw).hexdigest()
    if (
        not PORTABLE and not matches_source(SOURCE, SOURCE_SHA256)
    ) or recorder_digest != sha(SOURCE):
        raise ValueError("Recorder source changed")
    tree = ast.parse(raw)
    imports = [
        n
        for n in tree.body
        if isinstance(n, ast.Import)
        and [(a.name, a.asname) for a in n.names] == [("common", "C")]
    ]
    if len(imports) != 1:
        raise ValueError("Original common import seam changed")
    tree.body.remove(imports[0])

    class Finalize(ast.NodeTransformer):
        count = 0

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if ast.unparse(node) == "temporary.replace(self.path)":
                self.count += 1
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_exclusive_finalize", ctx=ast.Load()),
                        args=[
                            ast.Name(id="temporary", ctx=ast.Load()),
                            ast.Attribute(
                                value=ast.Name(id="self", ctx=ast.Load()),
                                attr="path",
                                ctx=ast.Load(),
                            ),
                        ],
                        keywords=[],
                    ),
                    node,
                )
            return node

    transform = Finalize()
    tree = transform.visit(tree)
    if transform.count != 1:
        raise ValueError("Original MP4 finalization seam changed")
    scope = dict(
        __name__="_formal_video_private_v06",
        __file__=str(SOURCE),
        C=SimpleNamespace(
            ROOT=root, sha=sha, write=lambda path, value: _write(root, path, value)
        ),
        _exclusive_finalize=_exclusive_finalize,
        recorder_digest=recorder_digest,
    )
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE), "exec"), scope)
    if PORTABLE:
        scope["verify_ffmpeg"] = _verify_portable_encoder
    elif scope["FFMPEG_SHA256"] != FFMPEG_SHA256 or scope["FFMPEG"] != FFMPEG:
        raise ValueError("Original CPU encoder binding changed")
    _BASES[root] = scope
    return scope


def error_record(phase, error):
    try:
        message = str(error)[:2048]
    except BaseException:
        message = "<exception message unavailable>"
    return dict(phase=phase, type=type(error).__name__, error=message)


class _CameraLease:
    """Make fallback cleanup safe without removing a camera twice."""

    def __init__(self, camera):
        self.camera = camera
        self.removal_attempted = False

    def __getattr__(self, name):
        return getattr(self.camera, name)

    def remove(self):
        if not self.removal_attempted:
            self.removal_attempted = True
            return self.camera.remove()


class EpisodeVideoRecorder:
    def __init__(
        self,
        path,
        *,
        video_root,
        episode_identity,
        fps=20,
        width=1280,
        height=720,
        ffmpeg=FFMPEG,
        camera_factory=None,
        process_factory=None,
    ):
        self.root = Path(video_root).resolve()
        self.path = owned(path, self.root)
        if self.path.suffix != ".mp4":
            raise ValueError("Episode video must be an MP4 path")
        if Path(ffmpeg).resolve() != FFMPEG.resolve():
            raise ValueError("Pinned CPU ffmpeg required")
        if camera_factory is None and (width, height) != (1280, 720):
            raise ValueError("Production cinematic video must be1280x720")
        self.identity = json.loads(json.dumps(episode_identity, allow_nan=False))
        self.scope = _base(self.root)
        self.claimed = False
        self.started = False
        original = self.scope["NativeEpisodeVideo"]

        def camera(task):
            value = (
                camera_factory(task)
                if camera_factory is not None
                else original._create_camera(self.inner, task)
            )
            return None if value is None else _CameraLease(value)

        self.inner = original(
            self.path,
            fps=fps,
            width=width,
            height=height,
            ffmpeg=ffmpeg,
            camera_factory=camera,
            process_factory=process_factory,
        )
        self.state = self.inner.state
        self.state.update(
            episode_identity=self.identity,
            caller_video_root=str(self.root),
            recorder_source=str(SOURCE),
            recorder_source_sha256=self.scope["recorder_digest"],
            injected_camera=camera_factory is not None,
            injected_process=process_factory is not None,
            receipt_write_failures=0,
        )
        self.inner._error = self._error
        self.inner.capture = self.capture
        self.inner.persist = self.persist

    def _error(self, phase, error):
        self.state["status"] = "partial"
        if len(self.state["errors"]) < 16:
            self.state["errors"].append(error_record(phase, error))

    def persist(self):
        if not self.claimed:
            return
        try:
            _write(self.root, self.path.with_suffix(".video.json"), self.state)
        except BaseException as error:
            self.state["receipt_write_failures"] += 1
            self._error("persist", error)

    def start(self, task):
        if self.started:
            raise RuntimeError("Recorder belongs to exactly one episode")
        self.started = True
        try:
            # Check the fixed binary even when a fake process is injected.
            self.state["encoder_proof"] = self.scope["verify_ffmpeg"](FFMPEG)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            artifacts = [
                self.path,
                self.path.with_suffix(".partial.mp4"),
                self.path.with_suffix(".ffmpeg.log"),
                self.path.with_suffix(".video.json"),
            ]
            if any(p.exists() for p in artifacts):
                raise FileExistsError("Existing episode video artifacts are immutable")
            with self.path.with_suffix(".claim.json").open(
                "x", encoding="utf-8"
            ) as stream:
                self.claimed = True
                json.dump(
                    dict(episode_identity=self.identity, owner_pid=os.getpid()),
                    stream,
                    allow_nan=False,
                )
                stream.write("\n")
            self.inner.start(task)
        except BaseException as error:
            self._error("start", error)
        self.persist()

    def capture(self):
        try:
            self.scope["NativeEpisodeVideo"].capture(self.inner)
        except BaseException as error:
            self._error("capture", error)

    def write_rgb(self, pixels):
        return self.inner.write_rgb(pixels)

    def _fallback_cleanup(self):
        inner = self.inner
        operations = []
        if (
            inner.scene is not None
            and inner.callback is not None
            and inner.scene._step_callback is inner.callback
        ):
            operations.append(
                (
                    "callback_restore",
                    lambda: inner.scene.register_step_callback(inner.old_callback),
                )
            )
        if (
            inner.pyrep is not None
            and inner.recorded_physics_step is not None
            and inner.pyrep.step is inner.recorded_physics_step
        ):
            operations.append(
                (
                    "physics_restore",
                    lambda: setattr(inner.pyrep, "step", inner.original_physics_step),
                )
            )
        if inner.camera is not None:
            operations.append(("camera_cleanup", inner.camera.remove))
        for phase, operation in operations:
            try:
                operation()
            except BaseException as error:
                self._error(phase, error)
        if inner.process is not None and self.state.get("ffmpeg_returncode") is None:
            try:
                inner.process.kill()
                self.state["ffmpeg_returncode"] = inner.process.wait(timeout=10)
            except BaseException as error:
                self._error("encoder_cleanup", error)
        if inner.stderr_stream is not None:
            try:
                inner.stderr_stream.close()
            except BaseException as error:
                self._error("encoder_log_cleanup", error)

    def finish(self):
        if not self.inner.finished:
            try:
                self.inner.finish()
            except BaseException as error:
                self._error("finish", error)
                self.inner.finished = True
                self._fallback_cleanup()
        if self.state.get("verified_mp4") and self.path.is_file():
            try:
                self.state["mp4_sha256"] = sha(self.path)
            except BaseException as error:
                self._error("hash_mp4", error)
        self.state.setdefault("verified_mp4", False)
        self.persist()
        return json.loads(json.dumps(self.state, allow_nan=False))
