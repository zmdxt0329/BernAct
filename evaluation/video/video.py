"""Record the actual native episode through a Scene callback and stream MP4.

No imports of simulator/image/numerical packages occur until recording starts.
The callback adds no physics steps and leaves policy cameras untouched.
"""

from __future__ import annotations

import math
import hashlib
from pathlib import Path
import resource
import subprocess
import time

import common as C
from bernact_paths import FFMPEG

FFMPEG_SHA256 = "700073daef5c23bbcb18c2eae60553a454a5221ec19b4a88c8c367a664671a7c"
_VERIFIED_FFMPEG = set()


def verify_ffmpeg(path=FFMPEG):
    """Use the already installed immutable CPU encoder; never install dependencies."""
    path = Path(path).resolve()
    if path != FFMPEG.resolve():
        raise ValueError("The pinned existing ffmpeg binary is required")
    metadata = path.stat()
    identity = (
        str(path),
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )
    if identity not in _VERIFIED_FFMPEG:
        if C.sha(path) != FFMPEG_SHA256:
            raise ValueError("Existing ffmpeg binary SHA256 mismatch")
        _VERIFIED_FFMPEG.add(identity)
    return dict(
        path=str(path), sha256=FFMPEG_SHA256, bytes=metadata.st_size, gpu_encoding=False
    )


class NativeEpisodeVideo:
    def __init__(
        self,
        path,
        *,
        fps=20,
        width=1280,
        height=720,
        ffmpeg=FFMPEG,
        camera_factory=None,
        process_factory=None,
    ):
        self.path = Path(path).resolve()
        if not self.path.is_relative_to(C.ROOT):
            raise ValueError(f"Video writes must remain under {C.ROOT}")
        if fps != 20 or width % 2 or height % 2:
            raise ValueError("Require 20fps and even image dimensions")
        self.fps, self.width, self.height = fps, width, height
        self.camera_factory = camera_factory or self._create_camera
        self.process_factory = process_factory or subprocess.Popen
        self.ffmpeg = str(ffmpeg)
        self.camera = self.scene = self.process = None
        self.pyrep = self.original_physics_step = self.recorded_physics_step = None
        self.old_callback = self.callback = None
        self.stderr_stream = None
        self.finished = False
        self.timestep = self.next_capture = 0.0
        self.encoder_started = None
        self.cpu_before = 0.0
        self.state = dict(
            path=str(self.path),
            status="pending",
            frames=0,
            fps=fps,
            width=width,
            height=height,
            scene_steps=0,
            physics_steps=0,
            capture_seconds=0.0,
            encoder_submit_wait_seconds=0.0,
            encoder_finish_seconds=0.0,
            video_encoding_seconds=0.0,
            encoder_cpu_seconds=0.0,
            encoding_overlaps_testing=True,
            errors=[],
            added_physics_steps=0,
            policy_cameras_modified=False,
            frame_source="actual_native_PyRep_step_return_including_arm_and_gripper",
            reset_frames=0,
            replayed=False,
            ffmpeg_returncode=None,
        )

    def _create_camera(self, task):
        import numpy as np
        from pyrep.const import RenderMode
        from pyrep.objects.dummy import Dummy
        from pyrep.objects.vision_sensor import VisionSensor

        base = np.asarray(Dummy("cam_cinematic_base").get_matrix(), dtype=float)
        reference = np.asarray(
            Dummy("cam_cinematic_placeholder").get_matrix(), dtype=float
        )
        yaw = np.array(
            [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        camera = VisionSensor.create(
            [self.width, self.height],
            explicit_handling=True,
            show_volume_not_detecting=False,
            show_volume_detecting=False,
            render_mode=RenderMode.OPENGL,
        )
        try:
            camera.set_matrix(base @ yaw @ np.linalg.inv(base) @ reference)
        except BaseException:
            camera.remove()
            raise
        return camera

    def _error(self, phase, error):
        self.state["status"] = "partial"
        if len(self.state["errors"]) < 16:
            self.state["errors"].append(
                {"phase": phase, "type": type(error).__name__, "error": str(error)}
            )

    def start(self, task):
        """Attach after reset_to_demo; chain any already registered native callback."""
        if self.scene is not None or self.finished:
            raise RuntimeError("A recorder belongs to exactly one native episode")
        try:
            if self.process_factory is subprocess.Popen:
                self.state["encoder_proof"] = verify_ffmpeg(self.ffmpeg)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() or self.path.with_suffix(".partial.mp4").exists():
                raise FileExistsError("Existing episode video is immutable")
            self.scene = task._scene
            pyrep = getattr(task, "_pyrep", None) or self.scene.pyrep
            self.pyrep = pyrep
            self.timestep = float(pyrep.get_simulation_timestep())
            if (
                not math.isfinite(self.timestep)
                or not 0 < self.timestep <= 1 / self.fps + 1e-9
            ):
                raise ValueError("Native timestep cannot support requested 20fps")
            self.state["simulation_timestep"] = self.timestep
            self.camera = self.camera_factory(task)
            log_path = self.path.with_suffix(".ffmpeg.log")
            self.stderr_stream = log_path.open("wb")
            command = [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{self.width}x{self.height}",
                "-framerate",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-n",
                str(self.path.with_suffix(".partial.mp4")),
            ]
            self.cpu_before = (
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
                + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime
            )
            self.encoder_started = time.monotonic()
            self.process = self.process_factory(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.stderr_stream,
            )
            self.state.update(
                status="recording", ffmpeg_command=command, ffmpeg_log=str(log_path)
            )
            self.old_callback = self.scene._step_callback

            def callback():
                if self.old_callback is not None:
                    self.old_callback()
                self.state["scene_steps"] += 1

            self.callback = callback
            self.scene.register_step_callback(callback)
            self.original_physics_step = pyrep.step

            def recorded_physics_step(*args, **kwargs):
                # Gripper uses PyRep.step directly, bypassing Scene callbacks.
                # Preserve the native call, return and exception exactly.
                result = self.original_physics_step(*args, **kwargs)
                self.state["physics_steps"] += 1
                simulated = self.state["physics_steps"] * self.timestep
                if simulated + 1e-9 >= self.next_capture:
                    self.capture()
                    while self.next_capture <= simulated + 1e-9:
                        self.next_capture += 1 / self.fps
                return result

            self.recorded_physics_step = recorded_physics_step
            pyrep.step = recorded_physics_step
            self.capture()
            self.state["reset_frames"] = self.state["frames"]
            self.next_capture = 1 / self.fps
        except Exception as error:
            self._error("start", error)
        self.persist()

    def write_rgb(self, pixels):
        """Submit one actual RGB frame; factored for source-only recorder tests."""
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("Encoder stdin is unavailable")
        if len(pixels) != self.width * self.height * 3:
            raise ValueError("Exact RGB24 frame bytes required")
        started = time.monotonic()
        self.process.stdin.write(pixels)
        self.state["encoder_submit_wait_seconds"] += time.monotonic() - started
        self.state["frames"] += 1

    def capture(self):
        if self.camera is None or self.finished or self.state["status"] != "recording":
            return
        started = time.monotonic()
        try:
            import numpy as np

            self.camera.handle_explicitly()
            rgb = np.asarray(self.camera.capture_rgb())
            if rgb.shape != (self.height, self.width, 3) or not np.isfinite(rgb).all():
                raise ValueError("Native camera returned invalid RGB")
            pixels = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            self.write_rgb(pixels.tobytes())
        except Exception as error:
            self._error("capture", error)
        finally:
            self.state["capture_seconds"] += time.monotonic() - started

    def persist(self):
        C.write(self.path.with_suffix(".video.json"), self.state)

    def finish(self):
        if self.finished:
            return dict(self.state)
        self.capture()
        self.finished = True
        if (
            self.scene is not None
            and self.callback is not None
            and self.scene._step_callback is self.callback
        ):
            self.scene.register_step_callback(self.old_callback)
        if (
            self.pyrep is not None
            and self.recorded_physics_step is not None
            and self.pyrep.step is self.recorded_physics_step
        ):
            self.pyrep.step = self.original_physics_step
        if self.camera is not None:
            try:
                self.camera.remove()
            except Exception as error:
                self._error("camera_cleanup", error)
        if self.process is not None:
            started = time.monotonic()
            try:
                if self.process.stdin is not None:
                    self.process.stdin.close()
                self.state["ffmpeg_returncode"] = self.process.wait(timeout=60)
            except Exception as error:
                self._error("ffmpeg_finish", error)
                self.process.kill()
                self.state["ffmpeg_returncode"] = self.process.wait(timeout=10)
            self.state["encoder_finish_seconds"] = time.monotonic() - started
            self.state["video_encoding_seconds"] = (
                time.monotonic() - self.encoder_started
            )
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            self.state["encoder_cpu_seconds"] = max(
                0.0, usage.ru_utime + usage.ru_stime - self.cpu_before
            )
        if self.stderr_stream is not None:
            self.stderr_stream.close()
        temporary = self.path.with_suffix(".partial.mp4")
        verified = (
            self.state["ffmpeg_returncode"] == 0
            and self.state["frames"] > 0
            and temporary.is_file()
            and temporary.stat().st_size > 0
        )
        if verified:
            temporary.replace(self.path)
            self.state["bytes"] = self.path.stat().st_size
            if not self.state["errors"]:
                self.state["status"] = "complete"
        else:
            self._error(
                "verify_mp4",
                RuntimeError(
                    "Require ffmpeg exit0, positive native frame count and nonempty MP4"
                ),
            )
        self.state["verified_mp4"] = verified
        self.state["duration_seconds"] = self.state["frames"] / self.fps
        self.persist()
        return dict(self.state)
