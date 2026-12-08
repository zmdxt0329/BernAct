"""Native factory ABI wrapper for later formal episode videos, never diagnostics."""

import hashlib
import json
from pathlib import Path
import re

from bernact_paths import artifact_path, matches_source
from streaming_video import (
    EpisodeVideoRecorder,
    FFMPEG,
    FFMPEG_SHA256,
    PORTABLE,
    SOURCE,
    SOURCE_SHA256,
    error_record,
    owned,
    sha,
)

FORMAL_TASK_COUNT = 18
FORMAL_REPEATS = 3
EPISODES_PER_TASK = 25


def episode_identity(adapter):
    entry = vars(adapter).get("entry")
    required = ("episode_uid", "task", "repeat", "episode_number", "epoch")
    if not isinstance(entry, dict) or any(name not in entry for name in required):
        raise ValueError("Saved native episode identity is required")
    result = {name: entry[name] for name in required}
    if (
        type(result["episode_uid"]) is not str
        or not result["episode_uid"]
        or type(result["task"]) is not str
        or re.fullmatch("[a-z][a-z0-9_]*", result["task"]) is None
        or type(result["repeat"]) is not int
        or not 0 <= result["repeat"] < FORMAL_REPEATS
        or type(result["episode_number"]) is not int
        or not 0 <= result["episode_number"] < EPISODES_PER_TASK
        or type(result["epoch"]) is not int
        or result["epoch"] < 1
    ):
        raise ValueError("Invalid saved native episode identity")
    if "source_split" in entry:
        if entry["source_split"] != "test":
            raise ValueError("Formal videos require the native TEST split")
        result["source_split"] = "test"
    return result


class NativeVideoCapture:
    def __init__(self, video_root, sink, *, recorder_factory=EpisodeVideoRecorder):
        if not callable(sink) or not callable(recorder_factory):
            raise TypeError("Callable sink and recorder required")
        self.root = Path(video_root).resolve()
        owned(self.root / "ownership_check.mp4", self.root)
        self.sink = sink
        self.recorder_factory = recorder_factory
        self.active = {}
        self.seen = set()
        self.finished = []
        self.stats = dict(
            started_videos=0, completed_videos=0, recording_failures=0, sink_failures=0
        )
        self.errors = []

    def _failure(self, phase, error):
        self.stats["recording_failures"] += 1
        if len(self.errors) < 32:
            self.errors.append(error_record(phase, error))

    def _emit(self, row):
        try:
            self.sink(json.loads(json.dumps(row, allow_nan=False)))
        except BaseException as error:
            self.stats["sink_failures"] += 1
            if len(self.errors) < 32:
                self.errors.append(error_record("sink", error))

    def _finish_recorder(self, recorder, reason):
        try:
            result = recorder.finish()
            result.update(stage="episode_video_finished", finish_reason=reason)
            self.finished.append(result)
            if (
                result.get("status") == "complete"
                and result.get("verified_mp4") is True
            ):
                self.stats["completed_videos"] += 1
            else:
                self.stats["recording_failures"] += 1
            self._emit(result)
        except BaseException as error:
            self._failure("finish", error)

    def _finish(self, environment, reason):
        recorder = self.active.pop(id(environment), None)
        if recorder is not None:
            self._finish_recorder(recorder, reason)

    def _start(self, environment, adapter):
        identity = None
        try:
            identity = episode_identity(adapter)
            if identity["episode_uid"] in self.seen:
                raise FileExistsError("Episode video UID was already started")
            self.seen.add(identity["episode_uid"])
            digest = hashlib.sha256(identity["episode_uid"].encode()).hexdigest()[:16]
            path = (
                self.root
                / f"r{identity['repeat'] + 1}"
                / identity["task"]
                / f"episode{identity['episode_number']:02d}_{digest}.mp4"
            )
            recorder = self.recorder_factory(
                path, video_root=self.root, episode_identity=identity
            )
            self.active[id(environment)] = recorder
            self.stats["started_videos"] += 1
            recorder.start(environment._task)
        except BaseException as error:
            self._failure("start", error)
            self._emit(
                dict(
                    stage="episode_video_recording_failure",
                    episode_identity=identity,
                    error=error_record("start", error),
                )
            )

    def capture_environment_class(self, original_factory):
        manager = self

        def capture(
            native_env_type, adapter, action_sink, transition_type, raw_transform=None
        ):
            captured = original_factory(
                native_env_type,
                adapter,
                action_sink,
                transition_type,
                raw_transform=raw_transform,
            )

            class VideoEnvironment(captured):
                def reset_to_demo(self, *args, **kwargs):
                    manager._finish(self, "next_reset")
                    result = super().reset_to_demo(*args, **kwargs)
                    manager._start(self, adapter)
                    return result

                def step(self, *args, **kwargs):
                    try:
                        result = super().step(*args, **kwargs)
                    except BaseException:
                        manager._finish(self, "native_step_exception")
                        raise
                    try:
                        if result.terminal:
                            manager._finish(self, "native_terminal")
                    except BaseException as error:
                        manager._failure("terminal_metadata", error)
                    return result

                def shutdown(self, *args, **kwargs):
                    manager._finish(self, "shutdown")
                    return super().shutdown(*args, **kwargs)

            return VideoEnvironment

        return capture

    def finish_all(self, reason="caller_cleanup"):
        # Call before simulator teardown if the native shutdown failed or was skipped.
        for identifier, recorder in list(self.active.items()):
            self.active.pop(identifier)
            self._finish_recorder(recorder, reason)

    def receipt(self):
        return json.loads(
            json.dumps(
                dict(
                    **self.stats,
                    active_videos=len(self.active),
                    video_root=str(self.root),
                    errors=self.errors,
                    added_physics_steps=0,
                    extra_observations=0,
                    extra_task_success_calls=0,
                    extra_planner_calls=0,
                    final1350_video_audit_required=True,
                ),
                allow_nan=False,
            )
        )


def audit_episode_videos(expected_episodes, finished_rows, video_root):
    """Validate one complete actual file per saved native episode identity.

    The caller supplies the exact native episode plan and finished video rows.
    The full formal grid covers all tasks and all three repetitions.
    This verifies artifacts and trusted recorder receipts, not robot semantics.
    """
    from types import SimpleNamespace

    if not PORTABLE and not matches_source(SOURCE, SOURCE_SHA256):
        raise ValueError("Pinned recorder source changed")
    recorder_hashes = {sha(SOURCE)} if PORTABLE else {SOURCE_SHA256, sha(SOURCE)}
    errors = []
    expected = {}
    observed = {}
    paths = set()
    verified = []
    for entry in expected_episodes:
        try:
            identity = episode_identity(SimpleNamespace(entry=entry))
            uid = identity["episode_uid"]
            if uid in expected:
                raise ValueError("Duplicate expected episode UID: " + uid)
            expected[uid] = identity
        except (TypeError, ValueError) as error:
            errors.append(str(error))
    for row in finished_rows:
        try:
            identity = row["episode_identity"]
            uid = identity["episode_uid"]
            if uid not in expected or identity != expected[uid]:
                raise ValueError("Foreign or mismatched video identity")
            if uid in observed:
                raise ValueError("Duplicate video for episode UID: " + uid)
            observed[uid] = row
            path = owned(row["path"], video_root)
            if str(path) in paths:
                raise ValueError("One video file reused by multiple episode identities")
            paths.add(str(path))
            if (
                row.get("status") != "complete"
                or row.get("verified_mp4") is not True
                or type(row.get("ffmpeg_returncode")) is not int
                or row["ffmpeg_returncode"] != 0
                or type(row.get("frames")) is not int
                or row["frames"] <= 0
                or row.get("fps") != 20
                or row.get("width") != 1280
                or row.get("height") != 720
                or row.get("injected_camera") is not False
                or row.get("injected_process") is not False
                or row.get("errors") != []
                or type(row.get("receipt_write_failures")) is not int
                or row["receipt_write_failures"] != 0
                or row.get("recorder_source_sha256") not in recorder_hashes
            ):
                raise ValueError(
                    "Video is incomplete, synthetic/injected, or differs from the production contract: "
                    + uid
                )
            proof = row.get("encoder_proof", {})
            if (
                artifact_path(proof.get("path", "")).resolve() != FFMPEG.resolve()
                or proof.get("sha256") != FFMPEG_SHA256
                or proof.get("gpu_encoding") is not False
            ):
                raise ValueError("Video CPU encoder proof differs: " + uid)
            if (
                not path.is_file()
                or path.name.endswith(".partial.mp4")
                or path.stat().st_size <= 0
                or path.stat().st_size != row.get("bytes")
                or sha(path) != row.get("mp4_sha256")
            ):
                raise ValueError("Actual final MP4 is missing or changed: " + uid)
            sidecar = json.loads(path.with_suffix(".video.json").read_text())
            for name in ("episode_identity", "path", "frames", "status", "mp4_sha256"):
                if sidecar.get(name) != row.get(name):
                    raise ValueError("Video sidecar differs: " + uid)
            verified.append(uid)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            errors.append(str(error))
    missing = sorted(set(expected) - set(verified))
    if missing:
        errors.append("Missing complete videos: " + str(len(missing)))
    complete = bool(expected) and not errors and len(verified) == len(expected)
    identities = list(expected.values())
    tasks = {r["task"] for r in identities}
    keys = {(r["task"], r["repeat"], r["episode_number"]) for r in identities}
    grid = {
        (task, repeat, number)
        for task in tasks
        for repeat in range(FORMAL_REPEATS)
        for number in range(EPISODES_PER_TASK)
    }
    full = (
        complete
        and len(tasks) == FORMAL_TASK_COUNT
        and keys == grid
        and len(expected) == FORMAL_TASK_COUNT * FORMAL_REPEATS * EPISODES_PER_TASK
        and len({r["epoch"] for r in identities}) == 1
    )
    return dict(
        complete=complete,
        formal_1350_complete=full,
        expected_episodes=len(expected),
        verified_videos=len(verified),
        missing_episode_uids=missing,
        errors=errors,
    )
