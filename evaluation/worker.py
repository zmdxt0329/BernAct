"""Run one BernAct E45 task shard with per-episode recording."""

from contextlib import ExitStack
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import traceback
from types import SimpleNamespace

import support as S
import protocol
import serving
from native_simulation import native_worker


class ExternalWorkerStop(BaseException):
    pass


def native_request(job, *, diagnostic=False):
    return dict(
        mode="c1",
        epoch=job["epoch"],
        repeat=job["repeat"],
        output=job["output"],
        diagnostic=diagnostic,
        tasks=[job["task"]],
        eval_episodes=1 if diagnostic else S.EPISODES_PER_TASK,
        horizon=25,
        execution_layout="diagnostic_probe" if diagnostic else "task_sharded",
    )


def ready_inference(value):
    return (
        value.get("prediction_called") is True
        and value.get("inference_seconds") is not None
        and (
            value.get("status") == "ok"
            or (
                value.get("status") == "error"
                and (value.get("prediction_error") or {}).get("type")
                == "KnownCertificateBudgetFailure"
            )
        )
    )


def make_route(job, stack, sources, *, diagnostic):
    output = S.artifact_path(job["output"]).resolve()
    authorization = serving.authorization(job)
    source_manifest = job["evaluation_source_manifest"]
    source_digest = job["evaluation_source_manifest_sha256"]
    adopted = False
    ready = False
    identity = dict(
        campaign_id=job["campaign_id"],
        variant=job["variant"],
        epoch=job["epoch"],
        task=job["task"],
        repeat=job["repeat"],
        gpu_uuid=job["gpu_uuid"],
        source_manifest_sha256=source_digest,
        snapshot_manifest_sha256=job["expected_manifest_sha256"],
    )

    def owned(path):
        path = Path(path).resolve()
        if not path.is_relative_to(output):
            raise ValueError("Native write escaped selected attempt")
        return path

    def write(path, value, exclusive=False):
        path = owned(path)
        if path.name in ("plan.json", "summary.json", "status.json", "sources.json"):
            value = dict(
                value,
                evaluation_variant=job["variant"],
                group="combined",
                formal_1350=not diagnostic,
                external_videos=True,
                axis_policy=job["axis_policy"],
                axis_threshold=job["axis_threshold"],
                solver_policy=job["solver_policy"],
                solver_rescue_only=job["solver_rescue_only"],
                solver_application="rescue_only_after_native_budget_exhaustion",
            )
            if "fixed_ignore_collisions" in value:
                value.update(
                    fixed_ignore_collisions=None,
                    learned_collision_source=str(
                        Path(job["snapshot"]) / "collision.pt"
                    ),
                )
        S.write(path, value, exclusive=exclusive)

    def append(path, value):
        nonlocal adopted, ready
        path = owned(path)
        action = value.get("action")
        if isinstance(action, list) and len(action) == 9:
            value = dict(value, ignore_collisions=int(action[8]))
        if (
            path.name == "events.jsonl"
            and value.get("stage") == "matched_six_states_verified_after_native_restore"
        ):
            adopted = True
            write(
                output / "checkpoint_proof.json",
                dict(
                    value["proof"],
                    checkpoint_adoption_audited=True,
                    post_restore_frozen=value["frozen"],
                    collision=value["collision"],
                ),
            )
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        if (
            path.name == "inferences.jsonl"
            and adopted
            and not ready
            and ready_inference(value)
        ):
            import torch

            process = S.LIFE.process_info(os.getpid())
            write(
                output / "runtime_ready.json",
                dict(
                    identity,
                    pid=os.getpid(),
                    birth_ticks=process["birth_ticks"],
                    all_six_adopted=True,
                    first_prediction_complete=True,
                    peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
                ),
                exclusive=True,
            )
            ready = True

    def episode_plan(mode, epoch, repeat, tasks=None):
        if (mode, epoch, repeat, tasks) != (
            "c1",
            job["epoch"],
            job["repeat"],
            [job["task"]],
        ):
            raise ValueError("Native episode request differs from the selected job")
        return [
            protocol.expected_episode(job, number)
            for number in range(S.EPISODES_PER_TASK)
        ]

    def construct_predictor(mode, epoch, device, sink, supplied):
        if (mode, epoch, supplied) != ("c1", job["epoch"], authorization):
            raise ValueError("Native request differs from the selected checkpoint")
        return serving.construct(job, device, sink, stack)

    def verify_sources():
        S.verify_sources(source_manifest, source_digest)
        return source_digest

    return SimpleNamespace(
        owned=owned,
        write=write,
        append=append,
        read=S.read,
        output_root=lambda mode: Path(job["campaign_root"]).resolve(),
        gpu=lambda mode: dict(index=job["physical_gpu"], uuid=job["gpu_uuid"]),
        checkpoint_commit=lambda mode, epoch: authorization,
        episode_plan=episode_plan,
        test_root=S.RUNTIME.rlbench_split("test"),
        verify_sources=verify_sources,
        source_receipt=lambda: sources,
        construct_predictor=construct_predictor,
        assert_predictor_adopted=serving.assert_adopted,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-file", required=True)
    parser.add_argument(
        "--diagnostic", action="store_true", help="Run one TEST episode"
    )
    args = parser.parse_args(argv)
    job = serving.validate_job(S.read(args.job_file))
    output = S.artifact_path(job["output"]).resolve()
    if args.diagnostic != job["campaign_id"].startswith("diagnostic-"):
        parser.error("Diagnostic evaluation requires a diagnostic campaign")
    if output.exists() and any(
        path.name not in {"cache", "worker.log"} for path in output.iterdir()
    ):
        raise FileExistsError("Completed results or existing attempt at " + str(output))
    if Path(sys.executable).resolve() != S.PYTHON.resolve():
        raise ValueError("Evaluation worker must use the selected Python environment")
    serving.check_environment()
    sources = S.verify_sources(
        job["evaluation_source_manifest"], job["evaluation_source_manifest_sha256"]
    )["sources"]

    def cancelled(signum, frame):
        process = S.LIFE.process_info(os.getpid())
        S.write(
            output / "external_stop_intent.json",
            dict(pid=os.getpid(), birth_ticks=process["birth_ticks"], signal=signum),
        )
        raise ExternalWorkerStop(
            "Evaluation worker interrupted by signal " + str(signum)
        )

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, cancelled)

    with ExitStack() as stack:
        route = make_route(job, stack, sources, diagnostic=args.diagnostic)
        video = S.video_module().NativeVideoCapture(
            output / "videos",
            lambda row: route.append(output / "video_events.jsonl", row),
        )
        capture = native_worker.capture_environment_class
        native_worker.capture_environment_class = video.capture_environment_class(
            capture
        )
        stack.callback(setattr, native_worker, "capture_environment_class", capture)
        try:
            code = native_worker.run_worker(
                native_request(job, diagnostic=args.diagnostic), route
            )
            if code == 0:
                summary = S.read(output / "summary.json")
                S.write(
                    output / "result.json",
                    dict(
                        schema="matched_six_actor_native_shard_v1",
                        complete=summary["complete"],
                        variant=job["variant"],
                        epoch=job["epoch"],
                        task=job["task"],
                        repeat=job["repeat"],
                        snapshot_manifest_sha256=job["expected_manifest_sha256"],
                        horizon=25,
                        native_successes=summary["successes"],
                        final_state_proof=summary["final_state_proof"],
                    ),
                )
            return code
        except BaseException as error:
            S.write(
                output / "wrapper_error.json",
                dict(
                    error_type=type(error).__name__,
                    error=str(error),
                    traceback=traceback.format_exc(),
                ),
            )
            raise
        finally:
            video.finish_all("worker_cleanup")
            S.write(output / "video_installation.json", video.receipt())


if __name__ == "__main__":
    raise SystemExit(main())
