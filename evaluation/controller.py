"""Schedule the three rounds of the public E45 evaluation."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import audit
import protocol
import support as S

GPUS = dict(S.GPUS)


def require(value, message):
    if not value:
        raise ValueError(message)


def can_admit(free, active, limit=5):
    minimum = S.RUNTIME.minimum_gpu_bytes()
    return (
        type(free) is int
        and free >= minimum
        and type(limit) is int
        and 1 <= limit <= 5
        and len(active) < limit
        and all(r["ready"] for r in active)
    )


def valid_proof(proof):
    return (
        type(proof) is dict
        and proof.get("complete") is True
        and type(proof.get("verified_episodes")) is int
        and proof["verified_episodes"] == S.EPISODES_PER_TASK
        and type(proof.get("verified_videos")) is int
        and proof["verified_videos"] == S.EPISODES_PER_TASK
        and type(proof.get("native_successes")) is int
        and 0 <= proof["native_successes"] <= S.EPISODES_PER_TASK
    )


def completed_repeats(records):
    results = []
    for repeat in range(S.REPEAT_COUNT):
        shard = [r for r in records.values() if r["job"]["repeat"] == repeat]
        if len(shard) != S.TASK_COUNT or not all(
            r["status"] == "complete"
            and valid_proof(r.get("proof"))
            and r.get("actual_wait") is True
            and type(r.get("exit_code")) is int
            and r["exit_code"] == 0
            and r.get("cleanup", {}).get("complete") is True
            and r["cleanup"].get("remaining") == []
            for r in shard
        ):
            break
        results.append(
            dict(
                repeat=repeat,
                completed=S.EPISODES_PER_REPEAT,
                successes=sum(r["proof"]["native_successes"] for r in shard),
            )
        )
    return results


def next_job(records):
    repeat = len(completed_repeats(records))
    return next(
        (
            k
            for k, r in records.items()
            if r["status"] == "queued" and r["job"]["repeat"] == repeat
        ),
        None,
    )


def average(completed, successes):
    require(
        type(completed) is int
        and type(successes) is int
        and 0 <= successes <= completed <= S.PLANNED_EPISODES,
        "Typed genuine episode totals required",
    )
    return (
        100 * successes / S.PLANNED_EPISODES
        if completed == S.PLANNED_EPISODES
        else None
    )


def validate_plan(plan):
    require(
        type(plan) is dict
        and plan.get("variant") == "field_c1_spatial"
        and type(plan.get("epoch")) is int
        and plan["epoch"] == 45,
        "Only baseline memory E45 required",
    )
    require(
        type(plan.get("repeats")) is int
        and plan["repeats"] == S.REPEAT_COUNT
        and type(plan.get("eval_episodes")) is int
        and plan["eval_episodes"] == S.EPISODES_PER_TASK
        and type(plan.get("planned_episodes")) is int
        and plan["planned_episodes"] == S.PLANNED_EPISODES
        and plan.get("early_stopping") is False,
        "Three complete repeats of 25 episodes per task are required",
    )
    cid = plan.get("campaign_id")
    require(
        type(cid) is str
        and cid
        and Path(cid).name == cid
        and S.artifact_path(plan.get("campaign_root", "")).resolve() == S.RUNS / cid,
        "Fresh owned campaign identity required",
    )
    require(plan.get("portable_runtime") is True, "Public evaluation plan required")
    require(
        S.artifact_path(plan.get("snapshot", "")).resolve() == S.SNAPSHOT.resolve(),
        "Selected memory E45 checkpoint required",
    )
    require(
        type(plan.get("expected_binding")) is dict and plan["expected_binding"],
        "Explicit selected training binding required",
    )
    for name in ("expected_manifest_sha256", "evaluation_source_manifest_sha256"):
        digest = plan.get(name)
        require(
            type(digest) is str
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest),
            "Explicit SHA256 required: " + name,
        )
    require(
        S.artifact_path(plan.get("evaluation_source_manifest", ""))
        .resolve()
        .is_relative_to(S.ROOT),
        "Owned evaluation source required",
    )
    return plan


def make_plan(campaign_id, source_manifest, source_digest, *, devices=None):
    checkpoint = S.read(S.SNAPSHOT / "manifest.json")
    plan = dict(
        schema="bernact_main_eval_plan_v2",
        campaign_id=campaign_id,
        campaign_root=str(S.RUNS / campaign_id),
        variant="field_c1_spatial",
        epoch=45,
        snapshot=S.relative_reference(S.SNAPSHOT),
        expected_binding=checkpoint["binding"],
        expected_manifest_sha256=S.sha(S.SNAPSHOT / "manifest.json"),
        evaluation_source_manifest=str(Path(source_manifest).resolve()),
        evaluation_source_manifest_sha256=source_digest,
        portable_runtime=True,
        devices=devices,
        eval_episodes=S.EPISODES_PER_TASK,
        repeats=S.REPEAT_COUNT,
        planned_episodes=S.PLANNED_EPISODES,
        horizon=25,
        videos=True,
        early_stopping=False,
    )
    return validate_plan(plan)


def jobs(plan):
    validate_plan(plan)
    tasks = S.full_tasks()
    require(
        len(tasks) == len(set(tasks)) == S.TASK_COUNT,
        "18 unique official TEST tasks required",
    )
    shared = {
        k: plan[k]
        for k in (
            "campaign_id",
            "campaign_root",
            "variant",
            "epoch",
            "snapshot",
            "expected_binding",
            "expected_manifest_sha256",
            "evaluation_source_manifest",
            "evaluation_source_manifest_sha256",
        )
    }
    shared.update(portable_runtime=True, snapshot=str(S.SNAPSHOT))
    return [
        dict(
            shared,
            id=f"field_c1_spatial/{task}/r{r + 1}",
            task=task,
            repeat=r,
            output=str(Path(plan["campaign_root"]) / task / f"r{r + 1}" / "attempt001"),
            physical_gpu=None,
            gpu_uuid=None,
            formal_1350=True,
            videos=True,
            eval_episodes=S.EPISODES_PER_TASK,
            horizon=25,
            axis_policy="span_backoff",
            axis_threshold=0.5,
            solver_policy="combined",
            solver_rescue_only=True,
        )
        for r in range(S.REPEAT_COUNT)
        for task in tasks
    ]


def validate_ready(row):
    job = row["job"]
    path = Path(job["output"]) / "runtime_ready.json"
    try:
        receipt = S.read(path)
    except FileNotFoundError:
        return None
    info = S.LIFE.process_info(row["pid"])
    if info is None or info["state"] == "Z":
        return None
    expected = dict(
        pid=row["pid"],
        birth_ticks=row["birth_ticks"],
        campaign_id=job["campaign_id"],
        task=job["task"],
        repeat=job["repeat"],
        variant=job["variant"],
        epoch=job["epoch"],
        gpu_uuid=job["gpu_uuid"],
        snapshot_manifest_sha256=job["expected_manifest_sha256"],
        source_manifest_sha256=job["evaluation_source_manifest_sha256"],
        all_six_adopted=True,
        first_prediction_complete=True,
    )
    require(
        type(receipt) is dict
        and info["birth_ticks"] == row["birth_ticks"]
        and info["pgid"] == info["session"] == row["pid"]
        and all(
            type(receipt.get(name)) is type(value) and receipt[name] == value
            for name, value in expected.items()
        ),
        "Worker readiness identity differs from the assigned evaluation shard",
    )
    return receipt


class Manager:
    def __init__(self, plan, *, max_workers_per_gpu=1, stop_requested=lambda: None):
        self.plan = validate_plan(plan)
        require(GPUS, "No physical GPU assignment was supplied by the launcher")
        require(
            type(max_workers_per_gpu) is int and 1 <= max_workers_per_gpu <= 5,
            "Per-card cap1..5 required",
        )
        self.initial_limit = max_workers_per_gpu
        self.root = S.artifact_path(plan["campaign_root"])
        self.records = {
            j["id"]: dict(job=j, status="queued", actual_wait=False) for j in jobs(plan)
        }
        self.active = {}
        self.stop_requested = stop_requested
        self.failed = False
        self.error = None
        self.started_at = time.time()
        self.observations = {
            str(g): dict(active=0, free_bytes=None, admission_error=None) for g in GPUS
        }
        self.progress = dict(completed=0, successes=0, failures=0)

    def limit(self, gpu=None):
        path = self.root / "runtime/admission.json"
        if not path.exists():
            return self.initial_limit
        value = S.read(path)
        require(
            value.get("campaign_id") == self.plan["campaign_id"],
            "Admission control campaign differs",
        )
        limit = value.get("max_workers_per_gpu")
        if type(limit) is dict:
            require(
                set(limit) == {str(g) for g in GPUS}
                and all(type(v) is int and 1 <= v <= 5 for v in limit.values()),
                "Complete typed per-card cap1..5 required",
            )
            if gpu is None:
                return dict(limit)
            require(
                type(gpu) is int and gpu in GPUS,
                "Authorized physical GPU required for admission",
            )
            return limit[str(gpu)]
        require(
            type(limit) is int and 1 <= limit <= 5, "Dynamic per-card cap1..5 required"
        )
        return limit

    def initialize(self):
        require(
            not self.root.exists(),
            "Fresh unique campaign required; do not overwrite or restart",
        )
        info = S.LIFE.process_info(os.getpid())
        require(
            info is not None and info["pgid"] == info["session"] == os.getpid(),
            "Controller must own its session",
        )
        self.root.mkdir(parents=True, exist_ok=False)
        S.write(
            self.root / "runtime/owner.json",
            dict(pid=os.getpid(), campaign_id=self.plan["campaign_id"], **info),
            exclusive=True,
        )
        S.write(self.root / "runtime/plan.json", self.plan, exclusive=True)
        self.persist()

    def start(self, key, gpu):
        require(type(gpu) is int and gpu in GPUS, "Assigned physical GPU required")
        row = self.records[key]
        require(
            row["status"] == "queued" and not row.get("pid"),
            "Fresh unlaunched shard required",
        )
        job = row["job"]
        job.update(physical_gpu=gpu, gpu_uuid=GPUS[gpu])
        output = S.artifact_path(job["output"])
        output.mkdir(parents=True, exist_ok=False)
        jobfile = (
            self.root
            / "runtime/jobs"
            / (job["task"] + "_r" + str(job["repeat"] + 1) + ".json")
        )
        S.write(jobfile, job, exclusive=True)
        command = [
            str(S.PYTHON),
            "-B",
            str(S.ROOT / "worker.py"),
            "--job-file",
            str(jobfile),
        ]
        env = S.RUNTIME.worker_environment(gpu, GPUS[gpu], output)
        env.update(
            BERNACT_GPU_MAP=json.dumps({gpu: GPUS[gpu]}), MEMORY_EVAL_GPU=str(gpu)
        )
        log = (output / "worker.log").open("x")
        try:
            child = subprocess.Popen(
                command,
                cwd=S.ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        active = dict(
            process=child,
            birth=None,
            log=log,
            job=job,
            ready=False,
            owns_session=S.LIFE.owns_new_session(child),
        )
        self.active[key] = active
        row.update(
            pid=child.pid,
            command=command,
            job_file=str(jobfile),
            status="starting",
            started_at=time.time(),
        )
        info = S.LIFE.process_info(child.pid)
        require(
            info is not None and info["pgid"] == info["session"] == child.pid,
            "Native child session identity missing",
        )
        active["birth"] = info["birth_ticks"]
        row["birth_ticks"] = info["birth_ticks"]

    def close(self, key, *, terminate=False):
        a = self.active[key]
        row, child = self.records[key], a["process"]
        if terminate and child.poll() is None:
            code = S.LIFE.terminate_owned(child, a["birth"])
        else:
            code = child.wait()
        row.update(actual_wait=True, exit_code=code, waited_at=time.time())
        if a["birth"] is not None:
            cleanup = S.LIFE.cleanup_owned(child, a["birth"])
        elif a["owns_session"]:
            cleanup = S.LIFE.cleanup_unknown_birth_session(child)
        else:
            cleanup = dict(
                complete=False, remaining=[], error="Unknown owned session/birth"
            )
        row["cleanup"] = cleanup
        a["log"].close()
        del self.active[key]
        row.update(
            status="cancelled" if terminate else "failed", finished_at=time.time()
        )
        require(
            cleanup.get("complete") is True and cleanup.get("remaining") == [],
            "Owned native cleanup incomplete",
        )
        if terminate:
            return
        require(code == 0, "Native shard exited unsuccessfully: " + key)
        row["proof"] = audit.audit_output(row["job"])
        require(
            valid_proof(row["proof"]), "Native25 episode/video audit failed: " + key
        )
        row["status"] = "complete"

    def abort(self, reason):
        self.failed = True
        self.error = reason
        for key in list(self.active):
            try:
                self.close(key, terminate=True)
            except BaseException as error:
                self.records[key]["cleanup_error"] = (
                    type(error).__name__ + ": " + str(error)
                )
        for row in self.records.values():
            if row["status"] == "queued":
                row["status"] = "blocked"

    def tick(self):
        if self.stop_requested():
            self.abort("Controller signal " + str(self.stop_requested()))
            return
        for key, a in list(self.active.items()):
            # A fully completed shard need not retain a live /proc identity.
            # Reap and audit it before applying live startup admission checks.
            if a["process"].poll() is not None:
                self.close(key)
                continue
            if not a["ready"]:
                receipt = validate_ready(self.records[key])
                if receipt is not None:
                    a["ready"] = True
                    self.records[key].update(status="running", runtime_ready=receipt)
        proofs = [
            row["proof"] for row in self.records.values() if row["status"] == "complete"
        ]
        active_jobs = [item["job"] for item in self.active.values()]
        running = protocol.aggregate(
            (job, protocol.finished_jsonl(Path(job["output"]) / "episodes.jsonl"))
            for job in active_jobs
        )
        completed = running["completed"] + sum(
            proof["verified_episodes"] for proof in proofs
        )
        successes = running["successes"] + sum(
            proof["native_successes"] for proof in proofs
        )
        self.progress = dict(
            completed=completed, successes=successes, failures=completed - successes
        )
        for gpu in GPUS:
            key = next_job(self.records)
            if key is None or self.stop_requested():
                break
            obs = self.observations[str(gpu)]
            obs["observed_at"] = time.time()
            try:
                free = S.RUNTIME.free_gpu_bytes(gpu, GPUS[gpu])
                obs.update(free_bytes=free, admission_error=None)
            except Exception as error:
                obs.update(
                    free_bytes=None,
                    admission_error=type(error).__name__ + ": " + str(error),
                )
                continue
            active = [
                a for a in self.active.values() if a["job"]["physical_gpu"] == gpu
            ]
            if can_admit(free, active, self.limit(gpu)):
                self.start(key, gpu)
        require(
            all(
                sum(a["job"]["physical_gpu"] == g for a in self.active.values()) <= 5
                for g in GPUS
            ),
            "Selected GPU worker cap exceeded",
        )

    def report(self):
        verified = [
            r["proof"]
            for r in self.records.values()
            if r["status"] == "complete" and valid_proof(r.get("proof"))
        ]
        repeats = completed_repeats(self.records)
        complete = (
            len(repeats) == S.REPEAT_COUNT and not self.failed and not self.active
        )
        n, s = (
            sum(p["verified_episodes"] for p in verified),
            sum(p["native_successes"] for p in verified),
        )
        videos = sum(p["verified_videos"] for p in verified)
        for gpu in GPUS:
            self.observations[str(gpu)]["active"] = sum(
                a["job"]["physical_gpu"] == gpu for a in self.active.values()
            )
        progress = dict(self.progress)
        if complete:
            progress.update(completed=n, successes=s, failures=n - s)
        return dict(
            schema="field_c1_spatial_e45_gpu23_status_v1",
            campaign_id=self.plan["campaign_id"],
            variant="field_c1_spatial",
            epoch=45,
            status="failed" if self.failed else "complete" if complete else "running",
            error=self.error,
            completed=progress["completed"],
            successes=progress["successes"],
            live_progress=progress,
            verified_jobs=len(verified),
            verified_episodes=n,
            verified_videos=videos,
            native_successes=s,
            full18_average=average(n, s) if complete else None,
            repeats=repeats,
            gpus=self.observations,
            active_workers=len(self.active),
            max_workers_per_gpu=self.limit(),
            jobs=self.records,
            started_at=self.started_at,
            updated_at=time.time(),
            planned_repeats=S.REPEAT_COUNT,
            planned_episodes=S.PLANNED_EPISODES,
            early_stopping=False,
        )

    def persist(self):
        S.write(self.root / "runtime/status.json", self.report())

    def run(self):
        self.initialize()
        try:
            while (
                not self.failed
                and len(completed_repeats(self.records)) < S.REPEAT_COUNT
            ):
                self.tick()
                self.persist()
                if (
                    not self.failed
                    and len(completed_repeats(self.records)) < S.REPEAT_COUNT
                ):
                    time.sleep(3)
        except BaseException as error:
            self.abort(type(error).__name__ + ": " + str(error))
        finally:
            while self.active:
                self.abort(self.error or "Controller exit cleanup")
                self.persist()
                if self.active:
                    time.sleep(3)
            self.persist()
        return self.report()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--max-workers-per-gpu", type=int, default=1)
    args = parser.parse_args(argv)
    plan = validate_plan(S.read(args.plan_file))
    S.verify_sources(
        plan["evaluation_source_manifest"], plan["evaluation_source_manifest_sha256"]
    )
    # Own orphaned simulator descendants if their immediate worker exits first.
    require(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, "Subreaper setup failed")
    stops = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: stops.append(signum))
    with S.LIFE.queue_lock(S.ROOT / "runtime/controller.lock"):
        manager = Manager(
            plan,
            max_workers_per_gpu=args.max_workers_per_gpu,
            stop_requested=lambda: stops[-1] if stops else None,
        )
        result = manager.run()
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
