"""Process ownership, cleanup, and queue locking for the public evaluator."""

from contextlib import contextmanager
import ctypes
import errno
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from runtime_environment.driver_runtime import process_stat


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_number(value):
    raise ValueError(f"Nonfinite JSON: {value}")


def decode_json(data):
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=_bad_number)


def read(path):
    return decode_json(Path(path).read_bytes())


def process_info(pid):
    try:
        return process_stat(pid)
    except (OSError, ValueError, IndexError):
        return None


def group_members(pgid, birth):
    result = []
    for path in Path("/proc").glob("[0-9]*"):
        pid = int(path.name)
        info = process_info(pid)
        if (
            info
            and info["pgid"] == pgid
            and info["session"] == pgid
            and (birth is None or info["birth_ticks"] >= birth)
        ):
            result.append((pid, info))
    return result


def owns_new_session(process):
    """Capture kernel ownership before a fallible birth lookup can reap a child."""
    if not isinstance(process, subprocess.Popen):
        return False
    try:
        return (
            os.getpgid(process.pid) == process.pid
            and os.getsid(process.pid) == process.pid
        )
    except OSError:
        return False


def open_pidfd(pid):
    """The pinned Python lacks os.pidfd_open; use the same Linux syscall."""
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid, 0)
    if os.uname().machine not in ("x86_64", "aarch64"):
        raise OSError(errno.ENOSYS, "pidfd_open is unavailable on this architecture")
    libc = ctypes.CDLL(None, use_errno=True)
    descriptor = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if descriptor < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(descriptor)


def cleanup_unknown_birth_session(process):
    """Reap descendants acquired from an already kernel-verified owned session.

    Signal individual pidfds only after the exact member birth/PGID/SID is
    rechecked. A missing root birth still cannot yield a complete proof.
    """
    signalled = set()
    reaped = []
    errors = []
    for sig, seconds in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
        deadline = time.monotonic() + seconds
        while True:
            members = group_members(process.pid, None)
            if not members:
                break
            for pid, info in members:
                identity = (pid, info["birth_ticks"], sig)
                if identity not in signalled:
                    descriptor = None
                    try:
                        descriptor = open_pidfd(pid)
                        current = process_info(pid)
                        if current and all(
                            current[key] == info[key]
                            for key in ("birth_ticks", "pgid", "session")
                        ):
                            signal.pidfd_send_signal(descriptor, sig)
                            signalled.add(identity)
                    except ProcessLookupError:
                        pass
                    except OSError as error:
                        errors.append(type(error).__name__ + ": " + str(error))
                    finally:
                        if descriptor is not None:
                            os.close(descriptor)
                try:
                    waited, _ = os.waitpid(pid, os.WNOHANG)
                    if waited:
                        reaped.append(waited)
                except (ChildProcessError, ProcessLookupError):
                    pass
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    remaining = group_members(process.pid, None)
    return dict(
        complete=False,
        error="Unknown birth",
        owned_session_cleanup_attempted=True,
        reaped_descendants=sorted(set(reaped)),
        remaining=[dict(pid=pid, **info) for pid, info in remaining],
        errors=errors,
    )


def terminate_owned(process, birth):
    """Bounded wait even if /proc publication failed; never signal an unowned PID.

    A Popen child not yet reaped cannot have its PID reused. Kernel PGID/SID
    checks can therefore identify its own new session when birth is unavailable.
    Without that session check, signal only the owned Popen leader.
    """

    def send(sig):
        if process.poll() is not None:
            return
        try:
            info = process_info(process.pid)
        except Exception:
            info = None
        birth_matches = (
            birth is None or info is None or info.get("birth_ticks") == birth
        )
        try:
            own_group = (
                birth_matches
                and os.getpgid(process.pid) == process.pid
                and os.getsid(process.pid) == process.pid
            )
        except ProcessLookupError:
            return
        except OSError:
            own_group = False
        try:
            if own_group:
                os.killpg(process.pid, sig)
            elif sig == signal.SIGTERM:
                process.terminate()
            else:
                process.kill()
        except ProcessLookupError:
            pass

    send(signal.SIGTERM)
    try:
        return process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL)
        return process.wait(timeout=15)


def cleanup_owned(process, birth):
    """The caller has waited for the leader; reap only this owned session's descendants."""
    members = group_members(process.pid, birth)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not members:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + (2 if sig == signal.SIGTERM else 5)
        while time.monotonic() < deadline:
            for pid, _ in members:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except (ChildProcessError, ProcessLookupError):
                    pass
            members = group_members(process.pid, birth)
            if not members:
                break
            time.sleep(0.05)
    return dict(
        complete=not members, remaining=[dict(pid=pid, **info) for pid, info in members]
    )


@contextmanager
def queue_lock(path):
    """One owner coordinates all pending-start memory reservations."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An evaluation queue owner is already active") from error
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(str(os.getpid()) + "\n")
            stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
