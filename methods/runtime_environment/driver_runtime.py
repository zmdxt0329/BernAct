"""Read GPU properties and process identities."""

import csv
import io
from pathlib import Path
import subprocess


def nvidia_query(
    query, *, executable="nvidia-smi", devices=None, env=None, timeout=None, check=True
):
    """Run one CSV query against the caller's selected driver and devices."""
    command = [str(executable)]
    if devices is not None:
        command.extend(("-i", str(devices)))
    command.extend((query, "--format=csv,noheader,nounits"))
    return subprocess.run(
        command, env=env, text=True, capture_output=True, check=check, timeout=timeout
    )


def gpu_memory_rows(
    *fields, executable="nvidia-smi", devices=None, env=None, timeout=None
):
    """Read GPU index, UUID, and the requested memory fields in MiB."""
    query = "--query-gpu=" + ",".join(("index", "uuid", *fields))
    result = nvidia_query(
        query, executable=executable, devices=devices, env=env, timeout=timeout
    )
    for row in _rows(result.stdout):
        if len(row) != 2 + len(fields):
            raise ValueError("Unexpected nvidia-smi memory CSV fields")
        index, uuid, *values = row
        yield int(index), uuid, *values


def process_stat(pid):
    """Read the process start ticks and owning group and session from procfs."""
    raw = (Path("/proc") / str(pid) / "stat").read_text()
    fields = raw.rsplit(")", 1)[1].split()
    return dict(
        birth_ticks=int(fields[19]),
        pgid=int(fields[2]),
        session=int(fields[3]),
        state=fields[0],
    )


def _rows(text):
    return [
        [field.strip() for field in row]
        for row in csv.reader(io.StringIO(text))
        if row and any(field.strip() for field in row)
    ]
