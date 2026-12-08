#!/usr/bin/env bash
set -euo pipefail

evaluate=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
root=$(realpath -e -- "$evaluate/..")
workspace=$(dirname -- "$root")

usage() {
    cat <<'EOF'
Usage
  ./training/run --run-id NAME [--devices DEVICES] [--wait]
  ./training/run --inspect
  ./evaluation/run --smoke [--task TASK] [--devices DEVICES] [--checkpoint PATH]
  ./evaluation/run --prepare NAME [--devices DEVICES] [--checkpoint PATH]
  ./evaluation/run --plan-file PATH
  ./evaluation/dispatch.sh exec COMMAND [ARG...]
EOF
}

if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
method="$root/methods"
train="$root/training"
export PYTHONPATH="$method${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

mode=$1
shift
if [[ $mode == exec && $# -ge 1 ]]; then
    exec "$@"
fi
if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
fi
variant=$1
shift

python=${BERNACT_PYTHON:-}
if [[ -z $python ]]; then
    if [[ -n ${VIRTUAL_ENV:-} || ( -n ${CONDA_PREFIX:-} && ${CONDA_DEFAULT_ENV:-} != base ) ]]; then
        python=$(command -v python)
    elif [[ -x $workspace/envs/rvt2/bin/python ]]; then
        python="$workspace/envs/rvt2/bin/python"
    else
        python=$(command -v python || command -v python3)
    fi
fi
if ! command -v -- "$python" >/dev/null; then
    printf 'BernAct Python environment not found: %s\n' "$python" >&2
    exit 1
fi
export BERNACT_PYTHON="$python"
export BERNACT_PORTABLE=1

case "$mode:$variant" in
    train:main)
        if [[ ${1:-} == --inspect ]]; then
            exec "$python" -B -m spatial_memory.train --kind spatial "$@"
        fi
        exec "$python" -B "$train/launch.py" --kind spatial "$@"
        ;;
    eval:main)
        exec "$python" -B "$evaluate/launch.py" "$@"
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
