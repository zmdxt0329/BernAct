# BernAct

BernAct learns a continuous Bernstein score field over end-effector position, orientation, and gripper state. The main policy uses spatial observation history, closed-form orientation optimization, and branch-and-bound position search. The released epoch-45 model succeeded in 1,190 of 1,350 RLBench evaluation episodes across 18 tasks and three repeats, for an average success rate of 88.1%.

[Project page](https://bernact.github.io/) · [Model weights](https://huggingface.co/zmdxt0329/BernAct) · [Reported results](results/README.md) · [Demo videos](demos/README.md) · [Code review guide](CODE_REVIEW_GUIDE.md)

| Goal | Start here |
| --- | --- |
| Run the released model in one simulated episode and view the recording | [Quick start](#quick-start) |
| Prepare the training inputs, retrain, and run the 1,350-episode evaluation | [Full reproduction](#full-reproduction) |
| Inspect the inference and training code | [Code review guide](CODE_REVIEW_GUIDE.md) |

## Environment and installation

### Reference environment

| Component | Reference setup |
| --- | --- |
| OS and interpreter | Ubuntu 22.04.5 LTS, x86-64, Python 3.11.16 |
| Python dependencies | [Reference versions](requirements-reference.txt) |
| Torch | PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 |
| CUDA | CUDA Toolkit 12.8 for extension builds, NVIDIA driver 595.84 on the reference host |
| Simulator and display | CoppeliaSim Player 4.1.0, PyRep 4.1.0.3, RLBench 1.2.0, a working X11/OpenGL session |
| Evaluation GPU memory | The launcher checks for an idle NVIDIA GPU with at least 12 GiB free by default. The recorded evaluation peaked at about 7.2 GiB reserved by PyTorch. |
| Training GPU memory | Use a 48 GiB-class CUDA GPU for the reference recipe. The full reference run reached about 42.4 GiB reserved by PyTorch on a 48 GiB RTX 4090. |

The memory figures describe the reference runs. The checks and build commands below assume Python 3.11 with `venv`, a working NVIDIA driver, and the full CUDA 12.8 developer toolkit with `nvcc`, cuRAND headers, and static CUDA runtime libraries. On Ubuntu with NVIDIA's package repository configured, install `cuda-toolkit-12-8`. [CUDA installation guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-linux/) · [PyTorch builds](https://pytorch.org/get-started/previous-versions/)

The Python pins record the direct dependencies resolved in the environment used to verify the release, including NumPy 2.4.6 and SciPy 1.17.1. The installer resolves transitive dependencies. Pandas, psutil, timeout-decorator, and fvcore were absent from the verification environment. Upstream training or benchmarking entry points may bring their own dependencies.

### Upstream revisions

| Dependency | Reference revision |
| --- | --- |
| RVT-2 and CUDA point renderer | [NVlabs/RVT at `367995a`](https://github.com/NVlabs/RVT/tree/367995a1a2169b6352bf4e8b0ed405890462a3a0) |
| CLIP | [OpenAI CLIP at `d05afc4`](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) |
| PyRep | [`231a1ac`](https://github.com/stepjam/PyRep/tree/231a1ac6b0a179cff53c1d403d379260b9f05f2f), pinned by RVT |
| RLBench | [RVT's RLBench fork at `587a6a0`](https://github.com/buttomnutstoast/RLBench/tree/587a6a0e6dc8cd36612a208724eb275fe8cb4470), pinned by RVT |
| YARR, PerAct, and PerAct Colab | Revisions pinned by [the RVT checkout](https://github.com/NVlabs/RVT/tree/367995a1a2169b6352bf4e8b0ed405890462a3a0/rvt/libs) |
| PyTorch3D | [v0.7.8 at `75ebeea`](https://github.com/facebookresearch/pytorch3d/tree/75ebeeaea0908c5527e7b1e305fbc7681382db47), built against the installed torch and toolkit |

### Install on Ubuntu

Run the following blocks in order from the repository root. The example stores dependencies and assets under `$HOME/bernact-assets`.

```bash
git clone https://github.com/zmdxt0329/BernAct.git
cd BernAct

sudo apt-get update
sudo apt-get install -y build-essential git curl cmake ninja-build ffmpeg xauth \
  x11-xserver-utils mesa-utils libgl1 libgl-dev libglu1-mesa libglib2.0-0 \
  libegl1 libxkbcommon-x11-0 libxcb-xinerama0 libffi-dev

python3.11 -m venv "$HOME/.venvs/bernact"
source "$HOME/.venvs/bernact/bin/activate"
export BERNACT_PYTHON="$VIRTUAL_ENV/bin/python"
export BERNACT_ASSETS="$HOME/bernact-assets"
export BERNACT_UPSTREAM="$BERNACT_ASSETS/upstream"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$BERNACT_UPSTREAM"

nvidia-smi
nvcc --version
python -m pip install 'pip==24.0'
python -m pip install 'setuptools==79.0.1' 'wheel==0.47.0'
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0' 'torchvision==0.26.0'
```

Replace `CUDA_HOME` if your toolkit is installed elsewhere. On a build machine with a visible GPU, PyTorch can detect its architecture. For a build without a visible GPU, set `TORCH_CUDA_ARCH_LIST` to the target GPU's compute capability, such as `8.9` for the reference RTX 4090.

```bash
git clone https://github.com/NVlabs/RVT.git "$BERNACT_UPSTREAM/RVT"
git -C "$BERNACT_UPSTREAM/RVT" checkout --detach 367995a1a2169b6352bf4e8b0ed405890462a3a0
git -C "$BERNACT_UPSTREAM/RVT" submodule update --init --recursive

git clone https://github.com/openai/CLIP.git "$BERNACT_UPSTREAM/CLIP"
git -C "$BERNACT_UPSTREAM/CLIP" checkout --detach d05afc436d78f1c48dc0dbf8e5980a9d471f35f6

curl -fL https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu20_04.tar.xz \
  -o "$BERNACT_ASSETS/coppeliasim-4.1.0.tar.xz"
tar -xf "$BERNACT_ASSETS/coppeliasim-4.1.0.tar.xz" -C "$BERNACT_UPSTREAM"
export COPPELIASIM_ROOT="$BERNACT_UPSTREAM/CoppeliaSim_Player_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"

python -m pip install -r requirements-reference.txt
python -m pip install --no-deps 'pyrender==0.1.45'
python -m pip install --no-build-isolation "$BERNACT_UPSTREAM/CLIP"

rvt="$BERNACT_UPSTREAM/RVT"
libs="$rvt/rvt/libs"
python -m pip install --no-build-isolation --no-deps -e "$rvt" \
  -e "$libs/PyRep" -e "$libs/RLBench" -e "$libs/YARR" -e "$libs/peract_colab"
python -m pip install --no-build-isolation --no-deps "$libs/point-renderer"
FORCE_CUDA=1 python -m pip install --no-build-isolation --no-deps \
  'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
```

BernAct reads RVT and CLIP source assets from these checkouts. The explicit package installs use the reference Python and CUDA stack with the pinned upstream source. Install `pyrender` with `--no-deps` to keep the reference PyOpenGL 3.1.10. The `pyrender` package metadata specifies PyOpenGL 3.1.0. Keep the CoppeliaSim directory writable during the PyRep install. [RVT installation notes](https://github.com/NVlabs/RVT#install) · [PyRep installation notes](https://github.com/stepjam/PyRep#install)

Run the following checks from an X11 session that can access the GPU. Use that session's `DISPLAY` and `XAUTHORITY` when launching through SSH.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); import pyrep, rlbench, pytorch3d._C, point_renderer._C'
glxinfo -B
ffmpeg -hide_banner -encoders | grep libx264
```

### Environment variables

The examples below export the asset paths before launching. Retain them when opening a new shell, along with your activated Python environment.

| Variable | When to set it | Example or default |
| --- | --- | --- |
| `BERNACT_UPSTREAM` | Upstream checkouts and simulator root | Example `$HOME/bernact-assets/upstream`. The fallback is an `upstream/` directory next to the repository. |
| `BERNACT_RLBENCH_ROOT` | Extracted dataset location | Example `$HOME/bernact-assets/rlbench`. Accepts splits directly below this root or under `raw/`. |
| `BERNACT_RVT2_WEIGHTS`, `BERNACT_CLIP_WEIGHTS` | Frozen weights for evaluation and preparing training inputs | Set these to the two downloaded files. The fallback is `checkpoints/rvt2/model_99.pth` and `checkpoints/clip/RN50.pt` under `BERNACT_UPSTREAM`. |
| `BERNACT_CHECKPOINT` | BernAct evaluation snapshot | Point to the complete `epoch_045/` directory or pass `--checkpoint`. |
| `COPPELIASIM_ROOT` | PyRep build and simulation | Point to the extracted CoppeliaSim 4.1.0 directory. The evaluator also accepts `--coppeliasim-root` for simulation. |
| `DISPLAY`, `XAUTHORITY` | X11 display and authorization for simulation | Use the values from the host running the X server. Optional overrides are `BERNACT_DISPLAY` and `BERNACT_XAUTHORITY`. |
| `BERNACT_PYTHON` | Optional explicit Python executable | Example `$VIRTUAL_ENV/bin/python`. The launcher otherwise uses the active environment when available. |
| `BERNACT_DEVICES` | Optional GPU selection | Example `0` or a full NVIDIA GPU UUID. The commands below use `--devices 0`. |
| `BERNACT_RENDER_PROVIDER`, `BERNACT_RENDER_PROVIDER_<index>` | Only on systems that need NVIDIA PRIME render offload | Use the exact provider name shown by `xrandr --listproviders` for the selected physical GPU. |
| `BERNACT_DRIVER_OVERLAY` | Optional for a host with a separately installed matching NVIDIA driver | Point to the overlay root containing `lib/`. The system driver is the default. |
| `BERNACT_FFMPEG` | Optional FFmpeg override | Point to an executable with `libx264` support. |
| `BERNACT_MIN_GPU_MEMORY_GIB` | Optional free-memory threshold for launcher admission | Defaults to `12`. Training itself uses the memory listed above. |
| `BERNACT_TRAIN_ASSETS` | Prepared training inputs, needed for retraining | Example `$HOME/bernact-assets/train-assets`. |
| `BERNACT_TRAIN_CHECKPOINTS`, `BERNACT_TRAIN_RUNS` | Optional training output locations | Defaults are `checkpoints/main/` and `checkpoints/main/training_logs/` within the repository. |

## Quick start

### Configure TEST data

Download the official PerAct RLBench [demonstrations](https://github.com/peract/peract#download) and extract the TEST split under your dataset root. The first smoke run reads episode 0 of `close_jar`. Download the TRAIN split as well for [retraining](#prepare-training-data). [RVT dataset instructions](https://github.com/NVlabs/RVT#install)

```bash
export BERNACT_RLBENCH_ROOT="$BERNACT_ASSETS/rlbench"
mkdir -p "$BERNACT_RLBENCH_ROOT"
# Extract the official TEST archive with test/ at this root.
test -d "$BERNACT_RLBENCH_ROOT/test/close_jar/all_variations/episodes/episode0"
```

### Download the model weights

Download the released BernAct checkpoint, the official RVT-2 frozen weights, and OpenAI's CLIP RN50 weights. The BernAct snapshot's `manifest.json` and its six `.pt` components must stay together. [BernAct model card](https://huggingface.co/zmdxt0329/BernAct) · [RVT-2 checkpoint](https://huggingface.co/ankgoyal/rvt/tree/f4c52270ebd3041aba0ebd77f43f4e2c4e660287/rvt2) · [Hugging Face download CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

```bash
weights="$BERNACT_ASSETS/weights"
mkdir -p "$weights"

hf download zmdxt0329/BernAct --include 'epoch_045/*' --local-dir "$weights"
hf download ankgoyal/rvt rvt2/model_99.pth \
  --revision f4c52270ebd3041aba0ebd77f43f4e2c4e660287 --local-dir "$weights"
curl -fL https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt \
  -o "$weights/RN50.pt"

export BERNACT_CHECKPOINT="$weights/epoch_045"
export BERNACT_RVT2_WEIGHTS="$weights/rvt2/model_99.pth"
export BERNACT_CLIP_WEIGHTS="$weights/RN50.pt"
```

### Run one closed-loop episode

```bash
./evaluation/run --smoke --task close_jar --devices 0 \
  --checkpoint "$BERNACT_CHECKPOINT"
```

The foreground command reports the output path and verifies one completed episode and one video. A completed episode can have a task outcome of success or failure. The directory printed as `output` contains `episodes.jsonl`, `summary.json`, `worker.log`, and the MP4 under `videos/r1/close_jar/`. You can also locate them with the following command.

```bash
find results/main -path '*/diagnostic-close_jar-*/*' \
  \( -name summary.json -o -name episodes.jsonl -o -name '*.mp4' \) -print
```

## Full reproduction

### Prepare training data

Extract the official TRAIN demonstrations under the same dataset root. Preparation registers expert keyframes, generates the fixed augmentations, and builds the frozen visual features consumed by training. Allow about 145 GiB for the prepared bundle, plus about 86 GiB for extracted TRAIN and 22 GiB for TEST. The launcher also checks for about 65.5 GiB free at the checkpoint root and 8 GiB free at the training log root.

```bash
test -d "$BERNACT_RLBENCH_ROOT/train"
export BERNACT_TRAIN_ASSETS="$BERNACT_ASSETS/train-assets"

python training/prepare_training.py --output "$BERNACT_TRAIN_ASSETS" prepare --gpu 0
python training/prepare_training.py --output "$BERNACT_TRAIN_ASSETS" check
```

The check verifies the manifest and checks the prepared file layout and sizes. The first training launch also hashes the tensor payloads, so initialization can take several minutes even for the one-update probe. To move a prepared bundle, update `BERNACT_TRAIN_ASSETS` to the new directory. The trainer rebuilds its local input verification cache when needed.

### Train and select epoch 45

```bash
./training/run --run-id smoke-train --devices 0 --probe-updates 1 --wait

run_id=bernact-retrain
./training/run --run-id "$run_id" --devices 0 --wait

checkpoint_root="${BERNACT_TRAIN_CHECKPOINTS:-$PWD/checkpoints/main}"
export BERNACT_CHECKPOINT="$checkpoint_root/spatial_${run_id}/epoch_045"
test -f "$BERNACT_CHECKPOINT/manifest.json"
```

The optional one-update probe exercises input loading, model initialization, and optimization. The full main recipe uses a 100-epoch learning-rate schedule and runs through epoch 60. Select the retained epoch-45 checkpoint to match the reported evaluation. Use a fresh run ID for each launch. Training logs are under `${BERNACT_TRAIN_RUNS:-checkpoints/main/training_logs}/`, with the model's diagnostics in `spatial_<run-id>/` and the launch log in `launch_logs/`.

### Run the full RLBench evaluation

The same commands work with the released checkpoint from [Quick start](#quick-start) or with the retrained epoch-45 checkpoint above. The full run evaluates 18 TEST tasks, with 25 episodes per task and three repeats for 1,350 episodes. Each episode has a 25-step horizon.

```bash
campaign="bernact-e45-$(date +%Y%m%d-%H%M%S)"
plan=$(./evaluation/run --prepare "$campaign" --devices 0 \
  --checkpoint "$BERNACT_CHECKPOINT")
./evaluation/run --plan-file "$plan"
```

The plan records exact source file hashes. Prepare a fresh plan after changing the checkout. The launcher starts the controller in the background. View its progress and inspect the individual tasks and episodes once the run finishes.

```bash
tail -f "evaluation/runtime/native/$campaign/controller.log"
```

```bash
python -m json.tool "results/main/$campaign/runtime/status.json"
find "results/main/$campaign" -name episodes.jsonl -print
find "results/main/$campaign" -name '*.mp4' -print
```

A completed campaign reports `status: "complete"` and `verified_episodes: 1350`. The status file's `repeats` and `jobs` include per-task and per-repeat results. Each task's attempt directory contains per-episode records in `episodes.jsonl` and the matching rollouts under `videos/`. The published [results directory](results/README.md) includes ready-to-view per-task and per-episode CSVs for the reference run.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| CUDA is unavailable, or the selected GPU is busy | Run `nvidia-smi` and the torch import check above. Select a free physical GPU by index or UUID. If `CUDA_VISIBLE_DEVICES` is already set, the device must also be visible there. |
| PyTorch3D or point renderer fails to build or reports an undefined symbol | Verify `nvcc --version`, `CUDA_HOME`, and `torch.version.cuda`. Rebuild the extension in the active Python environment after installing the matching torch wheel. |
| PyRep cannot find `libcoppeliaSim.so.1` | Verify the extracted version is CoppeliaSim 4.1.0, confirm `COPPELIASIM_ROOT` is writable during the PyRep build, and put the directory on `LD_LIBRARY_PATH` before rerunning the PyRep install. |
| CoppeliaSim fails to create an OpenGL context, reports an `xcb` error, or exits before the first frame | Check `DISPLAY` and `XAUTHORITY` with `glxinfo -B` in the same shell. Point `QT_QPA_PLATFORM_PLUGIN_PATH` to the simulator root and use headless OpenCV. If your host requires PRIME offload, check the provider with `xrandr --listproviders`. Inspect `worker.log` in the printed output directory. |
| FFmpeg or `libx264` is missing | Check `ffmpeg -hide_banner -encoders` or set `BERNACT_FFMPEG` to an FFmpeg executable with `libx264` support. |
| Missing TEST data or checkpoint manifest | Check the exact `test/<task>/all_variations/episodes/` layout and pass the directory containing `manifest.json` as the checkpoint. |

## Repository layout

| Path | Contents |
| --- | --- |
| [`methods/`](methods/) | BernAct model, action solver, spatial memory, and joint training components |
| [`training/`](training/) | Training launcher, data preparation, and main configuration |
| [`evaluation/`](evaluation/) | RLBench evaluation launcher, scheduling, and recording |
| [`results/`](results/) | Reported main RLBench results |
| [`demos/`](demos/) | Selected RLBench rollouts |

Python formatting uses Ruff 0.15.1 with Python 3.11 as the target. The [native cube decoder](methods/action_solver/coarse_localization/native_cube_decoder.py) and the [canonical objective](methods/action_solver/local_action_field/field_c1/canonical_objective.py) are retained byte-for-byte because the planar decoder and normalization recipe record their source fingerprints.

```bash
ruff format --check --target-version py311 \
  --exclude native_cube_decoder.py --exclude canonical_objective.py \
  evaluation methods training
```

See the [code review guide](CODE_REVIEW_GUIDE.md) for inference and training entry points and [third-party notices](THIRD_PARTY_NOTICES.md) for upstream terms.
