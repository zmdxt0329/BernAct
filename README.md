# BernAct

BernAct learns a continuous Bernstein score field over end-effector position, orientation, and gripper state. The main policy uses spatial observation history, closed-form orientation optimization, and branch-and-bound position search. The reported E45 model completed 1,190 of 1,350 RLBench evaluation episodes across 18 tasks and three repeats, for a mean success rate of 88.1%.

## Dependencies

Use a Linux environment with CUDA, Python, PyTorch, and a working OpenGL display for CoppeliaSim. The local verification environment uses Python 3.11, PyTorch 2.11.0 with CUDA 12.8, torchvision 0.26.0, and CoppeliaSim 4.1.

Set `BERNACT_UPSTREAM` to a directory with the RVT and CLIP source checkouts. BernAct uses those source files directly, including CLIP's tokenizer vocabulary.

~~~bash
export BERNACT_UPSTREAM=/path/to/upstream
mkdir -p "$BERNACT_UPSTREAM"
git clone --recurse-submodules https://github.com/NVlabs/RVT.git "$BERNACT_UPSTREAM/RVT"
git clone https://github.com/openai/CLIP.git "$BERNACT_UPSTREAM/CLIP"
~~~

Install the RVT, PyRep, RLBench, YARR, PerAct Colab, and point-renderer dependencies using the [RVT-2 setup instructions](https://github.com/NVlabs/RVT#install). Build PyRep's extension with the CoppeliaSim installation visible, and build the point renderer and PyTorch3D against your installed PyTorch and CUDA versions. Install the compiler and CUDA toolkit before building the point renderer. Use `python -m pip install --no-build-isolation "$BERNACT_UPSTREAM/RVT/rvt/libs/point-renderer"` after PyTorch is installed. Install CLIP from the checkout. The evaluator also imports OpenCV, TensorBoard, and the RVT agent's Python dependencies, including bitsandbytes. Use FFmpeg with libx264 support.

Activate this environment before using the launchers, or set `BERNACT_PYTHON` to its Python executable. Set `COPPELIASIM_ROOT` and `DISPLAY` for the local simulator. On a host that uses NVIDIA PRIME offload, set `BERNACT_RENDER_PROVIDER` to the local provider name, or use `BERNACT_RENDER_PROVIDER_<index>` for each device. On a system with a separate matching NVIDIA driver installation, point `BERNACT_DRIVER_OVERLAY` to its root for the main launchers.

## Data and weights

- Set `BERNACT_RLBENCH_ROOT` to the extracted [PerAct RLBench benchmark data](https://github.com/NVlabs/RVT#install). Place the benchmark splits in `train/` and `test/`, directly under that directory or under its `raw/` subdirectory.
- Set `BERNACT_RVT2_WEIGHTS` to the official [RVT-2 model_99.pth](https://huggingface.co/ankgoyal/rvt/tree/f4c52270ebd3041aba0ebd77f43f4e2c4e660287/rvt2) and `BERNACT_CLIP_WEIGHTS` to [CLIP RN50 weights](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt).
- Download the complete `epoch_045/` directory from the [BernAct model repository on Hugging Face](https://huggingface.co/zmdxt0329/BernAct). Pass that directory to `--checkpoint` or set `BERNACT_CHECKPOINT` to it. Keep each file under the name recorded in the manifest. The component files contain the model configuration and the training normalization statistics. The portable evaluator loads those files and recreates the frozen vision layers from the official RVT-2 weights.

## Evaluate the main model

Run these commands from the BernAct directory. Replace the paths with the files on your machine. The device selector accepts physical GPU indices or NVIDIA UUIDs.

~~~bash
export BERNACT_RLBENCH_ROOT=/path/to/peract-rlbench
export BERNACT_RVT2_WEIGHTS=/path/to/model_99.pth
export BERNACT_CLIP_WEIGHTS=/path/to/RN50.pt
export COPPELIASIM_ROOT=/path/to/CoppeliaSim
export DISPLAY=:0

./evaluation/run --smoke --task close_jar --devices 0 \
  --checkpoint /path/to/bernact/epoch_045
~~~

The smoke command runs one closed-loop episode. The full evaluation uses 25 episodes per task, 18 tasks, three repeats, and a 25-step horizon.

~~~bash
plan=$(./evaluation/run --prepare bernact-e45 --devices 0 \
  --checkpoint /path/to/bernact/epoch_045)
./evaluation/run --plan-file "$plan"
~~~

Results and recordings are written to `results/main/`. Use a fresh campaign name for each run.

The [reported results](results/README.md) include per-task and per-episode data for the main model. The [demo index](demos/README.md) identifies the selected rollout clips and their outcomes.

## Train the main model

Prepare the training bundle from the official TRAIN demonstrations. This extracts the registered keyframes and creates the fixed augmentations and frozen visual features used by the trainer. The preparation script writes bundle-relative paths and content checksums. Allow approximately 145 GiB for the prepared bundle, plus space for the RLBench source data and training outputs. The reference one-update probe used approximately 40 GiB of allocated GPU memory.

~~~bash
export BERNACT_TRAIN_ASSETS=/path/to/processed-train

python training/prepare_training.py --output "$BERNACT_TRAIN_ASSETS" prepare --gpu 0
python training/prepare_training.py --output "$BERNACT_TRAIN_ASSETS" check

./training/run --run-id smoke-train --devices 0 --probe-updates 1 --wait
./training/run --run-id bernact-retrain --devices 0 --wait
~~~

The one-update probe checks the data, model initialization, and optimizer. The full run uses the main recipe and retains its epoch 45 checkpoint. Train on the TRAIN split and evaluate against TEST. To move a prepared bundle, point `BERNACT_TRAIN_ASSETS` to the new location. The trainer regenerates its local file verification cache as needed.

## Repository layout

| Path | Contents |
| --- | --- |
| `methods/` | BernAct model, action solver, spatial memory, and joint training components |
| `training/` | Training launcher, data preparation, and main configuration, including the task order used for evaluation |
| `evaluation/` | RLBench evaluation launcher, scheduling, and recording |
| `results/` | Reported main RLBench results |
| `demos/` | Selected RLBench rollouts |

## Third-party notices

See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream code and weights.
